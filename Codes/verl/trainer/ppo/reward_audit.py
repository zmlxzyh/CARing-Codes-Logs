"""Step-scoped reward, advantage, and policy-probability audits for PPO."""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


REWARD_AUDIT_SCHEMA_VERSION = 1


def parse_reward_audit_steps(values: Any) -> tuple[int, ...]:
    """Normalize a Hydra list or comma-separated audit-step string."""
    if values is None or values == "":
        return ()
    if isinstance(values, str):
        materialized: Iterable[Any] = values.split(",")
    elif isinstance(values, Iterable):
        materialized = values
    else:
        raise ValueError("reward audit steps must be a list or comma-separated string")

    steps: set[int] = set()
    for raw in materialized:
        text = str(raw).strip()
        if not text:
            continue
        try:
            step = int(text)
        except ValueError as exc:
            raise ValueError(f"invalid reward audit step: {raw!r}") from exc
        if step <= 0:
            raise ValueError(f"reward audit steps must be positive, got {step}")
        steps.add(step)
    return tuple(sorted(steps))


def select_complete_group_indices(
    group_ids: Sequence[Any],
    *,
    max_groups: int,
    expected_rollout_n: int,
    seed: int | None = None,
) -> list[int]:
    """Select complete rollout groups without assuming batch order.

    Supplying ``seed`` makes the group sample random but reproducible.  Omitting
    it preserves insertion order, which is useful in unit tests and callers that
    have already shuffled their groups.
    """
    max_groups = int(max_groups)
    expected_rollout_n = int(expected_rollout_n)
    if max_groups <= 0:
        raise ValueError("reward audit token_sample_groups must be positive")
    if expected_rollout_n <= 0:
        raise ValueError("expected_rollout_n must be positive")

    grouped: dict[str, list[int]] = defaultdict(list)
    order: list[str] = []
    for index, raw_group_id in enumerate(group_ids):
        group_id = str(raw_group_id)
        if group_id not in grouped:
            order.append(group_id)
        grouped[group_id].append(index)

    complete = [
        group_id for group_id in order if len(grouped[group_id]) == expected_rollout_n
    ]
    if len(complete) < max_groups:
        histogram = Counter(len(indices) for indices in grouped.values())
        raise ValueError(
            "reward audit cannot select the requested number of complete groups: "
            f"requested={max_groups}, available={len(complete)}, "
            f"group_size_histogram={dict(sorted(histogram.items()))}"
        )
    if seed is not None:
        complete = list(np.random.default_rng(seed).permutation(complete))
    return [index for group_id in complete[:max_groups] for index in grouped[group_id]]


def masked_logprob_statistics(
    log_probs: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return response lengths, summed logprob, and mean logprob per token."""
    if log_probs.shape != response_mask.shape:
        raise ValueError("log_probs and response_mask must have identical shapes")
    mask = response_mask.to(dtype=log_probs.dtype)
    lengths = mask.sum(dim=-1)
    if torch.any(lengths <= 0):
        raise ValueError("reward audit requires every response to contain a token")
    sums = (log_probs * mask).sum(dim=-1)
    means = sums / lengths
    return tuple(
        tensor.detach().cpu().to(dtype=torch.float64).numpy()
        for tensor in (lengths, sums, means)
    )


def compute_binary_em_sequence_advantage(
    exact_matches: Sequence[Any],
    group_ids: Sequence[Any],
    *,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Recompute the standard GRPO exact-match advantage for offline comparison."""
    exact = np.asarray(exact_matches, dtype=np.float64)
    if exact.ndim != 1 or len(exact) != len(group_ids):
        raise ValueError(
            "exact_matches and group_ids must be aligned one-dimensional values"
        )
    if not np.isin(exact, (0.0, 1.0)).all():
        raise ValueError("exact_matches must be binary")

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        grouped[str(group_id)].append(index)

    advantages = np.zeros_like(exact)
    for indices in grouped.values():
        values = exact[indices]
        if len(indices) == 1:
            mean = 0.0
            std = 1.0
        else:
            mean = float(values.mean())
            std = float(values.std(ddof=1))
        advantages[indices] = (values - mean) / (std + epsilon)
    return advantages


def sequence_advantage_from_tokens(
    token_advantages: torch.Tensor,
    response_mask: torch.Tensor,
) -> np.ndarray:
    """Collapse the broadcast token-level advantage to one value per response."""
    _, _, means = masked_logprob_statistics(token_advantages, response_mask)
    return means


def _entropy_from_counter(values: Counter[str]) -> tuple[float, float, float]:
    count = sum(values.values())
    if count == 0:
        return 0.0, 0.0, 0.0
    probabilities = np.asarray(list(values.values()), dtype=np.float64) / count
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    return entropy, float(np.exp(entropy)), max(values.values()) / count


def _sample_std(values: Sequence[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _json_sid_list(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return []
    else:
        decoded = value
    if not isinstance(decoded, (list, tuple)):
        return []
    return [str(item) for item in decoded]


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _group_type(
    *,
    hit_count: int,
    correct_sid_count: int,
    hit_frequencies: Sequence[int],
    reward_std: float,
) -> str:
    if hit_count == 0:
        return "zero_hit"
    if reward_std == 0:
        return "zero_reward_variance"
    if correct_sid_count == 1:
        return "single_correct_sid"
    if len(set(hit_frequencies)) <= 1:
        return "multi_correct_equal_frequency"
    return "diversity_active"


def build_reward_audit_records(
    *,
    step: int,
    group_ids: Sequence[Any],
    rollout_ids: Sequence[Any],
    answer_sids: Sequence[Any],
    exact_matches: Sequence[Any],
    answer_sid_frequencies: Sequence[Any],
    diversity_bonuses: Sequence[Any],
    scores: Sequence[Any],
    current_advantages: Sequence[Any],
    response_token_lengths: Sequence[Any],
    old_logprob_sums: Sequence[Any],
    old_logprob_means: Sequence[Any],
    ref_logprob_sums: Sequence[Any],
    ref_logprob_means: Sequence[Any],
    actor_ref_logratio_means: Sequence[Any],
    outputs: Sequence[str],
    prompts: Sequence[str],
    extra_infos: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build rollout-level and group-level audit tables plus a compact summary."""
    fields = {
        "group_ids": group_ids,
        "rollout_ids": rollout_ids,
        "answer_sids": answer_sids,
        "exact_matches": exact_matches,
        "answer_sid_frequencies": answer_sid_frequencies,
        "diversity_bonuses": diversity_bonuses,
        "scores": scores,
        "current_advantages": current_advantages,
        "response_token_lengths": response_token_lengths,
        "old_logprob_sums": old_logprob_sums,
        "old_logprob_means": old_logprob_means,
        "ref_logprob_sums": ref_logprob_sums,
        "ref_logprob_means": ref_logprob_means,
        "actor_ref_logratio_means": actor_ref_logratio_means,
        "outputs": outputs,
        "prompts": prompts,
        "extra_infos": extra_infos,
    }
    lengths = {len(value) for value in fields.values()}
    if len(lengths) != 1:
        raise ValueError(
            "reward audit inputs have inconsistent lengths: "
            + ", ".join(f"{name}={len(value)}" for name, value in fields.items())
        )

    group_ids = [str(value) for value in group_ids]
    answer_sids = ["" if value is None else str(value).strip() for value in answer_sids]
    exact = np.asarray(exact_matches, dtype=np.float64)
    frequencies = np.asarray(answer_sid_frequencies, dtype=np.int64)
    bonuses = np.asarray(diversity_bonuses, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    current_advantages = np.asarray(current_advantages, dtype=np.float64)
    em_advantages = compute_binary_em_sequence_advantage(exact, group_ids)
    advantage_delta = current_advantages - em_advantages

    response_lengths = np.asarray(response_token_lengths, dtype=np.int64)
    old_sums = np.asarray(old_logprob_sums, dtype=np.float64)
    old_means = np.asarray(old_logprob_means, dtype=np.float64)
    ref_sums = np.asarray(ref_logprob_sums, dtype=np.float64)
    ref_means = np.asarray(ref_logprob_means, dtype=np.float64)
    actor_ref_means = np.asarray(actor_ref_logratio_means, dtype=np.float64)

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    group_order: list[str] = []
    for index, group_id in enumerate(group_ids):
        if group_id not in grouped_indices:
            group_order.append(group_id)
        grouped_indices[group_id].append(index)

    group_context: dict[str, dict[str, Any]] = {}
    group_records: list[dict[str, Any]] = []
    group_type_counts: Counter[str] = Counter()

    for group_id in group_order:
        indices = grouped_indices[group_id]
        group_answers = [answer_sids[index] for index in indices if answer_sids[index]]
        answer_counts = Counter(group_answers)
        dominant_sid, dominant_count = (
            answer_counts.most_common(1)[0] if answer_counts else ("", 0)
        )
        correct_sids = {
            answer_sids[index]
            for index in indices
            if exact[index] == 1.0 and answer_sids[index]
        }
        correct_sid_counts = {
            sid: int(answer_counts[sid]) for sid in sorted(correct_sids)
        }
        hit_indices = [index for index in indices if exact[index] == 1.0]
        hit_count = len(hit_indices)
        unique_correct_count = len(correct_sids)
        hit_frequencies = [int(frequencies[index]) for index in hit_indices]
        group_scores = scores[indices]
        reward_mean = float(group_scores.mean())
        reward_std = _sample_std(group_scores)
        group_delta = advantage_delta[indices]
        diversity_active = bool(np.max(np.abs(group_delta), initial=0.0) > 1e-6)
        group_type = _group_type(
            hit_count=hit_count,
            correct_sid_count=unique_correct_count,
            hit_frequencies=hit_frequencies,
            reward_std=reward_std,
        )
        group_type_counts[group_type] += 1

        extra = (
            extra_infos[indices[0]] if isinstance(extra_infos[indices[0]], dict) else {}
        )
        ground_truth_sids = _json_sid_list(extra.get("ground_truth_sids", []))
        ground_truth_count = int(
            extra.get("ground_truth_count", len(ground_truth_sids))
        )
        entropy, effective_count, top1_share = _entropy_from_counter(answer_counts)
        hit_efficiency = unique_correct_count / hit_count if hit_count else None
        union_coverage = (
            unique_correct_count / ground_truth_count
            if ground_truth_count > 0
            else None
        )
        correlation = _safe_correlation(
            current_advantages[indices], em_advantages[indices]
        )
        record = {
            "schema_version": REWARD_AUDIT_SCHEMA_VERSION,
            "step": int(step),
            "uid": group_id,
            "sample_id": str(extra.get("sample_id", "")),
            "split": str(extra.get("split", "")),
            "prompt": str(prompts[indices[0]]),
            "ground_truth_sids": ground_truth_sids,
            "ground_truth_count": ground_truth_count,
            "original_visit_count": _optional_int(extra.get("original_visit_count")),
            "retained_visit_count": _optional_int(extra.get("retained_visit_count")),
            "visits_dropped": _optional_int(extra.get("visits_dropped")),
            "prompt_length": _optional_int(extra.get("prompt_length")),
            "rollout_count": len(indices),
            "parsed_count": len(group_answers),
            "unique_answer_sid_count": len(answer_counts),
            "answer_sid_counts": dict(sorted(answer_counts.items())),
            "dominant_sid": dominant_sid,
            "dominant_count": dominant_count,
            "dominant_share": dominant_count / len(indices),
            "sid_entropy_group": entropy,
            "sid_effective_count_group": effective_count,
            "sid_top1_share_group_parsed": top1_share,
            "hit_count": hit_count,
            "unique_correct_sid_count": unique_correct_count,
            "correct_sid_counts": correct_sid_counts,
            "hit_frequency_partition": sorted(hit_frequencies, reverse=True),
            "hit_efficiency_unique_per_hit": hit_efficiency,
            "hit_duplicate_rate": (
                None if hit_efficiency is None else 1.0 - hit_efficiency
            ),
            "gt_union_coverage": union_coverage,
            "reward_mean": reward_mean,
            "reward_std_grpo": reward_std,
            "zero_reward_variance": reward_std == 0.0,
            "current_advantage_mean": float(current_advantages[indices].mean()),
            "current_advantage_std": _sample_std(current_advantages[indices]),
            "em_advantage_mean": float(em_advantages[indices].mean()),
            "em_advantage_std": _sample_std(em_advantages[indices]),
            "advantage_delta_l2": float(np.linalg.norm(group_delta)),
            "advantage_delta_max_abs": float(np.max(np.abs(group_delta), initial=0.0)),
            "advantage_current_em_correlation": correlation,
            "diversity_active": diversity_active,
            "group_type": group_type,
        }
        group_records.append(record)
        group_context[group_id] = {
            "reward_mean": reward_mean,
            "reward_std_grpo": reward_std,
            "group_type": group_type,
            "diversity_active": diversity_active,
        }

    sequence_records: list[dict[str, Any]] = []
    for index, group_id in enumerate(group_ids):
        extra = extra_infos[index] if isinstance(extra_infos[index], dict) else {}
        context = group_context[group_id]
        sequence_records.append(
            {
                "schema_version": REWARD_AUDIT_SCHEMA_VERSION,
                "step": int(step),
                "uid": group_id,
                "sample_id": str(extra.get("sample_id", "")),
                "split": str(extra.get("split", "")),
                "rollout_id": int(rollout_ids[index]),
                "output": str(outputs[index]),
                "answer_sid": answer_sids[index],
                "parse_ok": bool(answer_sids[index]),
                "exact_match": float(exact[index]),
                "answer_sid_frequency": int(frequencies[index]),
                "reward": float(scores[index]),
                "diversity_bonus": float(bonuses[index]),
                "group_reward_mean": context["reward_mean"],
                "group_reward_std_grpo": context["reward_std_grpo"],
                "current_advantage": float(current_advantages[index]),
                "em_advantage": float(em_advantages[index]),
                "diversity_advantage_delta": float(advantage_delta[index]),
                "diversity_active_group": context["diversity_active"],
                "group_type": context["group_type"],
                "old_logprob_sum": float(old_sums[index]),
                "old_logprob_mean_per_token": float(old_means[index]),
                "ref_logprob_sum": float(ref_sums[index]),
                "ref_logprob_mean_per_token": float(ref_means[index]),
                "actor_ref_logratio_mean": float(actor_ref_means[index]),
                "response_token_length": int(response_lengths[index]),
            }
        )

    global_counts = Counter(answer_sid for answer_sid in answer_sids if answer_sid)
    global_entropy, global_effective_count, global_top1_share = _entropy_from_counter(
        global_counts
    )
    hit_frequencies = frequencies[exact == 1.0]
    correlation = _safe_correlation(current_advantages, em_advantages)
    summary = {
        "schema_version": REWARD_AUDIT_SCHEMA_VERSION,
        "step": int(step),
        "reward_semantics": "training score z_i/c_i; exact_match stores z_i",
        "old_logprob_semantics": "actor probability before this step's optimizer update",
        "ref_logprob_semantics": "frozen reference probability on the same response",
        "rollout_count": len(group_ids),
        "group_count": len(group_records),
        "group_type_count": dict(sorted(group_type_counts.items())),
        "group_type_rate": {
            key: value / len(group_records)
            for key, value in sorted(group_type_counts.items())
        },
        "diversity_active_group_rate": (
            sum(record["diversity_active"] for record in group_records)
            / len(group_records)
        ),
        "zero_reward_variance_group_rate": (
            sum(record["zero_reward_variance"] for record in group_records)
            / len(group_records)
        ),
        "single_correct_sid_given_hit_group_rate": (
            sum(
                record["hit_count"] > 0 and record["unique_correct_sid_count"] == 1
                for record in group_records
            )
            / max(1, sum(record["hit_count"] > 0 for record in group_records))
        ),
        "hit_frequency_histogram": {
            str(key): value
            for key, value in sorted(Counter(hit_frequencies.tolist()).items())
        },
        "hit_frequency_one_rate": (
            float(np.mean(hit_frequencies == 1)) if hit_frequencies.size else 0.0
        ),
        "reward_value_histogram": {
            format(float(key), ".12g"): value
            for key, value in sorted(Counter(scores.tolist()).items())
        },
        "sid_entropy_global": global_entropy,
        "sid_effective_count_global": global_effective_count,
        "sid_top1_share_global": global_top1_share,
        "global_answer_sid_top50": [
            {"sid": sid, "count": count, "share": count / sum(global_counts.values())}
            for sid, count in global_counts.most_common(50)
        ],
        "current_em_advantage_correlation": correlation,
        "advantage_delta_l2": float(np.linalg.norm(advantage_delta)),
        "advantage_delta_mean_abs": float(np.mean(np.abs(advantage_delta))),
        "probability_summary": {
            "old_logprob_sum_mean": float(old_sums.mean()),
            "old_logprob_mean_per_token_mean": float(old_means.mean()),
            "ref_logprob_sum_mean": float(ref_sums.mean()),
            "ref_logprob_mean_per_token_mean": float(ref_means.mean()),
            "actor_ref_logratio_mean": float(actor_ref_means.mean()),
            "response_token_length_mean": float(response_lengths.mean()),
        },
    }
    return sequence_records, group_records, summary


def _atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def write_reward_audit_step(
    *,
    output_dir: str | Path,
    step: int,
    sequence_records: Sequence[dict[str, Any]],
    group_records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    token_payload: dict[str, Any],
) -> Path:
    """Atomically publish one self-contained audit-step directory."""
    step_dir = Path(output_dir).expanduser() / f"step_{int(step):06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        step_dir / "sequences.jsonl",
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in sequence_records
        ),
    )
    _atomic_write_text(
        step_dir / "groups.jsonl",
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in group_records
        ),
    )
    _atomic_write_text(
        step_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    token_path = step_dir / "token_logprobs.pt"
    temporary = token_path.with_name(f".{token_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(token_payload, temporary)
    os.replace(temporary, token_path)
    return step_dir


def build_token_logprob_payload(
    *,
    step: int,
    selected_indices: Sequence[int],
    group_ids: Sequence[Any],
    rollout_ids: Sequence[Any],
    sample_ids: Sequence[Any],
    response_token_ids: torch.Tensor,
    response_mask: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
) -> dict[str, Any]:
    """Create the portable CPU tensor bundle for the sampled token audit."""
    expected_shape = response_token_ids.shape
    for name, tensor in {
        "response_mask": response_mask,
        "old_log_probs": old_log_probs,
        "ref_log_probs": ref_log_probs,
        "new_log_probs": new_log_probs,
    }.items():
        if tensor.shape != expected_shape:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} differs from response tokens "
                f"{tuple(expected_shape)}"
            )
    mask = response_mask.bool()
    lengths = mask.sum(dim=-1)
    if torch.any(lengths <= 0):
        raise ValueError("token logprob audit selected an empty response")
    old_ref = old_log_probs - ref_log_probs
    new_ref = new_log_probs - ref_log_probs
    new_old = new_log_probs - old_log_probs

    float_mask = mask.to(dtype=old_log_probs.dtype)

    def sequence_sum(tensor: torch.Tensor) -> torch.Tensor:
        return (tensor * float_mask).sum(dim=-1)

    def sequence_mean(tensor: torch.Tensor) -> torch.Tensor:
        return sequence_sum(tensor) / lengths.to(dtype=tensor.dtype)

    def cpu(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().cpu().contiguous()

    return {
        "schema_version": REWARD_AUDIT_SCHEMA_VERSION,
        "step": int(step),
        "selected_indices": torch.as_tensor(selected_indices, dtype=torch.int64),
        "uid": [str(value) for value in group_ids],
        "sample_id": [str(value) for value in sample_ids],
        "rollout_id": torch.as_tensor(rollout_ids, dtype=torch.int64),
        "response_token_ids": cpu(response_token_ids),
        "response_mask": cpu(mask),
        "response_token_length": cpu(lengths.to(dtype=torch.int64)),
        "old_logprob_sum": cpu(sequence_sum(old_log_probs)),
        "old_logprob_mean_per_token": cpu(sequence_mean(old_log_probs)),
        "ref_logprob_sum": cpu(sequence_sum(ref_log_probs)),
        "ref_logprob_mean_per_token": cpu(sequence_mean(ref_log_probs)),
        "new_logprob_sum": cpu(sequence_sum(new_log_probs)),
        "new_logprob_mean_per_token": cpu(sequence_mean(new_log_probs)),
        "actor_ref_logratio_mean": cpu(sequence_mean(old_ref)),
        "new_ref_logratio_mean": cpu(sequence_mean(new_ref)),
        "new_old_logratio_mean": cpu(sequence_mean(new_old)),
        "old_logprob": cpu(old_log_probs),
        "ref_logprob": cpu(ref_log_probs),
        "new_logprob": cpu(new_log_probs),
        "old_ref_logratio": cpu(old_ref),
        "new_ref_logratio": cpu(new_ref),
        "new_old_logratio": cpu(new_old),
    }
