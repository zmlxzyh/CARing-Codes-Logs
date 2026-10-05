"""Pure helpers for the EHR all-ground-truth CE monitor.

This module intentionally has no torch or vLLM dependency so candidate
construction, prompt-logprob parsing, and visit aggregation can be unit tested
without loading a model.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ehr_cot_utils import ANSWER_SEPARATOR, FULL_SID_PATTERN, normalize_cot_completion


GT_CE_VALUE = "gt_ce_monitor_value"
GT_CE_GT_COUNT = "gt_ce_monitor_gt_count"
GT_CE_FORCED_OPEN = "gt_ce_monitor_forced_open"
GT_CE_FORCED_CLOSE = "gt_ce_monitor_forced_close"
GT_CE_TRUNCATED = "gt_ce_monitor_truncated"
GT_CE_SCORING_SECONDS = "gt_ce_monitor_scoring_seconds"
GT_CE_TENSOR_KEYS = (
    GT_CE_VALUE,
    GT_CE_GT_COUNT,
    GT_CE_FORCED_OPEN,
    GT_CE_FORCED_CLOSE,
    GT_CE_TRUNCATED,
    GT_CE_SCORING_SECONDS,
)

_SID_COMPONENT_PATTERN = re.compile(r"<[abc]_\d+>")


@dataclass(frozen=True)
class GTCandidate:
    """One teacher-forced prompt ending in exactly one three-token GT SID."""

    prompt_token_ids: tuple[int, ...]
    target_token_ids: tuple[int, int, int]
    target_positions: tuple[int, int, int]
    rollout_index: int
    ground_truth_index: int
    sample_id: str


@dataclass(frozen=True)
class RolloutCandidateSet:
    candidates: tuple[GTCandidate, ...]
    gt_count: int
    forced_open: bool
    forced_close: bool
    truncated: bool


def _encode(tokenizer, text: str) -> list[int]:
    return [int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False)]


def parse_atomic_ground_truth_sids(
    tokenizer, raw_ground_truth: Any, *, context: str
) -> list[tuple[str, tuple[int, int, int]]]:
    """Parse and strictly validate unique SIDs made of three atomic tokens."""
    if isinstance(raw_ground_truth, str):
        try:
            ground_truth = json.loads(raw_ground_truth)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{context}: ground_truth_sids is not valid JSON") from exc
    else:
        ground_truth = raw_ground_truth

    if not isinstance(ground_truth, (list, tuple)) or not ground_truth:
        raise ValueError(f"{context}: ground_truth_sids must be a non-empty list")

    parsed: list[tuple[str, tuple[int, int, int]]] = []
    seen: set[str] = set()
    for gt_index, sid in enumerate(ground_truth):
        if not isinstance(sid, str) or FULL_SID_PATTERN.fullmatch(sid) is None:
            raise ValueError(f"{context}: invalid ground-truth SID at index {gt_index}: {sid!r}")
        if sid in seen:
            raise ValueError(f"{context}: duplicate ground-truth SID: {sid}")
        seen.add(sid)

        components = _SID_COMPONENT_PATTERN.findall(sid)
        if len(components) != 3 or "".join(components) != sid:
            raise ValueError(f"{context}: SID is not exactly three components: {sid}")
        component_ids = []
        for component in components:
            encoded_component = _encode(tokenizer, component)
            if len(encoded_component) != 1:
                raise ValueError(
                    f"{context}: SID component is not one atomic token: {component!r} -> {encoded_component}"
                )
            component_ids.append(encoded_component[0])
        encoded_sid = _encode(tokenizer, sid)
        if encoded_sid != component_ids:
            raise ValueError(
                f"{context}: SID does not encode as its three atomic components: {sid!r} -> {encoded_sid}"
            )
        parsed.append((sid, tuple(component_ids)))
    return parsed


def build_rollout_gt_candidates(
    *,
    tokenizer,
    prompt_token_ids: Sequence[int],
    raw_response_text: str,
    raw_ground_truth: Any,
    max_model_len: int,
    rollout_index: int,
    sample_id: str,
    reserve_generation_tokens: int = 1,
) -> RolloutCandidateSet:
    """Build all-GT scoring prompts for one rollout, truncating only the CoT tail."""
    context = f"sample_id={sample_id}, rollout_index={rollout_index}"
    normalized = normalize_cot_completion(raw_response_text)
    parsed_ground_truth = parse_atomic_ground_truth_sids(
        tokenizer, raw_ground_truth, context=context
    )

    prompt_ids = [int(token_id) for token_id in prompt_token_ids]
    cot_prefix_ids = _encode(tokenizer, normalized["cot_prefix"])
    open_ids = _encode(tokenizer, "<think>")
    separator_ids = _encode(tokenizer, ANSWER_SEPARATOR)
    if not open_ids or cot_prefix_ids[: len(open_ids)] != open_ids:
        raise ValueError(f"{context}: normalized CoT prefix does not preserve the opening delimiter")

    target_width = 3
    cot_budget = (
        int(max_model_len)
        - int(reserve_generation_tokens)
        - len(prompt_ids)
        - len(separator_ids)
        - target_width
    )
    if cot_budget < len(open_ids):
        required = (
            len(prompt_ids)
            + len(open_ids)
            + len(separator_ids)
            + target_width
            + int(reserve_generation_tokens)
        )
        raise ValueError(
            f"{context}: prompt plus delimiters/SID/scoring token requires {required} tokens, "
            f"exceeding model context={max_model_len}"
        )

    truncated = len(cot_prefix_ids) > cot_budget
    retained_cot_prefix_ids = cot_prefix_ids[:cot_budget]
    candidate_prefix = prompt_ids + retained_cot_prefix_ids + separator_ids
    candidates = []
    for gt_index, (_, target_ids) in enumerate(parsed_ground_truth):
        target_start = len(candidate_prefix)
        candidate_ids = tuple(candidate_prefix + list(target_ids))
        if len(candidate_ids) + reserve_generation_tokens > max_model_len:
            raise RuntimeError(f"{context}: internal context-budget error")
        candidates.append(
            GTCandidate(
                prompt_token_ids=candidate_ids,
                target_token_ids=target_ids,
                target_positions=(target_start, target_start + 1, target_start + 2),
                rollout_index=int(rollout_index),
                ground_truth_index=gt_index,
                sample_id=str(sample_id),
            )
        )
    return RolloutCandidateSet(
        candidates=tuple(candidates),
        gt_count=len(candidates),
        forced_open=bool(normalized["cot_forced_open"]),
        forced_close=bool(normalized["cot_forced_close"]),
        truncated=truncated,
    )


def _lookup_actual_logprob(position_logprobs: Any, token_id: int, *, context: str) -> float:
    if position_logprobs is None:
        raise RuntimeError(f"{context}: prompt log-prob entry is missing")
    try:
        value = position_logprobs[token_id]
    except (KeyError, TypeError, IndexError):
        try:
            value = position_logprobs[str(token_id)]
        except (KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"{context}: actual target token {token_id} is missing") from exc
    logprob = getattr(value, "logprob", value)
    try:
        logprob = float(logprob)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{context}: invalid log-prob value {logprob!r}") from exc
    if not math.isfinite(logprob):
        raise RuntimeError(f"{context}: non-finite log-prob {logprob!r}")
    return logprob


def candidate_ce_from_prompt_logprobs(request_output: Any, candidate: GTCandidate) -> float:
    """Extract the actual three target-token log-probs from one vLLM response."""
    context = (
        f"sample_id={candidate.sample_id}, rollout_index={candidate.rollout_index}, "
        f"ground_truth_index={candidate.ground_truth_index}"
    )
    returned_prompt_ids = getattr(request_output, "prompt_token_ids", None)
    if returned_prompt_ids is not None:
        returned_prompt_ids = tuple(int(token_id) for token_id in returned_prompt_ids)
        if returned_prompt_ids != candidate.prompt_token_ids:
            raise RuntimeError(f"{context}: vLLM response prompt is out of order or altered")

    prompt_logprobs = getattr(request_output, "prompt_logprobs", None)
    if prompt_logprobs is None:
        raise RuntimeError(f"{context}: vLLM did not return prompt_logprobs")
    if len(prompt_logprobs) != len(candidate.prompt_token_ids):
        raise RuntimeError(
            f"{context}: prompt_logprobs length={len(prompt_logprobs)} does not match "
            f"prompt length={len(candidate.prompt_token_ids)}"
        )

    target_logprobs = []
    for position, token_id in zip(
        candidate.target_positions, candidate.target_token_ids, strict=True
    ):
        if candidate.prompt_token_ids[position] != token_id:
            raise RuntimeError(f"{context}: target position/token metadata is inconsistent")
        target_logprobs.append(
            _lookup_actual_logprob(
                prompt_logprobs[position], token_id, context=f"{context}, position={position}"
            )
        )
    ce = -sum(target_logprobs) / 3.0
    if not math.isfinite(ce):
        raise RuntimeError(f"{context}: non-finite CE {ce!r}")
    return ce


def score_gt_candidates_batched(
    candidates: Sequence[GTCandidate],
    *,
    rollout_gt_counts: Sequence[int],
    candidate_batch_size: int,
    generate_batch,
) -> list[float]:
    """Score candidates in stable chunks and return one all-GT mean per rollout."""
    candidate_batch_size = int(candidate_batch_size)
    if candidate_batch_size <= 0:
        raise ValueError("candidate_batch_size must be positive")
    rollout_gt_counts = [int(count) for count in rollout_gt_counts]
    if not rollout_gt_counts or any(count <= 0 for count in rollout_gt_counts):
        raise ValueError("rollout_gt_counts must contain positive counts")
    if len(candidates) != sum(rollout_gt_counts):
        raise RuntimeError(
            "all-GT CE candidate count mismatch: "
            f"expected={sum(rollout_gt_counts)}, built={len(candidates)}"
        )

    order = [
        (candidate.rollout_index, candidate.ground_truth_index)
        for candidate in candidates
    ]
    if order != sorted(order):
        raise RuntimeError("all-GT CE candidates are not in stable rollout/GT order")

    rollout_ce_sums = [0.0] * len(rollout_gt_counts)
    rollout_candidate_counts = [0] * len(rollout_gt_counts)
    scored_candidate_count = 0
    for start in range(0, len(candidates), candidate_batch_size):
        chunk = candidates[start : start + candidate_batch_size]
        chunk_outputs = generate_batch(chunk)
        if len(chunk_outputs) != len(chunk):
            raise RuntimeError(
                "all-GT CE vLLM response count mismatch: "
                f"requested={len(chunk)}, returned={len(chunk_outputs)}"
            )
        for candidate, request_output in zip(chunk, chunk_outputs, strict=True):
            if not 0 <= candidate.rollout_index < len(rollout_gt_counts):
                raise RuntimeError(
                    f"all-GT CE candidate has invalid rollout_index={candidate.rollout_index}"
                )
            ce = candidate_ce_from_prompt_logprobs(request_output, candidate)
            rollout_ce_sums[candidate.rollout_index] += ce
            rollout_candidate_counts[candidate.rollout_index] += 1
            scored_candidate_count += 1

    if scored_candidate_count != len(candidates):
        raise RuntimeError(
            "all-GT CE scoring returned a partial result: "
            f"expected={len(candidates)}, scored={scored_candidate_count}"
        )
    rollout_ces = []
    for rollout_index, expected_count in enumerate(rollout_gt_counts):
        actual_count = rollout_candidate_counts[rollout_index]
        if actual_count != expected_count:
            raise RuntimeError(
                f"all-GT CE rollout {rollout_index}: expected {expected_count} "
                f"GT scores, got {actual_count}"
            )
        rollout_ces.append(rollout_ce_sums[rollout_index] / actual_count)
    return rollout_ces


def aggregate_gt_ce_records(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_rollout_n: int,
    metric_prefix: str,
    scoring_seconds: float,
) -> dict[str, float]:
    """Aggregate rollout CE as GT -> rollout -> visit macro means."""
    expected_rollout_n = int(expected_rollout_n)
    if expected_rollout_n <= 0:
        raise ValueError("expected_rollout_n must be positive")
    records = list(records)
    if not records:
        raise ValueError("all-GT CE monitoring produced no rollout records")

    grouped: dict[str, list[float]] = defaultdict(list)
    grouped_gt_counts: dict[str, set[int]] = defaultdict(set)
    gt_counts = []
    forced_opens = []
    forced_closes = []
    truncations = []
    for index, record in enumerate(records):
        sample_id = record.get("sample_id")
        if sample_id is None or str(sample_id) == "":
            raise ValueError(f"all-GT CE rollout {index} has no sample_id")
        ce = float(record["ce"])
        gt_count = int(record["gt_count"])
        if not math.isfinite(ce):
            raise ValueError(f"sample_id={sample_id}: non-finite rollout CE {ce!r}")
        if gt_count <= 0:
            raise ValueError(f"sample_id={sample_id}: non-positive GT count {gt_count}")
        normalized_sample_id = str(sample_id)
        grouped[normalized_sample_id].append(ce)
        grouped_gt_counts[normalized_sample_id].add(gt_count)
        gt_counts.append(gt_count)
        forced_opens.append(bool(record["forced_open"]))
        forced_closes.append(bool(record["forced_close"]))
        truncations.append(bool(record["truncated"]))

    for sample_id, rollout_ces in grouped.items():
        if len(rollout_ces) != expected_rollout_n:
            raise ValueError(
                f"sample_id={sample_id}: expected {expected_rollout_n} rollouts, got {len(rollout_ces)}"
            )
        if len(grouped_gt_counts[sample_id]) != 1:
            raise ValueError(
                f"sample_id={sample_id}: rollout GT counts disagree: "
                f"{sorted(grouped_gt_counts[sample_id])}"
            )

    visit_means = [sum(values) / len(values) for values in grouped.values()]
    rollout_count = len(records)
    prefix = metric_prefix.rstrip("/")
    scoring_seconds = float(scoring_seconds)
    if not math.isfinite(scoring_seconds) or scoring_seconds < 0:
        raise ValueError(f"invalid all-GT CE scoring_seconds={scoring_seconds!r}")
    return {
        f"{prefix}/all_gt_mean": sum(visit_means) / len(visit_means),
        f"{prefix}/visit_count": float(len(grouped)),
        f"{prefix}/rollout_count": float(rollout_count),
        f"{prefix}/candidate_pair_count": float(sum(gt_counts)),
        f"{prefix}/cot_forced_open_rate": sum(forced_opens) / rollout_count,
        f"{prefix}/cot_forced_close_rate": sum(forced_closes) / rollout_count,
        f"{prefix}/cot_truncation_rate": sum(truncations) / rollout_count,
        f"{prefix}/scoring_seconds": scoring_seconds,
    }


def should_monitor_gt_ce_train_step(
    *, enabled: bool, train_freq: int, global_step: int, is_last_step: bool
) -> bool:
    """Return whether the pre-update actor should be CE-scored at this step."""
    if not enabled:
        return False
    train_freq = int(train_freq)
    if train_freq <= 0:
        raise ValueError("gt_ce_monitor.train_freq must be positive")
    return bool(is_last_step or int(global_step) % train_freq == 0)
