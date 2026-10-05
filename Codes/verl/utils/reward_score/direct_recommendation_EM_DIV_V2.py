"""Visit-level exact-match reward with counterfactual SID-diversity diagnostics."""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


FULL_SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+>")
DIAGNOSTIC_SCHEMA_VERSION = 3
_DIAGNOSTIC_LOCK = threading.Lock()
_DIAGNOSTIC_SESSION_ID = str(uuid.uuid4())
_DIAGNOSTIC_CALL_INDEX = 0


def extract_answer_sid(solution_str: Any) -> str | None:
    """Return the unique strict answer after the final closing think tag."""
    solution = "" if solution_str is None else str(solution_str)
    if "</think>" not in solution:
        return None
    answer_region = solution.rsplit("</think>", 1)[1].strip()
    if FULL_SID_PATTERN.fullmatch(answer_region) is None:
        return None
    return answer_region


def parse_ground_truth_sids(ground_truth: Any) -> tuple[str, ...]:
    """Decode the converter's JSON-string list and reject malformed targets."""
    if isinstance(ground_truth, str):
        try:
            parsed = json.loads(ground_truth)
        except json.JSONDecodeError as exc:
            raise ValueError("ground_truth is not valid JSON") from exc
    else:
        parsed = (
            ground_truth.tolist() if hasattr(ground_truth, "tolist") else ground_truth
        )
    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError("ground_truth must decode to a non-empty SID list")

    normalized: list[str] = []
    for sid in parsed:
        if not isinstance(sid, str) or FULL_SID_PATTERN.fullmatch(sid.strip()) is None:
            raise ValueError(f"ground_truth contains an invalid SID: {sid!r}")
        normalized.append(sid.strip())
    if len(normalized) != len(set(normalized)):
        raise ValueError("ground_truth contains duplicate SIDs")
    return tuple(normalized)


def exact_match_score(solution_str: Any, ground_truth: Any) -> tuple[float, str | None]:
    answer_sid = extract_answer_sid(solution_str)
    targets = parse_ground_truth_sids(ground_truth)
    return float(answer_sid is not None and answer_sid in set(targets)), answer_sid


def _as_float(value: Any, *, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not 0 <= parsed <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {parsed}")
    return parsed


def _as_nonnegative_float(value: Any, *, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be non-negative, got {parsed}")
    return parsed


def _apply_correct_sid_diversity_reward(
    scored: list[dict[str, Any]], *, diversity_beta: float
) -> None:
    """Attach legacy beta*z_i/c_i diagnostics while keeping the score equal to z_i.

    ``z_i`` is the full-SID exact-match indicator and ``c_i`` is the number of
    rollouts in the same prompt group that emitted the same SID. The legacy
    shaped reward is retained only for counterfactual diagnostics and never
    enters the optimizer's actual reward score.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in scored:
        groups[(item["split"], item["sample_id"])].append(item)

    for (split, _), group in groups.items():
        answer_counts = Counter(
            item["answer_sid"] for item in group if item["answer_sid"] is not None
        )
        for item in group:
            answer_sid = item["answer_sid"]
            frequency = (
                answer_counts.get(answer_sid, 0) if answer_sid is not None else 0
            )
            exact_match = float(item["exact_match"])
            diversity_bonus = 0.0
            if split == "train" and exact_match == 1.0:
                if frequency <= 0:
                    raise RuntimeError(
                        "a correct parsed SID must have positive group frequency"
                    )
                diversity_bonus = diversity_beta / frequency
            item["answer_sid_frequency"] = frequency
            item["diversity_bonus"] = diversity_bonus
            item["legacy_shaped_reward"] = exact_match + diversity_bonus
            item["score"] = exact_match


def _group_summary(group: list[dict[str, Any]]) -> dict[str, Any]:
    group_size = len(group)
    parsed_answers = [item["answer_sid"] for item in group if item["answer_sid"]]
    answer_counts = Counter(parsed_answers)
    dominant_count = max(answer_counts.values(), default=0)
    actual_rewards = [float(item["score"]) for item in group]
    shaped_rewards = [float(item["legacy_shaped_reward"]) for item in group]
    exact_matches = [float(item["exact_match"]) for item in group]
    correct_answers = {
        item["answer_sid"]
        for item in group
        if item["exact_match"] == 1.0 and item["answer_sid"] is not None
    }
    return {
        "group_size": group_size,
        "parsed_count": len(parsed_answers),
        "unique_answer_sid_count": len(answer_counts),
        "dominant_answer_share": dominant_count / group_size,
        "all_same_answer": dominant_count == group_size and group_size > 1,
        "unique_exact_sid_count": len(correct_answers),
        "exact_match_hit_count": sum(exact_matches),
        "mean_actual_reward": _mean(actual_rewards),
        "mean_shaped_reward": _mean(shaped_rewards),
        "mean_diversity_bonus": _mean(float(item["diversity_bonus"]) for item in group),
        "all_zero_exact_match": all(value == 0.0 for value in exact_matches),
        "all_one_exact_match": all(value == 1.0 for value in exact_matches),
        "zero_exact_match_variance": len(set(exact_matches)) == 1,
        "zero_reward_variance": len(set(actual_rewards)) == 1,
        "zero_shaped_reward_variance": len(set(shaped_rewards)) == 1,
    }


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return float(mean(materialized)) if materialized else None


def build_diagnostic_record(
    scored: list[dict[str, Any]],
    *,
    expected_rollout_n: int,
    expected_validation_rollout_n: int,
    warn_dominant_share: float,
    warn_all_same_rate: float,
    diversity_beta: float,
) -> dict[str, Any]:
    """Aggregate actual exact-match and counterfactual shaped-reward diagnostics."""
    if expected_rollout_n <= 0:
        raise ValueError("expected_rollout_n must be positive")
    if expected_validation_rollout_n <= 0:
        raise ValueError("expected_validation_rollout_n must be positive")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in scored:
        groups[(item["split"], item["sample_id"])].append(item)

    summaries = [_group_summary(group) for group in groups.values()]
    train_summaries = [
        _group_summary(group)
        for (split, _), group in groups.items()
        if split == "train"
    ]
    validation_summaries = [
        _group_summary(group) for (split, _), group in groups.items() if split == "test"
    ]
    expected_sizes = {
        (split, sample_id): (
            expected_rollout_n if split == "train" else expected_validation_rollout_n
        )
        for split, sample_id in groups
    }
    mismatches = sum(len(group) != expected_sizes[key] for key, group in groups.items())
    group_size_histogram = Counter(summary["group_size"] for summary in summaries)

    train_group_count = len(train_summaries)
    mean_dominant = _mean(
        summary["dominant_answer_share"] for summary in train_summaries
    )
    all_same_rate = _mean(
        float(summary["all_same_answer"]) for summary in train_summaries
    )
    alerts: list[str] = []
    if mean_dominant is not None and mean_dominant >= warn_dominant_share:
        alerts.append("mean_dominant_answer_share")
    if all_same_rate is not None and all_same_rate >= warn_all_same_rate:
        alerts.append("all_same_group_rate")
    if mismatches:
        alerts.append("rollout_group_size_mismatch")

    split_histogram = Counter(item["split"] for item in scored)
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "session_id": _DIAGNOSTIC_SESSION_ID,
        "split_rollout_count": dict(sorted(split_histogram.items())),
        "rollout_count": len(scored),
        "group_count": len(groups),
        "train_group_count": train_group_count,
        "expected_train_rollout_n": expected_rollout_n,
        "validation_group_count": len(validation_summaries),
        "expected_validation_rollout_n": expected_validation_rollout_n,
        "diversity_beta": diversity_beta,
        "group_size_histogram": {
            str(size): count for size, count in sorted(group_size_histogram.items())
        },
        "group_size_mismatch_count": mismatches,
        "parse_success_rate": _mean(
            float(item["answer_sid"] is not None) for item in scored
        ),
        "exact_hit_rate": _mean(float(item["exact_match"]) for item in scored),
        "mean_actual_reward": _mean(float(item["score"]) for item in scored),
        "mean_shaped_reward": _mean(float(item["legacy_shaped_reward"]) for item in scored),
        "mean_diversity_bonus": _mean(
            float(item["diversity_bonus"]) for item in scored
        ),
        "unique_answer_sids_per_train_group": {
            "mean": _mean(
                summary["unique_answer_sid_count"] for summary in train_summaries
            ),
            "min": min(
                (summary["unique_answer_sid_count"] for summary in train_summaries),
                default=None,
            ),
            "max": max(
                (summary["unique_answer_sid_count"] for summary in train_summaries),
                default=None,
            ),
        },
        "unique_answer_sids_per_validation_group": {
            "mean": _mean(
                summary["unique_answer_sid_count"] for summary in validation_summaries
            ),
            "min": min(
                (
                    summary["unique_answer_sid_count"]
                    for summary in validation_summaries
                ),
                default=None,
            ),
            "max": max(
                (
                    summary["unique_answer_sid_count"]
                    for summary in validation_summaries
                ),
                default=None,
            ),
        },
        "exact_match_hits_per_validation_group": {
            "mean": _mean(
                summary["exact_match_hit_count"] for summary in validation_summaries
            ),
            "min": min(
                (summary["exact_match_hit_count"] for summary in validation_summaries),
                default=None,
            ),
            "max": max(
                (summary["exact_match_hit_count"] for summary in validation_summaries),
                default=None,
            ),
        },
        "mean_dominant_answer_share": mean_dominant,
        "max_dominant_answer_share": max(
            (summary["dominant_answer_share"] for summary in train_summaries),
            default=None,
        ),
        "all_same_group_rate": all_same_rate,
        "mean_unique_exact_sids_per_train_group": _mean(
            summary["unique_exact_sid_count"] for summary in train_summaries
        ),
        # Keep the schema-v1 names as aliases for binary exact-match group
        # outcomes so existing diagnostics consumers remain compatible.
        "all_zero_reward_group_rate": _mean(
            float(summary["all_zero_exact_match"]) for summary in train_summaries
        ),
        "all_one_reward_group_rate": _mean(
            float(summary["all_one_exact_match"]) for summary in train_summaries
        ),
        "all_zero_exact_match_group_rate": _mean(
            float(summary["all_zero_exact_match"]) for summary in train_summaries
        ),
        "all_one_exact_match_group_rate": _mean(
            float(summary["all_one_exact_match"]) for summary in train_summaries
        ),
        "zero_exact_match_variance_group_rate": _mean(
            float(summary["zero_exact_match_variance"]) for summary in train_summaries
        ),
        "zero_reward_variance_group_rate": _mean(
            float(summary["zero_reward_variance"]) for summary in train_summaries
        ),
        "zero_shaped_reward_variance_group_rate": _mean(
            float(summary["zero_shaped_reward_variance"]) for summary in train_summaries
        ),
        "warning_thresholds": {
            "mean_dominant_answer_share": warn_dominant_share,
            "all_same_group_rate": warn_all_same_rate,
        },
        "alerts": alerts,
    }


def _append_diagnostic(path: str | Path, record: dict[str, Any]) -> None:
    global _DIAGNOSTIC_CALL_INDEX
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _DIAGNOSTIC_LOCK:
        _DIAGNOSTIC_CALL_INDEX += 1
        record["call_index"] = _DIAGNOSTIC_CALL_INDEX
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def exact_match_reward_batched(
    data_sources: Iterable[Any],
    solution_strs: Iterable[Any],
    ground_truths: Iterable[Any],
    extra_infos: Iterable[Any],
    *,
    diagnostics_path: str | None = None,
    expected_rollout_n: int = 16,
    expected_validation_rollout_n: int = 1,
    warn_dominant_share: float = 0.75,
    warn_all_same_rate: float = 0.10,
    diversity_beta: float = 1.5,
) -> list[dict[str, Any]]:
    """VERL batch reward entry point returning pure EM plus legacy diagnostics."""
    data_sources = list(data_sources)
    solution_strs = list(solution_strs)
    ground_truths = list(ground_truths)
    extra_infos = list(extra_infos)
    lengths = {
        len(data_sources),
        len(solution_strs),
        len(ground_truths),
        len(extra_infos),
    }
    if len(lengths) != 1:
        raise ValueError("batch reward inputs have inconsistent lengths")
    if not solution_strs:
        return []

    expected_rollout_n = int(expected_rollout_n)
    expected_validation_rollout_n = int(expected_validation_rollout_n)
    warn_dominant_share = _as_float(warn_dominant_share, name="warn_dominant_share")
    warn_all_same_rate = _as_float(warn_all_same_rate, name="warn_all_same_rate")
    diversity_beta = _as_nonnegative_float(diversity_beta, name="diversity_beta")

    scored: list[dict[str, Any]] = []
    for index, (solution, ground_truth, extra_info) in enumerate(
        zip(solution_strs, ground_truths, extra_infos, strict=True)
    ):
        if not isinstance(extra_info, dict):
            raise ValueError(f"extra_info[{index}] must be a dictionary")
        sample_id = str(extra_info.get("sample_id", "")).strip()
        split = str(extra_info.get("split", "")).strip().lower()
        if not sample_id:
            raise ValueError(f"extra_info[{index}] has no sample_id")
        if split not in {"train", "test"}:
            raise ValueError(f"extra_info[{index}] has invalid split {split!r}")
        exact_match, answer_sid = exact_match_score(solution, ground_truth)
        scored.append(
            {
                "sample_id": sample_id,
                "split": split,
                "answer_sid": answer_sid,
                "exact_match": exact_match,
            }
        )

    _apply_correct_sid_diversity_reward(scored, diversity_beta=diversity_beta)
    outputs = [
        {
            "score": item["score"],
            "exact_match": item["exact_match"],
            "parse_ok": float(item["answer_sid"] is not None),
            "answer_sid": item["answer_sid"] or "",
            "diversity_bonus": item["diversity_bonus"],
            "answer_sid_frequency": item["answer_sid_frequency"],
        }
        for item in scored
    ]

    diagnostic = build_diagnostic_record(
        scored,
        expected_rollout_n=expected_rollout_n,
        expected_validation_rollout_n=expected_validation_rollout_n,
        warn_dominant_share=warn_dominant_share,
        warn_all_same_rate=warn_all_same_rate,
        diversity_beta=diversity_beta,
    )
    if diagnostics_path:
        _append_diagnostic(diagnostics_path, diagnostic)
    if diagnostic["alerts"]:
        print(
            "[EHR VISIT EXACT WARNING] "
            + json.dumps(diagnostic, ensure_ascii=False, sort_keys=True),
            flush=True,
        )
    return outputs
