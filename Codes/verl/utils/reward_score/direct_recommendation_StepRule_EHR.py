"""Hierarchical rule reward for EHR three-level semantic IDs."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SID_INFO_PATH = (
    "./data/EHR/mimic3_icd_name_path/info/mimic3_icd.info.tsv"
)
SID_PATTERN = re.compile(r"(<a_\d+>)(<b_\d+>)(<c_\d+>)")
SOLUTION_CLIP_CHARS = 256


def extract_solution(solution_str: str) -> tuple[str, str, str] | None:
    """Extract the first complete SID occurring after the closing think tag."""
    clipped = str(solution_str)[-SOLUTION_CLIP_CHARS:]
    match = re.search(r"</think>\s*(.*)", clipped, flags=re.DOTALL)
    if match is None:
        return None
    sid_match = SID_PATTERN.search(match.group(1).strip())
    if sid_match is None:
        return None
    return sid_match.groups()


def extract_ground_truth(ground_truth: str) -> tuple[str, str, str]:
    match = SID_PATTERN.fullmatch(str(ground_truth).strip())
    if match is None:
        raise ValueError(
            f"ground_truth is not a complete three-level SID: {ground_truth!r}"
        )
    return match.groups()


def parse_ground_truth_set(ground_truth: Any) -> tuple[str, ...]:
    """Decode and validate a visit-level JSON list of complete SIDs."""
    if isinstance(ground_truth, str):
        try:
            parsed = json.loads(ground_truth)
        except json.JSONDecodeError as exc:
            raise ValueError("visit ground_truth is not valid JSON") from exc
    else:
        parsed = ground_truth.tolist() if hasattr(ground_truth, "tolist") else ground_truth

    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError("visit ground_truth must decode to a non-empty SID list")

    normalized: list[str] = []
    for sid in parsed:
        if not isinstance(sid, str) or SID_PATTERN.fullmatch(sid.strip()) is None:
            raise ValueError(f"visit ground_truth contains an invalid SID: {sid!r}")
        normalized.append(sid.strip())
    if len(normalized) != len(set(normalized)):
        raise ValueError("visit ground_truth contains duplicate SIDs")
    return tuple(normalized)


def calculate_reward(
    answer_sids: tuple[str, str, str],
    ground_truth_sids: tuple[str, str, str],
) -> float:
    """Award 0.25/0.5/1.0 for the deepest correct SID prefix."""
    if answer_sids[0] != ground_truth_sids[0]:
        return 0.0
    if answer_sids[1] != ground_truth_sids[1]:
        return 0.25
    if answer_sids[2] != ground_truth_sids[2]:
        return 0.5
    return 1.0


@lru_cache(maxsize=None)
def construct_prefix_allowed_hashmap(
    sid_info_path: str,
) -> dict[tuple[str, ...], frozenset[str]]:
    """Load valid a->b and (a,b)->c transitions from the EHR catalog."""
    path = Path(sid_info_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"EHR SID info file does not exist: {path}")

    prefix_map: dict[tuple[str, ...], set[str]] = {}
    valid_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            semantic_id = line.split("\t", 1)[0].strip()
            match = SID_PATTERN.fullmatch(semantic_id)
            if match is None:
                raise ValueError(
                    f"{path}:{line_number}: invalid three-level SID {semantic_id!r}"
                )
            a_sid, b_sid, c_sid = match.groups()
            prefix_map.setdefault((a_sid,), set()).add(b_sid)
            prefix_map.setdefault((a_sid, b_sid), set()).add(c_sid)
            valid_rows += 1
    if valid_rows == 0:
        raise ValueError(f"EHR SID info file contains no catalog rows: {path}")
    return {prefix: frozenset(values) for prefix, values in prefix_map.items()}


def calculate_format_reward(
    answer_sids: tuple[str, str, str],
    prefix_map: dict[tuple[str, ...], frozenset[str]],
) -> float:
    a_sid, b_sid, c_sid = answer_sids
    if b_sid not in prefix_map.get((a_sid,), ()):
        return 0.0
    if c_sid not in prefix_map.get((a_sid, b_sid), ()):
        return 0.0
    return 1.0


def rule_base_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    sid_info_path: str = DEFAULT_SID_INFO_PATH,
) -> float:
    """VERL custom reward entry point."""
    del data_source, extra_info
    answer_sids = extract_solution(solution_str)
    if answer_sids is None:
        return 0.0
    ground_truth_sids = extract_ground_truth(ground_truth)
    prefix_map = construct_prefix_allowed_hashmap(str(Path(sid_info_path).expanduser()))
    return calculate_reward(answer_sids, ground_truth_sids) + 0.1 * calculate_format_reward(
        answer_sids, prefix_map
    )


def _is_visit_ground_truth(ground_truth: Any) -> bool:
    if isinstance(ground_truth, (list, tuple)):
        return True
    if hasattr(ground_truth, "tolist"):
        return isinstance(ground_truth.tolist(), (list, tuple))
    return isinstance(ground_truth, str) and ground_truth.lstrip().startswith("[")


def rule_base_reward_batched(
    data_sources: Iterable[Any],
    solution_strs: Iterable[Any],
    ground_truths: Iterable[Any],
    extra_infos: Iterable[Any],
    *,
    sid_info_path: str = DEFAULT_SID_INFO_PATH,
) -> list[dict[str, float | str]]:
    """Score code-level training and visit-level validation in one batch.

    Code-level rows retain the hierarchical StepRule score. Visit-level rows use
    exact match against any target SID. Exact match and the parsed answer are
    always returned as auxiliary observations and never alter a training score.
    """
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

    outputs: list[dict[str, float | str]] = []
    for solution_str, ground_truth in zip(solution_strs, ground_truths, strict=True):
        answer_sids = extract_solution(str(solution_str))
        answer_sid = "" if answer_sids is None else "".join(answer_sids)

        if _is_visit_ground_truth(ground_truth):
            target_sids = parse_ground_truth_set(ground_truth)
            exact_match = float(bool(answer_sid) and answer_sid in set(target_sids))
            score = exact_match
        else:
            ground_truth_sids = extract_ground_truth(str(ground_truth))
            exact_match = float(answer_sids == ground_truth_sids)
            if answer_sids is None:
                score = 0.0
            else:
                prefix_map = construct_prefix_allowed_hashmap(str(Path(sid_info_path).expanduser()))
                score = calculate_reward(answer_sids, ground_truth_sids) + 0.1 * calculate_format_reward(
                    answer_sids, prefix_map
                )

        outputs.append(
            {
                "score": float(score),
                "exact_match": exact_match,
                "parse_ok": float(answer_sids is not None),
                "answer_sid": answer_sid,
            }
        )
    return outputs
