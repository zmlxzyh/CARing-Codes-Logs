"""Utilities for answer-only multi-positive supervision in EHR GRPO."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
import torch


FULL_SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+>")
SID_COMPONENT_PATTERN = re.compile(r"<[abc]_\d+>")
SID_TOKEN_COUNT = 3

MP_TARGET_TOKEN_IDS = "mp_target_token_ids"
MP_ANSWER_POSITIONS = "mp_answer_positions"
MP_SEQUENCE_WEIGHTS = "mp_sequence_weights"
MP_VALID_MASK = "mp_valid_mask"
MULTI_POSITIVE_TENSOR_KEYS = (
    MP_TARGET_TOKEN_IDS,
    MP_ANSWER_POSITIONS,
    MP_SEQUENCE_WEIGHTS,
    MP_VALID_MASK,
)


def resolve_multi_positive_config(config: Any) -> tuple[bool, float, bool]:
    """Return the effective enabled flag, loss coefficient, and mp-only flag."""
    enabled = bool(config.get("enabled", False))
    loss_coef = float(config.get("loss_coef", 0.0))
    if not math.isfinite(loss_coef) or loss_coef < 0:
        raise ValueError("actor.multi_positive.loss_coef must be finite and non-negative")
    effective_enabled = enabled and loss_coef > 0
    mp_only = bool(config.get("mp_only", False))
    if mp_only and not effective_enabled:
        raise ValueError(
            "actor.multi_positive.mp_only requires enabled=true and loss_coef > 0, "
            "otherwise the actor would receive no gradient at all"
        )
    return effective_enabled, loss_coef, mp_only


def _parse_ground_truth_sids(raw: Any, *, context: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{context}: ground_truth_sids is not valid JSON") from exc
    else:
        parsed = raw.tolist() if hasattr(raw, "tolist") else raw
    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError(f"{context}: ground_truth_sids must be a non-empty list")

    normalized = tuple(str(value).strip() for value in parsed)
    if any(FULL_SID_PATTERN.fullmatch(sid) is None for sid in normalized):
        raise ValueError(f"{context}: ground_truth_sids contains an invalid SID")
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{context}: ground_truth_sids contains duplicates")
    return normalized


def _atomic_sid_token_ids(tokenizer, sid: str, *, context: str) -> tuple[int, int, int]:
    if FULL_SID_PATTERN.fullmatch(sid) is None:
        raise ValueError(f"{context}: invalid SID {sid!r}")
    components = SID_COMPONENT_PATTERN.findall(sid)
    if len(components) != SID_TOKEN_COUNT or "".join(components) != sid:
        raise ValueError(f"{context}: SID must contain exactly three components")

    token_ids: list[int] = []
    for component in components:
        encoded = tokenizer.encode(component, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(
                f"{context}: SID component {component!r} must encode to one token, "
                f"got {len(encoded)}"
            )
        token_ids.append(int(encoded[0]))
    combined = [int(value) for value in tokenizer.encode(sid, add_special_tokens=False)]
    if combined != token_ids:
        raise ValueError(
            f"{context}: concatenated SID encoding {combined} does not match "
            f"its atomic components {token_ids}"
        )
    return (token_ids[0], token_ids[1], token_ids[2])


def _find_final_answer_positions(
    *,
    response_ids: Sequence[int],
    valid_length: int,
    answer_token_ids: tuple[int, int, int],
) -> tuple[int, int, int] | None:
    """Locate the last matching SID after reward parsing validated the answer."""
    if valid_length < SID_TOKEN_COUNT or valid_length > len(response_ids):
        return None
    selected_ids = response_ids[:valid_length]
    if isinstance(selected_ids, torch.Tensor):
        valid_ids = [int(value) for value in selected_ids.tolist()]
    else:
        valid_ids = [int(value) for value in selected_ids]
    for start in range(valid_length - SID_TOKEN_COUNT, -1, -1):
        if tuple(valid_ids[start : start + SID_TOKEN_COUNT]) == answer_token_ids:
            return (start, start + 1, start + 2)
    return None


def build_multi_positive_tensors(
    *,
    tokenizer,
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    group_ids: Sequence[Any],
    rollout_ids: Sequence[Any],
    answer_sids: Sequence[Any],
    extra_infos: Sequence[Any],
    global_step: int,
    rollout_n: int,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Assign rotating GT SIDs to rollout branches and build compact tensors.

    A valid branch retains its generated reasoning and replaces only the strict
    three-token final SID.  Weights make selected GT SIDs equal within a group
    while keeping every group's total weight equal to ``rollout_n``.
    """
    if responses.ndim != 2 or response_mask.shape != responses.shape:
        raise ValueError("responses and response_mask must be identically shaped rank-2 tensors")
    batch_size = int(responses.shape[0])
    values = {
        "group_ids": group_ids,
        "rollout_ids": rollout_ids,
        "answer_sids": answer_sids,
        "extra_infos": extra_infos,
    }
    for name, value in values.items():
        if len(value) != batch_size:
            raise ValueError(f"{name} must contain {batch_size} entries, got {len(value)}")
    global_step = int(global_step)
    rollout_n = int(rollout_n)
    if global_step <= 0:
        raise ValueError("global_step must be positive")
    if rollout_n <= 0:
        raise ValueError("rollout_n must be positive")

    device = responses.device
    target_ids = torch.zeros((batch_size, SID_TOKEN_COUNT), dtype=responses.dtype, device=device)
    answer_positions = torch.zeros((batch_size, SID_TOKEN_COUNT), dtype=torch.long, device=device)
    sequence_weights = torch.zeros(batch_size, dtype=torch.float32, device=device)
    valid_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

    grouped: dict[Any, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        try:
            grouped[group_id].append(index)
        except TypeError as exc:
            raise ValueError("group_ids must be hashable") from exc

    # Keep the long response matrix as a tensor. Converting the complete batch
    # to nested Python lists would add a large per-step temporary allocation.
    response_rows = responses.detach().cpu()
    response_lengths = response_mask.sum(dim=-1).detach().cpu().tolist()
    sid_cache: dict[str, tuple[int, int, int]] = {}
    non_atomic_answer_sids: set[str] = set()
    non_atomic_answer_count = 0
    selected_counts: list[int] = []
    ground_truth_counts: list[int] = []
    covered_fractions: list[float] = []
    valid_group_count = 0

    for group_id, indices in grouped.items():
        if len(indices) != rollout_n:
            raise ValueError(
                f"multi-positive group {group_id!r} has {len(indices)} rollouts; expected {rollout_n}"
            )
        group_rollout_ids = [int(rollout_ids[index]) for index in indices]
        if sorted(group_rollout_ids) != list(range(rollout_n)):
            raise ValueError(
                f"multi-positive group {group_id!r} rollout_ids must be exactly 0..{rollout_n - 1}"
            )

        group_ground_truths: list[tuple[str, ...]] = []
        for index in indices:
            extra = extra_infos[index]
            if not isinstance(extra, dict):
                raise ValueError(f"multi-positive extra_info[{index}] must be a dictionary")
            group_ground_truths.append(
                _parse_ground_truth_sids(
                    extra.get("ground_truth_sids"),
                    context=f"multi-positive extra_info[{index}]",
                )
            )
        ground_truth = group_ground_truths[0]
        if any(value != ground_truth for value in group_ground_truths[1:]):
            raise ValueError(
                f"multi-positive group {group_id!r} ground_truth_sids must be constant and ordered identically"
            )
        ground_truth_counts.append(len(ground_truth))
        for sid in ground_truth:
            if sid not in sid_cache:
                sid_cache[sid] = _atomic_sid_token_ids(
                    tokenizer, sid, context=f"multi-positive group {group_id!r} ground truth"
                )

        valid_members: list[tuple[int, int, tuple[int, int, int]]] = []
        for index in indices:
            answer_sid = str(answer_sids[index] or "").strip()
            if not answer_sid:
                continue
            if answer_sid in non_atomic_answer_sids:
                non_atomic_answer_count += 1
                continue
            if answer_sid not in sid_cache:
                try:
                    sid_cache[answer_sid] = _atomic_sid_token_ids(
                        tokenizer, answer_sid, context=f"multi-positive answer_sids[{index}]"
                    )
                except ValueError:
                    # Sampling can name a codebook index that does not exist, e.g.
                    # <c_723> against a 256-entry codebook. Such a SID tokenizes into
                    # several pieces, so the rollout owns no three-token answer slot
                    # and cannot carry a rotated target.
                    non_atomic_answer_sids.add(answer_sid)
                    non_atomic_answer_count += 1
                    continue
            positions = _find_final_answer_positions(
                response_ids=response_rows[index],
                valid_length=int(response_lengths[index]),
                answer_token_ids=sid_cache[answer_sid],
            )
            if positions is not None:
                valid_members.append((int(rollout_ids[index]), index, positions))
        valid_members.sort(key=lambda item: item[0])

        if not valid_members:
            selected_counts.append(0)
            covered_fractions.append(0.0)
            continue
        valid_group_count += 1
        offset = ((global_step - 1) * rollout_n) % len(ground_truth)
        assignments: list[tuple[int, tuple[int, int, int], str]] = []
        for valid_rank, (_, index, positions) in enumerate(valid_members):
            target_sid = ground_truth[(offset + valid_rank) % len(ground_truth)]
            assignments.append((index, positions, target_sid))

        assignment_counts = Counter(target_sid for _, _, target_sid in assignments)
        selected_target_count = len(assignment_counts)
        selected_counts.append(selected_target_count)
        covered_fractions.append(selected_target_count / len(ground_truth))
        for index, positions, target_sid in assignments:
            target_ids[index] = torch.as_tensor(
                sid_cache[target_sid], dtype=responses.dtype, device=device
            )
            answer_positions[index] = torch.as_tensor(positions, dtype=torch.long, device=device)
            sequence_weights[index] = rollout_n / (
                selected_target_count * assignment_counts[target_sid]
            )
            valid_mask[index] = True

    if grouped:
        expected_total_weight = rollout_n * valid_group_count
        actual_total_weight = float(sequence_weights.sum().item())
        if not math.isclose(actual_total_weight, expected_total_weight, rel_tol=1e-6, abs_tol=1e-5):
            raise RuntimeError(
                "multi-positive sequence weights are not group normalized: "
                f"actual={actual_total_weight}, expected={expected_total_weight}"
            )

    metrics = {
        "mp/valid_rollout_rate": float(valid_mask.float().mean().item()) if batch_size else 0.0,
        "mp/valid_group_rate": valid_group_count / len(grouped) if grouped else 0.0,
        "mp/selected_gt_coverage_macro": (
            float(np.mean(covered_fractions)) if covered_fractions else 0.0
        ),
        "mp/selected_gt_count_per_group": (
            float(np.mean(selected_counts)) if selected_counts else 0.0
        ),
        "mp/mean_gt_count": (
            float(np.mean(ground_truth_counts)) if ground_truth_counts else 0.0
        ),
        "mp/non_atomic_answer_rate": (
            non_atomic_answer_count / batch_size if batch_size else 0.0
        ),
    }
    return (
        {
            MP_TARGET_TOKEN_IDS: target_ids,
            MP_ANSWER_POSITIONS: answer_positions,
            MP_SEQUENCE_WEIGHTS: sequence_weights,
            MP_VALID_MASK: valid_mask,
        },
        metrics,
    )


def build_multi_positive_model_inputs(model_inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone a PPO micro-batch and replace only assigned final SID tokens."""
    missing = [key for key in MULTI_POSITIVE_TENSOR_KEYS if key not in model_inputs]
    if missing:
        raise ValueError(f"multi-positive model inputs are missing fields: {missing}")
    responses = model_inputs["responses"]
    input_ids = model_inputs["input_ids"]
    positions = model_inputs[MP_ANSWER_POSITIONS].long()
    targets = model_inputs[MP_TARGET_TOKEN_IDS].to(dtype=responses.dtype)
    valid = model_inputs[MP_VALID_MASK].bool()
    if positions.shape != targets.shape or positions.shape != (responses.shape[0], SID_TOKEN_COUNT):
        raise ValueError("multi-positive targets and positions must have shape [batch, 3]")

    auxiliary_responses = responses.clone()
    auxiliary_input_ids = input_ids.clone()
    if torch.any(valid):
        row_indices = torch.nonzero(valid, as_tuple=False).flatten()
        valid_positions = positions[row_indices]
        valid_targets = targets[row_indices]
        auxiliary_responses[row_indices.unsqueeze(1), valid_positions] = valid_targets
        prompt_length = input_ids.shape[-1] - responses.shape[-1]
        auxiliary_input_ids[
            row_indices.unsqueeze(1), valid_positions + prompt_length
        ] = valid_targets

    auxiliary = dict(model_inputs)
    auxiliary["responses"] = auxiliary_responses
    auxiliary["input_ids"] = auxiliary_input_ids
    return auxiliary


def compute_multi_positive_loss(
    log_probs: torch.Tensor,
    answer_positions: torch.Tensor,
    sequence_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the group-normalized mean NLL over the three target SID tokens."""
    if log_probs.ndim != 2:
        raise ValueError("multi-positive log_probs must be rank 2")
    if answer_positions.shape != (log_probs.shape[0], SID_TOKEN_COUNT):
        raise ValueError("multi-positive answer_positions must have shape [batch, 3]")
    if sequence_weights.shape != (log_probs.shape[0],):
        raise ValueError("multi-positive sequence_weights must have shape [batch]")
    if valid_mask.shape != (log_probs.shape[0],):
        raise ValueError("multi-positive valid_mask must have shape [batch]")
    if not torch.isfinite(log_probs).all():
        raise FloatingPointError("multi-positive log_probs contains non-finite values")
    if not torch.isfinite(sequence_weights).all() or torch.any(sequence_weights < 0):
        raise FloatingPointError("multi-positive sequence_weights must be finite and non-negative")

    selected_log_probs = log_probs.gather(1, answer_positions.long())
    per_sequence_nll = -selected_log_probs.mean(dim=-1)
    weighted = per_sequence_nll * sequence_weights.to(per_sequence_nll.dtype) * valid_mask.to(
        per_sequence_nll.dtype
    )
    loss = weighted.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("multi-positive loss is non-finite")
    return loss
