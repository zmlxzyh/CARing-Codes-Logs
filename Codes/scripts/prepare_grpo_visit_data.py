#!/usr/bin/env python3
"""Convert EHR visit-level records into VERL exact-match GRPO parquet files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd


FULL_SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+>")
REQUIRED_FIELDS = {
    "sample_id",
    "split",
    "history_sid_visits",
    "ground_truth_sids",
    "ground_truth_disease_ids",
}
DATA_GRANULARITY = "visit_level"
REWARD_MODE = "exact_match_any_ground_truth_sid"
GROUND_TRUTH_ENCODING = "json_string_list"
PROMPT_MODES = ("thinking", "thinking_history", "nonthinking")
PROMPT_SUBDIRS = {
    "thinking": "rec_reasoning_verl_visit",
    "thinking_history": "rec_reasoning_history_verl_visit",
    "nonthinking": "rec_nonthinking_verl_visit",
}
DATA_SOURCE_SUFFIXES = {
    "thinking": "visit_exact",
    "thinking_history": "visit_exact_history_prompt",
    "nonthinking": "visit_exact_nonthink",
}


def _load_message_builders(
    prompt_mode: str,
) -> tuple[
    Callable[[list[list[str]]], list[dict[str, str]]],
    Callable[[list[list[str]]], list[dict[str, str]]],
]:
    """Load output and retention-reference prompt builders."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"unsupported prompt_mode: {prompt_mode!r}")
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from ehr_data_Qwen3 import (
        build_ehr_history_aware_rl_messages,
        build_ehr_reasoning_activation_messages,
        build_ehr_sid_prediction_messages,
    )

    output_builder = {
        "thinking": build_ehr_reasoning_activation_messages,
        "thinking_history": build_ehr_history_aware_rl_messages,
        "nonthinking": build_ehr_sid_prediction_messages,
    }[prompt_mode]
    # Keep the original reasoning-prompt truncation boundary for non-thinking
    # data so both ablations retain exactly the same visits and samples.
    retention_builder = (
        build_ehr_reasoning_activation_messages
        if prompt_mode == "nonthinking"
        else output_builder
    )
    return output_builder, retention_builder


def _validate_sid(value: Any, *, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: SID must be a string")
    sid = value.strip()
    if not FULL_SID_PATTERN.fullmatch(sid):
        raise ValueError(f"{context}: invalid complete three-level SID {value!r}")
    return sid


def _validate_string_list(value: Any, *, context: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context}: must be a non-empty list")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{context}: must contain non-empty strings")
    return [item.strip() for item in value]


def parse_history_sid_visits(value: Any, *, context: str) -> list[list[str]]:
    """Validate a chronological, non-empty visit history without reordering it."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context}: history_sid_visits must be a non-empty list")
    visits: list[list[str]] = []
    for visit_index, raw_visit in enumerate(value):
        if not isinstance(raw_visit, list) or not raw_visit:
            raise ValueError(
                f"{context}: history visit {visit_index} must be a non-empty list"
            )
        visits.append(
            [
                _validate_sid(
                    sid,
                    context=f"{context}: history visit {visit_index}",
                )
                for sid in raw_visit
            ]
        )
    return visits


def parse_ground_truth(record: dict[str, Any], *, context: str) -> tuple[list[str], list[str]]:
    disease_ids = _validate_string_list(
        record["ground_truth_disease_ids"],
        context=f"{context}: ground_truth_disease_ids",
    )
    raw_sids = record["ground_truth_sids"]
    if not isinstance(raw_sids, list) or not raw_sids:
        raise ValueError(f"{context}: ground_truth_sids must be a non-empty list")
    sids = [
        _validate_sid(sid, context=f"{context}: ground_truth_sids")
        for sid in raw_sids
    ]
    if len(disease_ids) != len(sids):
        raise ValueError(
            f"{context}: ground-truth disease ID and SID counts are not aligned"
        )
    if len(disease_ids) != len(set(disease_ids)):
        raise ValueError(f"{context}: duplicate ground-truth disease IDs")
    if len(sids) != len(set(sids)):
        raise ValueError(f"{context}: duplicate ground-truth SIDs")
    return disease_ids, sids


def read_visit_jsonl(path: Path, *, expected_split: str) -> list[dict[str, Any]]:
    """Read and strictly validate one visit-level JSONL split."""
    records: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            missing = sorted(REQUIRED_FIELDS - set(record))
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields: {missing}")
            split = str(record["split"]).strip().lower()
            if split != expected_split:
                raise ValueError(
                    f"{path}:{line_number}: expected split={expected_split!r}, got {split!r}"
                )
            sample_id = str(record["sample_id"]).strip()
            if not sample_id:
                raise ValueError(f"{path}:{line_number}: sample_id is empty")
            if sample_id in sample_ids:
                raise ValueError(f"{path}:{line_number}: duplicate sample_id {sample_id!r}")
            sample_ids.add(sample_id)
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no visit records found")
    return records


def _normalize_token_ids(tokenized: Any) -> list[int]:
    if isinstance(tokenized, dict):
        if "input_ids" not in tokenized:
            raise ValueError("tokenizer output is missing input_ids")
        tokenized = tokenized["input_ids"]
    if hasattr(tokenized, "tolist"):
        tokenized = tokenized.tolist()
    if (
        isinstance(tokenized, list)
        and len(tokenized) == 1
        and isinstance(tokenized[0], list)
    ):
        tokenized = tokenized[0]
    if not isinstance(tokenized, list) or not all(
        isinstance(token_id, int) for token_id in tokenized
    ):
        raise ValueError("chat template must return a flat list of integer token IDs")
    return tokenized


def render_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    """Tokenize exactly as VERL's RLHFDataset prompt-length filter does."""
    return _normalize_token_ids(
        tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors=None,
            **(chat_template_kwargs or {}),
        )
    )


def fit_history_to_prompt(
    history_sid_visits: list[list[str]],
    tokenizer: Any,
    message_builder: Callable[[list[list[str]]], list[dict[str, str]]],
    max_prompt_length: int,
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Drop complete oldest visits while retaining at least one history visit."""
    if max_prompt_length <= 0:
        raise ValueError("max_prompt_length must be positive")
    kept_visits = [list(visit) for visit in history_sid_visits]
    visits_dropped = 0
    original_prompt_length: int | None = None

    while True:
        messages = message_builder(kept_visits)
        if not isinstance(messages, list) or any(
            not isinstance(message, dict) for message in messages
        ):
            raise ValueError("message builder must return message dictionaries")
        if any(message.get("role") == "assistant" for message in messages):
            raise ValueError("RL prompt must not contain an assistant response")
        prompt_length = len(
            render_prompt_ids(
                tokenizer,
                messages,
                chat_template_kwargs=chat_template_kwargs,
            )
        )
        if original_prompt_length is None:
            original_prompt_length = prompt_length
        if prompt_length <= max_prompt_length:
            return {
                "messages": messages,
                "retained_visits": kept_visits,
                "visits_dropped": visits_dropped,
                "original_prompt_length": original_prompt_length,
                "prompt_length": prompt_length,
                "skip_reason": None,
            }
        if len(kept_visits) == 1:
            return {
                "messages": None,
                "retained_visits": kept_visits,
                "visits_dropped": visits_dropped,
                "original_prompt_length": original_prompt_length,
                "prompt_length": prompt_length,
                "skip_reason": "single_visit_overlong",
            }
        kept_visits = kept_visits[1:]
        visits_dropped += 1


def convert_records(
    records: Iterable[dict[str, Any]],
    *,
    split: str,
    tokenizer: Any,
    message_builder: Callable[[list[list[str]]], list[dict[str, str]]],
    max_prompt_length: int,
    data_source: str,
    chat_template_kwargs: dict[str, Any] | None = None,
    retention_message_builder: Callable[
        [list[list[str]]], list[dict[str, str]]
    ]
    | None = None,
    retention_chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert validated visits to one VERL sample per visit."""
    records = list(records)
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    rows: list[dict[str, Any]] = []
    cardinalities: list[int] = []
    stats: dict[str, Any] = {
        "split": split,
        "input_records": len(records),
        "output_rows": 0,
        "skipped_rows": 0,
        "single_visit_overlong": 0,
        "samples_with_visits_dropped": 0,
        "visits_dropped_total": 0,
        "max_original_prompt_length": 0,
        "max_retained_prompt_length": 0,
        "ground_truth_occurrences": 0,
        "ground_truth_cardinality": {},
    }

    seen_sample_ids: set[str] = set()
    for source_index, record in enumerate(records):
        context = f"{split} record {source_index}"
        missing = sorted(REQUIRED_FIELDS - set(record))
        if missing:
            raise ValueError(f"{context}: missing fields: {missing}")
        row_split = str(record["split"]).strip().lower()
        if row_split != split:
            raise ValueError(f"{context}: expected split={split!r}, got {row_split!r}")
        sample_id = str(record["sample_id"]).strip()
        if not sample_id:
            raise ValueError(f"{context}: sample_id is empty")
        if sample_id in seen_sample_ids:
            raise ValueError(f"{context}: duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)

        visits = parse_history_sid_visits(
            record["history_sid_visits"], context=context
        )
        disease_ids, ground_truth_sids = parse_ground_truth(record, context=context)
        retention_builder = retention_message_builder or message_builder
        retention_kwargs = (
            retention_chat_template_kwargs
            if retention_chat_template_kwargs is not None
            else chat_template_kwargs
        )
        fitted = fit_history_to_prompt(
            visits,
            tokenizer,
            retention_builder,
            max_prompt_length,
            chat_template_kwargs=retention_kwargs,
        )
        original_prompt_length = len(
            render_prompt_ids(
                tokenizer,
                message_builder(visits),
                chat_template_kwargs=chat_template_kwargs,
            )
        )
        stats["max_original_prompt_length"] = max(
            stats["max_original_prompt_length"], original_prompt_length
        )
        if fitted["skip_reason"] is not None:
            stats["skipped_rows"] += 1
            stats[fitted["skip_reason"]] += 1
            continue

        prompt = message_builder(fitted["retained_visits"])
        prompt_length = len(
            render_prompt_ids(
                tokenizer,
                prompt,
                chat_template_kwargs=chat_template_kwargs,
            )
        )
        if prompt_length > max_prompt_length:
            raise ValueError(
                f"{context}: output prompt length exceeds max_prompt_length "
                f"({prompt_length} > {max_prompt_length})"
            )
        visits_dropped = int(fitted["visits_dropped"])
        if visits_dropped:
            stats["samples_with_visits_dropped"] += 1
            stats["visits_dropped_total"] += visits_dropped
        stats["max_retained_prompt_length"] = max(
            stats["max_retained_prompt_length"], prompt_length
        )

        cardinality = len(ground_truth_sids)
        cardinalities.append(cardinality)
        stats["ground_truth_occurrences"] += cardinality
        ground_truth_json = json.dumps(
            ground_truth_sids,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        prompt = copy.deepcopy(prompt)
        output_index = len(rows)
        rows.append(
            {
                "data_source": data_source,
                "prompt": prompt,
                "ability": "EHR Diagnosis Prediction",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": ground_truth_json,
                },
                "extra_info": {
                    "split": split,
                    "index": output_index,
                    "source_record_index": source_index,
                    "sample_id": sample_id,
                    "ground_truth_sids": ground_truth_json,
                    "ground_truth_disease_ids": json.dumps(
                        disease_ids,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "ground_truth_count": cardinality,
                    "original_visit_count": len(visits),
                    "retained_visit_count": len(fitted["retained_visits"]),
                    "visits_dropped": visits_dropped,
                    "original_prompt_length": original_prompt_length,
                    "prompt_length": prompt_length,
                    "retention_reference_original_prompt_length": int(
                        fitted["original_prompt_length"]
                    ),
                    "retention_reference_prompt_length": int(
                        fitted["prompt_length"]
                    ),
                },
            }
        )

    stats["output_rows"] = len(rows)
    if cardinalities:
        ordered = sorted(cardinalities)
        stats["ground_truth_cardinality"] = {
            "min": ordered[0],
            "max": ordered[-1],
            "mean": sum(ordered) / len(ordered),
            "median": (
                ordered[len(ordered) // 2]
                if len(ordered) % 2
                else (
                    ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]
                )
                / 2
            ),
        }
    if stats["output_rows"] + stats["skipped_rows"] != stats["input_records"]:
        raise AssertionError(f"{split}: converted and skipped rows do not cover input")
    if not rows:
        raise ValueError(f"{split}: no visit records remain after prompt fitting")
    return rows, stats


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet(rows: Iterable[dict[str, Any]], output_path: Path) -> int:
    materialized = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    pd.DataFrame(materialized).to_parquet(temporary_path, index=False)
    os.replace(temporary_path, output_path)
    return len(materialized)


def _write_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="./data/EHR/mimic3_icd_name_path")
    parser.add_argument("--dataset_prefix", default="mimic3_icd")
    parser.add_argument("--train_file")
    parser.add_argument("--test_file")
    parser.add_argument("--local_dir")
    parser.add_argument("--manifest_file")
    parser.add_argument("--stage2_checkpoint", required=True)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument(
        "--prompt_mode",
        choices=PROMPT_MODES,
        default="thinking",
        help=(
            "Render the original Stage 2 reasoning prompt, the history-aware "
            "Stage 3 RL prompt, or a direct-SID prompt."
        ),
    )
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument(
        "--no_trust_remote_code", action="store_false", dest="trust_remote_code"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_prompt_length <= 0:
        raise ValueError("--max_prompt_length must be positive")

    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir).expanduser().resolve()
    checkpoint = Path(args.stage2_checkpoint).expanduser().resolve()
    train_file = (
        Path(args.train_file).expanduser().resolve()
        if args.train_file
        else data_dir / "visit_level" / "train.jsonl"
    )
    test_file = (
        Path(args.test_file).expanduser().resolve()
        if args.test_file
        else data_dir / "visit_level" / "test.jsonl"
    )
    default_rl_subdir = PROMPT_SUBDIRS[args.prompt_mode]
    local_dir = (
        Path(args.local_dir).expanduser().resolve()
        if args.local_dir
        else data_dir / default_rl_subdir / args.dataset_prefix
    )
    manifest_file = (
        Path(args.manifest_file).expanduser().resolve()
        if args.manifest_file
        else local_dir / "conversion_manifest.json"
    )

    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Stage 2 checkpoint does not exist: {checkpoint}")
    for source_path in (train_file, test_file):
        if not source_path.is_file():
            raise FileNotFoundError(f"EHR visit source does not exist: {source_path}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint),
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    message_builder, retention_message_builder = _load_message_builders(
        args.prompt_mode
    )
    enable_thinking = args.prompt_mode != "nonthinking"
    chat_template_kwargs = {"enable_thinking": enable_thinking}
    retention_chat_template_kwargs = {"enable_thinking": True}
    response_format = "think_then_sid" if enable_thinking else "sid_only"
    data_source_suffix = DATA_SOURCE_SUFFIXES[args.prompt_mode]
    data_source = f"ehr/{args.dataset_prefix}/{data_source_suffix}"
    inputs = {"train": train_file, "test": test_file}
    output_paths = {
        "train": local_dir / "train.parquet",
        "test": local_dir / "test.parquet",
    }

    split_stats: dict[str, Any] = {}
    for split in ("train", "test"):
        print(f"Reading {split} visits from {inputs[split]}")
        records = read_visit_jsonl(inputs[split], expected_split=split)
        converted, stats = convert_records(
            records,
            split=split,
            tokenizer=tokenizer,
            message_builder=message_builder,
            max_prompt_length=args.max_prompt_length,
            data_source=data_source,
            chat_template_kwargs=chat_template_kwargs,
            retention_message_builder=retention_message_builder,
            retention_chat_template_kwargs=retention_chat_template_kwargs,
        )
        written = write_parquet(converted, output_paths[split])
        if written != stats["output_rows"]:
            raise AssertionError(f"{split}: parquet row count drifted during write")
        split_stats[split] = stats
        print(
            f"Saved {written} {split} visits to {output_paths[split]} "
            f"(skipped={stats['skipped_rows']}, "
            f"visit-trimmed={stats['samples_with_visits_dropped']})"
        )

    manifest = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "data_source": data_source,
        "dataset_prefix": args.dataset_prefix,
        "data_granularity": DATA_GRANULARITY,
        "reward_mode": REWARD_MODE,
        "ground_truth_encoding": GROUND_TRUTH_ENCODING,
        "prompt_mode": args.prompt_mode,
        "enable_thinking": enable_thinking,
        "response_format": response_format,
        "chat_template_kwargs": chat_template_kwargs,
        "retention_reference": {
            "prompt_mode": (
                "thinking" if args.prompt_mode == "nonthinking" else args.prompt_mode
            ),
            "chat_template_kwargs": retention_chat_template_kwargs,
        },
        "stage2_checkpoint": str(checkpoint),
        "tokenizer_name_or_path": str(
            getattr(tokenizer, "name_or_path", checkpoint)
        ),
        "tokenizer_vocab_size": len(tokenizer),
        "max_prompt_length": args.max_prompt_length,
        "visit_truncation": "drop_complete_oldest_visits_keep_at_least_one",
        "history_order": "source_visit_and_within_visit_order_preserved",
        "sources": {
            split: {"path": str(path), "sha256": _sha256(path)}
            for split, path in inputs.items()
        },
        "outputs": {
            split: {
                "path": str(path),
                "sha256": _sha256(path),
                "rows": split_stats[split]["output_rows"],
            }
            for split, path in output_paths.items()
        },
        "splits": split_stats,
    }
    _write_manifest(manifest, manifest_file)
    print(f"Conversion manifest: {manifest_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
