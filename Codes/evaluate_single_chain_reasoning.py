"""Visit-level Transformers thinking evaluation for EHR Stage 2 checkpoints."""

import glob
import json
import os
import statistics

import numpy as np
import torch
import torch.multiprocessing as torch_mp
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ehr_data_Qwen3 import Reasoning_Eval_Dataset
from evaluate_direct_inference import (
    _left_pad_batch,
    _preflight_payload,
    atomic_write_jsonl,
    build_prefix_constraint,
    collision_impact,
    generate_ranklists,
    load_sid_index,
    parse_ks,
    recall_at_k,
    set_seed,
    sha256_file,
    tokenizer_vocab_hash,
    update_split_json,
    validate_ground_truth,
    weighted_f1_at_true_cardinality,
)
from ehr_cot_utils import (
    ANSWER_SEPARATOR,
    FULL_SID_PATTERN,
    normalize_cot_completion,
)


EVALUATION_VERSION = "ehr-stage2-thinking-visit-eval-v3"


def parse_cot_completion(raw_text, finish_reason, tokenizer, history_sid_visits):
    """Extract the first reasoning body and retain transparent format diagnostics."""
    normalized = normalize_cot_completion(raw_text)
    cot = normalized["cot"]
    mentioned_sids = sorted(set(FULL_SID_PATTERN.findall(cot)))
    history_sids = {
        sid for visit in history_sid_visits for sid in visit
    }
    unseen_history_sids = sorted(set(mentioned_sids) - history_sids)
    cot_token_count = len(tokenizer.encode(cot, add_special_tokens=False))
    return {
        **normalized,
        "cot_finish_reason": None if finish_reason is None else str(finish_reason),
        "cot_token_count": cot_token_count,
        "cot_mentioned_sids": mentioned_sids,
        "cot_unseen_history_sids": unseen_history_sids,
    }


def generate_cots_transformers(
    *,
    model,
    tokenizer,
    samples,
    batch_size,
    max_reasoning_tokens,
    left_pad_batch_fn=None,
    progress_desc="greedy CoT generation",
    progress_position=0,
):
    """Generate one deterministic raw CoT completion per visit with HF."""
    if batch_size <= 0 or max_reasoning_tokens <= 0:
        raise ValueError("CoT batch_size and max_reasoning_tokens must be positive")
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("tokenizer must define EOS and padding token IDs")
    left_pad_batch_fn = left_pad_batch_fn or _left_pad_batch
    device = next(model.parameters()).device
    generations = []

    for start in tqdm(
        range(0, len(samples), batch_size),
        desc=progress_desc,
        position=progress_position,
    ):
        batch = samples[start : start + batch_size]
        input_ids, attention_mask, prompt_width = left_pad_batch_fn(
            batch, tokenizer.pad_token_id, device
        )
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=max_reasoning_tokens,
                return_dict_in_generate=True,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        sequences = generated.sequences
        if hasattr(sequences, "detach"):
            sequences = sequences.detach().cpu().tolist()
        else: 
            sequences = [list(sequence) for sequence in sequences]
        if len(sequences) != len(batch):
            raise RuntimeError(
                "Transformers output count does not match the CoT batch size"
            )

        for sequence in sequences:
            if len(sequence) < prompt_width:
                raise RuntimeError("generated sequence is shorter than its padded prompt")
            completion_ids = [int(token_id) for token_id in sequence[prompt_width:]]
            eos_position = next(
                (
                    position
                    for position, token_id in enumerate(completion_ids)
                    if token_id == tokenizer.eos_token_id
                ),
                None,
            )
            if eos_position is None:
                decoded_ids = completion_ids
                finish_reason = "length"
            else:
                decoded_ids = completion_ids[:eos_position]
                finish_reason = "eos"
            generations.append(
                {
                    "raw_text": tokenizer.decode(
                        decoded_ids, skip_special_tokens=False
                    ),
                    "finish_reason": finish_reason,
                }
            )
    return generations


def build_thinking_samples(
    *,
    samples,
    generations,
    tokenizer,
    inference_context_len,
    max_sid_depth,
):
    """Attach CoTs and retokenize the exact prefix used by constrained beam."""
    if len(samples) != len(generations):
        raise ValueError("thinking samples and generations are not aligned")

    thinking_samples = []
    for sample, generation in zip(samples, generations):
        cot_metadata = parse_cot_completion(
            generation.get("raw_text"),
            generation.get("finish_reason"),
            tokenizer,
            sample["history_sid_visits"],
        )
        prompt_cot = (
            sample["prompt_text"]
            + cot_metadata["cot_prefix"]
            + ANSWER_SEPARATOR
        )
        input_ids = tokenizer.encode(prompt_cot, add_special_tokens=False)
        required_length = len(input_ids) + max_sid_depth + 1
        if required_length > inference_context_len:
            raise ValueError(
                f"sample {sample['sample_id']}: thinking prefix plus SID/EOS requires "
                f"{required_length} tokens, exceeding context={inference_context_len}"
            )

        enriched = dict(sample)
        enriched["input_ids"] = input_ids
        enriched["attention_mask"] = [1] * len(input_ids)
        enriched["prompt_cot"] = prompt_cot
        enriched.update(cot_metadata)
        thinking_samples.append(enriched)
    return thinking_samples


def summarize_cots(samples):
    token_counts = [int(sample["cot_token_count"]) for sample in samples]
    return {
        "visit_count": len(samples),
        "closed_by_model_count": sum(
            bool(sample["cot_closed_by_model"]) for sample in samples
        ),
        "forced_close_count": sum(
            bool(sample["cot_forced_close"]) for sample in samples
        ),
        "opened_by_model_count": sum(
            bool(sample["cot_opened_by_model"]) for sample in samples
        ),
        "forced_open_count": sum(
            bool(sample["cot_forced_open"]) for sample in samples
        ),
        "empty_cot_count": sum(bool(sample["cot_empty"]) for sample in samples),
        "repeated_open_tag_count": sum(
            bool(sample["cot_repeated_open_tag"]) for sample in samples
        ),
        "multiple_close_tag_count": sum(
            int(sample["cot_close_tag_count"]) > 1 for sample in samples
        ),
        "unseen_sid_visit_count": sum(
            bool(sample["cot_unseen_history_sids"]) for sample in samples
        ),
        "unseen_sid_reference_count": sum(
            len(sample["cot_unseen_history_sids"]) for sample in samples
        ),
        "cot_tokens": {
            "min": min(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
            "mean": float(np.mean(token_counts)) if token_counts else 0.0,
            "median": float(statistics.median(token_counts)) if token_counts else 0.0,
        },
    }


def attach_cots_to_ranklists(ranklists, samples):
    if len(ranklists) != len(samples):
        raise ValueError("rank-lists and thinking samples are not aligned")
    cot_fields = (
        "cot",
        "raw_reasoning_completion",
        "prompt_cot",
        "cot_finish_reason",
        "cot_closed_by_model",
        "cot_forced_close",
        "cot_opened_by_model",
        "cot_forced_open",
        "cot_empty",
        "cot_repeated_open_tag",
        "cot_open_tag_count",
        "cot_close_tag_count",
        "cot_token_count",
        "cot_mentioned_sids",
        "cot_unseen_history_sids",
    )
    enriched = []
    for ranklist, sample in zip(ranklists, samples):
        if str(ranklist["sample_id"]) != str(sample["sample_id"]):
            raise ValueError(
                "rank-list/thinking sample_id mismatch: "
                f"{ranklist['sample_id']} != {sample['sample_id']}"
            )
        record = dict(ranklist)
        for field in cot_fields:
            record[field] = sample[field]
        enriched.append(record)
    return enriched


def _load_eval_model(base_model, tokenizer):
    if torch.cuda.is_available():
        dtype = torch.bfloat16
        device = torch.device("cuda:0")
    else:
        dtype = torch.float32
        device = torch.device("cpu")
        print(
            "[warn] CUDA is unavailable; CPU thinking evaluation is intended only "
            "for very small smoke-test samples"
        )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    model.config.use_cache = True
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    return model


def _build_worker_context(config):
    """Rebuild tokenizer/constraint/dataset inside a spawned worker."""
    set_seed(config["seed"])
    sid_data = load_sid_index(config["index_path"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    constraint = build_prefix_constraint(sid_data["sid_index"], tokenizer)
    dataset = Reasoning_Eval_Dataset(
        visit_file=config["visit_file"],
        tokenizer=tokenizer,
        inference_context_len=config["inference_context_len"],
        max_reasoning_tokens=config["max_reasoning_tokens"],
        max_sid_depth=constraint["max_sid_depth"],
        sample=config["sample"],
        seed=config["seed"],
    )
    samples = dataset.get_inputs_list()
    if not samples:
        raise ValueError(f"no visit samples loaded from {config['visit_file']}")
    validate_ground_truth(samples, sid_data["disease_to_sid"])
    return sid_data, tokenizer, constraint, samples


def _shard_worker(rank, world_size, config, shard_dir, split):
    # Must run before any CUDA call in this spawned process: remap the worker to
    # its dedicated physical GPU, then "cuda:0" below refers to that GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = config["visible_devices"][rank]
    sid_data, tokenizer, constraint, samples = _build_worker_context(config)

    indexed_samples = list(enumerate(samples))[rank::world_size]
    shard_samples = [sample for _, sample in indexed_samples]
    diagnostics = {
        "invalid_candidate_count": 0,
        "duplicate_beam_count": 0,
        "candidate_shortage_visit_count": 0,
    }
    failures = []
    records = []
    if shard_samples:
        model = _load_eval_model(config["base_model"], tokenizer)
        generations = generate_cots_transformers(
            model=model,
            tokenizer=tokenizer,
            samples=shard_samples,
            batch_size=config["cot_batch_size"],
            max_reasoning_tokens=config["max_reasoning_tokens"],
            progress_desc=f"[gpu{rank}] greedy CoT generation",
            progress_position=rank,
        )
        thinking_samples = build_thinking_samples(
            samples=shard_samples,
            generations=generations,
            tokenizer=tokenizer,
            inference_context_len=config["inference_context_len"],
            max_sid_depth=constraint["max_sid_depth"],
        )
        ranklists, diagnostics, failures = generate_ranklists(
            model=model,
            tokenizer=tokenizer,
            samples=thinking_samples,
            constraint=constraint,
            sid_to_disease=sid_data["sid_to_disease"],
            batch_size=config["batch_size"],
            num_beams=config["num_beams"],
            length_penalty=float(config["length_penalty"]),
            required_candidates=config["required_candidates"],
            stop_on_failure=True,
        )
        # With stop_on_failure the rank-list may be a strict prefix of the shard.
        records = attach_cots_to_ranklists(
            ranklists, thinking_samples[: len(ranklists)]
        )
        del model
        torch.cuda.empty_cache()

    for record, (global_index, _) in zip(records, indexed_samples):
        record["_global_index"] = global_index

    shard_path = os.path.join(
        shard_dir, f"{split}_shard_{rank:03d}_of_{world_size:03d}.json"
    )
    temporary_path = shard_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "records": records,
                "diagnostics": diagnostics,
                "failures": failures,
            },
            handle,
            ensure_ascii=False,
        )
    os.replace(temporary_path, shard_path)
    print(
        f"[gpu{rank}] shard done: {len(records)}/{len(shard_samples)} visits, "
        f"failures={len(failures)}"
    )


def _run_multi_gpu(num_gpus, split, result_dir, config):
    """Shard visits across GPUs (one process per GPU) and merge in input order."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        device_ids = [part for part in (p.strip() for p in visible.split(",")) if part]
    else:
        device_ids = [str(index) for index in range(torch.cuda.device_count())]
    if num_gpus > len(device_ids):
        raise ValueError(
            f"num_gpus={num_gpus} exceeds visible GPUs: {device_ids}"
        )
    config = dict(config)
    config["visible_devices"] = device_ids[:num_gpus]

    shard_dir = os.path.join(result_dir, ".shards")
    os.makedirs(shard_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(shard_dir, f"{split}_shard_*_of_*.json")):
        os.remove(stale)

    torch_mp.spawn(
        _shard_worker,
        args=(num_gpus, config, shard_dir, split),
        nprocs=num_gpus,
        join=True,
    )

    records = []
    diagnostics = {
        "invalid_candidate_count": 0,
        "duplicate_beam_count": 0,
        "candidate_shortage_visit_count": 0,
    }
    failures = []
    for rank in range(num_gpus):
        shard_path = os.path.join(
            shard_dir, f"{split}_shard_{rank:03d}_of_{num_gpus:03d}.json"
        )
        if not os.path.isfile(shard_path):
            raise RuntimeError(
                f"missing shard output, worker {rank} may have died: {shard_path}"
            )
        with open(shard_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records.extend(payload["records"])
        for key in diagnostics:
            diagnostics[key] += payload["diagnostics"][key]
        failures.extend(payload["failures"])

    records.sort(key=lambda record: record["_global_index"])
    for record in records:
        record.pop("_global_index")
    cot_diagnostics = summarize_cots(records)
    return records, diagnostics, failures, cot_diagnostics


def main(
    base_model=None,
    data_dir="./data/EHR/mimic3_icd_name_path",
    dataset_prefix="mimic3_icd",
    split="test",
    visit_file=None,
    result_dir="./results/think",
    batch_size=2,
    cot_batch_size=8,
    num_beams=40,
    inference_context_len=2048,
    max_reasoning_tokens=1024,
    length_penalty=0.0,
    ks=(10, 20, 30, 40),
    sample=-1,
    preflight_samples=100,
    seed=42,
    num_gpus=1,
):
    if not base_model:
        raise ValueError(
            "--base_model is required and must point to the Stage 2 final_checkpoint"
        )
    split = str(split).strip().lower()
    if split not in {"valid", "test"}:
        raise ValueError("split must be 'valid' or 'test'")
    ks = parse_ks(ks)
    batch_size = int(batch_size)
    cot_batch_size = int(cot_batch_size)
    num_beams = int(num_beams)
    inference_context_len = int(inference_context_len)
    max_reasoning_tokens = int(max_reasoning_tokens)
    sample = int(sample)
    preflight_samples = int(preflight_samples)
    seed = int(seed)
    num_gpus = int(num_gpus)
    if num_gpus <= 0:
        raise ValueError("num_gpus must be positive")
    if num_gpus > 1 and not torch.cuda.is_available():
        raise ValueError("num_gpus > 1 requires CUDA")
    if min(
        batch_size,
        cot_batch_size,
        num_beams,
        inference_context_len,
        max_reasoning_tokens,
        preflight_samples,
    ) <= 0:
        raise ValueError("all batch, beam, context, token, and preflight values must be positive")
    if num_beams < max(ks):
        raise ValueError(
            f"num_beams={num_beams} cannot supply Top-{max(ks)} predictions"
        )
    visit_file = visit_file or os.path.join(data_dir, "visit_level", f"{split}.jsonl")
    index_path = os.path.join(data_dir, "index", f"{dataset_prefix}.index.json")
    disease_manifest_path = os.path.join(
        data_dir, "manifest", "disease_manifest.json"
    )
    required_paths = {
        "base_model": base_model,
        "visit_file": visit_file,
        "index_path": index_path,
        "disease_manifest_path": disease_manifest_path,
    }
    for name, path in required_paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} does not exist: {path}")

    os.makedirs(result_dir, exist_ok=True)
    preflight_path = os.path.join(result_dir, "thinking_evaluation_preflight.json")
    set_seed(seed)

    sid_data = load_sid_index(index_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    constraint = build_prefix_constraint(sid_data["sid_index"], tokenizer)
    if len(constraint["path_to_sid"]) < max(ks):
        raise ValueError("SID index has fewer unique paths than the largest K")

    dataset = Reasoning_Eval_Dataset(
        visit_file=visit_file,
        tokenizer=tokenizer,
        inference_context_len=inference_context_len,
        max_reasoning_tokens=max_reasoning_tokens,
        max_sid_depth=constraint["max_sid_depth"],
        sample=sample,
        seed=seed,
    )
    samples = dataset.get_inputs_list()
    if not samples:
        raise ValueError(f"no visit samples loaded from {visit_file}")
    validate_ground_truth(samples, sid_data["disease_to_sid"])

    required_candidates = max(ks)

    if num_gpus > 1:
        worker_config = {
            "base_model": base_model,
            "visit_file": visit_file,
            "index_path": index_path,
            "inference_context_len": inference_context_len,
            "max_reasoning_tokens": max_reasoning_tokens,
            "cot_batch_size": cot_batch_size,
            "batch_size": batch_size,
            "num_beams": num_beams,
            "length_penalty": float(length_penalty),
            "required_candidates": required_candidates,
            "sample": sample,
            "seed": seed,
        }
        ranklists, diagnostics, failures, cot_diagnostics = _run_multi_gpu(
            num_gpus, split, result_dir, worker_config
        )
        print(
            json.dumps(
                {"cot_diagnostics": cot_diagnostics}, ensure_ascii=False, indent=2
            )
        )
        preflight_status = "passed" if not failures else "failed"
        preflight_payload = _preflight_payload(
            preflight_status,
            len(ranklists),
            required_candidates,
            diagnostics,
            failures,
            stage="multi_gpu_strict_validation",
        )
        preflight_payload["cot_diagnostics"] = cot_diagnostics
        update_split_json(preflight_path, split, preflight_payload)
        if failures:
            raise RuntimeError(
                f"multi-GPU beam validation failed for {len(failures)} visit(s); "
                f"diagnostics written to {preflight_path}"
            )
    else:
        model = _load_eval_model(base_model, tokenizer)

        generations = generate_cots_transformers(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            batch_size=cot_batch_size,
            max_reasoning_tokens=max_reasoning_tokens,
        )
        samples = build_thinking_samples(
            samples=samples,
            generations=generations,
            tokenizer=tokenizer,
            inference_context_len=inference_context_len,
            max_sid_depth=constraint["max_sid_depth"],
        )
        cot_diagnostics = summarize_cots(samples)
        print(json.dumps({"cot_diagnostics": cot_diagnostics}, ensure_ascii=False, indent=2))

        preflight_count = min(preflight_samples, len(samples))
        first_ranklists, first_diagnostics, first_failures = generate_ranklists(
            model=model,
            tokenizer=tokenizer,
            samples=samples[:preflight_count],
            constraint=constraint,
            sid_to_disease=sid_data["sid_to_disease"],
            batch_size=batch_size,
            num_beams=num_beams,
            length_penalty=float(length_penalty),
            required_candidates=required_candidates,
        )
        preflight_status = "passed" if not first_failures else "failed"
        preflight_payload = _preflight_payload(
            preflight_status,
            preflight_count,
            required_candidates,
            first_diagnostics,
            first_failures,
        )
        preflight_payload["cot_diagnostics"] = summarize_cots(
            samples[:preflight_count]
        )
        update_split_json(preflight_path, split, preflight_payload)
        if first_failures:
            raise RuntimeError(
                f"online preflight failed for {len(first_failures)} visit(s); "
                f"diagnostics written to {preflight_path}"
            )

        later_ranklists = []
        later_diagnostics = {
            "invalid_candidate_count": 0,
            "duplicate_beam_count": 0,
            "candidate_shortage_visit_count": 0,
        }
        if preflight_count < len(samples):
            later_ranklists, later_diagnostics, later_failures = generate_ranklists(
                model=model,
                tokenizer=tokenizer,
                samples=samples[preflight_count:],
                constraint=constraint,
                sid_to_disease=sid_data["sid_to_disease"],
                batch_size=batch_size,
                num_beams=num_beams,
                length_penalty=float(length_penalty),
                required_candidates=required_candidates,
                stop_on_failure=True,
            )
            if later_failures:
                combined_diagnostics = {
                    key: first_diagnostics[key] + later_diagnostics[key]
                    for key in first_diagnostics
                }
                failure_payload = _preflight_payload(
                    "failed",
                    preflight_count + len(later_ranklists),
                    required_candidates,
                    combined_diagnostics,
                    later_failures,
                    stage="post_preflight_strict_validation",
                )
                failure_payload["cot_diagnostics"] = cot_diagnostics
                update_split_json(preflight_path, split, failure_payload)
                raise RuntimeError(
                    f"strict beam validation failed for {len(later_failures)} visit(s); "
                    f"diagnostics written to {preflight_path}"
                )

        ranklists = attach_cots_to_ranklists(
            first_ranklists + later_ranklists, samples
        )
        diagnostics = {
            key: first_diagnostics[key] + later_diagnostics[key]
            for key in first_diagnostics
        }
    ground_truth = [record["ground_truth_disease_ids"] for record in ranklists]
    predicted = [
        [prediction["disease_id"] for prediction in record["predictions"]]
        for record in ranklists
    ]
    collision_stats = collision_impact(
        [
            (record["sample_id"], record["ground_truth_disease_ids"])
            for record in ranklists
        ],
        sid_data["overwritten_disease_ids"],
    )
    cardinalities = [len(set(values)) for values in ground_truth]
    metrics = {
        **recall_at_k(ground_truth, predicted, ks),
        "oracle_cardinality_weighted_f1": weighted_f1_at_true_cardinality(
            ground_truth, predicted, sorted(sid_data["disease_to_sid"])
        ),
        "visit_count": len(ranklists),
        "CC": diagnostics["invalid_candidate_count"],
        "diagnostics": diagnostics,
        "cot_diagnostics": cot_diagnostics,
        "gt_cardinality": {
            "min": min(cardinalities),
            "max": max(cardinalities),
            "mean": float(np.mean(cardinalities)),
            "median": float(statistics.median(cardinalities)),
        },
        "collision_impact": collision_stats,
    }

    manifest = {
        "evaluation_version": EVALUATION_VERSION,
        "evaluation_script_sha256": sha256_file(os.path.abspath(__file__)),
        "checkpoint": os.path.abspath(base_model),
        "tokenizer_vocab_sha256": tokenizer_vocab_hash(tokenizer),
        "files": {
            "index": {
                "path": os.path.abspath(index_path),
                "sha256": sha256_file(index_path),
            },
            "disease_manifest": {
                "path": os.path.abspath(disease_manifest_path),
                "sha256": sha256_file(disease_manifest_path),
            },
            "visit_file": {
                "path": os.path.abspath(visit_file),
                "sha256": sha256_file(visit_file),
            },
        },
        "sample_limit": sample,
        "seed": seed,
        "num_gpus": num_gpus,
        "thinking_protocol": {
            "enabled": True,
            "cot_backend": "transformers",
            "sid_backend": "transformers",
            "model_loaded_once": True,
            "one_cot_shared_by_all_beams": True,
            "apply_chat_template_enable_thinking": True,
            "prompt_contract": "assistant generation start; model emits <think>",
            "temperature": 0.0,
            "max_reasoning_tokens": max_reasoning_tokens,
            "inference_context_len": inference_context_len,
            "missing_open_policy": "force_open_and_continue",
            "missing_close_policy": "force_close_and_continue",
            "answer_separator": ANSWER_SEPARATOR,
            "cot_batch_size": cot_batch_size,
            "cot_diagnostics": cot_diagnostics,
        },
        "constraint": {
            "type": "dynamic prefix-to-allowed-token table from index.json",
            "leaf_rule": "EOS only",
            "sid_depths": constraint["sid_depths"],
            "max_new_tokens": constraint["max_sid_depth"] + 1,
            "sid_token_count": len(constraint["sid_token_ids"]),
            "visit_token_ids": constraint["visit_token_ids"],
        },
        "beam": {
            "batch_size": batch_size,
            "num_beams": num_beams,
            "num_return_sequences": num_beams,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": float(length_penalty),
        },
        "ks": list(ks),
        "weighted_f1_cutoff": "per-visit Top-|GT| (oracle cardinality)",
        "collision_policy": {
            "sid_to_disease": "sorted disease ID iteration with later overwrite",
            "disease_count": len(sid_data["disease_to_sid"]),
            "unique_sid_count": len(sid_data["sid_to_disease"]),
            "collision_disease_count": len(sid_data["overwritten_disease_ids"]),
            "overwritten_disease_ids": sid_data["overwritten_disease_ids"],
            "collision_groups": sid_data["collision_groups"],
            **collision_stats,
        },
    }

    ranklist_path = os.path.join(result_dir, f"{split}_thinking_ranklist.jsonl")
    atomic_write_jsonl(ranklist_path, ranklists)
    update_split_json(os.path.join(result_dir, "metrics.json"), split, metrics)
    update_split_json(
        os.path.join(result_dir, "thinking_evaluation_manifest.json"),
        split,
        manifest,
    )
    print(json.dumps({split: metrics}, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"thinking rank-list saved to {ranklist_path}")
    return metrics


if __name__ == "__main__":
    import fire
    fire.Fire(main)
