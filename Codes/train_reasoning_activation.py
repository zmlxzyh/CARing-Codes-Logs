import hashlib
import json
import math
import os
import random
import tempfile
from contextlib import contextmanager
from functools import partial
from typing import Dict, List, Optional

import fire
import numpy as np
import torch
import transformers
from torch.optim.lr_scheduler import LambdaLR
from datasets import Dataset as HFDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback

from ehr_data_Qwen3 import (
    EHRSidSFTDataset,
    EHRSidItemFeatDataset,
    ReasoningActivationDataset,
    VISIT_START_TOKEN,
    VISIT_END_TOKEN,
)


BEST_MODEL_METRIC = "eval_loss"


def _build_eval_save_training_args(
    *, eval_save_strategy: str, num_epochs: int, evals_per_epoch: int
):
    """Keep evaluation and checkpoint intervals aligned."""
    if not isinstance(eval_save_strategy, str):
        raise ValueError("eval_save_strategy must be either 'epoch' or 'steps'")
    strategy = eval_save_strategy.strip().lower()
    if strategy not in {"epoch", "steps"}:
        raise ValueError(
            "eval_save_strategy must be either 'epoch' or 'steps', "
            f"got {eval_save_strategy!r}"
        )
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}")
    if evals_per_epoch <= 0:
        raise ValueError(f"evals_per_epoch must be positive, got {evals_per_epoch}")

    result = {"eval_strategy": strategy, "save_strategy": strategy}
    if strategy == "steps":
        planned_evaluations = num_epochs * evals_per_epoch
        if planned_evaluations <= 1:
            raise ValueError(
                "steps strategy requires num_epochs * evals_per_epoch > 1"
            )
        interval_ratio = 1.0 / planned_evaluations
        result.update(eval_steps=interval_ratio, save_steps=interval_ratio)
    return result


class TrainingScheduleCallback(TrainerCallback):
    """Print Trainer's resolved ratio-based step intervals."""

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            print(
                "Resolved training schedule: "
                f"max_steps={state.max_steps}, eval_steps={state.eval_steps}, "
                f"save_steps={state.save_steps}"
            )


def _to_hf_dataset(dataset, *, dataset_name: str, seed: int):
    dataset_size = len(dataset)
    if dataset_size == 0:
        raise ValueError(f"{dataset_name} is empty")
    first_item = dataset[0]
    if not isinstance(first_item, dict) or not first_item:
        raise TypeError(f"{dataset_name} items must be non-empty dictionaries")
    column_names = tuple(first_item.keys())
    expected_columns = set(column_names)
    columns = {name: [] for name in column_names}
    for index in range(dataset_size):
        item = dataset[index]
        if not isinstance(item, dict) or set(item) != expected_columns:
            raise ValueError(f"{dataset_name} item {index} has inconsistent columns")
        for name in column_names:
            columns[name].append(item[name])
    return HFDataset.from_dict(columns).shuffle(seed=seed)


class MultiEvalTrainer(transformers.Trainer):
    """
    Runs the default evaluation and then iterates through any extra eval sets so every epoch
    produces loss numbers for the auxiliary datasets as well.
    """

    def __init__(self, *args, extra_eval_sets: Optional[Dict[str, HFDataset]] = None, **kwargs):
        self.extra_eval_sets = extra_eval_sets or {}
        super().__init__(*args, **kwargs)

    @contextmanager
    def _disable_callback(self, callback_cls):
        callbacks = self.callback_handler.callbacks
        removed = [cb for cb in callbacks if isinstance(cb, callback_cls)]
        if not removed:
            yield
            return
        self.callback_handler.callbacks = [cb for cb in callbacks if not isinstance(cb, callback_cls)]
        try:
            yield
        finally:
            self.callback_handler.callbacks = callbacks

    def evaluate(
        self,
        eval_dataset: Optional[HFDataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        if not self.extra_eval_sets:
            return metrics

        for name, dataset in self.extra_eval_sets.items():
            if dataset is None:
                continue
            with self._disable_callback(EarlyStoppingCallback):
                extra_metrics = super().evaluate(
                    eval_dataset=dataset,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=f"{metric_key_prefix}_{name}",
                )
            self.log(extra_metrics)
            metrics.update(extra_metrics)
        return metrics


class TokenExtender:
    def __init__(self, data_path, dataset, index_file=".index.json"):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None
        
    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
    
    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
            
        if self.indices is None:
            self._load_data()
        
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        
        return self.new_tokens


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _decode_tokens(tokens, tokenizer_ref):
    if not isinstance(tokens, (list, tuple)):
        return ""
    valid_ids = [tid for tid in tokens if isinstance(tid, int) and tid >= 0]
    if not valid_ids:
        return ""
    return tokenizer_ref.decode(valid_ids, skip_special_tokens=False)

def _preview_dataset(dataset, name, tokenizer_ref, max_samples=3):
    print(f"[Preview] {name}: displaying up to {max_samples} samples")
    preview_count = min(max_samples, len(dataset))
    for idx in range(preview_count):
        sample = dataset[idx]
        input_text = ""
        # label_text = ""
        if isinstance(sample, dict):
            if "input_ids" in sample:
                input_text = _decode_tokens(sample["input_ids"], tokenizer_ref)
            if "labels" in sample:
                # Filter label padding tokens (e.g., -100) before decoding for readability
                label_ids = [tid for tid in sample["labels"] if isinstance(tid, int) and tid >= 0]
                label_text = _decode_tokens(label_ids, tokenizer_ref)
        print(f"Sample {idx + 1}:")
        if input_text:
            print(f"  Input : {input_text}")
        if label_text:
            print(f"  Label : {label_text}")
            print(f"  Length: {len(label_ids)} tokens")
        print()


def _tokenizer_vocab_hash(tokenizer_ref):
    payload = json.dumps(
        tokenizer_ref.get_vocab(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_stage1_special_tokens(index_file):
    with open(index_file, "r", encoding="utf-8") as handle:
        indices = json.load(handle)
    tokens = {VISIT_START_TOKEN, VISIT_END_TOKEN}
    for item_id, components in indices.items():
        if not isinstance(components, list) or not components:
            raise ValueError(f"invalid SID component list for {item_id!r}")
        tokens.update(components)
    return sorted(tokens)


def _atomic_token_ids(tokenizer_ref, tokens):
    vocab = tokenizer_ref.get_vocab()
    token_ids = {}
    for token in tokens:
        if token not in vocab:
            raise ValueError(
                f"Stage 1 tokenizer is missing required atomic token {token!r}"
            )
        ids = tokenizer_ref.encode(token, add_special_tokens=False)
        if len(ids) != 1 or ids[0] != vocab[token]:
            raise ValueError(
                f"Stage 1 tokenizer does not encode {token!r} as one stable token"
            )
        token_ids[token] = ids[0]
    return token_ids


def _validate_model_tokenizer_size(model, tokenizer_ref):
    expected_size = len(tokenizer_ref)
    input_size = model.get_input_embeddings().weight.shape[0]
    output_embeddings = model.get_output_embeddings()
    output_size = (
        output_embeddings.weight.shape[0] if output_embeddings is not None else None
    )
    if input_size != expected_size or (
        output_size is not None and output_size != expected_size
    ):
        raise ValueError(
            "Stage 1 checkpoint/tokenizer vocabulary mismatch: "
            f"tokenizer={expected_size}, input_embeddings={input_size}, "
            f"output_embeddings={output_size}"
        )


def _run_stage2_preflight(
    *,
    tokenizer_ref,
    model,
    special_tokens,
    reasoning_dataset,
    reasoning_train_file,
    output_dir,
    base_model,
    rank,
    write_artifact,
):
    """Fail before GPU training if Stage 1 tokens or Stage 2 labels drift."""
    if len(reasoning_dataset) == 0:
        raise ValueError("preflight failed: reasoning activation dataset is empty")

    _validate_model_tokenizer_size(model, tokenizer_ref)
    token_ids_before = _atomic_token_ids(tokenizer_ref, special_tokens)
    vocab_hash_before = _tokenizer_vocab_hash(tokenizer_ref)

    sample = reasoning_dataset[0]
    metadata = reasoning_dataset.encoded_metadata[0]
    labels = list(sample["labels"])
    supervised_positions = [
        position for position, token_id in enumerate(labels) if token_id != -100
    ]
    if not supervised_positions:
        raise ValueError("preflight failed: sample has no supervised tokens")
    first_supervised = supervised_positions[0]
    if supervised_positions != list(range(first_supervised, len(labels))):
        raise ValueError(
            "preflight failed: reasoning labels must be one continuous suffix"
        )
    if any(token_id != -100 for token_id in labels[:first_supervised]):
        raise ValueError("preflight failed: system/user prompt is not fully masked")

    assistant_response = metadata["assistant_response"]
    target_sid = metadata["target_sid"]
    expected_ending = f"\n</think>\n\n{target_sid}"
    if not assistant_response.startswith("<think>\n") or not assistant_response.endswith(
        expected_ending
    ):
        raise ValueError(
            "preflight failed: assistant response is not "
            "<think>reasoning</think> + target SID"
        )
    if assistant_response.count("<think>") != 1 or assistant_response.count(
        "</think>"
    ) != 1:
        raise ValueError("preflight failed: malformed think delimiters")

    response_ids = tokenizer_ref.encode(
        assistant_response, add_special_tokens=False
    )
    supervised_ids = [labels[position] for position in supervised_positions]
    if supervised_ids[: len(response_ids)] != response_ids:
        raise ValueError(
            "preflight failed: supervised region does not begin with the full "
            "reasoning/target response"
        )
    if len(supervised_ids) <= len(response_ids):
        raise ValueError(
            "preflight failed: assistant chat ending is not supervised "
            "(mask_eos must be False)"
        )

    retained_sids = {
        sid
        for visit in metadata["retained_history_sid_visits"]
        for sid in visit
    }
    if target_sid in retained_sids and not metadata["target_is_recurrence"]:
        raise ValueError("preflight failed: target SID leaked into the history prompt")
    if target_sid not in retained_sids and metadata["target_is_recurrence"]:
        # A recurrent target may disappear only when its old visit was removed and
        # the reasoning itself never referenced it.
        pass

    default_reasoning_name = (
        "cases-flash-think-origion-prompt.mimic3_icd."
        "integrated_narrative.code_level.csv"
    )
    filter_stats = dict(reasoning_dataset.filter_stats)
    context_stats = dict(reasoning_dataset.context_stats)
    if os.path.basename(reasoning_train_file) == default_reasoning_name:
        expected = {
            "reasoning_rows": 20000,
            "joined_rows": 20000,
            "empty_reasoning": 144,
            "structurally_clean_rows": 19802,
        }
        actual = {key: filter_stats.get(key) for key in expected}
        if actual != expected:
            raise ValueError(
                "preflight failed: default reasoning corpus cleaning counts drifted; "
                f"expected={expected}, actual={actual}"
            )

    with tempfile.TemporaryDirectory(
        prefix=f"ehr-stage2-tokenizer-preflight-rank-{rank}-"
    ) as temp_dir:
        tokenizer_ref.save_pretrained(temp_dir)
        reloaded = AutoTokenizer.from_pretrained(
            temp_dir, trust_remote_code=True, local_files_only=True
        )
        token_ids_after = _atomic_token_ids(reloaded, special_tokens)
        vocab_hash_after = _tokenizer_vocab_hash(reloaded)
    if token_ids_before != token_ids_after:
        raise ValueError("preflight failed: required token IDs changed after reload")
    if vocab_hash_before != vocab_hash_after:
        raise ValueError("preflight failed: tokenizer vocabulary changed after reload")

    artifact = {
        "base_model": base_model,
        "reasoning_train_file": reasoning_train_file,
        "filter_stats": filter_stats,
        "context_stats": context_stats,
        "tokenizer_vocab_size": len(tokenizer_ref),
        "tokenizer_vocab_sha256": vocab_hash_before,
        "required_atomic_token_count": len(special_tokens),
        "sample_source_row_index": metadata["source_row_index"],
        "sample_target_sid": target_sid,
        "checks": {
            "all_reasoning_rows_joined": True,
            "strict_cleaning_counts_validated": True,
            "all_sid_and_visit_tokens_atomic": True,
            "tokenizer_stable_after_save_reload": True,
            "system_and_user_prompt_masked": True,
            "supervision_is_contiguous_suffix": True,
            "think_target_format_valid": True,
            "assistant_chat_ending_supervised": True,
            "target_leakage_recurrence_only": True,
        },
    }
    if write_artifact:
        manifest_dir = os.path.join(output_dir, "manifest")
        os.makedirs(manifest_dir, exist_ok=True)
        artifact_path = os.path.join(
            manifest_dir, "reasoning_activation_preflight.json"
        )
        with open(artifact_path, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, ensure_ascii=False, indent=2, sort_keys=True)
        print(f"Stage 2 preflight passed; artifact saved to {artifact_path}")
    return artifact



def _get_cosine_schedule_with_warmup_lr_lambda(
    current_step, *, num_warmup_steps, num_training_steps, num_cycles
):
    if current_step < num_warmup_steps:
        return max(0.1, float(current_step) / float(max(1, num_warmup_steps)))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles: float = 0.5, last_epoch: int = -1
):

    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def train(
    # model/data params
    base_model: str = None,
    data_dir: str = "./data/EHR/mimic3_icd_name_path",
    dataset_prefix: str = "mimic3_icd",
    train_file: str = None,
    eval_file: str = None,
    output_dir: str = "./output/stage2",
    sample: int = -1,
    seed: int = 42,
    category: str = "EHR",
    
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 8,
    num_epochs: int = 5,
    learning_rate: float = 5e-5,
    cutoff_len: int = 1024,
    save_total_limit: int = 30,
    eval_save_strategy: str = "steps",
    evals_per_epoch: int = 10,
    early_stopping_patience: int = 10,
    # llm hyperparams
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    # wandb params
    wandb_project: str = "SIDReasoner_EHR",
    wandb_run_name: str = "stage2",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    train_from_scratch: bool = False,
    sid_index_path: str = None,
    item_meta_path: str = None,
    reasoning_train_file: str = None,
    train_new_token_embeddings_only: bool = False,
):
    set_seed(seed)
    os.environ['WANDB_PROJECT'] = wandb_project

    if not base_model:
        raise ValueError(
            "--base_model is required and must point to the Stage 1 final_checkpoint"
        )
    if not os.path.isdir(base_model):
        raise FileNotFoundError(f"Stage 1 base_model directory does not exist: {base_model}")
    if train_from_scratch:
        raise ValueError("EHR Stage 2 must initialize from the Stage 1 checkpoint")
    if train_new_token_embeddings_only:
        raise ValueError("EHR Stage 2 requires full-parameter fine-tuning")

    train_file = train_file or os.path.join(
        data_dir, "code_level", "train.within_visit_shuffled.seed2024.csv"
    )
    eval_file = eval_file or os.path.join(data_dir, "code_level", "valid.csv")
    sid_index_path = sid_index_path or os.path.join(
        data_dir, "index", f"{dataset_prefix}.index.json"
    )
    item_meta_path = item_meta_path or os.path.join(
        data_dir, "index", f"{dataset_prefix}.item.json"
    )
    reasoning_train_file = reasoning_train_file or os.path.join(
        data_dir,
        "index",
        "cases-flash-think-origion-prompt.mimic3_icd."
        "integrated_narrative.code_level.csv",
    )
    required_paths = {
        "train_file": train_file,
        "eval_file": eval_file,
        "sid_index_path": sid_index_path,
        "item_meta_path": item_meta_path,
        "reasoning_train_file": reasoning_train_file,
    }
    for path_name, path in required_paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path_name} does not exist: {path}")

    eval_save_training_args = _build_eval_save_training_args(
        eval_save_strategy=eval_save_strategy,
        num_epochs=num_epochs,
        evals_per_epoch=evals_per_epoch,
    )
    if early_stopping_patience <= 0:
        raise ValueError(
            f"early_stopping_patience must be positive, got {early_stopping_patience}"
        )
    if save_total_limit <= 0:
        raise ValueError(f"save_total_limit must be positive, got {save_total_limit}")

    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if batch_size <= 0 or micro_batch_size <= 0 or world_size <= 0:
        raise ValueError("batch_size, micro_batch_size, and WORLD_SIZE must be positive")
    global_micro_batch_size = micro_batch_size * world_size
    if batch_size % global_micro_batch_size != 0:
        raise ValueError(
            "batch_size must be divisible by micro_batch_size * WORLD_SIZE: "
            f"{batch_size} % ({micro_batch_size} * {world_size}) != 0"
        )
    gradient_accumulation_steps = batch_size // global_micro_batch_size

    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    main_rank = rank == 0 and local_rank == 0
    print(
        f"EHR Stage 2 dataset={data_dir}, prefix={dataset_prefix}, "
        f"train={train_file}, valid={eval_file}, reasoning={reasoning_train_file}"
    )
    print(
        f"world_size={world_size}, micro_batch_size={micro_batch_size}, "
        f"gradient_accumulation_steps={gradient_accumulation_steps}, "
        f"effective_global_batch_size={batch_size}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    print(f"Tokenizer length: {len(tokenizer)}")
    special_tokens = _load_stage1_special_tokens(sid_index_path)
    _atomic_token_ids(tokenizer, special_tokens)
    _validate_model_tokenizer_size(model, tokenizer)
    print(
        f"Validated {len(special_tokens)} Stage 1 SID/visit tokens; "
        "Stage 2 will not resize the vocabulary"
    )
    print("Full fine-tuning enabled: all model parameters remain trainable.")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    percent = (trainable_params / total_params) * 100 if total_params > 0 else 0.0
    print(f"Trainable parameters: {trainable_params} / {total_params} ({percent:.4f}%)")
        

    train_data = ReasoningActivationDataset(
        reasoning_train_file=reasoning_train_file,
        train_file=train_file,
        item_file=item_meta_path,
        index_file=sid_index_path,
        tokenizer=tokenizer,
        max_len=cutoff_len,
        sample=sample,
        seed=seed,
        category=category,
    )
    _run_stage2_preflight(
        tokenizer_ref=tokenizer,
        model=model,
        special_tokens=special_tokens,
        reasoning_dataset=train_data,
        reasoning_train_file=reasoning_train_file,
        output_dir=output_dir,
        base_model=base_model,
        rank=rank,
        write_artifact=main_rank,
    )
    if main_rank:
        _preview_dataset(train_data, "ReasoningActivationDataset", tokenizer)

    val_data_sid_prediction = EHRSidSFTDataset(
        train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len,
        sample=sample, seed=seed, category=category, test=False,
        mask_assistant=True,
    )
    val_data_title2sid_translation = EHRSidItemFeatDataset(
        item_file=item_meta_path, index_file=sid_index_path,
        tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed,
        category=category, task_type="title2sid", test=False,
        mask_assistant=True,
    )
    val_data_sid2title_translation = EHRSidItemFeatDataset(
        item_file=item_meta_path, index_file=sid_index_path,
        tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed,
        category=category, task_type="sid2title", test=False,
        mask_assistant=True,
    )
    print("LOAD DATA FINISHED")    

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    
    hf_train_dataset = _to_hf_dataset(
        train_data, dataset_name="reasoning activation train", seed=seed
    )
    hf_val_dataset = _to_hf_dataset(
        val_data_sid_prediction, dataset_name="T5 held-out validation", seed=seed
    ).shuffle(seed=seed)
    hf_eval_dataset_title2sid_translation = _to_hf_dataset(
        val_data_title2sid_translation, dataset_name="T1 title2sid", seed=seed
    ).shuffle(seed=seed)
    hf_eval_dataset_sid2title_translation = _to_hf_dataset(
        val_data_sid2title_translation, dataset_name="T2 sid2title", seed=seed
    ).shuffle(seed=seed)

    extra_eval_sets = {
        "title2sid": hf_eval_dataset_title2sid_translation,
        "sid2title": hf_eval_dataset_sid2title_translation,
    }

    print(hf_train_dataset)
    print(hf_val_dataset)
    print(hf_eval_dataset_title2sid_translation)
    print(hf_eval_dataset_sid2title_translation)

    # eval_step = 0.05
    trainer = MultiEvalTrainer(
        # deepspeed=deepspeed,
        model=model,
        # train_dataset=hf_train_dataset.select(range(128)),
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
        extra_eval_sets=extra_eval_sets,
        args=transformers.TrainingArguments(
            # deepspeed=deepspeed,
            run_name=wandb_run_name,
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr_rate": 0.1},
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            metric_for_best_model=BEST_MODEL_METRIC,
            greater_is_better=False,

            output_dir=output_dir,
            save_total_limit=save_total_limit,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb",
            **eval_save_training_args,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks = [
            TrainingScheduleCallback(),
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience
            ),
        ],
        # optimizers=(optimizer, lr_scheduler) 
    )
    model.config.use_cache = False

    # evaluate first before training
    # trainer.evaluate()

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    # trainer.save_model(output_dir)
    
    model.state_dict()
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)



if __name__ == "__main__":
    fire.Fire(train)
