import json
import hashlib
import os
import random
import tempfile
from contextlib import contextmanager
from typing import Dict, List, Optional

import fire
import numpy as np
import torch
import transformers
from datasets import Dataset as HFDataset
from torch.utils.data import ConcatDataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    TrainerCallback,
)

from ehr_data_Qwen3 import (
    EHRSFTData,
    EHRSidSFTDataset,
    EHRSidItemFeatDataset,
    EHRFusionSeqRecDataset,
    EHRTitleHistory2SidSFTDataset,
    SidTextInterleaveDataset_v2,
    SidTextInterleaveSequenceDataset,
    GeneralSFTReasonDataset,
    VISIT_START_TOKEN,
    VISIT_END_TOKEN,
)


BEST_MODEL_METRIC = "eval_loss"


def _build_eval_save_training_args(
    *,
    eval_save_strategy: str,
    num_epochs: int,
    evals_per_epoch: int,
):
    """Build matching Trainer evaluation/save arguments from experiment intent."""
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
        raise ValueError(
            f"evals_per_epoch must be positive, got {evals_per_epoch}"
        )

    training_args = {
        "eval_strategy": strategy,
        "save_strategy": strategy,
    }
    if strategy == "steps":
        planned_evaluations = num_epochs * evals_per_epoch
        if planned_evaluations <= 1:
            raise ValueError(
                "steps strategy requires num_epochs * evals_per_epoch > 1; "
                "use epoch strategy for one evaluation per training run"
            )
        interval_ratio = 1.0 / planned_evaluations
        training_args.update(
            eval_steps=interval_ratio,
            save_steps=interval_ratio,
        )
    return training_args


class TrainingScheduleCallback(TrainerCallback):
    """Print the step intervals after Trainer resolves ratio-based arguments."""

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            print(
                "Resolved training schedule: "
                f"max_steps={state.max_steps}, "
                f"eval_strategy={args.eval_strategy}, "
                f"eval_steps={state.eval_steps}, "
                f"save_strategy={args.save_strategy}, "
                f"save_steps={state.save_steps}"
            )


def _to_hf_dataset(
    dataset,
    *,
    dataset_name: str,
    seed: int,
    shuffle_repetitions: int = 1,
):
    """Materialize a PyTorch-style dataset as a shuffled Hugging Face Dataset."""
    dataset_size = len(dataset)
    if dataset_size == 0:
        raise ValueError(f"{dataset_name} is empty")
    if shuffle_repetitions < 0:
        raise ValueError("shuffle_repetitions must be non-negative")

    first_item = dataset[0]
    if not isinstance(first_item, dict) or not first_item:
        raise TypeError(f"{dataset_name} items must be non-empty dictionaries")

    column_names = tuple(first_item.keys())
    expected_columns = set(column_names)
    columns = {column_name: [] for column_name in column_names}
    for index in range(dataset_size):
        item = dataset[index]
        if not isinstance(item, dict) or set(item.keys()) != expected_columns:
            raise ValueError(
                f"{dataset_name} item {index} has inconsistent columns"
            )
        for column_name in column_names:
            columns[column_name].append(item[column_name])

    hf_dataset = HFDataset.from_dict(columns)
    for _ in range(shuffle_repetitions):
        hf_dataset = hf_dataset.shuffle(seed=seed)
    return hf_dataset


def _build_extra_eval_datasets(
    *,
    eval_file,
    tokenizer,
    item_meta_path,
    sid_index_path,
    cutoff_len,
    sample,
    seed,
    category,
    llm_generated_data_path,
    llm_generated_sequence_path,
    train_item_interleave_dataset=None,
    train_sequence_interleave_dataset=None,
):
    """Build auxiliary eval datasets without changing the primary T5 eval set."""
    extra_eval_datasets = {
        "alignment_reconstruction/title2sid": EHRSidItemFeatDataset(
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
            task_type="title2sid",
            test=False,
            mask_assistant=True,
        ),
        "alignment_reconstruction/sid2title": EHRSidItemFeatDataset(
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
            task_type="sid2title",
            test=False,
            mask_assistant=True,
        ),
        "heldout/t3_sid_history_to_title": EHRFusionSeqRecDataset(
            train_file=eval_file,
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=-1,
            seed=seed,
            category=category,
            test=False,
            mask_assistant=True,
        ),
        "heldout/t4_title_history_to_title": EHRSFTData(
            train_file=eval_file,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=-1,
            seed=seed,
            category=category,
            test=False,
            mask_assistant=True,
        ),
        "heldout/t6_title_history_to_sid": EHRTitleHistory2SidSFTDataset(
            train_file=eval_file,
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=-1,
            seed=seed,
            category=category,
            test=False,
            mask_assistant=True,
        ),
    }

    training_interleave_is_complete = sample <= 0
    if llm_generated_data_path is not None:
        item_interleave_dataset = None
        if training_interleave_is_complete:
            item_interleave_dataset = train_item_interleave_dataset
        if item_interleave_dataset is None:
            item_interleave_dataset = SidTextInterleaveDataset_v2(
                json_file=llm_generated_data_path,
                tokenizer=tokenizer,
                max_len=cutoff_len,
                sample=-1,
                seed=seed,
            )
        extra_eval_datasets[
            "corpus_reconstruction/item_sid_text_interleave"
        ] = item_interleave_dataset

    if llm_generated_sequence_path is not None:
        sequence_interleave_dataset = None
        if training_interleave_is_complete:
            sequence_interleave_dataset = train_sequence_interleave_dataset
        if sequence_interleave_dataset is None:
            sequence_interleave_dataset = SidTextInterleaveSequenceDataset(
                csv_file=llm_generated_sequence_path,
                tokenizer=tokenizer,
                max_len=cutoff_len,
                sample=-1,
                seed=seed,
            )
        extra_eval_datasets[
            "corpus_reconstruction/sequence_sid_text_interleave"
        ] = sequence_interleave_dataset

    return extra_eval_datasets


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
    def __init__(self, data_path, dataset, index_file=".index.json", extra_tokens=None):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None
        self.extra_tokens = list(extra_tokens or [])
        
    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
    
    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
            
        if self.indices is None:
            self._load_data()
        
        self.new_tokens = set(self.extra_tokens)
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


def _atomic_token_ids(tokenizer_ref, tokens):
    token_ids = {}
    for token in tokens:
        ids = tokenizer_ref.encode(token, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"preflight failed: {token!r} is encoded as {len(ids)} tokens")
        token_ids[token] = ids[0]
    return token_ids


def _run_tokenizer_preflight(
    tokenizer_ref,
    special_tokens,
    sid_prediction_dataset,
    output_dir,
    base_model,
    rank,
    write_artifact,
):
    """Fail before training when token atomicity or assistant-only labels drift."""
    if not special_tokens:
        raise ValueError("preflight failed: no SID/visit tokens were collected")
    if len(sid_prediction_dataset) == 0:
        raise ValueError("preflight failed: the T5 training dataset is empty")

    token_ids_before = _atomic_token_ids(tokenizer_ref, special_tokens)
    vocab_hash_before = _tokenizer_vocab_hash(tokenizer_ref)

    sample = sid_prediction_dataset[0]
    labels = list(sample["labels"])
    supervised_positions = [
        position for position, token_id in enumerate(labels) if token_id != -100
    ]
    if not supervised_positions:
        raise ValueError("preflight failed: T5 sample has no supervised tokens")
    first_supervised = supervised_positions[0]
    last_supervised = supervised_positions[-1]
    expected_positions = list(range(first_supervised, last_supervised + 1))
    if supervised_positions != expected_positions:
        raise ValueError("preflight failed: T5 supervised labels are not contiguous")
    if any(token_id != -100 for token_id in labels[:first_supervised]):
        raise ValueError("preflight failed: system/user prompt is not fully masked")
    if last_supervised >= len(labels) - 1:
        raise ValueError(
            "preflight failed: no masked assistant ending suffix was found after the answer"
        )
    if any(token_id != -100 for token_id in labels[last_supervised + 1 :]):
        raise ValueError("preflight failed: assistant ending suffix is supervised")

    target_sid = str(sid_prediction_dataset.data.iloc[0]["item_sid"]).strip()
    expected_response_ids = tokenizer_ref.encode(
        target_sid, add_special_tokens=False
    )
    supervised_ids = [labels[position] for position in supervised_positions]
    if supervised_ids != expected_response_ids:
        raise ValueError(
            "preflight failed: T5 labels do not exactly match the target SID; "
            f"target={target_sid!r}"
        )

    # Each torchrun rank uses a private temporary directory, so save/reload
    # validation has no shared-filesystem race.
    with tempfile.TemporaryDirectory(prefix=f"ehr-tokenizer-preflight-rank-{rank}-") as temp_dir:
        tokenizer_ref.save_pretrained(temp_dir)
        reloaded = AutoTokenizer.from_pretrained(
            temp_dir,
            trust_remote_code=True,
            local_files_only=True,
        )
        token_ids_after = _atomic_token_ids(reloaded, special_tokens)
        vocab_hash_after = _tokenizer_vocab_hash(reloaded)

    if token_ids_before != token_ids_after:
        raise ValueError("preflight failed: special-token IDs changed after tokenizer reload")
    if vocab_hash_before != vocab_hash_after:
        raise ValueError("preflight failed: tokenizer vocabulary changed after reload")

    artifact = {
        "base_model": base_model,
        "sid_token_count": sum(
            token not in {VISIT_START_TOKEN, VISIT_END_TOKEN}
            for token in special_tokens
        ),
        "visit_tokens": [VISIT_START_TOKEN, VISIT_END_TOKEN],
        "special_token_count": len(special_tokens),
        "tokenizer_vocab_size": len(tokenizer_ref),
        "tokenizer_vocab_sha256": vocab_hash_before,
        "checks": {
            "all_sid_and_visit_tokens_atomic": True,
            "token_ids_stable_after_save_reload": True,
            "vocabulary_stable_after_save_reload": True,
            "system_and_user_prompt_masked": True,
            "supervised_labels_equal_target_sid": True,
            "assistant_ending_suffix_masked": True,
        },
        "sample_target_sid": target_sid,
    }
    if write_artifact:
        manifest_dir = os.path.join(output_dir, "manifest")
        os.makedirs(manifest_dir, exist_ok=True)
        artifact_path = os.path.join(manifest_dir, "tokenizer_preflight.json")
        with open(artifact_path, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, ensure_ascii=False, indent=2, sort_keys=True)
        print(f"Tokenizer preflight passed; artifact saved to {artifact_path}")
    return artifact


def train(
    # model/data params
    base_model: str = "Qwen/Qwen3-1.7B",
    data_dir: str = "./data/EHR/mimic3_icd_name_path",
    dataset_prefix: str = "mimic3_icd",
    train_file: str = None,
    eval_file: str = None,
    output_dir: str = "./output/stage1",
    sample: int = -1,
    seed: int = 42,
    category: str = "EHR",
    
    # training hyperparams
    batch_size: int = 252,
    micro_batch_size: int = 2,
    num_epochs: int = 10,
    learning_rate: float = 2e-5,
    cutoff_len: int = 1024,
    save_total_limit: int = 3,
    eval_save_strategy: str = "epoch",
    evals_per_epoch: int = 10,
    early_stopping_patience: int = 3,
    # llm hyperparams
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    # wandb params
    wandb_project: str = "SIDReasoner_EHR",
    wandb_run_name: str = "stage1",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    train_from_scratch: bool = False,
    sid_index_path: str = None,
    item_meta_path: str = None,
    llm_generated_data_path: str = None,
    llm_generated_sequence_path: str = None,
    general_reasoning_path: str = None,
    mask_assistant: bool = True,   # Whether only the target response is used for loss calculation
    train_new_token_embeddings_only: bool = False,
):
    set_seed(seed)
    os.environ['WANDB_PROJECT'] = wandb_project

    eval_save_training_args = _build_eval_save_training_args(
        eval_save_strategy=eval_save_strategy,
        num_epochs=num_epochs,
        evals_per_epoch=evals_per_epoch,
    )
    if early_stopping_patience <= 0:
        raise ValueError(
            "early_stopping_patience must be positive, "
            f"got {early_stopping_patience}"
        )

    train_file = train_file or os.path.join(data_dir, "code_level", "train.within_visit_shuffled.seed2024.csv")
    eval_file = eval_file or os.path.join(data_dir, "code_level", "valid.within_visit_shuffled.seed2024.csv")
    sid_index_path = sid_index_path or os.path.join(
        data_dir, "index", f"{dataset_prefix}.index.json"
    )
    item_meta_path = item_meta_path or os.path.join(
        data_dir, "index", f"{dataset_prefix}.item.json"
    )
    required_paths = {
        "train_file": train_file,
        "eval_file": eval_file,
        "sid_index_path": sid_index_path,
        "item_meta_path": item_meta_path,
    }
    for path_name, path in required_paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path_name} does not exist: {path}")
    optional_corpus_paths = {
        "llm_generated_data_path": llm_generated_data_path,
        "llm_generated_sequence_path": llm_generated_sequence_path,
        "general_reasoning_path": general_reasoning_path,
    }
    for path_name, path in optional_corpus_paths.items():
        if path is not None and not os.path.isfile(path):
            raise FileNotFoundError(f"{path_name} does not exist: {path}")
    if not mask_assistant:
        raise ValueError("EHR SimpleSFT requires --mask_assistant True")

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    main_rank = rank == 0 and local_rank == 0
    print(
        f"EHR dataset={data_dir}, prefix={dataset_prefix}, train={train_file}, "
        f"valid={eval_file}"
    )

    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-hf'"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if micro_batch_size <= 0:
        raise ValueError(
            f"micro_batch_size must be positive, got {micro_batch_size}"
        )
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}")
    if save_total_limit <= 0:
        raise ValueError(
            f"save_total_limit must be positive, got {save_total_limit}"
        )

    global_micro_batch_size = micro_batch_size * world_size
    if batch_size % global_micro_batch_size != 0:
        raise ValueError(
            "batch_size must be divisible by micro_batch_size * WORLD_SIZE: "
            f"{batch_size} % ({micro_batch_size} * {world_size}) != 0"
        )
    gradient_accumulation_steps = batch_size // global_micro_batch_size

    device_map = "auto"
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}

    print(
        f"world_size={world_size}, micro_batch_size={micro_batch_size}, "
        f"gradient_accumulation_steps={gradient_accumulation_steps}, "
        f"effective_global_batch_size={batch_size}"
    )

    if not train_from_scratch:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
        )
    else:
        config = AutoConfig.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_config(config)
        print("Training from scratch!")
        
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    print(f"Tokenizer length: {len(tokenizer)}")
    
    if sid_index_path and os.path.exists(sid_index_path):
        print(f"Loading index from {sid_index_path}")
        token_extender = TokenExtender(
            data_path=os.path.dirname(sid_index_path),
            dataset=os.path.basename(sid_index_path).split('.')[0],
            extra_tokens=[VISIT_START_TOKEN, VISIT_END_TOKEN],
        )
        new_tokens = token_extender.get_new_tokens()
        if new_tokens:
            existing_vocab = set(tokenizer.get_vocab().keys())
            tokens_to_add = [tok for tok in new_tokens if tok not in existing_vocab]
            if tokens_to_add:
                print(f"Adding {len(tokens_to_add)} new tokens to tokenizer")
                tokenizer.add_tokens(tokens_to_add)
                model.resize_token_embeddings(len(tokenizer))
                num_new_tokens = len(tokens_to_add)
            else:
                print("All candidate tokens already exist in the tokenizer; skipping addition.")
                num_new_tokens = 0
        else:
            num_new_tokens = 0
    else:
        new_tokens = []
        num_new_tokens = 0

    if train_new_token_embeddings_only:
        from peft import TrainableTokensConfig, get_peft_model
        if num_new_tokens > 0:
            vocab_size = len(tokenizer)
            new_token_indices = list(range(vocab_size - num_new_tokens, vocab_size))
            print(f"Restricting training to new token ids.")
            peft_config = TrainableTokensConfig(
                token_indices=new_token_indices,
                target_modules=["embed_tokens"],
                init_weights=True,
            )
            model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()
    else:
        print("Full fine-tuning enabled: attention blocks, FFNs, and embeddings remain trainable.")

    if num_new_tokens == 0 and train_new_token_embeddings_only:
        print("No new tokens added; the entire model will remain trainable.")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    percent = (trainable_params / total_params) * 100 if total_params > 0 else 0.0
    print(f"Trainable parameters: {trainable_params} / {total_params} ({percent:.4f}%)")
        
    train_datasets = []
    train_dataset_names = []
    train_data1 = EHRSidSFTDataset(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, mask_assistant=mask_assistant)
    train_datasets.append(train_data1)
    train_dataset_names.append("T5/EHRSidSFTDataset")
    train_data2 = EHRSidItemFeatDataset(item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, mask_assistant=mask_assistant)
    train_datasets.append(train_data2)
    train_dataset_names.append("T1+T2/EHRSidItemFeatDataset")
    train_data3 = EHRFusionSeqRecDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, mask_assistant=mask_assistant)
    train_datasets.append(train_data3)
    train_dataset_names.append("T3/EHRFusionSeqRecDataset")
    train_data4 = EHRSFTData(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, mask_assistant=mask_assistant)
    train_datasets.append(train_data4)
    train_dataset_names.append("T4/EHRSFTData")
    train_data5 = EHRTitleHistory2SidSFTDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, mask_assistant=mask_assistant)
    train_datasets.append(train_data5)
    train_dataset_names.append("T6/EHRTitleHistory2SidSFTDataset")

    train_data7 = None
    train_data8 = None
    if llm_generated_data_path is not None:
        train_data7 = SidTextInterleaveDataset_v2(json_file=llm_generated_data_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed)
        train_datasets.append(train_data7)
        train_dataset_names.append("SidTextInterleaveDataset_v2")
    if llm_generated_sequence_path is not None:
        train_data8 = SidTextInterleaveSequenceDataset(csv_file=llm_generated_sequence_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed)
        train_datasets.append(train_data8)
        train_dataset_names.append("SidTextInterleaveSequenceDataset")
    if general_reasoning_path is not None:
        train_data9 = GeneralSFTReasonDataset(train_file=general_reasoning_path, tokenizer=tokenizer, max_len=3072,  sample=60000, seed=seed)
        train_datasets.append(train_data9)
        train_dataset_names.append("GeneralSFTReasonDataset")
    
    train_data = ConcatDataset(train_datasets)

    _run_tokenizer_preflight(
        tokenizer_ref=tokenizer,
        special_tokens=new_tokens,
        sid_prediction_dataset=train_data1,
        output_dir=output_dir,
        base_model=base_model,
        rank=rank,
        write_artifact=main_rank,
    )

    if main_rank:
        for ds, name in zip(train_datasets, train_dataset_names):
            _preview_dataset(ds, name, tokenizer)

    val_data_sid_prediction = EHRSidSFTDataset(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, test=False, mask_assistant=True)
    extra_eval_datasets = _build_extra_eval_datasets(
        eval_file=eval_file,
        tokenizer=tokenizer,
        item_meta_path=item_meta_path,
        sid_index_path=sid_index_path,
        cutoff_len=cutoff_len,
        sample=sample,
        seed=seed,
        category=category,
        llm_generated_data_path=llm_generated_data_path,
        llm_generated_sequence_path=llm_generated_sequence_path,
        train_item_interleave_dataset=train_data7,
        train_sequence_interleave_dataset=train_data8,
    )
    print("LOAD DATA FINISHED")    
    
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    
    sample_frac = 1
    hf_train_dataset = _to_hf_dataset(
        train_data,
        dataset_name="train",
        seed=seed,
    ).select(range(int(sample_frac * len(train_data))))
    hf_val_dataset = _to_hf_dataset(
        val_data_sid_prediction,
        dataset_name="T5 held-out validation",
        seed=seed,
    )
    del val_data_sid_prediction
    # Preserve the existing second deterministic shuffle for the primary eval set.
    hf_val_dataset = hf_val_dataset.shuffle(seed=seed)

    extra_eval_sets = {}
    for name, dataset in extra_eval_datasets.items():
        shuffle_repetitions = 2 if name.startswith("alignment_reconstruction/") else 1
        extra_eval_sets[name] = _to_hf_dataset(
            dataset,
            dataset_name=name,
            seed=seed,
            shuffle_repetitions=shuffle_repetitions,
        )
    del extra_eval_datasets

    print(hf_train_dataset)
    print(hf_val_dataset)
    for name, dataset in extra_eval_sets.items():
        print(f"{name}: {dataset}")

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
