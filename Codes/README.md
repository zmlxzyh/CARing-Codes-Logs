# CARing EHR: Run Steps

Run the commands from `Codes/`. The training scripts default to four NVIDIA GPUs; adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` in the scripts for your machine.

## 1. Set up the environment

Use Linux and Python 3.10. Install a PyTorch build compatible with your CUDA version, then install the dependencies:

```bash
cd Codes
python3 -m pip install -r requirements-ehr.txt
python3 -m pip install -r requirements-rl.txt
```

## 2. Prepare the inputs

Place the base model at `models/Qwen3-1.7B/` and the prepared MIMIC-III files at these paths:

```text
data/
├── general/sampled_data.arrow
└── EHR/mimic3_icd_name_path/
    ├── embeddings/
    │   ├── mimic3_icd.embedding_texts.jsonl
    │   └── mimic3_icd.emb-qwen3-embedding-8b.npy
    ├── code_level/
    │   ├── train.within_visit_shuffled.seed2024.csv
    │   ├── valid.within_visit_shuffled.seed2024.csv
    │   └── valid.csv
    ├── visit_level/
    │   ├── train.jsonl
    │   └── test.jsonl
    ├── index/
    │   ├── mimic3_icd.item.json
    │   ├── deepseek-v4-flash.mimic3_icd.item_enhanced.json
    │   └── cases-flash-think-origion-prompt.mimic3_icd.integrated_narrative.code_level.csv
    └── manifest/disease_manifest.json
```

## 3. Build medical SIDs

```bash
python3 -m ehr_pipeline.rqvae_sid train
python3 -m ehr_pipeline.rqvae_sid index
```

These commands create the RQ-VAE checkpoint and `data/EHR/mimic3_icd_name_path/index/mimic3_icd.index.json`.

## 4. Train the models

Run Stage 1 alignment, then Stage 2 reasoning activation:

```bash
bash train_sid_clinical_alignment.sh
bash train_reasoning_activation.sh
```

Prepare visit-level data with the Stage 2 checkpoint, then run Stage 3 coverage-aware GRPO:

```bash
python3 scripts/prepare_grpo_visit_data.py \
  --data_dir ./data/EHR/mimic3_icd_name_path \
  --dataset_prefix mimic3_icd \
  --stage2_checkpoint ./output/stage2/final_checkpoint \
  --max_prompt_length 1024 \
  --prompt_mode thinking
bash train_coverage_multi_positive_grpo.sh
```

## 5. Evaluate

For direct prediction, set `MODEL` in `evaluate_direct_inference.sh` to `./output/stage2/final_checkpoint`, then run:

```bash
bash evaluate_direct_inference.sh
```

For single-chain reasoning with Stage 3 weights, choose a saved step and merge its checkpoint:

```bash
STEP=100  # Replace with a saved step number.
python3 scripts/merge_fsdp_checkpoint.py --checkpoint "./checkpoints/stage3/global_step_${STEP}"
```

Set `MODEL` in `evaluate_single_chain_reasoning.sh` to that step's `actor_merged/` directory, then run:

```bash
bash evaluate_single_chain_reasoning.sh
```
