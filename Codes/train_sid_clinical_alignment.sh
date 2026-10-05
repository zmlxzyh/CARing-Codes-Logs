#!/usr/bin/env bash
# SID-clinical context alignment with multi-task and reasoning-enriched data.
set -e
cd "$(dirname "$0")"

MODEL="./models/Qwen3-1.7B"
DATA="./data/EHR/mimic3_icd_name_path"
OUTPUT="./output/stage1"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_MODE=offline
export OMP_NUM_THREADS=1

mkdir -p "$OUTPUT"
torchrun --nproc_per_node=4 --master_port=12340 train_sid_clinical_alignment.py \
  --base_model "$MODEL" \
  --data_dir "$DATA" \
  --dataset_prefix mimic3_icd \
  --llm_generated_data_path "$DATA/index/deepseek-v4-flash.mimic3_icd.item_enhanced.json" \
  --llm_generated_sequence_path "$DATA/index/cases-flash-think-origion-prompt.mimic3_icd.integrated_narrative.code_level.csv" \
  --general_reasoning_path ./data/general/sampled_data.arrow \
  --output_dir "$OUTPUT" \
  --batch_size 1024 \
  --micro_batch_size 2 \
  --num_epochs 10 \
  --learning_rate 3e-4 \
  --cutoff_len 1024 \
  --save_total_limit 5 \
  --eval_save_strategy epoch \
  --early_stopping_patience 1 \
  --sample -1 \
  --seed 42 \
  --wandb_project SIDReasoner_EHR \
  --wandb_run_name stage1 \
  --train_from_scratch False \
  --mask_assistant True \
  --train_new_token_embeddings_only False
