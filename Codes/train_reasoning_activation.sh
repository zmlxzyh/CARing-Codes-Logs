#!/usr/bin/env bash
# Stage 2: learn <think>...</think> followed by one SID.
set -e
cd "$(dirname "$0")"

DATA="./data/EHR/mimic3_icd_name_path"
MODEL="./output/stage1/final_checkpoint"
OUTPUT="./output/stage2"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_MODE=offline
export OMP_NUM_THREADS=1

mkdir -p "$OUTPUT"
torchrun --nproc_per_node=4 --master_port=29519 train_reasoning_activation.py \
  --base_model "$MODEL" \
  --data_dir "$DATA" \
  --dataset_prefix mimic3_icd \
  --reasoning_train_file "$DATA/index/cases-flash-think-origion-prompt.mimic3_icd.integrated_narrative.code_level.csv" \
  --output_dir "$OUTPUT" \
  --batch_size 1024 \
  --micro_batch_size 8 \
  --num_epochs 5 \
  --learning_rate 1e-5 \
  --cutoff_len 1024 \
  --save_total_limit 30 \
  --eval_save_strategy steps \
  --evals_per_epoch 10 \
  --early_stopping_patience 10 \
  --sample -1 \
  --seed 42 \
  --category EHR \
  --wandb_project SIDReasoner_EHR \
  --wandb_run_name stage2 \
  --train_from_scratch False \
  --train_new_token_embeddings_only False
