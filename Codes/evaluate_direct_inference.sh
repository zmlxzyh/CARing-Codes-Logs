#!/usr/bin/env bash
# Direct SID evaluation, without reasoning.
set -e
cd "$(dirname "$0")"

MODEL="./output/stage1/final_checkpoint"
DATA="./data/EHR/mimic3_icd_name_path"
export CUDA_VISIBLE_DEVICES=0

python3 evaluate_direct_inference.py \
  --base_model "$MODEL" \
  --data_dir "$DATA" \
  --dataset_prefix mimic3_icd \
  --split test \
  --result_dir ./results/direct \
  --batch_size 4 \
  --num_beams 40 \
  --cutoff_len 1024 \
  --ks 10,20,30,40
