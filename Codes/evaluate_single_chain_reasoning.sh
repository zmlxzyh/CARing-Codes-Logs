#!/usr/bin/env bash
# One reasoning chain followed by constrained SID beam search.
set -e
cd "$(dirname "$0")"

MODEL="./output/stage2/final_checkpoint" # For RL evaluation, set the merged actor path.
DATA="./data/EHR/mimic3_icd_name_path"
export CUDA_VISIBLE_DEVICES=0,1,2,3

python3 evaluate_single_chain_reasoning.py \
  --base_model "$MODEL" \
  --data_dir "$DATA" \
  --dataset_prefix mimic3_icd \
  --split test \
  --result_dir ./results/think \
  --batch_size 2 \
  --cot_batch_size 8 \
  --num_beams 40 \
  --inference_context_len 2048 \
  --max_reasoning_tokens 1024 \
  --ks 10,20,30,40 \
  --num_gpus 4
