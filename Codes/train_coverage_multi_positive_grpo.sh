#!/usr/bin/env bash
# Coverage-reward GRPO with multi-positive supervision.
set -e
cd "$(dirname "$0")"

MODEL="$PWD/output/stage2/final_checkpoint"
DATA="$PWD/data/EHR/mimic3_icd_name_path/rec_reasoning_verl_visit/mimic3_icd"
OUTPUT="$PWD/checkpoints/stage3"
REWARD="$PWD/verl/utils/reward_score/coverage_reward.py"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_MODE=offline
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

# Training hyperparameters live in verl/trainer/config/ehr_rl.yaml.
python3 -m verl.trainer.main_ppo --config-name ehr_rl \
  data.train_files="$DATA/train.parquet" \
  data.val_files="$DATA/test.parquet" \
  actor_rollout_ref.model.path="$MODEL" \
  custom_reward_function.path="$REWARD" \
  trainer.default_local_dir="$OUTPUT"
