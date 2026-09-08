#!/usr/bin/env bash
# Train TQC+dense expert policy — Shadow Hand ManipulateBlock (RotateZ)
#
# DDPG+HER+sparse failed rationale: HandManipulate's rotation threshold requires
# precise alignment that random exploration never achieves (0% success rate),
# so HER relabeling produces no useful transitions for Q-learning.
# Fix: TQC+dense — shaped reward = -rotation_distance per step gives a learning
# signal every step. Distributional Q (TQC) handles multi-modal reward landscape
# of high-DoF dexterous manipulation.
#
# Env: HandManipulateBlockRotateZDense-v1 (dense reward by env default)
# Expected: success_rate >= 0.30 by 5M steps (research-level hard task).
#
# Usage: bash scripts/Shadow/shadow_manipulate_block/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task shadow_manipulate_block \
    --algo tqc \
    --reward_type dense \
    --total_timesteps 5000000 \
    --gradient_steps 2 \
    --warmup_steps 10000 \
    --eval_freq 20000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --early_stop_patience 0 \
    --seed 0
