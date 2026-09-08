#!/usr/bin/env bash
# Train FrankaKitchen expert policy — BC pretraining + SAC fine-tuning (DAPG-style)
#
# Phase 1 (BC): 50k steps on Minari kitchen demos (partial + mixed + complete, ~317k transitions).
# Phase 2 (SAC): online fine-tuning from the BC-initialised policy.
# No HER needed: FrankaKitchen goal is dense task-completion state, not sparse GoalEnv.
#
# Usage: bash scripts/Franka/franka_kitchen/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task franka_kitchen \
    --algo dapg \
    --policy_type gaussian \
    --total_timesteps 2000000 \
    --gradient_steps 2 \
    --warmup_steps 5000 \
    --bc_steps 50000 \
    --eval_freq 20000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --early_stop_patience 0 \
    --seed 0
