#!/usr/bin/env bash
# Train SAC expert policy — RoboSuite Lift (Panda arm)
#
# Task: lift a cube using robosuite native staged dense reward.
# Success: _check_success() via robosuite internal (cube above threshold height).
#
# Expected: success_rate >= 0.80 by ~500K steps with dense reward.
# Total budget: 1M steps.
#
# Usage: bash scripts/RoboSuite/robosuite_lift/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task robosuite_lift \
    --policy_type gaussian \
    --total_timesteps 1000000 \
    --gradient_steps 1 \
    --tau 0.005 \
    --buffer_size 1000000 \
    --warmup_steps 5000 \
    --eval_freq 25000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --seed 0
