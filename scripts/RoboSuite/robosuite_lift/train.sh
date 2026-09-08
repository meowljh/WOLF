#!/usr/bin/env bash
# Train SAC expert policy — RoboSuite Lift (Panda arm)
#
# Task: lift a cube using native staged dense reward.
# Success: cube above threshold height (_check_success via RoboSuiteEnv).
#
# Expected: success_rate >= 0.80 by ~500K steps with dense reward.
# Usage: bash scripts/RoboSuite/robosuite_lift/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task robosuite_lift \
    --algo sac \
    --policy_type gaussian \
    --total_timesteps 1000000 \
    --buffer_size 1000000 \
    --batch_size 256 \
    --warmup_steps 5000 \
    --gradient_steps 1 \
    --eval_freq 25000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --early_stop_min_success_rate 0.8 \
    --seed 0
