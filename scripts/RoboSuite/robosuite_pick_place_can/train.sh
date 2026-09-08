#!/usr/bin/env bash
# Train TQC expert policy — RoboSuite PickPlaceCan (Panda arm)
#
# Task: pick up a can and place it in a target bin using staged dense reward
# (reach → grasp → lift → place). TQC preferred over SAC for harder
# pick-and-place exploration.
#
# Expected: success_rate >= 0.50 by ~1.5M steps.
# Usage: bash scripts/RoboSuite/robosuite_pick_place_can/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task robosuite_pick_place_can \
    --algo tqc \
    --policy_type gaussian \
    --total_timesteps 2000000 \
    --buffer_size 1000000 \
    --batch_size 256 \
    --warmup_steps 10000 \
    --gradient_steps 2 \
    --eval_freq 50000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --early_stop_min_success_rate 0.5 \
    --seed 0
