#!/usr/bin/env bash
# Train SAC expert policy — RoboSuite PickPlaceCan (Panda arm)
#
# Task: pick up a can and place it in a target bin using robosuite native
# staged dense reward (reach → grasp → lift → place).
#
# Expected: success_rate >= 0.50 by ~1.5M steps with dense reward.
# Total budget: 2M steps.
#
# Usage: bash scripts/RoboSuite/robosuite_pick_place_can/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task robosuite_pick_place_can \
    --policy_type gaussian \
    --total_timesteps 2000000 \
    --gradient_steps 1 \
    --tau 0.005 \
    --buffer_size 1000000 \
    --warmup_steps 10000 \
    --eval_freq 50000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --seed 0
