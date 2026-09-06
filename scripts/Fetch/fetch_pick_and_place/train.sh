#!/usr/bin/env bash
# Train SAC+HER expert policy — FetchPickAndPlace
#
# Hardest Fetch task: gripper must pick up block AND place at 3D air target.
# Uses dense reward: sparse reward makes grasp+lift discovery nearly impossible
# because random actions almost never produce the full grasp→lift→place sequence,
# and HER relabeling degenerates to floor-level goals only.
# Dense reward = -dist(object, goal) gives continuous gradient for approach+lift.
#
# Expected convergence: success_rate >= 0.70 around 1M–1.5M steps with dense reward.
#
# Usage: bash scripts/fetch_pick_and_place/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task fetch_pick_and_place \
    --policy_type gaussian \
    --n_sampled_goals 8 \
    --gamma 0.95 \
    --tau 0.05 \
    --total_timesteps 2000000 \
    --gradient_steps 2 \
    --warmup_steps 5000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.01 \
    --early_stop_min_success_rate 0.80 \
    --seed 0
