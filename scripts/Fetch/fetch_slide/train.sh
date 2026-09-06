#!/usr/bin/env bash
# Train SAC+HER expert policy — FetchSlide
#
# Hard Fetch task: puck slides on frictionless table — gripper can't grab,
# must hit puck at correct angle/velocity. Requires momentum reasoning.
#
# Uses dense reward (reward_type=dense) to overcome the sparse-reward
# bootstrapping trap: with no friction, random actions rarely touch the puck,
# so HER produces only degenerate "puck at initial position" positive examples.
# Dense reward gives a continuous gradient signal toward the puck and goal.
#
# Expected: success_rate >= 0.70 by 1.5M steps with dense reward.
#
# Usage: bash scripts/fetch_slide/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task fetch_slide \
    --policy_type gmm \
    --n_components 4 \
    --reward_type dense \
    --n_sampled_goals 16 \
    --gamma 0.95 \
    --tau 0.005 \
    --total_timesteps 5000000 \
    --gradient_steps 1 \
    --warmup_steps 5000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 250000 \
    --save_gif \
    --early_stop_patience 10 \
    --early_stop_min_delta 0.02 \
    --early_stop_min_success_rate 0.82 \
    --seed 0
