#!/usr/bin/env bash
# Train SAC expert policy — Ant
#
# 3-D quadruped: highest obs/action dimensionality in the locomotion suite.
# Needs more steps than bipedal tasks to find efficient gait.
#
# Expected: mean_return >= 4000 by 3M steps.
# Usage: bash scripts/ant_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_locomotion \
    --task               ant_walk \
    --policy_type        gaussian \
    --total_timesteps    3000000 \
    --buffer_size        1000000 \
    --batch_size         256 \
    --warmup_steps       10000 \
    --gradient_steps     1 \
    --eval_freq          10000 \
    --eval_episodes      10 \
    --save_freq          200000 \
    --early_stop_patience  20 \
    --early_stop_min_delta 100.0 \
    --early_stop_burnin_steps 500000 \
    --save_gif \
    --seed               0
