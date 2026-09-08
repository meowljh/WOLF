#!/usr/bin/env bash
# Train SAC expert policy — Ant
#
# 3-D quadruped: highest obs/action dimensionality in locomotion suite.
# SO(3) body quaternion handled in manifold; reward is dense forward velocity.
# reward_threshold=4000: early-stop when mean_return reaches expert level.
#
# Expected: mean_return >= 4000 by 3M steps.
# Usage: bash scripts/MuJoCo/ant_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task ant_walk \
    --algo sac \
    --policy_type gaussian \
    --total_timesteps 3000000 \
    --buffer_size 1000000 \
    --batch_size 256 \
    --warmup_steps 10000 \
    --gradient_steps 1 \
    --eval_freq 10000 \
    --eval_episodes 10 \
    --save_freq 500000 \
    --reward_threshold 4000.0 \
    --early_stop_patience 20 \
    --early_stop_min_delta 100.0 \
    --seed 0
