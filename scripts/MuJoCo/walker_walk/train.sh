#!/usr/bin/env bash
# Train SAC expert policy — Walker2d
#
# Bipedal locomotion; harder than Hopper but easier than Ant.
# Typically converges 1–2M steps.
# reward_threshold=3000: early-stop when mean_return reaches expert level.
#
# Expected: mean_return >= 3000 by 2M steps.
# Usage: bash scripts/MuJoCo/walker_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task walker_walk \
    --algo sac \
    --policy_type gaussian \
    --total_timesteps 5000000 \
    --buffer_size 1000000 \
    --batch_size 256 \
    --warmup_steps 10000 \
    --gradient_steps 1 \
    --eval_freq 10000 \
    --eval_episodes 10 \
    --save_freq 200000 \
    --reward_threshold 3000.0 \
    --early_stop_patience 20 \
    --early_stop_min_delta 50.0 \
    --seed 0
