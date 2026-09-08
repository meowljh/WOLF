#!/usr/bin/env bash
# Train SAC expert policy — Hopper
#
# Dense reward, continuous control. Converges around 500K–1M steps.
# reward_threshold=2000: early-stop when mean_return reaches expert level.
#
# Expected: mean_return >= 2000 by 1M steps.
# Usage: bash scripts/MuJoCo/hopper_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task hopper_walk \
    --algo sac \
    --policy_type gaussian \
    --total_timesteps 2000000 \
    --buffer_size 1000000 \
    --batch_size 256 \
    --warmup_steps 10000 \
    --gradient_steps 1 \
    --eval_freq 10000 \
    --eval_episodes 10 \
    --save_freq 200000 \
    --reward_threshold 2000.0 \
    --early_stop_patience 10 \
    --early_stop_min_delta 50.0 \
    --seed 0
