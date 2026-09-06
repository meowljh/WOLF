#!/usr/bin/env bash
# Train SAC expert policy — HalfCheetah
#
# HalfCheetah never terminates (no unhealthy check) so episodes run the full
# 1000 steps. Dense forward-velocity reward is well-behaved for SAC.
# Converges reliably within 1M steps; 2M is conservative.
#
# Expected: mean_return >= 6000 by 1.5M steps.
# Usage: bash scripts/half_cheetah/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_locomotion \
    --task               half_cheetah \
    --policy_type        gaussian \
    --total_timesteps    2000000 \
    --buffer_size        1000000 \
    --batch_size         256 \
    --warmup_steps       10000 \
    --gradient_steps     1 \
    --eval_freq          10000 \
    --eval_episodes      10 \
    --save_freq          200000 \
    --early_stop_patience  10 \
    --early_stop_min_delta 100.0 \
    --save_gif \
    --seed               0
