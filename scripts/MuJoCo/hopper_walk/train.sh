#!/usr/bin/env bash
# Train SAC expert policy — Hopper
#
# Dense reward, continuous control.  Converges around 500K–1M steps.
# Early-stopping fires when mean_return stops improving by >=50 for 10 evals.
#
# Expected: mean_return >= 2000 by 1M steps.
# Usage: bash scripts/hopper_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_locomotion \
    --task               hopper_walk \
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
    --early_stop_min_delta 50.0 \
    --save_gif \
    --seed               0
