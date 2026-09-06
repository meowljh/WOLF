#!/usr/bin/env bash
# Train SAC expert policy — Walker2d
#
# Bipedal locomotion; harder than Hopper but easier than Ant.
# Typically converges 1–2M steps.
#
# Expected: mean_return >= 3000 by 2M steps.
# Usage: bash scripts/walker_walk/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_locomotion \
    --task               walker_walk \
    --policy_type        gaussian \
    --total_timesteps    5000000 \
    --buffer_size        1000000 \
    --batch_size         256 \
    --warmup_steps       10000 \
    --gradient_steps     1 \
    --eval_freq          10000 \
    --eval_episodes      10 \
    --save_freq          200000 \
    --early_stop_patience  20 \
    --early_stop_min_delta 50.0 \
    --early_stop_burnin_steps 300000 \
    --save_gif \
    --seed               0
