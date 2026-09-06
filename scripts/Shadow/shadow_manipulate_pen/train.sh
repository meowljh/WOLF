#!/usr/bin/env bash
# Train SAC+HER expert policy — Shadow Hand ManipulatePen (Rotate)
# Hardest Shadow Hand task: pen is thin, contacts are unstable
# Usage: bash scripts/shadow_manipulate_pen/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task shadow_manipulate_pen \
    --policy_type gmm \
    --total_timesteps 5000000 \
    --gradient_steps 20 \
    --warmup_steps 10000 \
    --eval_freq 20000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --seed 0
