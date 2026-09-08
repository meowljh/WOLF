#!/usr/bin/env bash
# Train TQC+dense expert policy — Shadow Hand ManipulateEgg (RotateXYZ)
#
# Same rationale as ManipulateBlock: sparse+HER fails because 0% random success.
# TQC+dense: shaped reward = -rotation_distance per step.
# Egg (spherical, unstable) is harder than Block — expect longer convergence.
#
# Env: HandManipulateEggRotateDense-v1 (dense reward by env default)
# Expected: success_rate >= 0.20 by 5M steps.
#
# Usage: bash scripts/Shadow/shadow_manipulate_egg/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task shadow_manipulate_egg \
    --algo tqc \
    --reward_type dense \
    --total_timesteps 5000000 \
    --gradient_steps 2 \
    --warmup_steps 10000 \
    --eval_freq 20000 \
    --eval_episodes 20 \
    --save_freq 500000 \
    --early_stop_patience 0 \
    --seed 0
