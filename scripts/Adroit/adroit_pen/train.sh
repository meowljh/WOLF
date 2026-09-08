#!/usr/bin/env bash
# Train DAPG expert policy — Adroit Pen
#
# BC pretraining on 25 human demos + SAC fine-tuning with demo replay.
# D4RL demo data is auto-downloaded via minari on first run.
# bc_steps=50000: fast BC phase (~30s) to warm up Gaussian policy.
# Expected: success_rate >= 0.50 by 1M steps.
#
# Usage: bash scripts/Adroit/adroit_pen/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task adroit_pen \
    --algo dapg \
    --total_timesteps 1000000 \
    --gradient_steps 1 \
    --warmup_steps 0 \
    --bc_steps 50000 \
    --bc_lr 1e-3 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --early_stop_patience 0 \
    --seed 0
