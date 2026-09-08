#!/usr/bin/env bash
# Train DAPG expert policy — Adroit Relocate
#
# BC pretraining on 25 human demos + SAC fine-tuning with demo replay.
# D4RL demo data is auto-downloaded via minari on first run.
# Expected: success_rate >= 0.30 by 2M steps (hardest Adroit task).
#
# Usage: bash scripts/Adroit/adroit_relocate/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_expert \
    --task adroit_relocate \
    --algo dapg \
    --total_timesteps 2000000 \
    --gradient_steps 1 \
    --warmup_steps 0 \
    --bc_steps 50000 \
    --bc_lr 1e-3 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 250000 \
    --early_stop_patience 0 \
    --seed 0
