#!/usr/bin/env bash
# Train SAC+HER expert policy — FetchReach
#
# Easiest Fetch task: 3-DoF end-effector positioning only.
# Converges fast (~200K steps); 500K is conservative.
# gradient_steps=1 sufficient — dense enough reward signal.
#
# Expected: success_rate >= 0.95 by 300K steps.
#
# Usage: bash scripts/fetch_reach/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -m src.expert_policy.train_sac_her \
    --task fetch_reach \
    --policy_type gaussian \
    --total_timesteps 500000 \
    --gradient_steps 1 \
    --warmup_steps 2000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 100000 \
    --save_gif \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.02 \
    --seed 0
