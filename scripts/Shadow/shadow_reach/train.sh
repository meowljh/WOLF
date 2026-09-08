#!/usr/bin/env bash
# Train SAC expert policy — Shadow HandReach (dense reward, no HER)
#
# DDPG+HER+sparse failed: HandReach 2mm threshold means random exploration never
# succeeds, so HER never accumulates meaningful relabeled transitions.
# Fix: dense reward (reward = -finger_tip_distance per step) gives a shaped signal
# every step, making SAC converge without needing HER relabeling.
# Expected: success_rate >= 0.80 by 500K–1M steps.
#
# Usage: bash scripts/Shadow/shadow_reach/train.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

python -u -m src.expert_policy.train_expert \
    --task shadow_reach \
    --algo sac \
    --reward_type dense \
    --total_timesteps 1000000 \
    --gradient_steps 2 \
    --warmup_steps 5000 \
    --eval_freq 10000 \
    --eval_episodes 20 \
    --save_freq 200000 \
    --save_gif \
    --gif_save_freq 100000 \
    --gif_n_seeds 3 \
    --early_stop_patience 5 \
    --early_stop_min_success_rate 0.80 \
    --seed 0
