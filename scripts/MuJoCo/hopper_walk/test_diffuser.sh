#!/usr/bin/env bash
# Disruption sweep — Hopper, all guidance conditions.
#
# Runs four conditions in sequence and saves results to separate subdirs:
#   w0.00/  — unguided baseline  (no guidance, no correction)
#   w0.30/  — PID guidance only  (manifold-aware denoising-time PID)
#   w0.30_zproj/ — prior projection (z_t projected onto learned obs manifold)
#   w0.30_lora/  — LoRA obs normalizer (online adaptation)
#
# Usage:
#   bash scripts/MuJoCo/hopper_walk/test_diffuser.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

PYTHON="D:/miniconda3/envs/wolf/python.exe"
ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
CKPT="$ARTIFACT_ROOT/MuJoCo/hopper_walk/diffuser/ddpm/best.pt"
SWEEP="src/configs/disruption_sweeps/hopper_walk.yaml"
COMMON=(
    --task                hopper_walk
    --variant             ddpm
    --checkpoint          "$CKPT"
    --sweep_yaml          "$SWEEP"
    --episodes            20
    --num_inference_steps 50
    --k_exec              16
    --warm_start_tau      300
    --save_gif
    --rich_gif
)

# ── 1. Unguided baseline (w=0) ───────────────────────────────────────────────
echo "=== [1/4] Unguided baseline (w=0.00) ==="
"$PYTHON" -m src.diffuser.test_diffuser \
    "${COMMON[@]}" \
    --guidance_w 0.0

# ── 2. PID guidance (w=0.30) ────────────────────────────────────────────────
echo "=== [2/4] PID guidance (w=0.30) ==="
"$PYTHON" -m src.diffuser.test_diffuser \
    "${COMMON[@]}" \
    --guidance_w  0.30 \
    --pid_kp      1.0

# ── 3. Prior projection / z_proj (w=0.30 + z_proj) ─────────────────────────
# z_t is projected toward the diffuser's learned observation manifold at each
# denoising step (see guided_sampler._project_obs_step).
# Only active in the second half of denoising (z_proj_tau_max = T//2 = 500).
echo "=== [3/4] Prior projection (w=0.30 + z_proj) ==="
"$PYTHON" -m src.diffuser.test_diffuser \
    "${COMMON[@]}" \
    --guidance_w        0.30 \
    --pid_kp            1.0 \
    --z_proj_steps      3 \
    --z_proj_lr         0.01 \
    --z_proj_lam        0.1 \
    --z_proj_interval   1 \
    --z_proj_tau_max    500

# ── 4. LoRA obs normalizer (w=0.30 + lora) ──────────────────────────────────
# Online LoRA adapter updates A,B when diffuser uncertainty exceeds threshold.
echo "=== [4/4] LoRA normalizer (w=0.30 + lora) ==="
"$PYTHON" -m src.diffuser.test_diffuser \
    "${COMMON[@]}" \
    --guidance_w                  0.30 \
    --pid_kp                      1.0 \
    --correction_method           lora \
    --lora_rank                   8 \
    --lora_uncertainty_threshold  0.3 \
    --lora_adapt_every            10 \
    --lora_lambda_id              0.1 \
    --lora_lr                     1e-3 \
    --lora_adapt_steps            5 \
    --lora_buffer_size            32 \
    --lora_uncertainty_tau        250 \
    --lora_uncertainty_samples    5

echo "=== All conditions done. ==="
echo "Results under: $ARTIFACT_ROOT/hopper_walk/evaluation/ddpm/"
