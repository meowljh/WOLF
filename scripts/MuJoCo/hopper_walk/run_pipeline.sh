#!/usr/bin/env bash
# Hopper full pipeline: wait for dataset → train → test w=0 → test w=0.3
# Run from repo root:  bash scripts/hopper_walk/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

# Use wolf conda env Python (full path for non-interactive Bash sessions)
PYTHON="D:/miniconda3/envs/wolf/python.exe"

ARTIFACT_ROOT=${WOLF_ARTIFACT_ROOT:-./artifacts}
LOG_FILE="$ARTIFACT_ROOT/MuJoCo/hopper_walk/pipeline.log"
H5="$ARTIFACT_ROOT/MuJoCo/hopper_walk/dataset/diffuser_train.h5"
GIF_DIR="$ARTIFACT_ROOT/MuJoCo/hopper_walk/dataset/viz_gifs"
CKPT="$ARTIFACT_ROOT/MuJoCo/hopper_walk/diffuser/ddpm/best.pt"
W0_CSV="$ARTIFACT_ROOT/MuJoCo/hopper_walk/evaluation/ddpm/w0.00/disruption_results.csv"
W3_CSV="$ARTIFACT_ROOT/MuJoCo/hopper_walk/evaluation/ddpm/w0.30/disruption_results.csv"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"; }
log "=== Hopper pipeline started ==="

# ── Phase 1: Wait for dataset ────────────────────────────────────────────────
log "PHASE_DATASET: waiting for collect.sh to finish..."
while true; do
    n_gifs=0
    [ -d "$GIF_DIR" ] && n_gifs=$(ls "$GIF_DIR"/*.gif 2>/dev/null | wc -l || echo 0)
    h5_ok=0
    "$PYTHON" -c "import h5py; f=h5py.File('$H5','r'); f.close()" 2>/dev/null && h5_ok=1 || true
    if [ "$n_gifs" -ge 10 ] && [ "$h5_ok" -eq 1 ]; then
        steps=$("$PYTHON" -c "import h5py; f=h5py.File('$H5','r'); print(f['actions'].shape[0]); f.close()" 2>/dev/null || echo "?")
        log "PHASE_DATASET_DONE: ${n_gifs} GIFs, ${steps} steps in HDF5"
        break
    fi
    log "still collecting... gifs=${n_gifs} h5_ok=${h5_ok}"
    sleep 60
done

# ── Phase 2: Training ────────────────────────────────────────────────────────
if [ -f "$CKPT" ]; then
    log "PHASE_TRAIN_SKIP: best.pt already exists, skipping"
else
    log "PHASE_TRAIN_START"
    "$PYTHON" -m src.diffuser.train_diffuser \
        --dataset          "$ARTIFACT_ROOT/MuJoCo/hopper_walk/dataset/diffuser_train.h5" \
        --task             hopper_walk \
        --variant          ddpm \
        --config           src/configs/diffuser/default.yaml \
        --horizon          32 \
        --num_epochs       100 \
        --save_freq        10 \
        --eval_freq        10 \
        --eval_episodes    10 \
        --eval_ddpm_steps  50 \
        --eval_k_exec      8 \
        --max_windows_per_epoch 500000 \
        --delta_q 2>&1 | tee -a "$LOG_FILE"
    log "PHASE_TRAIN_DONE"
fi

# ── Phase 3: Test w=0.0 (unguided) ──────────────────────────────────────────
if [ -f "$W0_CSV" ]; then
    log "PHASE_TEST_W0_SKIP: results already exist"
else
    log "PHASE_TEST_W0_START"
    "$PYTHON" -m src.diffuser.test_diffuser \
        --task                hopper_walk \
        --variant             ddpm \
        --checkpoint          "$ARTIFACT_ROOT/MuJoCo/hopper_walk/diffuser/ddpm/best.pt" \
        --sweep_yaml          src/configs/disruption_sweeps/hopper_walk.yaml \
        --guidance_w          0.0 \
        --episodes            20 \
        --warm_start_tau      0 \
        --num_inference_steps 50 \
        --k_exec              8 \
        --save_gif \
        --rich_gif 2>&1 | tee -a "$LOG_FILE"
    log "PHASE_TEST_W0_DONE"
fi

# ── Phase 4: Test w=0.3 (guided) ────────────────────────────────────────────
if [ -f "$W3_CSV" ]; then
    log "PHASE_TEST_W3_SKIP: results already exist"
else
    log "PHASE_TEST_W3_START"
    "$PYTHON" -m src.diffuser.test_diffuser \
        --task                hopper_walk \
        --variant             ddpm \
        --checkpoint          "$ARTIFACT_ROOT/MuJoCo/hopper_walk/diffuser/ddpm/best.pt" \
        --sweep_yaml          src/configs/disruption_sweeps/hopper_walk.yaml \
        --guidance_w          0.3 \
        --episodes            20 \
        --warm_start_tau      0 \
        --num_inference_steps 50 \
        --k_exec              8 \
        --save_gif \
        --rich_gif 2>&1 | tee -a "$LOG_FILE"
    log "PHASE_TEST_W3_DONE"
fi

log "PIPELINE_DONE"
