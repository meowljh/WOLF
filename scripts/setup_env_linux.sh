#!/usr/bin/env bash
# Set up the 'wolf' conda environment on a Linux AI platform (GPU server).
#
# Verified target:
#   Python 3.10  |  torch 2.6.0+cu124  |  CUDA 12.4  |  Ubuntu 20.04/22.04
#
# Prerequisites (run once as root / via platform setup):
#   sudo apt-get update && sudo apt-get install -y \
#       libegl1 libgl1-mesa-dev libosmesa6-dev \
#       libgles2-mesa-dev libglfw3 libglfw3-dev
#
# Usage (from repo root):
#   bash scripts/setup_env_linux.sh
#
# Optional: override CUDA wheel version
#   TORCH_CUDA_TAG=cu118 bash scripts/setup_env_linux.sh
#
# After setup, activate and configure:
#   conda activate wolf
#   source scripts/aiplatform.env.example   # or copy and fill in your NAS path
set -euo pipefail

WOLF_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="wolf"
PYTHON_VERSION="3.10"
TORCH_CUDA_TAG="${TORCH_CUDA_TAG:-cu124}"
TORCH_VERSION="2.6.0"

# ---------------------------------------------------------------------------
# Locate conda
# ---------------------------------------------------------------------------
_find_conda() {
    for candidate in \
        "$HOME/miniconda3" \
        "$HOME/anaconda3" \
        "/opt/conda" \
        "/opt/miniconda3" \
        "/opt/anaconda3" \
        "/usr/local/conda"
    do
        if [ -f "$candidate/etc/profile.d/conda.sh" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if CONDA_ROOT=$(_find_conda); then
    echo "  conda root: $CONDA_ROOT"
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
elif command -v conda &>/dev/null; then
    CONDA_ROOT="$(conda info --base)"
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found. Install Miniconda first:" >&2
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" >&2
    echo "  bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3" >&2
    echo "  source ~/miniconda3/etc/profile.d/conda.sh" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# [1/5] Create env
# ---------------------------------------------------------------------------
echo "=== [1/5] conda env '$ENV_NAME' (Python $PYTHON_VERSION) ==="
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "    Already exists — skipping. To recreate: conda env remove -n $ENV_NAME"
else
    conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
fi
conda activate "$ENV_NAME"
echo "    $(python --version)"

# ---------------------------------------------------------------------------
# [2/5] PyTorch (cu124 wheels — adjust TORCH_CUDA_TAG for your cluster's CUDA)
# ---------------------------------------------------------------------------
echo "=== [2/5] PyTorch ${TORCH_VERSION}+${TORCH_CUDA_TAG} ==="
pip install "torch==${TORCH_VERSION}+${TORCH_CUDA_TAG}" \
    --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}"

python -c "
import torch
print(f'  torch {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}  toolkit: {torch.version.cuda}')
"

# ---------------------------------------------------------------------------
# [3/5] Environments — gymnasium LAST (some packages pin gymnasium<1.0)
# ---------------------------------------------------------------------------
echo "=== [3/5] MuJoCo / Gymnasium ==="
pip install "mujoco==3.12.0"
pip install "pettingzoo==1.27.0" "gymnasium-robotics==1.4.2"
pip install "gymnasium==1.3.0" --upgrade

python -c "
import mujoco, gymnasium, gymnasium_robotics
print(f'  mujoco {mujoco.__version__}  gymnasium {gymnasium.__version__}  gymnasium-robotics {gymnasium_robotics.__version__}')
"

# ---------------------------------------------------------------------------
# [4/5] Remaining dependencies
# ---------------------------------------------------------------------------
echo "=== [4/5] Remaining dependencies ==="
pip install \
    "numpy==1.26.4" \
    "h5py==3.11.0" \
    "imageio==2.35.1" "imageio[ffmpeg]" \
    "pillow==10.4.0" \
    "pyyaml==6.0.2" \
    "absl-py==2.1.0" \
    "cloudpickle==3.1.0" \
    "glfw==2.8.0" \
    "PyOpenGL==3.1.7" \
    "openai==3.6.0" \
    "packaging" \
    "typing_extensions"

# ---------------------------------------------------------------------------
# [5/5] Robust-Gymnasium (editable, --no-deps)
# ---------------------------------------------------------------------------
echo "=== [5/5] Robust-Gymnasium ==="
cd "$WOLF_ROOT"
if [ -d "Robust-Gymnasium" ]; then
    pip install -e ./Robust-Gymnasium --no-deps
    python -c "import robust_gymnasium; print(f'  robust_gymnasium {robust_gymnasium.__version__}')"
else
    echo "SKIP: Robust-Gymnasium/ not found."
    echo "  If it was added as a submodule, run: git submodule update --init"
    exit 1
fi

# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
echo ""
echo "=== Smoke test ==="
MUJOCO_GL="${MUJOCO_GL:-egl}" PYTHONPATH="$WOLF_ROOT" python - <<'PYEOF'
import sys, warnings, os
warnings.filterwarnings('ignore')

wolf_root = os.environ.get("PYTHONPATH", "").split(":")[0]
print(f"  WOLF_ROOT:          {wolf_root}")
print(f"  MUJOCO_GL:          {os.environ.get('MUJOCO_GL', 'not set')}")
print(f"  WOLF_ARTIFACT_ROOT: {os.environ.get('WOLF_ARTIFACT_ROOT', './artifacts (default)')}")

checks = [
    ('torch',              lambda: __import__('torch').__version__),
    ('numpy',              lambda: __import__('numpy').__version__),
    ('gymnasium',          lambda: __import__('gymnasium').__version__),
    ('gymnasium_robotics', lambda: __import__('gymnasium_robotics').__version__),
    ('mujoco',             lambda: __import__('mujoco').__version__),
    ('h5py',               lambda: __import__('h5py').__version__),
    ('imageio',            lambda: __import__('imageio').__version__),
    ('robust_gymnasium',   lambda: __import__('robust_gymnasium').__version__),
    ('src.envs.task_specs',         lambda: 'ok'),
    ('src.expert_policy.sac.agent', lambda: 'ok'),
    ('src.data_collection.writer',  lambda: 'ok'),
]
ok = True
for name, fn in checks:
    try:
        v = fn()
        print(f'  [OK  ]  {name:<40} {v}')
    except Exception as e:
        print(f'  [FAIL]  {name:<40} {e}', file=sys.stderr)
        ok = False

import torch
print(f'\n  CUDA: {torch.cuda.is_available()}', end='')
if torch.cuda.is_available():
    print(f'  |  {torch.cuda.get_device_name(0)}', end='')
print()

try:
    import gymnasium as gym, gymnasium_robotics
    gym.register_envs(gymnasium_robotics)
    env = gym.make('FetchReach-v4', render_mode=None)
    obs, _ = env.reset()
    env.close()
    print('  [OK  ]  FetchReach-v4 instantiation')
except Exception as e:
    print(f'  [FAIL]  FetchReach-v4: {e}', file=sys.stderr)
    ok = False

sys.exit(0 if ok else 1)
PYEOF

echo ""
echo "================================================================"
echo "  Next: source scripts/aiplatform.env.example  (edit NAS path)"
echo "  conda activate wolf"
echo "  cd $WOLF_ROOT"
echo "  bash scripts/fetch_reach/train.sh"
echo "================================================================"
