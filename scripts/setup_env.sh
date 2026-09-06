#!/usr/bin/env bash
# Create and configure the 'wolf' conda environment for the WOLF project.
#
# Verified setup:
#   Python 3.10.21  |  torch 2.6.0+cu124  |  CUDA driver 13.0
#   gymnasium 1.3.0  |  gymnasium-robotics 1.4.2  |  mujoco 3.12.0
#
# Background — why not the existing 'diffuser' env (Python 3.8):
#   - gymnasium >= 1.0  requires Python 3.9+
#   - torch >= 2.1      dropped Python 3.8 support
#   - mujoco >= 3.0     requires Python 3.9+
#
# Usage (Git Bash from D:/WOLF/):
#   bash scripts/setup_env.sh
#
# Then:
#   conda activate wolf
set -euo pipefail

CONDA_ROOT="/d/miniconda3"
ENV_NAME="wolf"
PYTHON_VERSION="3.10"
WOLF_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

source "$CONDA_ROOT/etc/profile.d/conda.sh"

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
# [2/5] PyTorch (cu124 wheels — backward-compatible with CUDA 13.0 driver)
# ---------------------------------------------------------------------------
echo "=== [2/5] PyTorch 2.6.0+cu124 ==="
pip install "torch==2.6.0+cu124" \
    --index-url https://download.pytorch.org/whl/cu124

python -c "
import torch
print(f'  torch {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}  toolkit: {torch.version.cuda}')
"

# ---------------------------------------------------------------------------
# [3/5] Environments — install in dependency order, gymnasium LAST
#        (some packages require gymnasium<1.0; installing it last avoids downgrade)
# ---------------------------------------------------------------------------
echo "=== [3/5] MuJoCo / Gymnasium ==="
pip install "mujoco==3.12.0"
pip install "pettingzoo==1.27.0" "gymnasium-robotics==1.4.2"
pip install "gymnasium==1.3.0" --upgrade   # must come after any package that pins <1.0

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
# [5/5] Robust-Gymnasium (editable, --no-deps — evaluation env only)
#   DO NOT run pip install -r Robust-Gymnasium/requirements.txt
#   (pulls in robosuite / jax / pybullet / pygame which fail on Windows)
# ---------------------------------------------------------------------------
echo "=== [5/5] Robust-Gymnasium ==="
cd "$WOLF_ROOT"
if [ -d "Robust-Gymnasium" ]; then
    PYTHONUTF8=1 pip install -e ./Robust-Gymnasium --no-deps
    python -c "import robust_gymnasium; print(f'  robust_gymnasium {robust_gymnasium.__version__}')"
else
    cat <<'MSG'
    SKIP: Robust-Gymnasium/ not found. Required only for evaluation.
    Clone and install:
      cd D:/WOLF
      git clone https://github.com/SafeRL-Lab/Robust-Gymnasium
      conda activate wolf
      PYTHONUTF8=1 pip install -e ./Robust-Gymnasium --no-deps
MSG
fi

# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
echo ""
echo "=== Smoke test ==="
PYTHONUTF8=1 python - <<'PYEOF'
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, 'D:/WOLF')

checks = [
    ('torch',              lambda: __import__('torch').__version__),
    ('numpy',              lambda: __import__('numpy').__version__),
    ('gymnasium',          lambda: __import__('gymnasium').__version__),
    ('gymnasium_robotics', lambda: __import__('gymnasium_robotics').__version__),
    ('mujoco',             lambda: __import__('mujoco').__version__),
    ('h5py',               lambda: __import__('h5py').__version__),
    ('imageio',            lambda: __import__('imageio').__version__),
    ('robust_gymnasium',   lambda: __import__('robust_gymnasium').__version__),
    ('src.envs.task_specs',          lambda: 'ok'),
    ('src.expert_policy.sac.agent',  lambda: 'ok'),
    ('src.data_collection.writer',   lambda: 'ok'),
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
    env = gym.make('FetchReach-v4')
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
echo "  conda activate wolf && cd D:/WOLF"
echo "  python -m src.expert_policy.train_sac_her \\"
echo "         --task fetch_reach --total_timesteps 1000 --warmup_steps 100"
echo "================================================================"
