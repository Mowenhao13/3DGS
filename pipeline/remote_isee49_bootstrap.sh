#!/usr/bin/env bash
# ============================================================================
# Zero-sudo user-space environment bootstrap for the gpu.example GPU server.
#
# Target host : gpu.example
# Work root   : /srv/cg-3dgs-work   (500 GB free, user-owned)
# GPUs        : ONLY 1, 2, 3, 4, 6. GPU 0 and GPU 5 are STRICTLY FORBIDDEN.
#
# The script never calls sudo, never writes outside the work root, and
# creates an isolated Python environment (micromamba when available,
# otherwise python3 -m venv) plus dedicated HF / Torch caches.
#
# Usage:
#   bash pipeline/remote_isee49_bootstrap.sh [--env-name cg3dgs] [--skip-torch]
#   ssh gpu.example "bash -s" < pipeline/remote_isee49_bootstrap.sh
# ============================================================================
set -euo pipefail

WORK_ROOT="/srv/cg-3dgs-work"
ENV_NAME="cg3dgs"
PYTHON_VERSION="3.10"
SKIP_TORCH="0"
SKIP_COLMAP="0"
ALLOWED_GPUS="1 2 3 4 6"

while [ $# -gt 0 ]; do
  case "$1" in
    --env-name)    ENV_NAME="$2"; shift 2 ;;
    --work-root)   WORK_ROOT="$2"; shift 2 ;;
    --python)      PYTHON_VERSION="$2"; shift 2 ;;
    --skip-torch)  SKIP_TORCH="1"; shift ;;
    --skip-colmap) SKIP_COLMAP="1"; shift ;;
    -h|--help)     sed -n "2,18p" "$0"; exit 0 ;;
    *) echo "[bootstrap][ERROR] unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ----------------------------------------------------------------------------
# 0. Safety guards: no sudo, sanctioned work root, GPU whitelist
# ----------------------------------------------------------------------------
if [ "$(id -u)" -eq 0 ]; then
  echo "[bootstrap][ERROR] refusing to run as root; strictly user-space" >&2
  exit 1
fi
case "$WORK_ROOT" in
  /srv/cg-3dgs-work) : ;;
  /srv/cg-3dgs-work/*) : ;;
  *)
    echo "[bootstrap][ERROR] work root must live under /srv/cg-3dgs-work, got: $WORK_ROOT" >&2
    exit 1
    ;;
esac
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  for g in $(echo "$CUDA_VISIBLE_DEVICES" | tr "," " "); do
    case "$g" in
      0|5)
        echo "[bootstrap][ERROR] forbidden GPU $g requested (allowed: 1 2 3 4 6)" >&2
        exit 1
        ;;
    esac
    case " $ALLOWED_GPUS " in
      *" $g "*) : ;;
      *)
        echo "[bootstrap][ERROR] non-whitelisted GPU $g (allowed: 1 2 3 4 6)" >&2
        exit 1
        ;;
    esac
  done
fi
echo "[bootstrap] work root: $WORK_ROOT"
echo "[bootstrap] allowed GPUs: $ALLOWED_GPUS (GPU 0 and GPU 5 strictly forbidden)"

# ----------------------------------------------------------------------------
# 1. Directory layout (create only, never delete)
# ----------------------------------------------------------------------------
mkdir -p "$WORK_ROOT/envs"
mkdir -p "$WORK_ROOT/cache/huggingface"
mkdir -p "$WORK_ROOT/cache/pip"
mkdir -p "$WORK_ROOT/cache/torch"
mkdir -p "$WORK_ROOT/cache/triton"
mkdir -p "$WORK_ROOT/runs" "$WORK_ROOT/logs" "$WORK_ROOT/data" "$WORK_ROOT/third_party"
export HF_HOME="$WORK_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip"
export TORCH_HOME="$WORK_ROOT/cache/torch"
export TRITON_CACHE_DIR="$WORK_ROOT/cache/triton"

# ----------------------------------------------------------------------------
# 2. Toolchain checks: ffmpeg + nvcc (+ optional colmap/glomap)
# ----------------------------------------------------------------------------
if command -v ffmpeg >/dev/null 2>&1; then
  echo "[bootstrap] ffmpeg: $(command -v ffmpeg)"
  ffmpeg -version | head -n 1
else
  echo "[bootstrap][WARN] ffmpeg not found on PATH" >&2
fi
if command -v ffprobe >/dev/null 2>&1; then
  echo "[bootstrap] ffprobe: $(command -v ffprobe)"
else
  echo "[bootstrap][WARN] ffprobe missing; duration probing returns 0" >&2
fi

NVCC_OK="0"
if command -v nvcc >/dev/null 2>&1; then
  NVCC_OK="1"
  echo "[bootstrap] nvcc: $(command -v nvcc)"
  nvcc --version | tail -n 1
else
  for cand in /usr/local/cuda/bin/nvcc /usr/local/cuda-12/bin/nvcc /opt/cuda/bin/nvcc; do
    if [ -x "$cand" ]; then
      NVCC_OK="1"
      echo "[bootstrap] nvcc: $cand"
      PATH="$(dirname "$cand"):$PATH"
      export PATH
      break
    fi
  done
fi
if [ "$NVCC_OK" = "0" ]; then
  echo "[bootstrap][WARN] nvcc not found; gsplat CUDA builds require it" >&2
fi

if [ "$SKIP_COLMAP" = "0" ]; then
  if command -v colmap >/dev/null 2>&1; then
    echo "[bootstrap] colmap: $(command -v colmap)"
  else
    echo "[bootstrap][WARN] colmap not on PATH; run_sfm_colmap.py needs it" >&2
  fi
  if command -v glomap >/dev/null 2>&1; then
    echo "[bootstrap] glomap: $(command -v glomap)"
  else
    echo "[bootstrap][WARN] glomap optional (only for --tool glomap)" >&2
  fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[bootstrap] GPU inventory:"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true
fi

# ----------------------------------------------------------------------------
# 3. Isolated Python environment (micromamba preferred, venv fallback)
# ----------------------------------------------------------------------------
ENV_PREFIX="$WORK_ROOT/envs/$ENV_NAME"
MICROMAMBA_BIN="$(command -v micromamba || true)"
if [ -z "$MICROMAMBA_BIN" ]; then
  if [ -x "$HOME/.local/bin/micromamba" ]; then
    MICROMAMBA_BIN="$HOME/.local/bin/micromamba"
  fi
fi

if [ -x "$ENV_PREFIX/bin/python" ]; then
  echo "[bootstrap] environment already exists: $ENV_PREFIX (reusing)"
elif [ -n "$MICROMAMBA_BIN" ]; then
  echo "[bootstrap] creating micromamba env at $ENV_PREFIX (python $PYTHON_VERSION)"
  "$MICROMAMBA_BIN" create -y -p "$ENV_PREFIX" -c conda-forge python="$PYTHON_VERSION" pip setuptools wheel ninja
else
  echo "[bootstrap] micromamba unavailable; falling back to python3 -m venv"
  python3 -m venv "$ENV_PREFIX"
fi

PY="$ENV_PREFIX/bin/python"
if [ ! -x "$PY" ]; then
  echo "[bootstrap][ERROR] python interpreter missing at $PY" >&2
  exit 1
fi
"$PY" -m pip install --no-input --upgrade pip setuptools wheel

# ----------------------------------------------------------------------------
# 4. Python packages (isolated inside the env, no sudo)
# ----------------------------------------------------------------------------
echo "[bootstrap] installing core scientific stack"
"$PY" -m pip install --no-input --no-cache-dir numpy scipy pillow tqdm pyyaml requests

if [ "$SKIP_TORCH" = "0" ]; then
  echo "[bootstrap] installing PyTorch CUDA 12.1 wheels"
  "$PY" -m pip install --no-input --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121 || "$PY" -m pip install --no-input --no-cache-dir torch torchvision
  echo "[bootstrap] installing gsplat CUDA rasterizer"
  "$PY" -m pip install --no-input --no-cache-dir git+https://github.com/nerfstudio-project/gsplat.git || "$PY" -m pip install --no-input --no-cache-dir gsplat || echo "[bootstrap][WARN] gsplat install failed; nerfstudio backend remains available" >&2
fi

echo "[bootstrap] installing nerfstudio (splatfacto backend)"
"$PY" -m pip install --no-input --no-cache-dir nerfstudio || echo "[bootstrap][WARN] nerfstudio install failed" >&2

echo "[bootstrap] installing SfM + mesh packages"
if [ "$SKIP_COLMAP" = "0" ]; then
  "$PY" -m pip install --no-input --no-cache-dir pycolmap || echo "[bootstrap][WARN] pycolmap install failed" >&2
fi
"$PY" -m pip install --no-input --no-cache-dir open3d || echo "[bootstrap][WARN] open3d install failed; heightfield meshing fallback will be used" >&2
"$PY" -m pip install --no-input --no-cache-dir trimesh networkx || echo "[bootstrap][WARN] trimesh install failed; pipeline/ply_io.py OBJ IO still works" >&2
"$PY" -m pip install --no-input --no-cache-dir opencv-python-headless imageio imageio-ffmpeg || echo "[bootstrap][WARN] optional image stack install failed" >&2

# ----------------------------------------------------------------------------
# 5. Verify imports and the GPU whitelist inside the environment
# ----------------------------------------------------------------------------
echo "[bootstrap] verifying Python imports"
"$PY" - <<'PYVERIFY'
import importlib
mods = ["numpy", "scipy", "PIL", "torch", "gsplat", "nerfstudio", "pycolmap", "open3d", "trimesh"]
ok, missing = [], []
for m in mods:
    try:
        importlib.import_module(m)
        ok.append(m)
    except Exception as exc:
        missing.append((m, type(exc).__name__))
print("[bootstrap] imports OK:", ", ".join(ok))
if missing:
    print("[bootstrap] imports missing:", ", ".join("%s(%s)" % t for t in missing))
try:
    import torch
    if torch.cuda.is_available():
        print("[bootstrap] CUDA visible device count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print("[bootstrap]   cuda:%d %s (%d MB)" % (i, torch.cuda.get_device_name(i), props.total_memory // 1048576))
    else:
        print("[bootstrap] CUDA not visible inside this env")
except Exception as exc:
    print("[bootstrap] torch CUDA probe failed:", exc)
PYVERIFY

echo "[bootstrap] verifying GPU whitelist via pipeline/gpu_guard.py"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
"$PY" - "$REPO_ROOT" <<'PYGPU'
import sys
sys.path.insert(0, sys.argv[1])
from pipeline import gpu_guard
for bad in (0, 5):
    try:
        gpu_guard.validate_gpus([bad])
    except RuntimeError:
        print("[bootstrap] GPU %d correctly rejected" % bad)
    else:
        raise SystemExit("GPU whitelist FAILED: GPU %d was accepted" % bad)
print("[bootstrap] allowed GPUs:", sorted(gpu_guard.ALLOWED_GPUS))
print("[bootstrap] freest GPU right now:", gpu_guard.pick_frees_gpu())
PYGPU

# ----------------------------------------------------------------------------
# 6. Summary + activation hints
# ----------------------------------------------------------------------------
echo ""
echo "============================================================================"
echo "  cg-3dgs bootstrap complete"
echo "  work root   : $WORK_ROOT"
echo "  env prefix  : $ENV_PREFIX"
echo "  caches      : HF_HOME=$HF_HOME TORCH_HOME=$TORCH_HOME"
echo "  activate    : export PATH=$ENV_PREFIX/bin:\$PATH"
echo "  GPU rule    : allowed $ALLOWED_GPUS, GPU 0 and GPU 5 strictly forbidden"
echo "============================================================================"
echo "[bootstrap] done"
