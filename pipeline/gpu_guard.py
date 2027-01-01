"""Strict GPU whitelist enforcement for the gpu.example reconstruction server.

Hard rules (SPEC.md section 2):
* Only GPUs in ``{1, 2, 3, 4, 6}`` may ever be used.
* GPU ``0`` and GPU ``5`` are strictly forbidden; requesting either one raises
  :class:`RuntimeError` immediately, before any CUDA context is created.
* All remote environments and data live under ``/srv/cg-3dgs-work``.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

ALLOWED_GPUS = frozenset((1, 2, 3, 4, 6))
FORBIDDEN_GPUS = frozenset((0, 5))
REMOTE_WORK_ROOT = "/srv/cg-3dgs-work"
DEFAULT_gpu_env_vars = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


def _as_int_list(value) -> List[int]:
    if value is None:
        return []
    if isinstance(value, (int,)):
        return [int(value)]
    out: List[int] = []
    if isinstance(value, str):
        parts = [p for p in re.split(r"[,\s]+", value.strip()) if p]
        for p in parts:
            if p.lower() in ("all", "none", "void", "null"):
                continue
            try:
                out.append(int(p))
            except ValueError:
                raise RuntimeError("Invalid GPU id in %r" % (value,))
        return out
    for v in value:
        out.extend(_as_int_list(v))
    return out


def validate_gpus(gpus) -> List[int]:
    """Validate a GPU id list; raises RuntimeError for GPU 0 or GPU 5."""
    ids = _as_int_list(gpus)
    if not ids:
        raise RuntimeError("No GPU ids provided; expected at least one of %s" % (sorted(ALLOWED_GPUS),))
    for g in ids:
        if g in FORBIDDEN_GPUS:
            raise RuntimeError(
                "GPU %d is STRICTLY FORBIDDEN on this server (allowed: %s)." % (g, sorted(ALLOWED_GPUS))
            )
        if g not in ALLOWED_GPUS:
            raise RuntimeError(
                "GPU %d is not in the whitelist %s" % (g, sorted(ALLOWED_GPUS))
            )
    # de-duplicate while preserving order
    seen = set()
    out = []
    for g in ids:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def _query_nvidia_smi() -> List[Dict[str, str]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        rows.append(
            dict(
                index=int(parts[0]),
                name=parts[1],
                mem_total=float(parts[2]),
                mem_used=float(parts[3]),
                util=float(parts[4]),
            )
        )
    return rows


def query_gpu_status() -> List[Dict[str, float]]:
    """Return per-GPU status dicts from nvidia-smi (empty list when unavailable)."""
    rows = _query_nvidia_smi()
    out = []
    for r in rows:
        total = max(r["mem_total"], 1.0)
        out.append(
            dict(
                index=r["index"],
                mem_total=r["mem_total"],
                mem_used=r["mem_used"],
                mem_free=max(0.0, r["mem_total"] - r["mem_used"]),
                util=r["util"],
                name=r["name"],
            )
        )
    return out


def pick_frees_gpu(gpus=None, min_free_mb=2000.0, nvidia_smi_rows=None) -> int:
    """Pick the freest allowed GPU.

    Parameters
    ----------
    gpus: optional explicit whitelist subset (validated first).
    min_free_mb: required free memory; ignored for explicit choices.
    nvidia_smi_rows: pre-fetched status rows (used by unit tests / offline mode).
    """
    candidates = validate_gpus(gpus if gpus is not None else sorted(ALLOWED_GPUS))
    rows = nvidia_smi_rows if nvidia_smi_rows is not None else query_gpu_status()
    by_index = dict([(int(r["index"]), r) for r in rows])
    scored = []
    for g in candidates:
        r = by_index.get(g)
        if r is None:
            # GPU absent from nvidia-smi output: rank last, never preferred.
            scored.append((-1.0, g))
        else:
            scored.append((float(r.get("mem_free", 0.0)), g))
    # Highest free memory first, tie-break on lower index for determinism.
    best = sorted(scored, key=lambda t: (-t[0], t[1]))[0][1]
    return int(best)


def apply_gpu_visibility(gpus, env=None) -> Dict[str, str]:
    """Return a copy of ``env`` (or os.environ) with CUDA_VISIBLE_DEVICES set."""
    ids = validate_gpus(gpus)
    target = dict(env if env is not None else os.environ)
    target["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in ids)
    target.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    target.pop("NVIDIA_VISIBLE_DEVICES", None)
    return target


def gpu_env_for_training(gpu_id: Optional[int] = None, min_free_mb: float = 2000.0) -> Tuple[int, Dict[str, str]]:
    """Resolve (gpu_id, env) with strict whitelist enforcement."""
    if gpu_id is None:
        gpu_id = pick_frees_gpu(min_free_mb=min_free_mb)
    else:
        gpu_id = validate_gpus([gpu_id])[0]
    return int(gpu_id), apply_gpu_visibility([gpu_id])


def require_remote_workdir(path: str) -> str:
    """Ensure a remote path is inside the sanctioned /srv/cg-3dgs-work root."""
    norm = os.path.normpath(path)
    root = REMOTE_WORK_ROOT.rstrip("/")
    if norm != root and not norm.startswith(root + os.sep):
        raise RuntimeError(
            "Remote path %s is outside the sanctioned root %s" % (path, root)
        )
    return norm


def current_visible_gpus(env=None) -> List[int]:
    """GPU ids visible in the current process environment (validates them too)."""
    src = env if env is not None else os.environ
    ids = _as_int_list(src.get("CUDA_VISIBLE_DEVICES"))
    return validate_gpus(ids) if ids else []
