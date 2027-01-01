"""FFmpeg video frame extraction with Laplacian sharpness scoring.

Walking videos suffer from motion blur; naively sampling every Nth frame
produces blurry multi-view images that wreck COLMAP feature matching.  This
module scores every candidate frame with a discrete Laplacian response

    L = |4*c - up - down - left - right|

and keeps, inside each sliding window of ``window`` frames, only the sharpest
frame.  The result is a temporally even, blur-free image set for SfM.

Usage
-----
    python3 -m pipeline.extract_frames walking.mp4 frames/ --fps 8 --window 4
    python3 -m pipeline.extract_frames walking.mp4 frames/ --gray pgm   # no PIL
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image
    HAS_PIL = True
except Exception:
    HAS_PIL = False

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False

DEFAULT_FPS = 8.0
DEFAULT_WINDOW = 4
DEFAULT_MIN_SIZE = 960


# ---------------------------------------------------------------------------
# Sharpness metrics
# ---------------------------------------------------------------------------


def laplacian_sharpness_from_rgb(width, height, pixels) -> float:
    """Mean absolute discrete Laplacian response over an RGB(A) byte buffer.

    Works on a flat byte array (PIL ``tobytes()`` or PPM payload) and uses a
    pure-Python implementation when numpy is unavailable.
    """
    channels = len(pixels) // max(1, width * height)
    if channels not in (1, 3, 4):
        raise ValueError("Unsupported channel count %d" % channels)
    return _laplacian_mean(width, height, channels, pixels)


def _laplacian_mean(width, height, channels, pixels) -> float:
    if HAS_NUMPY:
        arr = np.frombuffer(bytes(pixels), dtype=np.uint8)
        img = arr.reshape(height, width, channels).astype(np.float32)
        gray = img
        if channels >= 3:
            gray = img[:, :, 0] * 0.299 + img[:, :, 1] * 0.587 + img[:, :, 2] * 0.114
        if width < 3 or height < 3:
            return 0.0
        lap = (
            4.0 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        )
        return float(abs(lap).mean())
    # Pure-Python fallback: operate on a gray scanline list.
    n = width * height
    gray = [0.0] * n
    if channels == 1:
        for i in range(n):
            gray[i] = float(pixels[i])
    else:
        for i in range(n):
            base = i * channels
            gray[i] = (
                0.299 * pixels[base]
                + 0.587 * pixels[base + 1]
                + 0.114 * pixels[base + 2]
            )
    if width < 3 or height < 3:
        return 0.0
    total = 0.0
    count = 0
    for y in range(1, height - 1):
        row = y * width
        up = row - width
        down = row + width
        for x in range(1, width - 1):
            c = gray[row + x]
            lap = 4.0 * c - gray[up + x] - gray[down + x] - gray[row + x - 1] - gray[row + x + 1]
            total += abs(lap)
            count += 1
    return total / count if count else 0.0


def laplacian_sharpness_gray(width, height, gray_rows) -> float:
    """Laplacian sharpness for a pre-computed 2D grayscale nested list."""
    flat = [v for row in gray_rows for v in row]
    return _laplacian_mean(width, height, 1, flat)


def sharpness_scores(frames: Sequence[Tuple[int, int, object]]) -> List[float]:
    """Score (width, height, byte buffer) tuples."""
    return [laplacian_sharpness_from_rgb(w, h, buf) for w, h, buf in frames]


def select_sharpest_indices(scores: Sequence[float], window: int = DEFAULT_WINDOW) -> List[int]:
    """Pick the argmax score inside each non-overlapping window of ``window``.

    Deterministic: ties resolve to the earliest frame.  Always returns at
    least one index when the input is non-empty.
    """
    n = len(scores)
    if n == 0:
        return []
    window = max(1, int(window))
    out = []
    for start in range(0, n, window):
        end = min(start + window, n)
        best = start
        for i in range(start + 1, end):
            if scores[i] > scores[best]:
                best = i
        out.append(best)
    return out


def select_sliding_window(scores, window: int = DEFAULT_WINDOW, stride: Optional[int] = None) -> List[int]:
    """Sliding-window variant: window advances by ``stride`` (default window // 2)."""
    n = len(scores)
    if n == 0:
        return []
    window = max(1, int(window))
    stride = window // 2 if stride is None else max(1, int(stride))
    out = []
    for start in range(0, n, stride):
        end = min(start + window, n)
        best = start
        for i in range(start + 1, end):
            if scores[i] > scores[best]:
                best = i
        if best not in out:
            out.append(best)
        if end >= n:
            break
    return sorted(out)


# ---------------------------------------------------------------------------
# Frame decoding without external image libraries (PPM via ffmpeg)
# ---------------------------------------------------------------------------


def read_ppm(path) -> Tuple[int, int, bytes]:
    """Read a binary P6/P3 PPM file -> (width, height, rgb bytes)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(b"P"):
        raise ValueError("Not a PPM file: %s" % path)
    tok = []
    pos = 0
    while len(tok) < 4:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos] != 10:
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tok.append(data[start:pos])
    magic = tok[0]
    width, height, maxval = int(tok[1]), int(tok[2]), int(tok[3])
    if maxval > 65535 or maxval <= 0:
        raise ValueError("Unsupported PPM maxval: %d" % maxval)
    pos += 1
    payload = data[pos:]
    if magic == b"P6":
        if maxval <= 255:
            need = width * height * 3
            if len(payload) < need:
                raise ValueError("Truncated PPM payload")
            return width, height, payload[:need]
        need16 = width * height * 6
        if len(payload) < need16:
            raise ValueError("Truncated 16-bit PPM payload")
        # P6 16-bit PPM stores big-endian uint16 per channel; high byte is 8-bit value
        return width, height, payload[:need16:2]
    if magic == b"P3":
        vals = payload.split()
        out = bytearray(width * height * 3)
        shift = 8 if maxval > 255 else 0
        for i in range(width * height * 3):
            out[i] = (int(vals[i]) >> shift) & 255
        return width, height, bytes(out)
    raise ValueError("Unsupported PPM magic %r" % magic)


def score_frame_file(path) -> float:
    """Sharpness of an image file: PPM natively, other formats via PIL if present."""
    if path.lower().endswith((".ppm",)):
        w, h, buf = read_ppm(path)
        return laplacian_sharpness_from_rgb(w, h, buf)
    if HAS_PIL:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return laplacian_sharpness_from_rgb(rgb.width, rgb.height, rgb.tobytes())
    raise RuntimeError(
        "Cannot decode %s without PIL; install Pillow or use PPM output" % path
    )


def probe_video_duration(path) -> float:
    """Duration in seconds via ffprobe (0.0 when unavailable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _cleanup_dir(path):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full):
                os.remove(full)


def extract_frames(
    video_path,
    output_dir,
    fps=DEFAULT_FPS,
    window=DEFAULT_WINDOW,
    min_sharpness=0.0,
    scale_width=None,
    keep_all=False,
    ffmpeg_bin="ffmpeg",
):
    """Extract sharp frames from ``video_path`` into ``output_dir``.

    Returns a dict with ``kept`` (file list), ``scores`` and ``all_count``.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    ffmpeg = shutil.which(ffmpeg_bin) or ffmpeg_bin
    os.makedirs(output_dir, exist_ok=True)
    tmp_dir = os.path.join(output_dir, "_ppm_pool")
    os.makedirs(tmp_dir, exist_ok=True)
    _cleanup_dir(tmp_dir)
    vf_parts = ["fps=%s" % float(fps)]
    if scale_width:
        vf_parts.append("scale=%d:-1:flags=lanczos" % int(scale_width))
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", video_path, "-vf", ",".join(vf_parts),
        "-pix_fmt", "rgb24",
        "-vsync", "vfr", os.path.join(tmp_dir, "frame_%06d.ppm"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: %s" % proc.stderr.strip()[:2000])
    pool = sorted(
        f for f in os.listdir(tmp_dir) if f.lower().endswith(".ppm")
    )
    if not pool:
        raise RuntimeError("ffmpeg produced no frames")
    scores = []
    for name in pool:
        scores.append(score_frame_file(os.path.join(tmp_dir, name)))
    if keep_all:
        keep_idx = list(range(len(pool)))
    else:
        keep_idx = select_sharpest_indices(scores, window=window)
    kept = []
    counter = 0
    for i in keep_idx:
        if scores[i] < min_sharpness:
            continue
        counter += 1
        dst = os.path.join(output_dir, "frame_%06d.jpg" % counter)
        convert = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-y", "-i", os.path.join(tmp_dir, pool[i]),
            "-q:v", "2", dst,
        ]
        subprocess.run(convert, check=True, capture_output=True)
        kept.append(dst)
    _cleanup_dir(tmp_dir)
    if os.path.isdir(tmp_dir):
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    return dict(kept=kept, scores=scores, all_count=len(pool))


def build_parser():
    ap = argparse.ArgumentParser(description="Extract sharp video frames for 3DGS SfM")
    ap.add_argument("video", help="input video file")
    ap.add_argument("output_dir", help="output image directory")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS, help="candidate frames per second")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="sliding window size for sharpest-frame pick")
    ap.add_argument("--min-sharpness", type=float, default=0.0, help="discard frames below this Laplacian score")
    ap.add_argument("--scale-width", type=int, default=None, help="resize width before scoring/export")
    ap.add_argument("--keep-all", action="store_true", help="disable sharpness filtering")
    ap.add_argument("--dry-run", action="store_true", help="score only, write no frames")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    res = extract_frames(
        args.video, args.output_dir, fps=args.fps, window=args.window,
        min_sharpness=args.min_sharpness, scale_width=args.scale_width,
        keep_all=args.keep_all or args.dry_run,
    )
    print("frames considered: %d" % res["all_count"])
    print("frames kept:       %d" % len(res["kept"]))
    if res["scores"]:
        print("sharpness min/mean/max: %.3f / %.3f / %.3f" % (
            min(res["scores"]), sum(res["scores"]) / len(res["scores"]), max(res["scores"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
