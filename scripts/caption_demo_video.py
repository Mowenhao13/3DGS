#!/usr/bin/env python3
"""Burn the nine 1080p demo chapters without changing the source frame rate."""

import argparse
import os
from pathlib import Path
import subprocess

CHAPTERS = (
    (0, "F1    Courtyard   /   View-dependent spherical harmonics"),
    (6, "Cubic Bezier camera rail   /   Ray-ellipsoid picking"),
    (14, "F2    Gaussian covariance ellipsoids"),
    (19, "F3    Depth order   /   GPU bitonic sort"),
    (24, "F4    Diffuse SH0   /   View-dependent SH1"),
    (29, "F5    Proxy collider   /   Ground and obstacle footprints"),
    (34, "F6    Toon shading   /   Quantized luminance"),
    (38, "F1    Blinn-Phong spheres   /   Bounce and contact shadows"),
    (44, "Indoor workspace   /   Scale dissolve and camera glide"),
)


def build_filtergraph(fontfile=None):
    # Draw the plate only once. Each text layer owns its first frame.
    filters = ["drawbox=x=72:y=922:w=1776:h=94:color=0x0D0F14@0.76:t=fill",
               "drawbox=x=72:y=922:w=6:h=94:color=0x54DECE:t=fill"]
    font = ""
    if fontfile:
        path = Path(fontfile).as_posix().replace("\\", "/").replace(":", r"\:")
        font = f"fontfile='{path}':"
    for index, (start, title) in enumerate(CHAPTERS):
        enable = f"gte(t,{start:.1f})"
        if index + 1 < len(CHAPTERS):
            enable += f"*lt(t,{CHAPTERS[index + 1][0]:.1f})"
        filters.append(
            f"drawtext={font}text='{index + 1:02d}  /  09      {title}':"
            f"fontsize=36:fontcolor=white:x=108:y=969-text_h/2:enable='{enable}'"
        )
    return ",".join(filters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if not args.raw.is_file() or args.raw.resolve() == args.out.resolve():
        parser.error("Supply an existing input file and a distinct output file")
    font = None
    if os.name == "nt":
        font = Path(os.environ["SystemRoot"]) / "Fonts" / "segoeui.ttf"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        args.ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(args.raw),
        "-vf", build_filtergraph(font), "-c:v", "libx264", "-preset", "medium",
        "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", str(args.out),
    ], check=True)


if __name__ == "__main__":
    main()
