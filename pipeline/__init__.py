"""Headless 3D Gaussian Splatting reconstruction pipeline (SYSU CG Topic 8).

Modules
-------
ply_io                  Standard 3DGS PLY (binary_little_endian / ascii) + Wavefront OBJ IO.
geom                    Vector / quaternion / matrix helpers (pure Python, numpy optional).
gpu_guard               Strict GPU whitelist helpers ({1, 2, 3, 4, 6}; 0 and 5 forbidden).
extract_frames          FFmpeg frame extraction with Laplacian sharpness scoring.
run_sfm_colmap          Headless COLMAP / GLOMAP structure-from-motion runner.
train_3dgs_and_mesh     gsplat / nerfstudio splatfacto training + proxy mesh extraction.
prune_and_align         COLMAP RDF -> Unity left-handed Y-up conversion, RANSAC leveling,
                        splat pruning and scene_manifest.json emission.
splat_builder           Procedural Gaussian + low-poly mesh construction helpers.
generate_seed_scenes    Deterministic generator for the two shipped demo scenes.
"""

__version__ = "1.0.0"

__all__ = [
    "ply_io",
    "geom",
    "gpu_guard",
    "extract_frames",
    "run_sfm_colmap",
    "train_3dgs_and_mesh",
    "prune_and_align",
    "splat_builder",
    "generate_seed_scenes",
]
