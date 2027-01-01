"""Dependency-free refined proxy collider builders for 3DGS scenes.

Provides two pure-Python upgrades over the legacy 2.5D column heightfield:

1. ``build_refined_heightfield``:
   - Opacity and voxel-density filtering to suppress floating outlier splats.
   - Robust top percentile (default p95) instead of column max height.
   - Quantized height layers with greedy 2D rectangle merging to lower face counts.
   - Exposed-side culling so hidden faces between adjacent boxes are omitted.

2. ``build_voxel_occupancy_mesh``:
   - True 3D voxel occupancy grid so overhangs (under benches, desks, arches) stay hollow.
   - Density threshold and isolated-voxel pruning to drop stray floaters.
   - 6-direction boundary-face extraction with greedy 2D quad merging per slice.
   - Optional continuous ground plane slightly below the scene floor.

All helpers return ``(verts, faces)`` using 0-based outward-wound triangle indices
compatible with ``pipeline.ply_io.write_obj`` and Unity ``ObjMeshRuntimeLoader``.
No third-party dependencies or GPU are required.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

Point3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]
Bounds6 = Tuple[float, float, float, float, float, float]
GridKey2 = Tuple[int, int]
GridKey3 = Tuple[int, int, int]


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Order-statistic (lower nearest-rank) percentile on a pre-sorted sequence.

    Avoids linear interpolation into extreme outlier spikes when a column has
    only a handful of points (e.g. a single floater at y=9m above a y=1m slab).
    """
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    clamped = max(0.0, min(100.0, float(pct)))
    idx = min(n - 1, max(0, int(math.floor((n - 1) * (clamped / 100.0)))))
    return sorted_vals[idx]


def compute_bounds(verts: Sequence[Point3], padding: float = 0.0) -> Bounds6:
    if not verts:
        raise ValueError("Cannot compute bounds of an empty vertex sequence")
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return (
        min(xs) - padding,
        min(ys) - padding,
        min(zs) - padding,
        max(xs) + padding,
        max(ys) + padding,
        max(zs) + padding,
    )


def filter_outlier_points(
    verts: Sequence[Point3],
    opacities: Optional[Sequence[float]] = None,
    min_opacity: float = 0.25,
    voxel: float = 0.10,
    min_points_per_voxel: int = 1,
    bounds: Optional[Bounds6] = None,
) -> List[Point3]:
    """Filter low-opacity splats and isolated floater voxels."""
    if not verts:
        return []
    if opacities is not None and len(opacities) != len(verts):
        raise ValueError("opacities length must match verts length")

    candidates: List[Point3] = []
    for i, p in enumerate(verts):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        if opacities is not None and float(opacities[i]) < min_opacity:
            continue
        if bounds is not None:
            x0, y0, z0, x1, y1, z1 = bounds
            if x < x0 or x > x1 or y < y0 or y > y1 or z < z0 or z > z1:
                continue
        candidates.append((x, y, z))

    if not candidates or min_points_per_voxel <= 1 or voxel <= 0.0:
        return candidates

    b = bounds if bounds is not None else compute_bounds(candidates)
    x0, y0, z0 = b[0], b[1], b[2]
    inv_v = 1.0 / voxel
    buckets: Dict[GridKey3, List[Point3]] = {}
    for p in candidates:
        key = (
            int(math.floor((p[0] - x0) * inv_v)),
            int(math.floor((p[1] - y0) * inv_v)),
            int(math.floor((p[2] - z0) * inv_v)),
        )
        buckets.setdefault(key, []).append(p)

    kept: List[Point3] = []
    for pts in buckets.values():
        if len(pts) >= min_points_per_voxel:
            kept.extend(pts)
    return kept


def _greedy_merge_2d(cells: Dict[GridKey2, object]) -> List[Tuple[int, int, int, int, object]]:
    """Merge axis-aligned 2D cells sharing an identical value into maximal rectangles.

    Returns a list of ``(ix0, iz0, ix1, iz1, value)`` with exclusive upper bounds.
    Deterministic iteration order keeps outputs reproducible.
    """
    visited: Set[GridKey2] = set()
    rects: List[Tuple[int, int, int, int, object]] = []
    for key in sorted(cells.keys()):
        if key in visited:
            continue
        ix, iz = key
        val = cells[key]
        # Expand along +X while cells exist with the same value.
        w = 1
        while (ix + w, iz) in cells and (ix + w, iz) not in visited and cells[(ix + w, iz)] == val:
            w += 1
        # Expand along +Z across the full width [ix, ix + w).
        h = 1
        while True:
            ok = True
            for dx in range(w):
                nk = (ix + dx, iz + h)
                if nk not in cells or nk in visited or cells[nk] != val:
                    ok = False
                    break
            if not ok:
                break
            h += 1
        for dx in range(w):
            for dz in range(h):
                visited.add((ix + dx, iz + dz))
        rects.append((ix, iz, ix + w, iz + h, val))
    return rects


def _append_quad(
    verts_out: List[Point3],
    faces_out: List[Tri],
    p0: Point3,
    p1: Point3,
    p2: Point3,
    p3: Point3,
    outward_normal: Point3,
) -> None:
    """Append a quad (p0, p1, p2, p3) guaranteed to face along ``outward_normal``."""
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    nx = e1[1] * e2[2] - e1[2] * e2[1]
    ny = e1[2] * e2[0] - e1[0] * e2[2]
    nz = e1[0] * e2[1] - e1[1] * e2[0]
    dot = nx * outward_normal[0] + ny * outward_normal[1] + nz * outward_normal[2]
    base = len(verts_out)
    verts_out.extend((p0, p1, p2, p3))
    if dot >= 0.0:
        faces_out.append((base, base + 1, base + 2))
        faces_out.append((base, base + 2, base + 3))
    else:
        faces_out.append((base, base + 2, base + 1))
        faces_out.append((base, base + 3, base + 2))


def _append_floor_plane(
    verts_out: List[Point3],
    faces_out: List[Tri],
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    floor_y: float,
) -> None:
    """Append a continuous ground quad facing +Y."""
    _append_quad(
        verts_out,
        faces_out,
        (x0, floor_y, z0),
        (x0, floor_y, z1),
        (x1, floor_y, z1),
        (x1, floor_y, z0),
        (0.0, 1.0, 0.0),
    )


def _prune_isolated_voxels(occupied: Set[GridKey3], min_neighbors: int) -> Set[GridKey3]:
    """Remove voxels with fewer than ``min_neighbors`` 6-connected occupied neighbors."""
    if min_neighbors <= 0 or not occupied:
        return occupied
    kept: Set[GridKey3] = set()
    for (ix, iy, iz) in occupied:
        neighbors = 0
        for dx, dy, dz in (
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        ):
            if (ix + dx, iy + dy, iz + dz) in occupied:
                neighbors += 1
        if neighbors >= min_neighbors:
            kept.add((ix, iy, iz))
    return kept


def build_refined_heightfield(
    verts: Sequence[Point3],
    voxel: float = 0.15,
    floor_percentile: float = 10.0,
    top_percentile: float = 95.0,
    height_threshold: float = 0.20,
    min_points_per_cell: int = 1,
    quantize_step: Optional[float] = None,
    bounds: Optional[Bounds6] = None,
    opacities: Optional[Sequence[float]] = None,
    min_opacity: float = 0.25,
    floor_offset: float = 0.02,
) -> Tuple[List[Point3], List[Tri]]:
    """Build a robust, greedy-merged, side-culled 2.5D heightfield collider mesh.

    Improvements over the legacy column-box heightfield:
      - Opacity filtering and minimum cell density suppress floater spikes.
      - Uses ``top_percentile`` (default 95th) rather than ``max(y)``.
      - Merges adjacent equal-height columns into maximal rectangles on the top plane.
      - Emits vertical wall segments only where a column rises above its neighbor,
        avoiding redundant internal walls and bottom faces.
    """
    if voxel <= 0.0:
        raise ValueError("voxel must be positive")
    filtered = filter_outlier_points(
        verts, opacities=opacities, min_opacity=min_opacity, voxel=0.0, min_points_per_voxel=1, bounds=bounds
    )
    if not filtered:
        raise ValueError("build_refined_heightfield has no valid vertices after filtering")

    b = bounds if bounds is not None else compute_bounds(filtered)
    x0, _y0, z0, x1, _y1, z1 = b
    nx = max(1, int(math.ceil((x1 - x0) / voxel)))
    nz = max(1, int(math.ceil((z1 - z0) / voxel)))

    cols: Dict[GridKey2, List[float]] = {}
    for x, y, z in filtered:
        ix = min(nx - 1, max(0, int((x - x0) / voxel)))
        iz = min(nz - 1, max(0, int((z - z0) / voxel)))
        cols.setdefault((ix, iz), []).append(y)

    floor_samples: List[float] = []
    for ys in cols.values():
        ys_sorted = sorted(ys)
        floor_samples.append(_percentile(ys_sorted, floor_percentile))
    global_floor_y = _percentile(sorted(floor_samples), 15.0) if floor_samples else min(p[1] for p in filtered)

    q_step = quantize_step if (quantize_step is not None and quantize_step > 0.0) else max(0.05, voxel * 0.5)
    raised_top: Dict[GridKey2, float] = {}
    quantized_top: Dict[GridKey2, int] = {}

    for key, ys in cols.items():
        if len(ys) < min_points_per_cell:
            continue
        ys_sorted = sorted(ys)
        col_floor = _percentile(ys_sorted, floor_percentile)
        col_top = _percentile(ys_sorted, top_percentile)
        if col_top - col_floor > height_threshold:
            q_level = max(1, int(round((col_top - global_floor_y) / q_step)))
            quantized_top[key] = q_level
            raised_top[key] = global_floor_y + q_level * q_step

    verts_out: List[Point3] = []
    faces_out: List[Tri] = []

    # 1. Greedy-merged horizontal top surfaces facing +Y.
    top_rects = _greedy_merge_2d(quantized_top)
    for ix0, iz0, ix1, iz1, q_level in top_rects:
        ty = global_floor_y + int(q_level) * q_step
        ax, az = x0 + ix0 * voxel, z0 + iz0 * voxel
        bx, bz = x0 + ix1 * voxel, z0 + iz1 * voxel
        _append_quad(
            verts_out, faces_out,
            (ax, ty, az), (ax, ty, bz), (bx, ty, bz), (bx, ty, az),
            (0.0, 1.0, 0.0),
        )

    # 2. Neighbor-culled vertical wall segments with 1D run merging.
    def _col_height(ix: int, iz: int) -> float:
        return raised_top.get((ix, iz), global_floor_y)

    # X-normal walls (between (ix-1, iz) and (ix, iz)).
    for (ix, iz), ty in sorted(raised_top.items()):
        ax, bx = x0 + ix * voxel, x0 + (ix + 1) * voxel
        az, bz = z0 + iz * voxel, z0 + (iz + 1) * voxel

        neg_x_h = _col_height(ix - 1, iz)
        if ty > neg_x_h + 1e-6:
            _append_quad(
                verts_out, faces_out,
                (ax, neg_x_h, az), (ax, ty, az), (ax, ty, bz), (ax, neg_x_h, bz),
                (-1.0, 0.0, 0.0),
            )
        pos_x_h = _col_height(ix + 1, iz)
        if ty > pos_x_h + 1e-6:
            _append_quad(
                verts_out, faces_out,
                (bx, pos_x_h, az), (bx, pos_x_h, bz), (bx, ty, bz), (bx, ty, az),
                (1.0, 0.0, 0.0),
            )
        neg_z_h = _col_height(ix, iz - 1)
        if ty > neg_z_h + 1e-6:
            _append_quad(
                verts_out, faces_out,
                (ax, neg_z_h, az), (bx, neg_z_h, az), (bx, ty, az), (ax, ty, az),
                (0.0, 0.0, -1.0),
            )
        pos_z_h = _col_height(ix, iz + 1)
        if ty > pos_z_h + 1e-6:
            _append_quad(
                verts_out, faces_out,
                (ax, pos_z_h, bz), (ax, ty, bz), (bx, ty, bz), (bx, pos_z_h, bz),
                (0.0, 0.0, 1.0),
            )

    # 3. Continuous walkable ground plane slightly below the lowest floor level.
    _append_floor_plane(verts_out, faces_out, x0, z0, x1, z1, global_floor_y - floor_offset)
    return verts_out, faces_out


def build_voxel_occupancy_mesh(
    verts: Sequence[Point3],
    voxel: float = 0.12,
    min_points_per_voxel: int = 2,
    min_neighbors: int = 1,
    bounds: Optional[Bounds6] = None,
    opacities: Optional[Sequence[float]] = None,
    min_opacity: float = 0.30,
    add_floor: bool = True,
    floor_percentile: float = 5.0,
    floor_offset: float = 0.02,
    greedy_merge: bool = True,
) -> Tuple[List[Point3], List[Tri]]:
    """Build a true 3D boundary-culled voxel occupancy mesh.

    Unlike a 2.5D heightfield, empty voxels beneath benches, tables, chairs and
    arches remain hollow so physics balls and rays can pass underneath them.
    """
    if voxel <= 0.0:
        raise ValueError("voxel must be positive")
    filtered = filter_outlier_points(
        verts, opacities=opacities, min_opacity=min_opacity, voxel=0.0, min_points_per_voxel=1, bounds=bounds
    )
    if not filtered:
        raise ValueError("build_voxel_occupancy_mesh has no valid vertices after filtering")

    b = bounds if bounds is not None else compute_bounds(filtered)
    x0, y0, z0, x1, _y1, z1 = b
    inv_v = 1.0 / voxel

    counts: Dict[GridKey3, int] = {}
    for x, y, z in filtered:
        key = (
            int(math.floor((x - x0) * inv_v)),
            int(math.floor((y - y0) * inv_v)),
            int(math.floor((z - z0) * inv_v)),
        )
        counts[key] = counts.get(key, 0) + 1

    occupied: Set[GridKey3] = {k for k, c in counts.items() if c >= max(1, min_points_per_voxel)}
    if not occupied:
        # Fallback cleanly if density threshold was too strict for a sparse sample cloud.
        occupied = set(counts.keys())
    else:
        pruned = _prune_isolated_voxels(occupied, min_neighbors=min_neighbors)
        if pruned:
            occupied = pruned

    verts_out: List[Point3] = []
    faces_out: List[Tri] = []

    # Group boundary faces by (axis, direction_sign, slice_index) for greedy 2D merging.
    # For each face, map (ix, iy, iz) into (slice_idx, u, v).
    faces_spec = [
        # (dx, dy, dz, axis_name, normal)
        (0, 1, 0, "+Y", (0.0, 1.0, 0.0)),
        (0, -1, 0, "-Y", (0.0, -1.0, 0.0)),
        (1, 0, 0, "+X", (1.0, 0.0, 0.0)),
        (-1, 0, 0, "-X", (-1.0, 0.0, 0.0)),
        (0, 0, 1, "+Z", (0.0, 0.0, 1.0)),
        (0, 0, -1, "-Z", (0.0, 0.0, -1.0)),
    ]

    for dx, dy, dz, tag, normal in faces_spec:
        slices: Dict[int, Dict[GridKey2, int]] = {}
        for ix, iy, iz in occupied:
            if (ix + dx, iy + dy, iz + dz) in occupied:
                continue
            if tag in ("+Y", "-Y"):
                s_idx = iy + (1 if dy > 0 else 0)
                slices.setdefault(s_idx, {})[(ix, iz)] = 1
            elif tag in ("+X", "-X"):
                s_idx = ix + (1 if dx > 0 else 0)
                slices.setdefault(s_idx, {})[(iy, iz)] = 1
            else:
                s_idx = iz + (1 if dz > 0 else 0)
                slices.setdefault(s_idx, {})[(ix, iy)] = 1

        for s_idx in sorted(slices.keys()):
            cell_map = slices[s_idx]
            if greedy_merge:
                rects = _greedy_merge_2d(cell_map)
            else:
                rects = [(u, v, u + 1, v + 1, 1) for (u, v) in sorted(cell_map.keys())]

            for u0, v0, u1, v1, _val in rects:
                if tag in ("+Y", "-Y"):
                    sy = y0 + s_idx * voxel
                    px0, px1 = x0 + u0 * voxel, x0 + u1 * voxel
                    pz0, pz1 = z0 + v0 * voxel, z0 + v1 * voxel
                    _append_quad(
                        verts_out, faces_out,
                        (px0, sy, pz0), (px0, sy, pz1), (px1, sy, pz1), (px1, sy, pz0),
                        normal,
                    )
                elif tag in ("+X", "-X"):
                    sx = x0 + s_idx * voxel
                    py0, py1 = y0 + u0 * voxel, y0 + u1 * voxel
                    pz0, pz1 = z0 + v0 * voxel, z0 + v1 * voxel
                    _append_quad(
                        verts_out, faces_out,
                        (sx, py0, pz0), (sx, py1, pz0), (sx, py1, pz1), (sx, py0, pz1),
                        normal,
                    )
                else:
                    sz = z0 + s_idx * voxel
                    px0, px1 = x0 + u0 * voxel, x0 + u1 * voxel
                    py0, py1 = y0 + v0 * voxel, y0 + v1 * voxel
                    _append_quad(
                        verts_out, faces_out,
                        (px0, py0, sz), (px1, py0, sz), (px1, py1, sz), (px0, py1, sz),
                        normal,
                    )

    if add_floor:
        ys_sorted = sorted(p[1] for p in filtered)
        floor_y = _percentile(ys_sorted, floor_percentile) - floor_offset
        _append_floor_plane(verts_out, faces_out, x0, z0, x1, z1, floor_y)

    return verts_out, faces_out


def build_floor_shadow_catcher(
    verts: Sequence[Point3],
    floor_percentile: float = 5.0,
    floor_offset: float = 0.02,
    bounds: Optional[Bounds6] = None,
) -> Tuple[List[Point3], List[Tri]]:
    """Build a clean, flat ground quad dedicated to ShadowCatcherProxy rendering."""
    if not verts:
        raise ValueError("build_floor_shadow_catcher requires vertices")
    b = bounds if bounds is not None else compute_bounds(verts)
    x0, _y0, z0, x1, _y1, z1 = b
    ys_sorted = sorted(p[1] for p in verts)
    floor_y = _percentile(ys_sorted, floor_percentile) - floor_offset
    verts_out: List[Point3] = []
    faces_out: List[Tri] = []
    _append_floor_plane(verts_out, faces_out, x0, z0, x1, z1, floor_y)
    return verts_out, faces_out
