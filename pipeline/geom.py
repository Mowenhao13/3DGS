"""Pure-Python vector, quaternion and matrix helpers for the 3DGS pipeline.

No third-party dependencies: importable on a bare Python 3.9 interpreter.

Conventions
-----------
* Vectors are 3-tuples ``(x, y, z)`` of floats.
* Quaternions are 4-tuples ``(w, x, y, z)`` (scalar first, matching 3DGS
  ``rot_0..rot_3`` storage order).
* Matrices are row-major nested lists ``M[r][c]``.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]
Mat4 = List[List[float]]

# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a: Sequence[float], s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_length(a: Sequence[float]) -> float:
    return math.sqrt(vec_dot(a, a))


def vec_normalize(a: Sequence[float], eps: float = 1e-12) -> Vec3:
    n = vec_length(a)
    if n < eps:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def vec_lerp(a: Sequence[float], b: Sequence[float], t: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


# ---------------------------------------------------------------------------
# Quaternion helpers (w, x, y, z)
# ---------------------------------------------------------------------------


def quat_identity() -> Quat:
    return (1.0, 0.0, 0.0, 0.0)


def quat_normalize(q: Sequence[float], eps: float = 1e-12) -> Quat:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < eps:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_mul(a: Sequence[float], b: Sequence[float]) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conjugate(q: Sequence[float]) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def quat_rotate(q: Sequence[float], v: Sequence[float]) -> Vec3:
    """Rotate vector ``v`` by unit quaternion ``q``."""
    qv = (0.0, v[0], v[1], v[2])
    r = quat_mul(quat_mul(q, qv), quat_conjugate(q))
    return (r[1], r[2], r[3])


def quat_to_matrix(q: Sequence[float]) -> List[List[float]]:
    """Unit quaternion -> 3x3 rotation matrix (row-major nested list)."""
    w, x, y, z = quat_normalize(q)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def quat_from_axis_angle(axis: Sequence[float], angle_rad: float) -> Quat:
    ax = vec_normalize(axis)
    h = 0.5 * angle_rad
    s = math.sin(h)
    return (math.cos(h), ax[0] * s, ax[1] * s, ax[2] * s)


def quat_from_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> Quat:
    """Composite rotation ``R = Rz * Ry * Rx`` (degrees)."""
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(rx_deg))
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(ry_deg))
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(rz_deg))
    return quat_mul(quat_mul(qz, qy), qx)


def quat_slerp(a: Sequence[float], b: Sequence[float], t: float) -> Quat:
    qa = quat_normalize(a)
    qb = quat_normalize(b)
    dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]
    if dot < 0.0:
        qb = (-qb[0], -qb[1], -qb[2], -qb[3])
        dot = -dot
    if dot > 0.9995:
        out = (
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        )
        return quat_normalize(out)
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta0 * t
    sin0 = math.sin(theta0)
    s0 = math.sin(theta0 - theta) / sin0
    s1 = math.sin(theta) / sin0
    return (
        qa[0] * s0 + qb[0] * s1,
        qa[1] * s0 + qb[1] * s1,
        qa[2] * s0 + qb[2] * s1,
        qa[3] * s0 + qb[3] * s1,
    )


def matrix_to_quat(m: Sequence[Sequence[float]]) -> Quat:
    """3x3 rotation matrix -> unit quaternion (w, x, y, z)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w, x, y, z = (m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w, x, y, z = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w, x, y, z = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s
    return quat_normalize((w, x, y, z))


# ---------------------------------------------------------------------------
# Matrix helpers (4x4 homogeneous, row-major)
# ---------------------------------------------------------------------------


def mat4_identity() -> Mat4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    out = [[0.0] * 4 for _ in range(4)]
    for r in range(4):
        ar = a[r]
        for c in range(4):
            out[r][c] = ar[0] * b[0][c] + ar[1] * b[1][c] + ar[2] * b[2][c] + ar[3] * b[3][c]
    return out


def mat4_from_quat_translation(q: Sequence[float], t: Sequence[float]) -> Mat4:
    m = quat_to_matrix(q)
    return [
        [m[0][0], m[0][1], m[0][2], t[0]],
        [m[1][0], m[1][1], m[1][2], t[1]],
        [m[2][0], m[2][1], m[2][2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_transform_point(m: Mat4, p: Sequence[float]) -> Vec3:
    x, y, z = p
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def mat4_transform_dir(m: Mat4, v: Sequence[float]) -> Vec3:
    x, y, z = v
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z,
        m[1][0] * x + m[1][1] * y + m[1][2] * z,
        m[2][0] * x + m[2][1] * y + m[2][2] * z,
    )


def mat4_rotation_part(m: Mat4) -> List[List[float]]:
    return [list(row[:3]) for row in m[:3]]


def mat4_translation_part(m: Mat4) -> Vec3:
    return (m[0][3], m[1][3], m[2][3])


def _minor3(m: Sequence[Sequence[float]], skip_r: int, skip_c: int) -> float:
    sub = [list(row[:skip_c]) + list(row[skip_c + 1:]) for i, row in enumerate(m) if i != skip_r]
    return (
        sub[0][0] * (sub[1][1] * sub[2][2] - sub[1][2] * sub[2][1])
        - sub[0][1] * (sub[1][0] * sub[2][2] - sub[1][2] * sub[2][0])
        + sub[0][2] * (sub[1][0] * sub[2][1] - sub[1][1] * sub[2][0])
    )


def mat4_inverse(m: Mat4) -> Mat4:
    """General 4x4 inverse via cofactor expansion."""
    det = 0.0
    for c in range(4):
        det += ((-1) ** c) * m[0][c] * _minor3(m, 0, c)
    if abs(det) < 1e-15:
        raise ValueError("Singular 4x4 matrix")
    inv_det = 1.0 / det
    inv = [[0.0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            inv[c][r] = ((-1) ** (r + c)) * _minor3(m, r, c) * inv_det
    return inv


# ---------------------------------------------------------------------------
# Coordinate frames: COLMAP RDF -> Unity left-handed Y-up
# ---------------------------------------------------------------------------

# (x, -y, z) axis reflection; determinant -1.
RDF_TO_UNITY_M = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
UNITY_TO_RDF_M = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]


def rdf_to_unity_point(p: Sequence[float]) -> Vec3:
    """COLMAP RDF point -> Unity left-handed Y-up point: ``(x, -y, z)``."""
    return (float(p[0]), -float(p[1]), float(p[2]))


def unity_to_rdf_point(p: Sequence[float]) -> Vec3:
    """Unity point -> COLMAP RDF point: ``(x, -y, z)`` (reflection is involutive)."""
    return (float(p[0]), -float(p[1]), float(p[2]))


def reflect_quat_handedness(q: Sequence[float]) -> Quat:
    """Convert a rotation quaternion across the (x, -y, z) axis reflection.

    With reflection matrix ``M = diag(1, -1, 1)`` (M^-1 = M, det = -1), the
    equivalent proper rotation in the mirrored frame is ``R' = M R M``. For a
    quaternion ``(w, x, y, z)`` this maps to ``(w, -x, y, -z)``.
    """
    return quat_normalize((q[0], -q[1], q[2], -q[3]))


def reflect_matrix_handedness(r: Sequence[Sequence[float]]) -> List[List[float]]:
    """R' = M R M for the diag(1, -1, 1) reflection."""
    m = RDF_TO_UNITY_M
    return [[m[i][i] * r[i][j] * m[j][j] for j in range(3)] for i in range(3)]


def rdf_to_unity_quat(q: Sequence[float]) -> Quat:
    """Alias of :func:`reflect_quat_handedness`."""
    return reflect_quat_handedness(q)


def unity_to_rdf_quat(q: Sequence[float]) -> Quat:
    """Alias of :func:`reflect_quat_handedness` (involution)."""
    return reflect_quat_handedness(q)


# ---------------------------------------------------------------------------
# 3D Gaussian covariance
# ---------------------------------------------------------------------------


def splat_covariance(q: Sequence[float], s: Sequence[float]) -> List[List[float]]:
    """3DGS covariance ``Sigma = R S S^T R^T`` from unit quaternion + scales."""
    r = quat_to_matrix(q)
    s0, s1, s2 = float(s[0]), float(s[1]), float(s[2])
    m0 = [r[0][0] * s0, r[0][1] * s1, r[0][2] * s2]
    m1 = [r[1][0] * s0, r[1][1] * s1, r[1][2] * s2]
    m2 = [r[2][0] * s0, r[2][1] * s1, r[2][2] * s2]
    return [
        [m0[0] * m0[0] + m0[1] * m0[1] + m0[2] * m0[2], m0[0] * m1[0] + m0[1] * m1[1] + m0[2] * m1[2], m0[0] * m2[0] + m0[1] * m2[1] + m0[2] * m2[2]],
        [m1[0] * m0[0] + m1[1] * m0[1] + m1[2] * m0[2], m1[0] * m1[0] + m1[1] * m1[1] + m1[2] * m1[2], m1[0] * m2[0] + m1[1] * m2[1] + m1[2] * m2[2]],
        [m2[0] * m0[0] + m2[1] * m0[1] + m2[2] * m0[2], m2[0] * m1[0] + m2[1] * m1[1] + m2[2] * m1[2], m2[0] * m2[0] + m2[1] * m2[1] + m2[2] * m2[2]],
    ]


def mat3_det(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def covariance_det(sigma: Sequence[Sequence[float]]) -> float:
    """det(Sigma) = (s0 * s1 * s2)^2, invariant under rotation."""
    return mat3_det(sigma)


def covariance_inv_3x3(m: Sequence[Sequence[float]]) -> List[List[float]]:
    det = mat3_det(m)
    if abs(det) < 1e-20:
        raise ValueError("Singular covariance")
    inv_det = 1.0 / det
    return [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ]


# ---------------------------------------------------------------------------
# Planes and rotation alignment
# ---------------------------------------------------------------------------


def plane_from_normal_point(n: Sequence[float], p: Sequence[float]) -> Tuple[float, float, float, float]:
    """Plane ``a x + b y + c z + d = 0`` with unit normal pointing at ``n``."""
    nn = vec_normalize(n)
    d = -vec_dot(nn, p)
    return (nn[0], nn[1], nn[2], d)


def rotation_align_vectors(a: Sequence[float], b: Sequence[float]) -> List[List[float]]:
    """3x3 rotation matrix that maps unit vector ``a`` onto unit vector ``b``."""
    ua = vec_normalize(a)
    ub = vec_normalize(b)
    v = vec_cross(ua, ub)
    c = vec_dot(ua, ub)
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if c > 1.0 - 1e-12:
        return [list(row) for row in ident]
    if c < -1.0 + 1e-12:
        ortho = (1.0, 0.0, 0.0) if abs(ua[0]) <= 0.9 else (0.0, 1.0, 0.0)
        axis = vec_normalize(vec_cross(ua, ortho))
        return [
            [2.0 * axis[0] * axis[0] - 1.0, 2.0 * axis[0] * axis[1], 2.0 * axis[0] * axis[2]],
            [2.0 * axis[1] * axis[0], 2.0 * axis[1] * axis[1] - 1.0, 2.0 * axis[1] * axis[2]],
            [2.0 * axis[2] * axis[0], 2.0 * axis[2] * axis[1], 2.0 * axis[2] * axis[2] - 1.0],
        ]
    vx = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    out = [[0.0] * 3 for _ in range(3)]
    for r in range(3):
        for cidx in range(3):
            vv = sum(vx[r][k] * vx[k][cidx] for k in range(3))
            out[r][cidx] = (1.0 if r == cidx else 0.0) + vx[r][cidx] + vv / (1.0 + c)
    return out
