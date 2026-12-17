"""SE(3) rigid geometry utilities (meters, world-frame column vectors, T_parent_child).

Uses pure NumPy/SciPy (with optional MuJoCo helpers when available) so core
geometry runs identically in both the VLM process and simulator/real-robot process.
"""
from __future__ import annotations

import numpy as np


def make_pose(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Construct a validated 4x4 SE(3) homogeneous transform."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return validate_pose(T)


def validate_pose(pose: np.ndarray, atol: float = 1e-3) -> np.ndarray:
    """Validate and return a clean float64 copy of a 4x4 rigid transform."""
    T = np.array(pose, dtype=np.float64, copy=True)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"Expected finite (4, 4) SE(3) matrix, got shape {T.shape}")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError(f"Invalid homogeneous bottom row: {T[3]}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=atol) or np.linalg.det(R) < 0.99:
        raise ValueError("Rotation block is not a valid right-handed SO(3) matrix")
    return T


def orthonormalize_rotation(R: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 matrix cleanly onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    R_clean = U @ Vt
    if np.linalg.det(R_clean) < 0:
        U[:, -1] *= -1.0
        R_clean = U @ Vt
    return R_clean


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector")
    return arr / n


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) rotation vector (axis * angle in radians)."""
    R = orthonormalize_rotation(R)
    trace = float(np.trace(R))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - theta < 1e-5:
        # Near pi: extract axis from symmetric part (R + I) / 2
        diag = np.maximum(0.0, np.diag(R) + 1.0) * 0.5
        axis = np.sqrt(diag)
        # Fix signs using off-diagonals
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and R[idx, j] + R[j, idx] < 0:
                axis[j] = -axis[j]
        n = float(np.linalg.norm(axis))
        return (axis / max(n, 1e-12)) * theta
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return skew * (theta / (2.0 * np.sin(theta)))


def rotvec_to_rot(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues formula."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        K = _skew(v)
        return np.eye(3) + K + 0.5 * (K @ K)
    k = v / theta
    K = _skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    rv = rot_to_rotvec(R)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rv / theta
    q = np.r_[np.cos(0.5 * theta), np.sin(0.5 * theta) * axis]
    return q if q[0] >= 0.0 else -q


def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def rotation_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle (radians) between two SO(3) rotation matrices."""
    return float(np.linalg.norm(rot_to_rotvec(R_a.T @ R_b)))


def pose_error(current: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return (position_error_m, rotation_error_rad) between two world SE(3) poses."""
    pos_err = float(np.linalg.norm(target[:3, 3] - current[:3, 3]))
    rot_err = rotation_angle(current[:3, :3], target[:3, :3])
    return pos_err, rot_err


def pose_delta_6d(start: np.ndarray, end: np.ndarray, *, frame: str = "world") -> np.ndarray:
    """Compute 6D twist-like delta [dx, dy, dz, rx, ry, rz] from start to end.

    - frame='world': translation in world frame, rotation vector in start's body frame
      (matching proposals.py convention: end[:3,:3] = start[:3,:3] @ exp(rv)).
    - frame='body': relative transform T_delta = inv(start) @ end -> [p_body, rv_body].
    """
    if frame == "world":
        dp = end[:3, 3] - start[:3, 3]
        rv = rot_to_rotvec(start[:3, :3].T @ end[:3, :3])
        return np.r_[dp, rv]
    if frame == "body":
        rel = np.linalg.inv(start) @ end
        return np.r_[rel[:3, 3], rot_to_rotvec(rel[:3, :3])]
    raise ValueError(f"Unsupported frame '{frame}'")


def apply_delta_6d(start: np.ndarray, delta6: np.ndarray, *, frame: str = "world") -> np.ndarray:
    """Apply a 6D delta [dx, dy, dz, rx, ry, rz] to start pose."""
    d = np.asarray(delta6, dtype=np.float64).reshape(6)
    R_step = rotvec_to_rot(d[3:])
    if frame == "world":
        out = start.copy()
        out[:3, :3] = orthonormalize_rotation(start[:3, :3] @ R_step)
        out[:3, 3] = start[:3, 3] + d[:3]
        return out
    if frame == "body":
        T_delta = make_pose(R_step, d[:3])
        out = start @ T_delta
        out[:3, :3] = orthonormalize_rotation(out[:3, :3])
        return out
    raise ValueError(f"Unsupported frame '{frame}'")


def gripper_frame(approach_z: np.ndarray, closing_x_hint: np.ndarray) -> np.ndarray:
    """Build a right-handed gripper frame where +Z points toward fingertips and X is jaw closing axis."""
    z = unit(approach_z)
    proj = np.asarray(closing_x_hint, dtype=np.float64) - z * float(np.dot(closing_x_hint, z))
    if np.linalg.norm(proj) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        proj = fallback - z * float(np.dot(fallback, z))
    x = unit(proj)
    y = np.cross(z, x)
    return orthonormalize_rotation(np.column_stack((x, y, z)))


def interpolate_pose(start: np.ndarray, goal: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic interpolation on SE(3) with alpha in [0, 1]."""
    a = float(np.clip(alpha, 0.0, 1.0))
    rv = rot_to_rotvec(start[:3, :3].T @ goal[:3, :3])
    R = orthonormalize_rotation(start[:3, :3] @ rotvec_to_rot(a * rv))
    p = (1.0 - a) * start[:3, 3] + a * goal[:3, 3]
    return make_pose(R, p)


def estimate_point_cloud_normals(
    points: np.ndarray,
    viewpoint: np.ndarray,
    k: int = 16,
    max_samples: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate outward-oriented surface normals on a 3D point cloud using local PCA.

    Returns (sampled_points, normals) with all normals oriented toward `viewpoint`.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 6:
        raise ValueError(f"Need at least 6 points for normal estimation, got {len(pts)}")
    if len(pts) > max_samples:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(pts), max_samples, replace=False)
        pts = pts[idx]
    vp = np.asarray(viewpoint, dtype=np.float64).reshape(3)
    k_eff = min(k, len(pts))
    # Pairwise squared distances (fast for <= 1024 points)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    nbr_idx = np.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
    normals = np.empty_like(pts)
    for i in range(len(pts)):
        local = pts[nbr_idx[i]]
        centered = local - local.mean(axis=0)
        cov = centered.T @ centered
        _, vecs = np.linalg.eigh(cov)
        n = vecs[:, 0]
        if float(np.dot(n, vp - pts[i])) < 0.0:
            n = -n
        normals[i] = n / max(float(np.linalg.norm(n)), 1e-12)
    return pts, normals
