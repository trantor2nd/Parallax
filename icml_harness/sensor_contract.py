"""Strict Zero-Leakage Sensor & Robot I/O Contract.

Every manipulation policy and visual-choice harness MUST interact with the world
exclusively through `SensorFrame` and `RobotAdapter`.

Allowed real-world-equivalent inputs:
  - Calibrated camera views: RGB + optional metric depth + intrinsics K + extrinsics T_world_cam
    (e.g. third-person `agentview` and wrist `eye_in_hand`)
  - Robot proprioception: measured TCP SE(3) pose, gripper jaw width, optional joint positions
  - Natural language instruction

Strictly FORBIDDEN inside any policy / harness module:
  - Simulator object poses, velocities, bounding boxes, or joint states of scene objects
  - Simulator ground-truth instance segmentation IDs
  - BDDL goal predicates or task-internal object identifiers
  - Simulator cloning / snapshot / restore / lookahead physics rollouts
  - Calling `check_success()` to guide execution or retry decisions
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

import numpy as np

from .geometry import validate_pose


@dataclass(frozen=True)
class PinholeCamera:
    """Calibrated pinhole camera with optical frame (X=right, Y=down, Z=forward)."""

    K: np.ndarray
    T_world_camera: np.ndarray
    width: int
    height: int

    def __post_init__(self) -> None:
        K = np.asarray(self.K, dtype=np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError("Camera intrinsics K must be a finite (3, 3) matrix")
        T = validate_pose(self.T_world_camera)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "T_world_camera", T)

    @property
    def position_world(self) -> np.ndarray:
        return self.T_world_camera[:3, 3].copy()

    @property
    def axes_world(self) -> np.ndarray:
        """Columns are (right, down, forward) camera axes in world coordinates."""
        return self.T_world_camera[:3, :3].copy()

    def project(self, points_world: np.ndarray) -> np.ndarray:
        """Project world 3D points (..., 3) to pixel coordinates (..., 2) [u, v]."""
        pts = np.asarray(points_world, dtype=np.float64)
        R = self.T_world_camera[:3, :3]
        t = self.T_world_camera[:3, 3]
        xyz_cam = (pts - t) @ R
        uvw = xyz_cam @ self.K.T
        z = xyz_cam[..., 2:3]
        safe_z = np.where(z > 1e-6, z, np.nan)
        return uvw[..., :2] / safe_z

    def unproject_depth(self, depth_m: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Unproject metric depth image (H, W) into world-frame 3D points (N, 3)."""
        depth = np.asarray(depth_m, dtype=np.float64)
        h, w = depth.shape
        valid = np.isfinite(depth) & (depth > 0.02) & (depth < 6.0)
        if mask is not None:
            valid = valid & np.asarray(mask, dtype=bool)
        v, u = np.nonzero(valid)
        if len(u) == 0:
            return np.empty((0, 3), dtype=np.float64)
        z = depth[v, u]
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        pts_cam = np.column_stack((x_cam, y_cam, z))
        return pts_cam @ self.T_world_camera[:3, :3].T + self.T_world_camera[:3, 3]


@dataclass(frozen=True)
class CameraView:
    """One calibrated camera observation (real-world equivalent: RGB or RGB-D)."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray | None  # (H, W) float32/float64 metric depth in meters, or None
    camera: PinholeCamera

    def __post_init__(self) -> None:
        rgb = np.asarray(self.rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"CameraView '{self.name}' rgb must be (H, W, 3), got {rgb.shape}")
        object.__setattr__(self, "rgb", rgb)
        if self.depth_m is not None:
            depth = np.asarray(self.depth_m, dtype=np.float64)
            if depth.shape != rgb.shape[:2]:
                raise ValueError(f"Depth shape {depth.shape} != RGB shape {rgb.shape[:2]}")
            object.__setattr__(self, "depth_m", depth)


@dataclass(frozen=True)
class WorkspaceLimits:
    """Physical robot safety and kinematic envelope (known from robot datasheet)."""

    xyz_min: tuple[float, float, float] = (-0.45, -0.45, 0.0)
    xyz_max: tuple[float, float, float] = (0.55, 0.45, 1.45)
    max_jaw_width_m: float = 0.080
    min_held_jaw_width_m: float = 0.004
    max_single_translation_m: float = 0.14
    max_single_rotation_rad: float = 0.70
    # Base position in world frame for coarse reachability radius check (Franka Panda ~0.855m)
    robot_base_xyz: tuple[float, float, float] = (-0.56, 0.0, 0.912)
    max_reach_radius_m: float = 0.85
    # True when gripper encoder reports true physical object width (e.g., Franka Panda);
    # False when gripper readout only reflects normalized command (e.g., RoboTwin ALOHA)
    has_physical_jaw_feedback: bool = True


@dataclass(frozen=True)
class SensorFrame:
    """Strictly leak-free observation delivered to the policy at each decision step.

    Supports both single-arm robots (e.g., LIBERO Franka Panda) and dual-arm / bimanual
    robots (e.g., RoboTwin ALOHA-Agilex) via optional per-arm TCP/jaw/wrist mappings.
    """

    views: Mapping[str, CameraView]
    tcp_pose: np.ndarray  # (4, 4) SE(3) measured active-arm end-effector TCP pose in world frame
    jaw_width_m: float  # Measured active-arm parallel-jaw opening in meters
    joint_q: np.ndarray | None = None  # Optional arm joint positions (proprioception)
    step_count: int = 0
    primary_view: str = "agentview"
    wrist_view: str | None = "eye_in_hand"
    active_arm: str = "single"
    arm_tcp_poses: Mapping[str, np.ndarray] = field(default_factory=dict)
    arm_jaw_widths_m: Mapping[str, float] = field(default_factory=dict)
    arm_wrist_views: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.primary_view not in self.views:
            raise ValueError(f"primary_view '{self.primary_view}' missing from views {list(self.views)}")
        tcp = validate_pose(self.tcp_pose)
        jaw = float(self.jaw_width_m)
        object.__setattr__(self, "tcp_pose", tcp)
        object.__setattr__(self, "jaw_width_m", jaw)
        if not self.arm_tcp_poses:
            object.__setattr__(self, "arm_tcp_poses", {self.active_arm: tcp})
        else:
            clean_poses = {k: validate_pose(v) for k, v in self.arm_tcp_poses.items()}
            object.__setattr__(self, "arm_tcp_poses", clean_poses)
        if not self.arm_jaw_widths_m:
            object.__setattr__(self, "arm_jaw_widths_m", {self.active_arm: jaw})
        else:
            object.__setattr__(self, "arm_jaw_widths_m", {k: float(v) for k, v in self.arm_jaw_widths_m.items()})

    @property
    def primary(self) -> CameraView:
        return self.views[self.primary_view]

    @property
    def wrist(self) -> CameraView | None:
        if self.wrist_view and self.wrist_view in self.views:
            return self.views[self.wrist_view]
        return None

    @property
    def arm_names(self) -> tuple[str, ...]:
        return tuple(self.arm_tcp_poses.keys())

    @property
    def is_bimanual(self) -> bool:
        return len(self.arm_tcp_poses) >= 2

    def get_tcp(self, arm: str | None = None) -> np.ndarray:
        key = arm or self.active_arm
        return self.arm_tcp_poses[key].copy()

    def get_jaw(self, arm: str | None = None) -> float:
        key = arm or self.active_arm
        return float(self.arm_jaw_widths_m[key])

    def get_wrist(self, arm: str | None = None) -> CameraView | None:
        key = arm or self.active_arm
        vname = self.arm_wrist_views.get(key)
        if vname and vname in self.views:
            return self.views[vname]
        return self.wrist if key == self.active_arm else None


@runtime_checkable
class RobotAdapter(Protocol):
    """Hardware-agnostic execution & sensing interface implemented by sim or real robots."""

    @property
    def limits(self) -> WorkspaceLimits: ...

    @property
    def step_count(self) -> int: ...

    @property
    def max_steps(self) -> int: ...

    def observe(self) -> SensorFrame: ...

    def move_tcp(
        self,
        target_pose: np.ndarray,
        *,
        max_steps: int = 20,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.05,
        vel_scale: float = 1.0,
    ) -> SensorFrame: ...

    def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame: ...


@runtime_checkable
class BimanualRobotAdapter(RobotAdapter, Protocol):
    """Dual-arm extension of `RobotAdapter` for bimanual platforms (e.g., RoboTwin ALOHA)."""

    @property
    def arm_names(self) -> tuple[str, ...]: ...

    @property
    def active_arm(self) -> str: ...

    def select_arm(self, arm: str) -> None: ...

    def arm_limits(self, arm: str) -> WorkspaceLimits: ...

    def move_dual_tcp(
        self,
        left_pose: np.ndarray | None,
        right_pose: np.ndarray | None,
        *,
        max_steps: int = 20,
        vel_scale: float = 1.0,
    ) -> SensorFrame: ...

    def set_dual_gripper(
        self,
        left_close: bool | None,
        right_close: bool | None,
        *,
        steps: int = 12,
    ) -> SensorFrame: ...
