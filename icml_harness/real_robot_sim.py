"""Realistic MuJoCo 3.x Real-Robot Tabletop Simulation Platforms & Zero-Leakage Adapters.

Builds two high-fidelity tabletop simulation testbeds from official vendor CAD/URDF/MJCF assets:
  1. AgileX Piper (6-DoF) + Pika Gripper (100 mm parallel jaw + wrist RGB-D + third-person D435)
     Assets: `agilexrobotics/agx_arm_urdf/piper` + `agilexrobotics/pika_ros/src/pika_gripper_description`
  2. LimX Dynamics TRON 2 (`DACH_TRON2A`, dual 7-DoF arms + 4-bar parallel graspers + 2-DoF head
     carrying official Intel RealSense D455 + dual wrist RGB-D cameras)
     Assets: `limxdynamics/tron2-robot-description/tron2a/DACH_TRON2A`

Zero-Leakage Contract (identical to `libero_adapter.py` and `robotwin_adapter.py`):
  - `PiperPikaAdapter` (`RobotAdapter`) and `Tron2DualArmAdapter` (`BimanualRobotAdapter`) expose ONLY
    calibrated RGB-D streams (`PinholeCamera`), TCP poses, and physical jaw widths to Parallax.
  - All task definitions and official geometric success checks live strictly outside the policy
    inside `RealRobotEvalShell`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np

from .geometry import orthonormalize_rotation, pose_error, validate_pose
from .sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


TABLE_Z = 0.78


@dataclass(frozen=True)
class PropSpec:
    name: str
    kind: str  # banana | dustbin | plate | glasses_box | block | ball | button | wooden_block | coaster | pen | pen_holder | paper_ball | metal_cup | water_bottle | metal_tray | drawer
    pos: tuple[float, float]
    rgba: tuple[float, float, float, float]
    yaw_deg: float = 0.0
    size_scale: float = 1.0


@dataclass(frozen=True)
class RealRobotTaskSpec:
    platform: str  # piper_pika | tron2_dach
    task_name: str
    instruction: str
    props: tuple[PropSpec, ...]
    check_kind: str
    check_args: dict[str, object] = field(default_factory=dict)


PIPER_PIKA_TASKS: dict[str, RealRobotTaskSpec] = {
    # === 4-Task Real-World Purchased-Asset Benchmark (20-trial eval suite) ===
    "block_on_coaster": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="block_on_coaster",
        instruction="Pick up the wooden block and place it onto the blue coaster.",
        props=(
            PropSpec("wooden_block", "wooden_block", (0.03, 0.11), (0.82, 0.68, 0.48, 1.0), yaw_deg=12.0),
            PropSpec("coaster", "coaster", (0.10, -0.11), (0.14, 0.24, 0.50, 1.0)),
        ),
        check_kind="on_coaster",
        check_args={"pairs": [("wooden_block", "coaster")], "tol_xy": 0.068},
    ),
    "pen_into_holder": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="pen_into_holder",
        instruction="Pick up the blue pen and put it into the black pen holder.",
        props=(
            PropSpec("pen", "pen", (0.03, 0.12), (0.14, 0.34, 0.72, 1.0), yaw_deg=14.0),
            PropSpec("pen_holder", "pen_holder", (0.10, -0.12), (0.14, 0.16, 0.19, 1.0)),
        ),
        check_kind="in_holder",
        check_args={"items": ["pen"], "holder": "pen_holder"},
    ),
    "tidy_trash_to_bin": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="tidy_trash_to_bin",
        instruction="Put both the yellow banana and the white paper ball into the dark trash bin.",
        props=(
            PropSpec("banana", "banana", (0.01, 0.14), (0.95, 0.82, 0.12, 1.0), yaw_deg=12.0),
            PropSpec("paper_ball", "paper_ball", (0.14, 0.09), (0.95, 0.94, 0.90, 1.0)),
            PropSpec("dustbin", "dustbin", (0.09, -0.14), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana", "paper_ball"], "bin": "dustbin"},
    ),
    "serve_bottle_cup_tray": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="serve_bottle_cup_tray",
        instruction="Put both the blue water bottle and the silver metal cup onto the silver metal tray.",
        props=(
            PropSpec("water_bottle", "water_bottle", (0.02, 0.15), (0.32, 0.64, 0.90, 1.0)),
            PropSpec("metal_cup", "metal_cup", (0.15, 0.11), (0.64, 0.68, 0.73, 1.0)),
            PropSpec("metal_tray", "metal_tray", (0.09, -0.13), (0.56, 0.59, 0.64, 1.0)),
        ),
        check_kind="on_tray",
        check_args={"items": ["water_bottle", "metal_cup"], "tray": "metal_tray"},
    ),
    "drawer_open_put_block_close": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="drawer_open_put_block_close",
        instruction="Open the white drawer, put the wooden block inside the drawer, and close the drawer.",
        props=(
            PropSpec("drawer", "drawer_closed_cabinet", (0.24, 0.06), (0.95, 0.95, 0.93, 1.0), yaw_deg=-170.0),
            PropSpec("wooden_block", "wooden_block", (0.06, -0.14), (0.82, 0.68, 0.48, 1.0), yaw_deg=10.0),
        ),
        check_kind="open_put_close_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    "drawer_put_block_close": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="drawer_put_block_close",
        instruction="Pick up the wooden block, put it inside the open drawer, and push the drawer closed.",
        props=(
            PropSpec("drawer", "drawer_cabinet", (0.04, 0.17), (0.95, 0.95, 0.93, 1.0), yaw_deg=-90.0),
            PropSpec("wooden_block", "wooden_block", (0.11, -0.14), (0.82, 0.68, 0.48, 1.0), yaw_deg=10.0),
        ),
        check_kind="block_in_closed_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    "drawer_store_block": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="drawer_store_block",
        instruction="Open the white drawer, then pick up the wooden block and put it inside the open drawer.",
        props=(
            PropSpec("drawer", "drawer", (0.14, -0.10), (0.95, 0.95, 0.93, 1.0)),
            PropSpec("wooden_block", "wooden_block", (0.02, 0.12), (0.82, 0.68, 0.48, 1.0), yaw_deg=8.0),
        ),
        check_kind="in_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    # === Legacy 6-Task Exploratory Suite ===
    "pick_banana_to_dustbin": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="pick_banana_to_dustbin",
        instruction="Pick up the yellow banana and put it into the dark trash bin.",
        props=(
            PropSpec("banana", "banana", (0.04, 0.11), (0.95, 0.82, 0.12, 1.0), yaw_deg=18.0),
            PropSpec("dustbin", "dustbin", (0.12, -0.14), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana"], "bin": "dustbin"},
    ),
    "pick_cube_to_plate": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="pick_cube_to_plate",
        instruction="Pick up the red block and place it onto the white plate.",
        props=(
            PropSpec("red_block", "block", (0.03, 0.11), (0.86, 0.16, 0.16, 1.0)),
            PropSpec("plate", "plate", (0.10, -0.12), (0.93, 0.93, 0.90, 1.0)),
        ),
        check_kind="on_plate",
        check_args={"pairs": [("red_block", "plate")]},
    ),
    "glasses_box_to_plate": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="glasses_box_to_plate",
        instruction="Pick up the blue glasses case and place it onto the white plate.",
        props=(
            PropSpec("glasses_box", "glasses_box", (0.04, 0.12), (0.16, 0.38, 0.78, 1.0), yaw_deg=12.0),
            PropSpec("plate", "plate", (0.10, -0.13), (0.93, 0.93, 0.90, 1.0)),
        ),
        check_kind="on_plate",
        check_args={"pairs": [("glasses_box", "plate")], "tol_xy": 0.088},
    ),
    "stack_green_on_red": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="stack_green_on_red",
        instruction="Pick up the green block and stack it on top of the red block.",
        props=(
            PropSpec("green_block", "block", (0.04, 0.12), (0.16, 0.68, 0.24, 1.0), size_scale=0.95),
            PropSpec("red_block", "block", (0.08, -0.09), (0.86, 0.16, 0.16, 1.0)),
        ),
        check_kind="stack",
        check_args={"top": "green_block", "bottom": "red_block"},
    ),
    "press_red_button": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="press_red_button",
        instruction="Press down the red button on the table.",
        props=(
            PropSpec("button", "button", (0.08, 0.00), (0.88, 0.15, 0.15, 1.0)),
        ),
        check_kind="button",
        check_args={"button": "button"},
    ),
    "tidy_two_items_to_bin": RealRobotTaskSpec(
        platform="piper_pika",
        task_name="tidy_two_items_to_bin",
        instruction="Put both the yellow banana and the green ball into the dark trash bin.",
        props=(
            PropSpec("banana", "banana", (0.02, 0.14), (0.95, 0.82, 0.12, 1.0), yaw_deg=10.0),
            PropSpec("green_ball", "ball", (0.15, 0.09), (0.18, 0.72, 0.30, 1.0)),
            PropSpec("dustbin", "dustbin", (0.09, -0.14), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana", "green_ball"], "bin": "dustbin"},
    ),
}


TRON2_DACH_TASKS: dict[str, RealRobotTaskSpec] = {
    # === 4-Task Real-World Purchased-Asset Benchmark (20-trial eval suite) ===
    "block_on_coaster": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="block_on_coaster",
        instruction="Pick up the wooden block and place it onto the blue coaster.",
        props=(
            PropSpec("wooden_block", "wooden_block", (0.40, 0.15), (0.82, 0.68, 0.48, 1.0), yaw_deg=12.0),
            PropSpec("coaster", "coaster", (0.43, -0.09), (0.14, 0.24, 0.50, 1.0)),
        ),
        check_kind="on_coaster",
        check_args={"pairs": [("wooden_block", "coaster")], "tol_xy": 0.068},
    ),
    "pen_into_holder": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="pen_into_holder",
        instruction="Pick up the blue pen and put it into the black pen holder.",
        props=(
            PropSpec("pen", "pen", (0.40, -0.15), (0.14, 0.34, 0.72, 1.0), yaw_deg=-14.0),
            PropSpec("pen_holder", "pen_holder", (0.43, 0.09), (0.14, 0.16, 0.19, 1.0)),
        ),
        check_kind="in_holder",
        check_args={"items": ["pen"], "holder": "pen_holder"},
    ),
    "tidy_trash_to_bin": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="tidy_trash_to_bin",
        instruction="Put both the yellow banana on the left and the white paper ball on the right into the dark trash bin in the center.",
        props=(
            PropSpec("banana", "banana", (0.50, 0.16), (0.95, 0.82, 0.12, 1.0), yaw_deg=18.0),
            PropSpec("paper_ball", "paper_ball", (0.50, -0.16), (0.95, 0.94, 0.90, 1.0)),
            PropSpec("dustbin", "dustbin", (0.40, 0.00), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana", "paper_ball"], "bin": "dustbin"},
    ),
    "serve_bottle_cup_tray": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="serve_bottle_cup_tray",
        instruction="Put both the blue water bottle on the left and the silver metal cup on the right onto the silver metal tray in the center.",
        props=(
            PropSpec("water_bottle", "water_bottle", (0.53, 0.16), (0.32, 0.64, 0.90, 1.0)),
            PropSpec("metal_cup", "metal_cup", (0.53, -0.16), (0.64, 0.68, 0.73, 1.0)),
            PropSpec("metal_tray", "metal_tray", (0.40, 0.00), (0.56, 0.59, 0.64, 1.0)),
        ),
        check_kind="on_tray",
        check_args={"items": ["water_bottle", "metal_cup"], "tray": "metal_tray"},
    ),
    "drawer_open_put_block_close": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="drawer_open_put_block_close",
        instruction="Open the white drawer, put the wooden block inside the drawer, and close the drawer.",
        props=(
            PropSpec("drawer", "drawer_closed_cabinet", (0.55, 0.13), (0.95, 0.95, 0.93, 1.0), yaw_deg=-155.0),
            PropSpec("wooden_block", "wooden_block", (0.41, -0.15), (0.82, 0.68, 0.48, 1.0), yaw_deg=-10.0),
        ),
        check_kind="open_put_close_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    "drawer_put_block_close": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="drawer_put_block_close",
        instruction="Pick up the wooden block, put it inside the open drawer, and push the drawer closed.",
        props=(
            PropSpec("drawer", "drawer_cabinet", (0.54, 0.15), (0.95, 0.95, 0.93, 1.0), yaw_deg=-125.0),
            PropSpec("wooden_block", "wooden_block", (0.42, -0.14), (0.82, 0.68, 0.48, 1.0), yaw_deg=-10.0),
        ),
        check_kind="block_in_closed_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    "drawer_store_block": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="drawer_store_block",
        instruction="Open the white drawer on the left, then pick up the wooden block on the right and put it inside the open drawer.",
        props=(
            PropSpec("drawer", "drawer", (0.50, 0.12), (0.95, 0.95, 0.93, 1.0)),
            PropSpec("wooden_block", "wooden_block", (0.41, -0.16), (0.82, 0.68, 0.48, 1.0), yaw_deg=-10.0),
        ),
        check_kind="in_drawer",
        check_args={"item": "wooden_block", "drawer": "drawer"},
    ),
    # === Legacy 6-Task Exploratory Suite ===
    "banana_to_dustbin": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="banana_to_dustbin",
        instruction="Pick up the yellow banana and put it into the dark trash bin.",
        props=(
            PropSpec("banana", "banana", (0.40, -0.16), (0.95, 0.82, 0.12, 1.0), yaw_deg=-15.0),
            PropSpec("dustbin", "dustbin", (0.43, 0.07), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana"], "bin": "dustbin"},
    ),
    "glasses_box_to_plate": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="glasses_box_to_plate",
        instruction="Pick up the blue glasses case and place it onto the white plate.",
        props=(
            PropSpec("glasses_box", "glasses_box", (0.40, 0.17), (0.16, 0.38, 0.78, 1.0), yaw_deg=10.0),
            PropSpec("plate", "plate", (0.43, -0.07), (0.93, 0.93, 0.90, 1.0)),
        ),
        check_kind="on_plate",
        check_args={"pairs": [("glasses_box", "plate")], "tol_xy": 0.088},
    ),
    "dual_arm_sort_plates": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="dual_arm_sort_plates",
        instruction="Put the red block onto the left white plate and put the blue block onto the right white plate.",
        props=(
            PropSpec("red_block", "block", (0.38, 0.09), (0.86, 0.16, 0.16, 1.0)),
            PropSpec("left_plate", "plate", (0.45, 0.24), (0.93, 0.93, 0.90, 1.0)),
            PropSpec("blue_block", "block", (0.38, -0.09), (0.16, 0.40, 0.85, 1.0)),
            PropSpec("right_plate", "plate", (0.45, -0.24), (0.93, 0.93, 0.90, 1.0)),
        ),
        check_kind="on_plate",
        check_args={"pairs": [("red_block", "left_plate"), ("blue_block", "right_plate")]},
    ),
    "bimanual_tidy_to_bin": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="bimanual_tidy_to_bin",
        instruction="Put both the yellow banana on the left and the green ball on the right into the dark trash bin in the center.",
        props=(
            PropSpec("banana", "banana", (0.48, 0.19), (0.95, 0.82, 0.12, 1.0), yaw_deg=20.0),
            PropSpec("green_ball", "ball", (0.48, -0.19), (0.18, 0.72, 0.30, 1.0)),
            PropSpec("dustbin", "dustbin", (0.44, 0.00), (0.22, 0.28, 0.36, 1.0)),
        ),
        check_kind="in_bin",
        check_args={"items": ["banana", "green_ball"], "bin": "dustbin"},
    ),
    "stack_green_on_red": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="stack_green_on_red",
        instruction="Pick up the green block and stack it on top of the red block.",
        props=(
            PropSpec("green_block", "block", (0.40, 0.15), (0.16, 0.68, 0.24, 1.0), size_scale=0.95),
            PropSpec("red_block", "block", (0.41, -0.06), (0.86, 0.16, 0.16, 1.0)),
        ),
        check_kind="stack",
        check_args={"top": "green_block", "bottom": "red_block"},
    ),
    "press_button_then_place": RealRobotTaskSpec(
        platform="tron2_dach",
        task_name="press_button_then_place",
        instruction="First press down the red button on the table, then pick up the blue block and place it onto the white plate.",
        props=(
            PropSpec("button", "button", (0.39, -0.17), (0.88, 0.15, 0.15, 1.0)),
            PropSpec("blue_block", "block", (0.40, 0.17), (0.16, 0.40, 0.85, 1.0)),
            PropSpec("plate", "plate", (0.45, 0.00), (0.93, 0.93, 0.90, 1.0)),
        ),
        check_kind="button_and_plate",
        check_args={"button": "button", "pairs": [("blue_block", "plate")]},
    ),
}


def get_task_registry(platform: str) -> dict[str, RealRobotTaskSpec]:
    if platform == "piper_pika":
        return PIPER_PIKA_TASKS
    if platform == "tron2_dach":
        return TRON2_DACH_TASKS
    raise ValueError(f"Unknown real-robot platform '{platform}'; expected 'piper_pika' or 'tron2_dach'")


def _seg_seg_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact minimum 3D Euclidean distance between closed line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-9
    if D < eps:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a
    sc = 0.0 if abs(sN) < eps else sN / max(sD, eps)
    tc = 0.0 if abs(tN) < eps else tN / max(tD, eps)
    diff = w + sc * u - tc * v
    return float(np.linalg.norm(diff))


def _rpy_to_quat_wxyz(r: float, p: float, y: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _lookat_quat_wxyz(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """Compute MuJoCo OpenGL camera quaternion (w,x,y,z) looking from eye -> target (-Z forward, +Y up)."""
    up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up_v)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / float(np.linalg.norm(right))
    cam_up = np.cross(right, fwd)
    R = orthonormalize_rotation(np.column_stack((right, cam_up, -fwd)))
    from .geometry import rot_to_quat_wxyz

    q = rot_to_quat_wxyz(R)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _prop_xml(
    prop: PropSpec,
    table_z: float = TABLE_Z,
    seed_jitter: tuple[float, float] = (0.0, 0.0),
    yaw_jitter_deg: float = 0.0,
) -> str:
    x = prop.pos[0] + seed_jitter[0]
    y = prop.pos[1] + seed_jitter[1]
    rgba = f"{prop.rgba[0]:.3f} {prop.rgba[1]:.3f} {prop.rgba[2]:.3f} {prop.rgba[3]:.3f}"
    qw, qx, qy, qz = _rpy_to_quat_wxyz(0.0, 0.0, math.radians(prop.yaw_deg + yaw_jitter_deg))
    quat_s = f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"
    sc = float(prop.size_scale)

    if prop.kind in ("block", "wooden_block"):
        hs = (0.021 if prop.kind == "wooden_block" else 0.022) * sc
        z = table_z + hs + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_g" type="box" size="{hs:.4f} {hs:.4f} {hs:.4f}" rgba="{rgba}"
                mass="0.075" friction="1.5 0.04 0.01" condim="4" solref="0.008 1"/>
        </body>"""
    if prop.kind == "coaster":
        hx, hy, hz = 0.062 * sc, 0.062 * sc, 0.0035
        z = table_z + hz
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <geom name="{prop.name}_pad" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}"
                friction="1.3 0.03 0.01"/>
          <geom name="{prop.name}_border" type="box" pos="0 0 0.0005" size="{hx - 0.006:.4f} {hy - 0.006:.4f} {hz:.4f}"
                rgba="0.18 0.30 0.58 1.0" contype="0" conaffinity="0"/>
        </body>"""
    if prop.kind == "pen":
        # Thick tabletop marker/pen with silver tip and flat anti-roll clip
        r = 0.0092 * sc
        hl = 0.050 * sc
        z = table_z + r + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_barrel" type="box" size="{hl:.4f} {r:.4f} {r:.4f}" rgba="{rgba}"
                mass="0.035" friction="1.7 0.05 0.01" condim="4" solref="0.007 1"/>
          <geom name="{prop.name}_cap_ring" type="cylinder" pos="-{hl * 0.45:.4f} 0 0" euler="0 1.5708 0"
                size="{r * 1.08:.4f} 0.004" rgba="0.82 0.84 0.88 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_tip" type="cylinder" pos="{hl + 0.008:.4f} 0 0" euler="0 1.5708 0"
                size="{r * 0.55:.4f} 0.008" rgba="0.82 0.84 0.88 1.0" mass="0.004" friction="1.4 0.04 0.01"/>
          <geom name="{prop.name}_clip" type="box" pos="-{hl * 0.32:.4f} {r + 0.002:.4f} 0" size="0.022 0.0025 0.003"
                rgba="0.78 0.80 0.84 1.0" mass="0.003" friction="1.4 0.04 0.01"/>
        </body>"""
    if prop.kind == "pen_holder":
        # Black desktop wire-mesh style pen holder (open-top rectangular caddy)
        w = 0.044 * sc
        h = 0.042 * sc  # 8.4 cm tall
        t = 0.005
        z = table_z + 0.004
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_floor" type="box" pos="0 0 0" size="{w:.4f} {w:.4f} 0.004" rgba="{rgba}" friction="1.3 0.03 0.01"/>
          <geom name="{prop.name}_w1" type="box" pos="{w:.4f} 0 {h:.4f}" size="{t:.4f} {w:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w2" type="box" pos="-{w:.4f} 0 {h:.4f}" size="{t:.4f} {w:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w3" type="box" pos="0 {w:.4f} {h:.4f}" size="{w:.4f} {t:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w4" type="box" pos="0 -{w:.4f} {h:.4f}" size="{w:.4f} {t:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rim1" type="box" pos="{w:.4f} 0 {2 * h + 0.002:.4f}" size="{t * 1.15:.4f} {w + 0.003:.4f} 0.0025" rgba="0.32 0.35 0.40 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_rim2" type="box" pos="-{w:.4f} 0 {2 * h + 0.002:.4f}" size="{t * 1.15:.4f} {w + 0.003:.4f} 0.0025" rgba="0.32 0.35 0.40 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_rim3" type="box" pos="0 {w:.4f} {2 * h + 0.002:.4f}" size="{w + 0.003:.4f} {t * 1.15:.4f} 0.0025" rgba="0.32 0.35 0.40 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_rim4" type="box" pos="0 -{w:.4f} {2 * h + 0.002:.4f}" size="{w + 0.003:.4f} {t * 1.15:.4f} 0.0025" rgba="0.32 0.35 0.40 1.0" contype="0" conaffinity="0"/>
        </body>"""
    if prop.kind == "paper_ball":
        # Crumpled off-white paper ball (multi-faceted cluster for realistic look & firm jaw grip)
        r = 0.0195 * sc
        z = table_z + r + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_g1" type="box" size="{r:.4f} {r * 0.92:.4f} {r * 0.88:.4f}" rgba="{rgba}"
                mass="0.025" friction="1.6 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_g2" type="box" euler="0.45 0.55 0.35" size="{r * 0.86:.4f} {r * 0.82:.4f} {r * 0.86:.4f}"
                rgba="0.89 0.88 0.84 1.0" mass="0.008" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_g3" type="box" euler="-0.5 0.3 0.7" size="{r * 0.78:.4f} {r * 0.88:.4f} {r * 0.78:.4f}"
                rgba="0.97 0.96 0.93 1.0" mass="0.005" contype="0" conaffinity="0"/>
        </body>"""
    if prop.kind == "metal_cup":
        # Small brushed stainless-steel shot cup (一口杯) with dark recessed interior look
        r = 0.0245 * sc
        h = 0.028 * sc  # 5.6 cm tall
        z = table_z + h + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_body" type="cylinder" size="{r:.4f} {h:.4f}" rgba="{rgba}"
                mass="0.070" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_inner" type="cylinder" pos="0 0 {h - 0.001:.4f}" size="{r * 0.82:.4f} 0.002"
                rgba="0.32 0.34 0.37 1.0" contype="0" conaffinity="0"/>
        </body>"""
    if prop.kind == "water_bottle":
        # Tabletop water bottle (low-CoM sky-blue body, white label band, royal-blue screw cap)
        r = 0.023 * sc
        h = 0.048 * sc  # body height 9.6 cm + neck/cap 2.4 cm = 12.0 cm total
        z = table_z + h + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_base" type="cylinder" pos="0 0 -{h * 0.20:.4f}" size="{r:.4f} {h * 0.80:.4f}" rgba="{rgba}"
                mass="0.11" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_upper" type="cylinder" pos="0 0 {h * 0.65:.4f}" size="{r * 0.96:.4f} {h * 0.35:.4f}" rgba="{rgba}"
                mass="0.02" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_label" type="cylinder" pos="0 0 0.002" size="{r * 1.02:.4f} 0.016"
                rgba="0.96 0.97 0.99 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_cap" type="cylinder" pos="0 0 {h + 0.010:.4f}" size="{r * 0.56:.4f} 0.010"
                rgba="0.10 0.32 0.82 1.0" mass="0.006" friction="1.4 0.04 0.01"/>
        </body>"""
    if prop.kind == "metal_tray":
        # Rectangular brushed stainless-steel tray (铁盘, ~18 x 15 cm)
        hx, hy = 0.088 * sc, 0.078 * sc
        bh = 0.0045
        rh = 0.0085
        z = table_z + bh
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_base" type="box" size="{hx:.4f} {hy:.4f} {bh:.4f}" rgba="{rgba}" friction="1.3 0.03 0.01"/>
          <geom name="{prop.name}_rim1" type="box" pos="{hx - 0.004:.4f} 0 {rh:.4f}" size="0.0045 {hy:.4f} {rh:.4f}" rgba="0.38 0.41 0.46 1.0"/>
          <geom name="{prop.name}_rim2" type="box" pos="-{hx - 0.004:.4f} 0 {rh:.4f}" size="0.0045 {hy:.4f} {rh:.4f}" rgba="0.38 0.41 0.46 1.0"/>
          <geom name="{prop.name}_rim3" type="box" pos="0 {hy - 0.004:.4f} {rh:.4f}" size="{hx:.4f} 0.0045 {rh:.4f}" rgba="0.38 0.41 0.46 1.0"/>
          <geom name="{prop.name}_rim4" type="box" pos="0 -{hy - 0.004:.4f} {rh:.4f}" size="{hx:.4f} 0.0045 {rh:.4f}" rgba="0.38 0.41 0.46 1.0"/>
        </body>"""
    if prop.kind in ("drawer_cabinet", "drawer_closed_cabinet"):
        # Realistic 3-tier white desktop drawer organizer (matches user's exact 3-tier organizer photo!)
        # Bottom tier (0..5.2 cm) is stationary base; MIDDLE tier (5.2..11.2 cm) slides out along local +X
        # with a prominent horizontal dark pull bar at z=+8.6 cm above table (clear of tabletop so vertical jaws
        # straddle above & below cleanly!); top tier (11.2..16.8 cm) is stationary upper housing.
        hx, hy = 0.068 * sc, 0.076 * sc
        base_h = 0.072 * sc
        mid_h = 0.060 * sc
        top_h = 0.054 * sc
        z = table_z + 0.004
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <!-- Stationary bottom tier (elevates middle drawer handle cleanly above tabletop) -->
          <geom name="{prop.name}_bot_tier" type="box" pos="-0.006 0 {base_h * 0.5:.4f}" size="{hx - 0.006:.4f} {hy:.4f} {base_h * 0.5:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_bfront" type="box" pos="{hx - 0.011:.4f} 0 {base_h * 0.5:.4f}" size="0.003 {hy - 0.008:.4f} {base_h * 0.42:.4f}" rgba="0.86 0.84 0.78 1.0" contype="0" conaffinity="0"/>
          <!-- Middle tier outer walls (back, left, right, shelf above) -->
          <geom name="{prop.name}_back" type="box" pos="-{hx - 0.004:.4f} 0 {base_h + mid_h * 0.5:.4f}" size="0.004 {hy:.4f} {mid_h * 0.5:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_lwall" type="box" pos="0 {hy - 0.004:.4f} {base_h + mid_h * 0.5:.4f}" size="{hx:.4f} 0.004 {mid_h * 0.5:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rwall" type="box" pos="0 -{hy - 0.004:.4f} {base_h + mid_h * 0.5:.4f}" size="{hx:.4f} 0.004 {mid_h * 0.5:.4f}" rgba="{rgba}"/>
          <!-- Stationary upper tier (slightly recessed so angled pull approach clears top lip cleanly) -->
          <geom name="{prop.name}_top_tier" type="box" pos="-0.010 0 {base_h + mid_h + top_h * 0.5:.4f}" size="{hx - 0.010:.4f} {hy:.4f} {top_h * 0.5:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_ufront" type="box" pos="{hx - 0.019:.4f} 0 {base_h + mid_h + top_h * 0.5:.4f}" size="0.003 {hy - 0.008:.4f} {top_h * 0.42:.4f}" rgba="0.86 0.84 0.78 1.0" contype="0" conaffinity="0"/>
          <geom name="{prop.name}_uhandle" type="box" pos="{hx - 0.015:.4f} 0 {base_h + mid_h + top_h * 0.5:.4f}" size="0.003 0.020 0.007" rgba="0.98 0.98 0.98 1.0" contype="0" conaffinity="0"/>
          <!-- Active middle sliding drawer tray (slides out along local +X, starts CLOSED qpos=0.0) -->
          <body name="{prop.name}_tray" pos="0.004 0 {base_h + 0.004:.4f}">
            <joint name="{prop.name}_slide" type="slide" axis="1 0 0" range="0.0 0.118" damping="0.8" frictionloss="0.03"/>
            <geom name="{prop.name}_tfloor" type="box" pos="0 0 0.003" size="{hx - 0.011:.4f} {hy - 0.013:.4f} 0.003"
                  rgba="0.86 0.81 0.73 1.0" mass="0.12" friction="1.4 0.04 0.01"/>
            <geom name="{prop.name}_tfront" type="box" pos="{hx - 0.011:.4f} 0 0.024" size="0.0045 {hy - 0.011:.4f} 0.024"
                  rgba="0.78 0.84 0.90 1.0" mass="0.04" friction="1.3 0.03 0.01"/>
            <geom name="{prop.name}_tfront_edge" type="box" pos="{hx - 0.010:.4f} 0 0.048" size="0.005 {hy - 0.010:.4f} 0.0025"
                  rgba="0.24 0.27 0.32 1.0" contype="0" conaffinity="0"/>
            <!-- Prominent dark horizontal pull bar with generous finger clearance -->
            <geom name="{prop.name}_hpost_l" type="box" pos="{hx + 0.008:.4f} 0.036 0.026" size="0.016 0.0035 0.005"
                  rgba="0.22 0.25 0.30 1.0" mass="0.005" contype="0" conaffinity="0"/>
            <geom name="{prop.name}_hpost_r" type="box" pos="{hx + 0.008:.4f} -0.036 0.026" size="0.016 0.0035 0.005"
                  rgba="0.22 0.25 0.30 1.0" mass="0.005" contype="0" conaffinity="0"/>
            <geom name="{prop.name}_thandle" type="box" pos="{hx + 0.024:.4f} 0 0.026" size="0.011 0.044 0.011"
                  rgba="0.16 0.20 0.26 1.0" mass="0.015" friction="2.2 0.06 0.01" condim="4"/>
            <geom name="{prop.name}_tback" type="box" pos="-{hx - 0.013:.4f} 0 0.022" size="0.004 {hy - 0.013:.4f} 0.022"
                  rgba="0.80 0.84 0.88 1.0" mass="0.025"/>
            <geom name="{prop.name}_tl" type="box" pos="0 {hy - 0.015:.4f} 0.022" size="{hx - 0.012:.4f} 0.004 0.022"
                  rgba="0.80 0.84 0.88 1.0" mass="0.02"/>
            <geom name="{prop.name}_tr" type="box" pos="0 -{hy - 0.015:.4f} 0.022" size="{hx - 0.012:.4f} 0.004 0.022"
                  rgba="0.80 0.84 0.88 1.0" mass="0.02"/>
          </body>
        </body>"""
    if prop.kind == "drawer":
        # White desktop single-tier drawer box with smooth slide-out tray & dark pull handle facing -X
        hx, hy, hz = 0.068 * sc, 0.072 * sc, 0.044 * sc
        z = table_z + 0.004
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_bot" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} 0.004" rgba="{rgba}"/>
          <geom name="{prop.name}_top" type="box" pos="0 0 {2 * hz:.4f}" size="{hx:.4f} {hy:.4f} 0.004" rgba="{rgba}"/>
          <geom name="{prop.name}_back" type="box" pos="{hx - 0.004:.4f} 0 {hz:.4f}" size="0.004 {hy:.4f} {hz:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_lwall" type="box" pos="0 {hy - 0.004:.4f} {hz:.4f}" size="{hx:.4f} 0.004 {hz:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rwall" type="box" pos="0 -{hy - 0.004:.4f} {hz:.4f}" size="{hx:.4f} 0.004 {hz:.4f}" rgba="{rgba}"/>
          <body name="{prop.name}_tray" pos="-0.008 0 0.008">
            <joint name="{prop.name}_slide" type="slide" axis="-1 0 0" range="0.0 0.105" damping="1.8" frictionloss="0.15"/>
            <geom name="{prop.name}_tfloor" type="box" pos="0 0 0.003" size="{hx - 0.010:.4f} {hy - 0.011:.4f} 0.003"
                  rgba="0.88 0.86 0.82 1.0" mass="0.12" friction="1.2 0.03 0.01"/>
            <geom name="{prop.name}_tfront" type="box" pos="-{hx - 0.010:.4f} 0 0.030" size="0.004 {hy - 0.011:.4f} 0.030"
                  rgba="0.90 0.92 0.95 1.0" mass="0.04"/>
            <geom name="{prop.name}_tback" type="box" pos="{hx - 0.014:.4f} 0 0.025" size="0.004 {hy - 0.011:.4f} 0.025"
                  rgba="0.86 0.85 0.82 1.0" mass="0.03"/>
            <geom name="{prop.name}_tl" type="box" pos="0 {hy - 0.014:.4f} 0.025" size="{hx - 0.012:.4f} 0.004 0.025"
                  rgba="0.86 0.85 0.82 1.0" mass="0.02"/>
            <geom name="{prop.name}_tr" type="box" pos="0 -{hy - 0.014:.4f} 0.025" size="{hx - 0.012:.4f} 0.004 0.025"
                  rgba="0.86 0.85 0.82 1.0" mass="0.02"/>
            <geom name="{prop.name}_handle" type="box" pos="-{hx + 0.008:.4f} 0 0.034" size="0.010 0.024 0.009"
                  rgba="0.22 0.25 0.30 1.0" mass="0.02" friction="1.6 0.05 0.01" condim="4"/>
          </body>
        </body>"""
    if prop.kind == "banana":
        r = 0.017 * sc
        hl = 0.042 * sc
        z = table_z + r + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_g1" type="capsule" fromto="-{hl:.4f} -0.008 0 0.000 0.006 0" size="{r:.4f}"
                rgba="{rgba}" mass="0.05" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_g2" type="capsule" fromto="0.000 0.006 0 {hl:.4f} -0.008 0" size="{r:.4f}"
                rgba="{rgba}" mass="0.05" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
          <geom name="{prop.name}_stem" type="cylinder" pos="{hl + 0.010:.4f} -0.010 0.002" size="0.006 0.010"
                euler="0 1.4 0" rgba="0.35 0.25 0.12 1" mass="0.005" contype="0" conaffinity="0"/>
        </body>"""
    if prop.kind == "glasses_box":
        hx, hy, hz = 0.024 * sc, 0.058 * sc, 0.018 * sc
        z = table_z + hz + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat_s}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_g" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}"
                mass="0.11" friction="1.4 0.04 0.01" condim="4" solref="0.008 1"/>
        </body>"""
    if prop.kind == "ball":
        r = 0.021 * sc
        z = table_z + r + 0.001
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <freejoint name="{prop.name}_fj"/>
          <geom name="{prop.name}_g" type="box" size="{r * 0.92:.4f} {r * 0.92:.4f} {r * 0.92:.4f}" rgba="{rgba}"
                mass="0.05" friction="1.5 0.05 0.01" condim="4" solref="0.008 1"/>
        </body>"""
    if prop.kind == "plate":
        r = 0.085 * sc
        h = 0.005
        rim_h = 0.008
        z = table_z + h
        # Square-ish octagonal visual/collision ceramic plate with low rim
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_base" type="cylinder" size="{r:.4f} {h:.4f}" rgba="{rgba}" friction="1.2 0.03 0.01"/>
          <geom name="{prop.name}_rim1" type="box" pos="{r - 0.005:.4f} 0 {rim_h:.4f}" size="0.006 {r * 0.65:.4f} {rim_h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rim2" type="box" pos="-{r - 0.005:.4f} 0 {rim_h:.4f}" size="0.006 {r * 0.65:.4f} {rim_h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rim3" type="box" pos="0 {r - 0.005:.4f} {rim_h:.4f}" size="{r * 0.65:.4f} 0.006 {rim_h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_rim4" type="box" pos="0 -{r - 0.005:.4f} {rim_h:.4f}" size="{r * 0.65:.4f} 0.006 {rim_h:.4f}" rgba="{rgba}"/>
        </body>"""
    if prop.kind == "dustbin":
        w = 0.072 * sc
        h = 0.045 * sc  # half-height -> 9 cm tall desktop trash bin
        t = 0.006
        z = table_z + 0.004
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_floor" type="box" pos="0 0 0" size="{w:.4f} {w:.4f} 0.004" rgba="{rgba}" friction="1.2 0.03 0.01"/>
          <geom name="{prop.name}_w1" type="box" pos="{w:.4f} 0 {h:.4f}" size="{t:.4f} {w:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w2" type="box" pos="-{w:.4f} 0 {h:.4f}" size="{t:.4f} {w:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w3" type="box" pos="0 {w:.4f} {h:.4f}" size="{w:.4f} {t:.4f} {h:.4f}" rgba="{rgba}"/>
          <geom name="{prop.name}_w4" type="box" pos="0 -{w:.4f} {h:.4f}" size="{w:.4f} {t:.4f} {h:.4f}" rgba="{rgba}"/>
        </body>"""
    if prop.kind == "button":
        z = table_z + 0.012
        return f"""
        <body name="{prop.name}" pos="{x:.4f} {y:.4f} {z:.4f}">
          <geom name="{prop.name}_housing" type="box" size="0.038 0.038 0.012" rgba="0.20 0.22 0.25 1.0"/>
          <body name="{prop.name}_cap" pos="0 0 0.022">
            <joint name="{prop.name}_slide" type="slide" axis="0 0 1" range="-0.015 0.0" stiffness="22" damping="3.0"/>
            <geom name="{prop.name}_cap_g" type="cylinder" size="0.026 0.012" rgba="{rgba}" mass="0.04" friction="1.0 0.03 0.01"/>
          </body>
        </body>"""
    raise ValueError(f"Unknown prop kind: {prop.kind}")


def _sample_prop_jitters(
    props: tuple[PropSpec, ...],
    rng: np.random.Generator,
    seed: int,
    *,
    xy_range: float = 0.024,
    min_sep: float = 0.140,
) -> list[tuple[tuple[float, float], float]]:
    """Sample collision-free XY & yaw jitters across randomized trials (seed=0 uses canonical pose)."""
    if int(seed) == 0:
        return [((0.0, 0.0), 0.0) for _ in props]
    static_kinds = {"dustbin", "plate", "coaster", "pen_holder", "metal_tray", "drawer", "drawer_cabinet", "drawer_closed_cabinet", "button"}
    placed: list[tuple[float, float]] = []
    out: list[tuple[tuple[float, float], float]] = []
    for prop in props:
        r_xy = xy_range * (0.75 if prop.kind in static_kinds else 1.0)
        best_j = (0.0, 0.0)
        for _ in range(40):
            jx = float(rng.uniform(-r_xy, r_xy))
            jy = float(rng.uniform(-r_xy, r_xy))
            cx, cy = prop.pos[0] + jx, prop.pos[1] + jy
            if all(math.hypot(cx - px, cy - py) >= min_sep for px, py in placed):
                best_j = (jx, jy)
                break
        placed.append((prop.pos[0] + best_j[0], prop.pos[1] + best_j[1]))
        if prop.kind in static_kinds:
            yaw_j = 0.0
        elif prop.kind in ("pen", "banana", "glasses_box"):
            yaw_j = float(rng.uniform(-22.0, 22.0))
        else:
            yaw_j = float(rng.uniform(-35.0, 35.0))
        out.append((best_j, yaw_j))
    return out


def build_piper_pika_scene_xml(
    assets_root: str | Path,
    task: RealRobotTaskSpec,
    *,
    seed: int = 0,
) -> str:
    """Construct complete MuJoCo 3.x XML for AgileX Piper (6-DoF) + official Pika Gripper."""
    root = Path(assets_root).resolve()
    piper_mesh = (root / "piper" / "meshes").as_posix()
    pika_mesh = (root / "pika_gripper" / "meshes").as_posix()

    rng = np.random.default_rng(1000 + int(seed))
    jitters = _sample_prop_jitters(task.props, rng, seed, xy_range=0.022, min_sep=0.135)
    props_xml = [
        _prop_xml(prop, TABLE_Z, jit, yaw_jitter_deg=yj)
        for prop, (jit, yj) in zip(task.props, jitters)
    ]

    # Official Piper joint quaternions derived from piper_description.urdf exact rpy values
    q_j2 = _rpy_to_quat_wxyz(1.5707963, -0.1357866, -3.1415926)
    q_j3 = _rpy_to_quat_wxyz(0.0, 0.0, -1.7938494)
    q_j4 = _rpy_to_quat_wxyz(1.5707963, 0.0, 0.0)
    q_j5 = _rpy_to_quat_wxyz(-1.5707963, 0.0, 0.0)
    q_j6 = _rpy_to_quat_wxyz(1.5707963, 0.0, 0.0)
    # Mount Pika Gripper (+X forward) onto Piper link6 (+Z forward)
    q_pika = _rpy_to_quat_wxyz(0.0, -1.5707963, 0.0)

    # Third-person lab RealSense D435 camera overlooking table + Piper arm
    # For front-facing articulated drawer tasks, use the side-quarter tripod viewpoint (matching real lab photo!)
    has_closed_drawer = any(p.kind == "drawer_closed_cabinet" for p in task.props)
    if has_closed_drawer:
        cam_eye = np.array([-0.14, -0.54, 1.24], dtype=np.float64)
        cam_tgt = np.array([0.08, 0.02, 0.85], dtype=np.float64)
    else:
        cam_eye = np.array([0.52, -0.22, 1.32], dtype=np.float64)
        cam_tgt = np.array([0.04, 0.00, 0.81], dtype=np.float64)
    q_head = _lookat_quat_wxyz(cam_eye, cam_tgt)

    # Spectator overview camera (not exposed to policy)
    ov_eye = np.array([0.55, 0.42, 1.28], dtype=np.float64)
    ov_tgt = np.array([-0.02, 0.00, 0.88], dtype=np.float64)
    q_ov = _lookat_quat_wxyz(ov_eye, ov_tgt)

    # Pika built-in wrist camera on gripper_base_link looking along +X toward fingertips (0.14, 0, 0.006)
    q_wrist = _lookat_quat_wxyz(
        np.array([0.045, 0.0, 0.052]),
        np.array([0.165, 0.0, 0.006]),
        up=np.array([0.0, 0.0, 1.0]),
    )

    def _qs(q: tuple[float, float, float, float]) -> str:
        return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"

    return f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="piper_pika_tabletop">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="3"/>
  <size njmax="4000" nconmax="1000"/>
  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/>
    <map znear="0.02" zfar="12.0"/>
  </visual>
  <asset>
    <mesh name="piper_base" file="{piper_mesh}/base_link.stl"/>
    <mesh name="piper_link1" file="{piper_mesh}/link1.stl"/>
    <mesh name="piper_link2" file="{piper_mesh}/link2.stl"/>
    <mesh name="piper_link3" file="{piper_mesh}/link3.stl"/>
    <mesh name="piper_link4" file="{piper_mesh}/link4.stl"/>
    <mesh name="piper_link5" file="{piper_mesh}/link5.stl"/>
    <mesh name="piper_link6" file="{piper_mesh}/link6.stl"/>
    <mesh name="pika_base" file="{pika_mesh}/gripper_base_link.STL"/>
    <mesh name="pika_left" file="{pika_mesh}/gripper_left_link.STL"/>
    <mesh name="pika_right" file="{pika_mesh}/gripper_right_link.STL"/>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.86 0.87 0.89" rgb2="0.78 0.80 0.82" width="256" height="256"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="6 6" texuniform="true" reflectance="0.05"/>
    <texture name="tex_wood" type="2d" builtin="flat" rgb1="0.76 0.64 0.50" width="64" height="64"/>
    <material name="mat_wood" texture="tex_wood" specular="0.08" shininess="0.2"/>
  </asset>
  <default>
    <joint damping="1.5" armature="0.02"/>
    <geom friction="1.1 0.03 0.01" solref="0.008 1"/>
  </default>
  <worldbody>
    <light pos="0.3 -0.4 2.4" dir="-0.1 0.15 -1" diffuse="0.85 0.85 0.85" specular="0.2 0.2 0.2" castshadow="false"/>
    <light pos="-0.4 0.5 2.2" dir="0.2 -0.2 -1" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 0.01" material="mat_floor"/>

    <!-- Realistic lab workbench (opaque wood surface strictly at z = {TABLE_Z:.3f} m) -->
    <body name="workbench" pos="0.0 0.0 0.0">
      <geom name="table_top" type="box" pos="0.0 0.0 {TABLE_Z - 0.02:.4f}" size="0.46 0.36 0.02" material="mat_wood" rgba="0.76 0.64 0.50 1.0" friction="1.1 0.03 0.01"/>
      <geom name="leg_1" type="box" pos="-0.40 -0.30 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1"/>
      <geom name="leg_2" type="box" pos="0.40 -0.30 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1"/>
      <geom name="leg_3" type="box" pos="-0.40 0.30 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1"/>
      <geom name="leg_4" type="box" pos="0.40 0.30 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1"/>
    </body>

    <!-- Calibrated third-person RealSense D435 camera -->
    <camera name="head_camera" pos="{cam_eye[0]:.4f} {cam_eye[1]:.4f} {cam_eye[2]:.4f}" quat="{_qs(q_head)}" fovy="52"/>
    <camera name="overview_camera" pos="{ov_eye[0]:.4f} {ov_eye[1]:.4f} {ov_eye[2]:.4f}" quat="{_qs(q_ov)}" fovy="50"/>

    <!-- Official AgileX Piper (6-DoF) + Pika Gripper mounted on workbench -->
    <body name="piper_base_link" pos="-0.31 0.0 {TABLE_Z:.4f}">
      <geom name="piper_base_vis" type="mesh" mesh="piper_base" rgba="0.18 0.20 0.23 1" contype="0" conaffinity="0"/>
      <body name="piper_link1" pos="0 0 0.123" gravcomp="1">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-2.61799 2.61799"/>
        <inertial pos="0.0003 -0.0004 -0.0035" mass="0.71" diaginertia="0.0005 0.0004 0.0005"/>
        <geom name="piper_l1_vis" type="mesh" mesh="piper_link1" rgba="0.24 0.26 0.30 1" contype="0" conaffinity="0"/>
        <body name="piper_link2" pos="0 0 0" quat="{_qs(q_j2)}" gravcomp="1">
          <joint name="joint2" type="hinge" axis="0 0 1" range="0.0 3.14159"/>
          <inertial pos="0.2185 -0.0086 0.0013" mass="1.16" diaginertia="0.0011 0.0676 0.0676"/>
          <geom name="piper_l2_vis" type="mesh" mesh="piper_link2" rgba="0.20 0.22 0.26 1" contype="0" conaffinity="0"/>
          <body name="piper_link3" pos="0.28503 0 0" quat="{_qs(q_j3)}" gravcomp="1">
            <joint name="joint3" type="hinge" axis="0 0 1" range="-2.96706 0.0"/>
            <inertial pos="-0.020 -0.148 -0.0005" mass="0.50" diaginertia="0.0135 0.0005 0.0136"/>
            <geom name="piper_l3_vis" type="mesh" mesh="piper_link3" rgba="0.26 0.28 0.32 1" contype="0" conaffinity="0"/>
            <body name="piper_link4" pos="-0.02198 -0.25075 0" quat="{_qs(q_j4)}" gravcomp="1">
              <joint name="joint4" type="hinge" axis="0 0 1" range="-1.74533 1.74533"/>
              <inertial pos="0.0001 -0.0008 -0.0039" mass="0.38" diaginertia="0.0002 0.0002 0.0002"/>
              <geom name="piper_l4_vis" type="mesh" mesh="piper_link4" rgba="0.20 0.22 0.26 1" contype="0" conaffinity="0"/>
              <body name="piper_link5" pos="0 0 0" quat="{_qs(q_j5)}" gravcomp="1">
                <joint name="joint5" type="hinge" axis="0 0 1" range="-1.22173 1.22173"/>
                <inertial pos="0.0002 -0.0610 -0.0023" mass="0.383" diaginertia="0.0017 0.0002 0.0017"/>
                <geom name="piper_l5_vis" type="mesh" mesh="piper_link5" rgba="0.26 0.28 0.32 1" contype="0" conaffinity="0"/>
                <body name="piper_link6" pos="0.00008826 -0.091 0" quat="{_qs(q_j6)}" gravcomp="1">
                  <joint name="joint6" type="hinge" axis="0 0 1" range="-2.96706 2.96706"/>
                  <inertial pos="0.0013 0 -0.0034" mass="0.02" diaginertia="0.00001 0.00001 0.00001"/>
                  <geom name="piper_l6_vis" type="mesh" mesh="piper_link6" rgba="0.72 0.74 0.77 1" contype="0" conaffinity="0"/>

                  <!-- Official AgileX Pika Gripper mounted on Piper flange -->
                  <body name="pika_base_link" pos="0 0 0.005" quat="{_qs(q_pika)}" gravcomp="1">
                    <inertial pos="0.0375 0 0.0084" mass="0.19" diaginertia="0.00022 0.00014 0.00011"/>
                    <geom name="pika_base_vis" type="mesh" mesh="pika_base" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>
                    <camera name="wrist_cam" pos="0.045 0.0 0.052" quat="{_qs(q_wrist)}" fovy="62"/>
                    <!-- Standard Parallax TCP frame: X = jaw closing (+Y_pika), Y = +Z_pika, Z = X x Y = +X_pika (toward fingertips!) -->
                    <site name="tcp_site" pos="0.138 0.0 0.0064" xyaxes="0 1 0 0 0 1" size="0.005" rgba="0 1 0 0"/>

                    <body name="pika_left_finger" pos="0.0815 0.050 0.0064">
                      <joint name="gripper_left_joint" type="slide" axis="0 1 0" range="-0.047 0.0" damping="1.0"/>
                      <inertial pos="0.033 -0.015 -0.006" mass="0.034" diaginertia="0.00002 0.00003 0.00004"/>
                      <geom name="pika_left_vis" type="mesh" mesh="pika_left" pos="0 0.0385 0" rgba="0.88 0.42 0.12 1" contype="0" conaffinity="0"/>
                      <geom name="pika_left_pad" type="box" pos="0.054 -0.003 0.0" size="0.022 0.004 0.014"
                            rgba="0.12 0.12 0.14 0.0" friction="2.0 0.05 0.01" condim="4" solref="0.006 1"/>
                    </body>
                    <body name="pika_right_finger" pos="0.0815 -0.050 0.0064">
                      <joint name="gripper_right_joint" type="slide" axis="0 1 0" range="0.0 0.047" damping="1.0"/>
                      <inertial pos="0.033 0.015 -0.006" mass="0.034" diaginertia="0.00002 0.00003 0.00004"/>
                      <geom name="pika_right_vis" type="mesh" mesh="pika_right" pos="0 -0.0385 0" rgba="0.88 0.42 0.12 1" contype="0" conaffinity="0"/>
                      <geom name="pika_right_pad" type="box" pos="0.054 0.003 0.0" size="0.022 0.004 0.014"
                            rgba="0.12 0.12 0.14 0.0" friction="2.0 0.05 0.01" condim="4" solref="0.006 1"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Task Props -->
    {''.join(props_xml)}
  </worldbody>

  <actuator>
    <position name="act_j1" joint="joint1" kp="350" kv="35" forcerange="-80 80"/>
    <position name="act_j2" joint="joint2" kp="420" kv="42" forcerange="-100 100"/>
    <position name="act_j3" joint="joint3" kp="350" kv="35" forcerange="-80 80"/>
    <position name="act_j4" joint="joint4" kp="220" kv="22" forcerange="-40 40"/>
    <position name="act_j5" joint="joint5" kp="220" kv="22" forcerange="-40 40"/>
    <position name="act_j6" joint="joint6" kp="180" kv="18" forcerange="-30 30"/>
    <position name="act_grip_l" joint="gripper_left_joint" kp="260" kv="18" forcerange="-35 35" ctrlrange="-0.048 0.0"/>
    <position name="act_grip_r" joint="gripper_right_joint" kp="260" kv="18" forcerange="-35 35" ctrlrange="0.0 0.048"/>
  </actuator>
</mujoco>
"""


def build_tron2_dach_scene_xml(
    assets_root: str | Path,
    task: RealRobotTaskSpec,
    *,
    seed: int = 0,
) -> str:
    """Adapt official `DACH_TRON2A/xml/robot_grasper.xml` into a realistic tabletop scene."""
    root = Path(assets_root).resolve()
    tron_xml_path = root / "tron2_dach" / "xml" / "robot_grasper.xml"
    tron_mesh_dir = (root / "tron2_dach" / "meshes").as_posix()

    tree = ET.parse(tron_xml_path)
    mj = tree.getroot()

    # Point meshdir directly to absolute path so XML can load from anywhere
    comp = mj.find("compiler")
    if comp is not None:
        comp.set("meshdir", tron_mesh_dir)
    opt = mj.find("option")
    if opt is not None:
        opt.set("timestep", "0.002")
        opt.set("noslip_iterations", "3")

    # Add nice lighting & visual clipping
    vis = mj.find("visual")
    if vis is None:
        vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "headlight", ambient="0.45 0.45 0.45", diffuse="0.55 0.55 0.55", specular="0.15 0.15 0.15")
    ET.SubElement(vis, "map", znear="0.02", zfar="12.0")

    asset = mj.find("asset")
    assert asset is not None
    ET.SubElement(asset, "texture", name="tex_wood", type="2d", builtin="flat", rgb1="0.76 0.64 0.50", width="64", height="64")
    ET.SubElement(asset, "material", name="mat_wood", texture="tex_wood", specular="0.08", shininess="0.2")

    wb = mj.find("worldbody")
    assert wb is not None

    # Remove debug mocap target spheres
    for child in list(wb):
        if child.tag == "body" and child.get("name") in ("target_left_body", "target_right_body"):
            wb.remove(child)

    # Fix TRON 2 base stand rigidly (remove free joint on base_Link), reduce static frictionloss for
    # smooth servo tracking, and disable arm-link STL collision clutter while keeping crisp jaw pads!
    base_body = wb.find("./body[@name='base_Link']")
    assert base_body is not None
    for ch in list(base_body):
        if ch.tag == "joint" and ch.get("type") == "free":
            base_body.remove(ch)

    for jnt in base_body.iter("joint"):
        if jnt.get("frictionloss") is not None:
            jnt.set("frictionloss", "0.08")
        if jnt.get("damping") is not None and "grasper" not in jnt.get("name", ""):
            jnt.set("damping", "1.5")

    for body in base_body.iter("body"):
        bname = body.get("name", "")
        # Enable firmware-equivalent gravity compensation on robot arm/head links (NOT on tabletop props!)
        body.set("gravcomp", "1")
        if "jaw_" not in bname:
            for g in body.findall("geom"):
                if g.get("class") == "collision" or g.get("type") == "box":
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
        else:
            for g in body.findall("geom"):
                if g.get("class") == "collision":
                    g.set("contype", "0")
                    g.set("conaffinity", "0")

    # Add TCP sites, wrist cameras (MuJoCo camera looks along local -Z -> quat="1 0 0 0" looks straight down between jaws!), and jaw pads
    q_w_s = "1 0 0 0"

    # Tilt official head D455 slightly downward inside d455_Link so the entire front workbench is centered!
    d455_cam = base_body.find(".//camera[@name='d455_depth']")
    if d455_cam is not None:
        d455_cam.set("fovy", "66")

    for side, s_tag in (("L", "left"), ("R", "right")):
        # Dedicated cross-arm physical collision bitmask: Left=2 collides strictly with Right=4 (and vice versa),
        # preventing false intra-arm self-collision while enforcing true physical left-arm <-> right-arm collision!
        ct = "2" if side == "L" else "4"
        ca = "4" if side == "L" else "2"
        upper_b = base_body.find(f".//body[@name='proximal_yaw_{side}_Link']")
        if upper_b is not None:
            ET.SubElement(
                upper_b, "geom", name=f"col_{side}_upper", type="capsule",
                fromto="0 0 -0.02 0 0 -0.20", size="0.046",
                rgba="0 0 0 0", contype=ct, conaffinity=ca,
            )
        fore_b = base_body.find(f".//body[@name='wrist_yaw_{side}_Link']")
        if fore_b is not None:
            ET.SubElement(
                fore_b, "geom", name=f"col_{side}_forearm", type="capsule",
                fromto="0 0 -0.01 0 0 -0.17", size="0.040",
                rgba="0 0 0 0", contype=ct, conaffinity=ca,
            )
        gbase = base_body.find(f".//body[@name='grasper_base_{side}_Link']")
        assert gbase is not None
        ET.SubElement(
            gbase, "geom", name=f"col_{side}_hand", type="capsule",
            fromto="0 0 -0.01 0 0 -0.13", size="0.042",
            rgba="0 0 0 0", contype=ct, conaffinity=ca,
        )
        # Standard Parallax TCP frame: X = +Y_base (jaw closing), Y = +X_base, Z = X x Y = -Z_base (toward fingertips!)
        ET.SubElement(
            gbase,
            "site",
            name=f"tcp_{s_tag}",
            pos="0.0 0.0 -0.145",
            xyaxes="0 1 0 1 0 0",
            size="0.005",
            rgba="0 1 0 0",
        )
        ET.SubElement(
            gbase,
            "camera",
            name=f"cam_{s_tag}_wrist",
            pos="0.052 0.0 -0.035",
            quat=q_w_s,
            fovy="62",
        )
        for jside, y_off in (("left", -0.004), ("right", 0.004)):
            jbody = gbase.find(f".//body[@name='grasper_{side}_jaw_{jside}_Link']")
            if jbody is not None:
                ET.SubElement(
                    jbody,
                    "geom",
                    name=f"pad_{side}_{jside}",
                    type="box",
                    pos=f"0.0 {y_off:.4f} -0.032",
                    size="0.013 0.004 0.022",
                    rgba="0.1 0.1 0.1 0.0",
                    friction="2.0 0.05 0.01",
                    condim="4",
                    solref="0.006 1",
                )

    # Add realistic front workbench (explicit opaque alpha=1.0 to override TRON2 default geom alpha=0.5!)
    ov_eye = np.array([1.15, 0.62, 1.48], dtype=np.float64)
    ov_tgt = np.array([0.32, 0.00, 0.96], dtype=np.float64)
    q_ov = _lookat_quat_wxyz(ov_eye, ov_tgt)
    ET.SubElement(
        wb,
        "camera",
        name="overview_camera",
        pos=f"{ov_eye[0]:.4f} {ov_eye[1]:.4f} {ov_eye[2]:.4f}",
        quat=f"{q_ov[0]:.6f} {q_ov[1]:.6f} {q_ov[2]:.6f} {q_ov[3]:.6f}",
        fovy="52",
    )

    table_xml = f"""
    <body name="workbench" pos="0.50 0.0 0.0">
      <geom name="table_top" type="box" pos="0.0 0.0 {TABLE_Z - 0.02:.4f}" size="0.34 0.44 0.02" material="mat_wood" rgba="0.76 0.64 0.50 1.0" friction="1.1 0.03 0.01"/>
      <geom name="leg_1" type="box" pos="-0.28 -0.38 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1.0"/>
      <geom name="leg_2" type="box" pos="0.28 -0.38 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1.0"/>
      <geom name="leg_3" type="box" pos="-0.28 0.38 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1.0"/>
      <geom name="leg_4" type="box" pos="0.28 0.38 {(TABLE_Z - 0.04) * 0.5:.4f}" size="0.025 0.025 {(TABLE_Z - 0.04) * 0.5:.4f}" rgba="0.25 0.27 0.30 1.0"/>
    </body>"""
    wb.append(ET.fromstring(table_xml))

    rng = np.random.default_rng(2000 + int(seed))
    jitters = _sample_prop_jitters(task.props, rng, seed, xy_range=0.024, min_sep=0.145)
    for prop, (jit, yj) in zip(task.props, jitters):
        wb.append(ET.fromstring(_prop_xml(prop, TABLE_Z, jit, yaw_jitter_deg=yj).strip()))

    # Replace raw torque <motor> actuators with smooth high-gain PD <position> servos
    act = mj.find("actuator")
    if act is not None:
        mj.remove(act)
    new_act = ET.SubElement(mj, "actuator")
    arm_gains = [
        ("proximal_pitch", 750, 70, 150),
        ("proximal_roll", 750, 70, 150),
        ("proximal_yaw", 520, 50, 60),
        ("elbow", 550, 52, 70),
        ("wrist_yaw", 260, 26, 20),
        ("wrist_pitch", 260, 26, 20),
        ("wrist_roll", 260, 26, 20),
    ]
    for side in ("L", "R"):
        for jbase, kp, kv, frc in arm_gains:
            ET.SubElement(
                new_act,
                "position",
                name=f"act_{jbase}_{side}",
                joint=f"{jbase}_{side}_Joint",
                kp=str(kp),
                kv=str(kv),
                forcerange=f"-{frc} {frc}",
            )
    ET.SubElement(
        new_act,
        "position",
        name="act_grasper_L",
        joint="grasper_L_drive_Joint",
        kp="38.0",
        kv="2.5",
        forcerange="-8.0 8.0",
        ctrlrange="-0.095 0.773",
    )
    ET.SubElement(
        new_act,
        "position",
        name="act_grasper_R",
        joint="grasper_R_drive_Joint",
        kp="38.0",
        kv="2.5",
        forcerange="-8.0 8.0",
        ctrlrange="-0.095 0.773",
    )
    ET.SubElement(new_act, "position", name="act_head_pitch", joint="head_pitch_Joint", kp="80", kv="12", forcerange="-20 20")
    ET.SubElement(new_act, "position", name="act_head_yaw", joint="head_yaw_Joint", kp="80", kv="12", forcerange="-20 20")

    # Remove old motor-referencing sensors so MuJoCo compiles cleanly
    sens = mj.find("sensor")
    if sens is not None:
        mj.remove(sens)

    return ET.tostring(mj, encoding="unicode")


class _MuJoCoRealRobotBase:
    """Shared MuJoCo 3.x RGB-D camera calibration + DLS Jacobian IK execution engine."""

    def __init__(
        self,
        xml_str: str,
        *,
        image_size: int = 384,
        max_steps: int = 260,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        import mujoco

        self._mj = mujoco
        self._model = mujoco.MjModel.from_xml_string(xml_str)
        self._data = mujoco.MjData(self._model)
        self._ik_data = mujoco.MjData(self._model)
        self._image_size = int(image_size)
        self._renderer = mujoco.Renderer(self._model, height=self._image_size, width=self._image_size)
        self._max_steps = int(max_steps)
        self._step_count = 0
        self._on_step = on_step
        self._substeps_per_step = 15  # 30 ms per control tick at dt=0.002

    def close(self) -> None:
        if getattr(self, "_renderer", None) is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def _render_camera(self, cam_name: str, *, include_depth: bool = True) -> CameraView:
        mj = self._mj
        cam_id = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            raise KeyError(f"MuJoCo camera '{cam_name}' not found")
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self._data, camera=cam_name)
        rgb = np.ascontiguousarray(self._renderer.render(), dtype=np.uint8)
        depth_m = None
        if include_depth:
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self._data, camera=cam_name)
            depth_m = np.ascontiguousarray(self._renderer.render(), dtype=np.float64)
            self._renderer.disable_depth_rendering()

        h = w = self._image_size
        fovy = float(self._model.cam_fovy[cam_id])
        fy = (0.5 * h) / math.tan(math.radians(fovy) * 0.5)
        K = np.array([[fy, 0.0, (w - 1) * 0.5], [0.0, fy, (h - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_gl = np.asarray(self._data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        R_opt = orthonormalize_rotation(R_gl @ np.diag([1.0, -1.0, -1.0]))
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_opt
        T_wc[:3, 3] = np.asarray(self._data.cam_xpos[cam_id], dtype=np.float64)
        return CameraView(
            name=cam_name,
            rgb=rgb,
            depth_m=depth_m,
            camera=PinholeCamera(K=K, T_world_camera=T_wc, width=w, height=h),
        )

    def _site_pose(self, site_name: str) -> np.ndarray:
        mj = self._mj
        sid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, site_name)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = orthonormalize_rotation(np.asarray(self._data.site_xmat[sid], dtype=np.float64).reshape(3, 3))
        T[:3, 3] = np.asarray(self._data.site_xpos[sid], dtype=np.float64)
        return T

    def _step_physics(self, n_ticks: int = 1) -> None:
        mj = self._mj
        for _ in range(max(1, int(n_ticks))):
            if self._step_count >= self._max_steps:
                raise RuntimeError(f"Real-robot action budget exhausted ({self._step_count}/{self._max_steps})")
            for _ in range(self._substeps_per_step):
                mj.mj_step(self._model, self._data)
            self._step_count += 1
            if self._on_step is not None:
                self._on_step(self._step_count)

    def _solve_kinematic_ik(
        self,
        site_name: str,
        target_pose: np.ndarray,
        joint_ids: list[int],
        home_q: np.ndarray,
        *,
        allow_jaw_flip: bool = True,
        extra_seeds: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Solve exact multi-start damped-least-squares IK on scratch MjData (identical to real robot IK)."""
        mj = self._mj
        sid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, site_name)
        tgt = validate_pose(target_pose)
        qpos_cols = [int(self._model.jnt_qposadr[j]) for j in joint_ids]
        dof_cols = [int(self._model.jnt_dofadr[j]) for j in joint_ids]
        q_cur = np.array([float(self._data.qpos[c]) for c in qpos_cols], dtype=np.float64)

        # Symmetric 2-finger parallel grippers are physically identical under 180 deg rotation about TCP Z!
        tgt_variants = [tgt]
        if allow_jaw_flip:
            tgt_flip = tgt.copy()
            tgt_flip[:3, :3] = tgt[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            tgt_variants.append(tgt_flip)

        seeds = [q_cur, np.asarray(home_q, dtype=np.float64)]
        if extra_seeds:
            seeds.extend(np.asarray(s, dtype=np.float64) for s in extra_seeds)
        posture_ref = np.asarray(extra_seeds[0], dtype=np.float64) if extra_seeds else np.asarray(home_q, dtype=np.float64)
        best_q = q_cur.copy()
        best_cost = float("inf")
        best_ep = float("inf")
        best_er = float("inf")

        for tgt_v in tgt_variants:
            for q_seed in seeds:
                self._ik_data.qpos[:] = self._data.qpos[:]
                for k, c in enumerate(qpos_cols):
                    self._ik_data.qpos[c] = float(q_seed[k])
                mj.mj_forward(self._model, self._ik_data)

                for _ in range(130):
                    cur_p = self._ik_data.site_xpos[sid]
                    cur_R = self._ik_data.site_xmat[sid].reshape(3, 3)
                    ep_v = tgt_v[:3, 3] - cur_p
                    R_err = tgt_v[:3, :3] @ cur_R.T
                    ang = math.acos(float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)))
                    if ang < 1e-6:
                        er_v = np.zeros(3, dtype=np.float64)
                    else:
                        ax = np.array(
                            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
                            dtype=np.float64,
                        ) / (2.0 * math.sin(ang) + 1e-9)
                        er_v = ax * min(ang, 0.45)

                    if float(np.linalg.norm(ep_v)) < 0.002 and ang < 0.02:
                        break

                    jacp = np.zeros((3, self._model.nv), dtype=np.float64)
                    jacr = np.zeros((3, self._model.nv), dtype=np.float64)
                    mj.mj_jacSite(self._model, self._ik_data, jacp, jacr, sid)
                    J = np.vstack((jacp[:, dof_cols], 0.35 * jacr[:, dof_cols]))
                    err = np.r_[ep_v, 0.35 * er_v]
                    JJt = J @ J.T + 0.003 * np.eye(6, dtype=np.float64)
                    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6, dtype=np.float64))
                    q_now = np.array([float(self._ik_data.qpos[c]) for c in qpos_cols], dtype=np.float64)
                    N = np.eye(len(joint_ids), dtype=np.float64) - J_pinv @ J
                    dq = J_pinv @ err + 0.05 * (N @ (posture_ref - q_now))
                    dq = np.clip(dq, -0.25, 0.25)
                    for k, (jid, c) in enumerate(zip(joint_ids, qpos_cols)):
                        lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
                        self._ik_data.qpos[c] = float(np.clip(q_now[k] + dq[k], lo + 0.015, hi - 0.015))
                    mj.mj_forward(self._model, self._ik_data)

                T_res = np.eye(4, dtype=np.float64)
                T_res[:3, :3] = orthonormalize_rotation(self._ik_data.site_xmat[sid].reshape(3, 3))
                T_res[:3, 3] = self._ik_data.site_xpos[sid]
                ep, er = pose_error(T_res, tgt_v)
                q_sol = np.array([float(self._ik_data.qpos[c]) for c in qpos_cols], dtype=np.float64)
                # Prefer exact pose, break ties by smaller joint displacement from current pose
                cost = ep * 20.0 + er * 1.5 + 0.05 * float(np.linalg.norm(q_sol - q_cur))
                if cost < best_cost:
                    best_cost = cost
                    best_q = q_sol
                    best_ep = ep
                    best_er = er
                if ep < 0.003 and er < 0.03:
                    return best_q, best_ep, best_er
        return best_q, best_ep, best_er

    def _track_joint_targets(
        self,
        arm_specs: list[tuple[str, np.ndarray, list[int], list[int], np.ndarray]],
        *,
        max_steps: int = 16,
        pos_tol_m: float = 0.006,
        rot_tol_rad: float = 0.08,
    ) -> None:
        """Solve kinematic IK for each requested arm and smoothly interpolate PD joint servos."""
        solved: list[tuple[str, np.ndarray, list[int], list[int], np.ndarray, np.ndarray]] = []
        max_delta = 0.0
        for site_name, tgt_pose, jids, aids, home_q in arm_specs:
            q_cur = np.array([float(self._data.qpos[self._model.jnt_qposadr[j]]) for j in jids], dtype=np.float64)
            reach_seed = getattr(self, "_reach_seed_q", None)
            if isinstance(reach_seed, list):
                extra = reach_seed
            elif isinstance(reach_seed, np.ndarray):
                extra = [reach_seed]
            else:
                extra = None
            q_tgt, _, _ = self._solve_kinematic_ik(site_name, tgt_pose, jids, home_q, extra_seeds=extra)
            max_delta = max(max_delta, float(np.max(np.abs(q_tgt - q_cur))))
            solved.append((site_name, validate_pose(tgt_pose), jids, aids, q_cur, q_tgt))

        n_interp = max(4, min(int(max_steps), max(5, int(math.ceil(max_delta / 0.14))), self._max_steps - self._step_count))
        for step_i in range(1, n_interp + 1):
            alpha = float(step_i) / float(n_interp)
            for _, _, _, aids, q_cur, q_tgt in solved:
                q_cmd = (1.0 - alpha) * q_cur + alpha * q_tgt
                for aid, val in zip(aids, q_cmd):
                    self._data.ctrl[aid] = float(val)
            self._step_physics(1)
            if self._step_count >= self._max_steps:
                return
        # Up to 7 settle ticks at final target so PD servos finish converging to < 3 mm
        for _ in range(min(7, self._max_steps - self._step_count)):
            done = True
            for site_name, tgt_pose, _, _, _, _ in solved:
                ep, er = pose_error(self._site_pose(site_name), tgt_pose)
                # Also accept 180-deg symmetric parallel jaw orientation
                t_flip = tgt_pose.copy()
                t_flip[:3, :3] = tgt_pose[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
                ep2, er2 = pose_error(self._site_pose(site_name), t_flip)
                if min(ep, ep2) > pos_tol_m or min(er, er2) > rot_tol_rad:
                    done = False
            if done:
                break
            self._step_physics(1)


class PiperPikaAdapter(_MuJoCoRealRobotBase):
    """Zero-leakage single-arm `RobotAdapter` for AgileX Piper + Pika Gripper."""

    def __init__(
        self,
        xml_str: str,
        *,
        image_size: int = 384,
        max_steps: int = 260,
        include_wrist: bool = True,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(xml_str, image_size=image_size, max_steps=max_steps, on_step=on_step)
        mj = self._mj
        self._include_wrist = bool(include_wrist)
        self._arm_jnames = [f"joint{i}" for i in range(1, 7)]
        self._arm_jids = [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, n) for n in self._arm_jnames]
        self._arm_aids = [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, f"act_j{i}") for i in range(1, 7)]
        self._grip_l_jid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "gripper_left_joint")
        self._grip_r_jid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "gripper_right_joint")
        self._grip_l_aid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_grip_l")
        self._grip_r_aid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_grip_r")

        # Real-world AgileX Piper+Pika initial pose: compactly folded/retracted over base with Pika held level/horizontal!
        self._home_q = np.array([0.0, 0.25, -0.05, 0.0, -0.10, 0.0], dtype=np.float64)
        # Multi-start IK seeds: (1) overhead top-down manipulation, (2) horizontal forward approach with vertical jaws (+90/-90 deg roll)
        self._reach_seed_q = [
            np.array([0.0, 1.28, -1.22, 0.0, 1.08, 0.0], dtype=np.float64),
            np.array([0.0, 1.55, -1.60, 0.0, 0.15, 1.5708], dtype=np.float64),
            np.array([0.0, 1.55, -1.60, 0.0, 0.15, -1.5708], dtype=np.float64),
        ]
        for jid, aid, q0 in zip(self._arm_jids, self._arm_aids, self._home_q):
            self._data.qpos[self._model.jnt_qposadr[jid]] = float(q0)
            self._data.ctrl[aid] = float(q0)
        # Open Pika jaws wide (0.0 -> 0.096 m stroke)
        self._data.qpos[self._model.jnt_qposadr[self._grip_l_jid]] = 0.0
        self._data.qpos[self._model.jnt_qposadr[self._grip_r_jid]] = 0.0
        self._data.ctrl[self._grip_l_aid] = 0.0
        self._data.ctrl[self._grip_r_aid] = 0.0
        mj.mj_forward(self._model, self._data)
        # Settle props gently onto table before episode starts (does not consume action budget)
        for _ in range(120):
            mj.mj_step(self._model, self._data)

        self._limits = WorkspaceLimits(
            xyz_min=(-0.22, -0.32, TABLE_Z - 0.01),
            xyz_max=(0.30, 0.32, TABLE_Z + 0.48),
            max_jaw_width_m=0.096,
            min_held_jaw_width_m=0.005,
            max_single_translation_m=0.14,
            max_single_rotation_rad=0.75,
            robot_base_xyz=(-0.31, 0.0, TABLE_Z + 0.12),
            max_reach_radius_m=0.66,
            has_physical_jaw_feedback=True,
        )

    @property
    def limits(self) -> WorkspaceLimits:
        return self._limits

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def _jaw_width_m(self) -> float:
        ql = float(self._data.qpos[self._model.jnt_qposadr[self._grip_l_jid]])  # -0.048 closed .. 0.0 open
        qr = float(self._data.qpos[self._model.jnt_qposadr[self._grip_r_jid]])  # 0.0 open .. +0.048 closed
        return float(np.clip((0.048 + ql) + (0.048 - qr), 0.0, 0.096))

    def observe(self) -> SensorFrame:
        views = {"head_camera": self._render_camera("head_camera", include_depth=True)}
        if self._include_wrist:
            views["wrist_cam"] = self._render_camera("wrist_cam", include_depth=True)
        q_arm = np.array([float(self._data.qpos[self._model.jnt_qposadr[j]]) for j in self._arm_jids], dtype=np.float64)
        return SensorFrame(
            views=views,
            tcp_pose=self._site_pose("tcp_site"),
            jaw_width_m=self._jaw_width_m(),
            joint_q=q_arm,
            step_count=self._step_count,
            primary_view="head_camera",
            wrist_view="wrist_cam" if self._include_wrist else None,
            metadata={"platform": "piper_pika_single_arm"},
        )

    def move_tcp(
        self,
        target_pose: np.ndarray,
        *,
        max_steps: int = 16,
        pos_tol_m: float = 0.006,
        rot_tol_rad: float = 0.08,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        del vel_scale
        self._track_joint_targets(
            [("tcp_site", target_pose, self._arm_jids, self._arm_aids, self._home_q)],
            max_steps=min(int(max_steps), 16),
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 8) -> SensorFrame:
        self._data.ctrl[self._grip_l_aid] = -0.047 if close else 0.0
        self._data.ctrl[self._grip_r_aid] = 0.047 if close else 0.0
        n_ticks = max(1, min(int(steps), 6, self._max_steps - self._step_count))
        self._step_physics(n_ticks)
        return self.observe()


class Tron2DualArmAdapter(_MuJoCoRealRobotBase):
    """Zero-leakage bimanual `BimanualRobotAdapter` for LimX Dynamics TRON 2 (`DACH_TRON2A`)."""

    def __init__(
        self,
        xml_str: str,
        *,
        image_size: int = 384,
        max_steps: int = 300,
        include_wrist: bool = True,
        on_step: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(xml_str, image_size=image_size, max_steps=max_steps, on_step=on_step)
        mj = self._mj
        self._include_wrist = bool(include_wrist)
        self._active_arm = "right"

        base_j = ["proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll"]
        self._arm_jids = {
            "left": [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, f"{n}_L_Joint") for n in base_j],
            "right": [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, f"{n}_R_Joint") for n in base_j],
        }
        self._arm_aids = {
            "left": [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, f"act_{n}_L") for n in base_j],
            "right": [mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, f"act_{n}_R") for n in base_j],
        }
        self._grip_aids = {
            "left": mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_grasper_L"),
            "right": mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_grasper_R"),
        }
        self._jaw_ref_jids = {
            "left": mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "grasper_L_jaw_left_Joint"),
            "right": mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "grasper_R_jaw_left_Joint"),
        }
        self._head_pitch_jid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "head_pitch_Joint")
        self._head_yaw_jid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, "head_yaw_Joint")
        self._head_pitch_aid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_head_pitch")
        self._head_yaw_aid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_ACTUATOR, "act_head_yaw")

        # Track dual-arm body/site IDs for real-time 3D capsule-to-capsule clearance monitoring & collision guard
        self._l_chain_ids = [
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "proximal_roll_L_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "elbow_L_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "wrist_pitch_L_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "grasper_base_L_Link"),
        ]
        self._r_chain_ids = [
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "proximal_roll_R_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "elbow_R_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "wrist_pitch_R_Link"),
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_BODY, "grasper_base_R_Link"),
        ]
        self._tcp_l_sid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, "tcp_left")
        self._tcp_r_sid = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, "tcp_right")
        self._l_col_gids = {
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, n)
            for n in ("col_L_upper", "col_L_forearm", "col_L_hand", "pad_L_left", "pad_L_right")
            if mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, n) >= 0
        }
        self._r_col_gids = {
            mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, n)
            for n in ("col_R_upper", "col_R_forearm", "col_R_hand", "pad_R_left", "pad_R_right")
            if mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_GEOM, n) >= 0
        }
        self._min_safe_clearance_m = 0.035  # strict 3.5 cm surface-to-surface safety buffer between arms

        # Exact real-world LimX TRON 2 initial joints from `tron2_openpi/deploy_config.py` (DEFAULT_INIT_JOINTS):
        # both arms held level/horizontal at the sides of the body ("扎马步端平待机", 24.3 cm inter-arm clearance!)
        self._home_q = {
            "left": np.array([0.026899, 0.2612, -0.0271, -1.5477, 0.265, 0.0181, -0.0615], dtype=np.float64),
            "right": np.array([0.008999, -0.2690, 0.0207, -1.5567, -0.254, -0.0231, 0.0647], dtype=np.float64),
        }
        # Human-like elbow-out overhead reaching seeds (verified 0.0 mm / 0.0 deg IK across entire workbench)
        self._reach_seed_q = {
            "left": np.array([-1.75, 0.78, -2.30, -1.78, 0.55, 0.62, -0.68], dtype=np.float64),
            "right": np.array([-1.75, -0.78, 2.30, -1.78, -0.55, 0.62, 0.68], dtype=np.float64),
        }
        for side in ("left", "right"):
            for jid, aid, q0 in zip(self._arm_jids[side], self._arm_aids[side], self._home_q[side]):
                self._data.qpos[self._model.jnt_qposadr[jid]] = float(q0)
                self._data.ctrl[aid] = float(q0)
            # Open TRON 2 4-bar parallel graspers wide (0.76 rad -> ~80 mm)
            self._data.ctrl[self._grip_aids[side]] = 0.76

        # Pitch TRON 2's 2-DoF head downward (1.02 rad ≈ 58 deg) so official D455 centers the entire tabletop cleanly!
        head_pitch = 1.02
        self._data.qpos[self._model.jnt_qposadr[self._head_pitch_jid]] = head_pitch
        self._data.qpos[self._model.jnt_qposadr[self._head_yaw_jid]] = 0.0
        self._data.ctrl[self._head_pitch_aid] = head_pitch
        self._data.ctrl[self._head_yaw_aid] = 0.0
        mj.mj_forward(self._model, self._data)
        for _ in range(160):
            mj.mj_step(self._model, self._data)

        self._arm_limits = {
            "left": WorkspaceLimits(
                xyz_min=(0.18, -0.14, TABLE_Z - 0.01),
                xyz_max=(0.64, 0.44, TABLE_Z + 0.50),
                max_jaw_width_m=0.084,
                min_held_jaw_width_m=0.005,
                max_single_translation_m=0.14,
                max_single_rotation_rad=0.75,
                robot_base_xyz=(0.0, 0.17, 1.26),
                max_reach_radius_m=0.74,
                has_physical_jaw_feedback=True,
            ),
            "right": WorkspaceLimits(
                xyz_min=(0.18, -0.44, TABLE_Z - 0.01),
                xyz_max=(0.64, 0.14, TABLE_Z + 0.50),
                max_jaw_width_m=0.084,
                min_held_jaw_width_m=0.005,
                max_single_translation_m=0.14,
                max_single_rotation_rad=0.75,
                robot_base_xyz=(0.0, -0.17, 1.26),
                max_reach_radius_m=0.74,
                has_physical_jaw_feedback=True,
            ),
        }

    @property
    def arm_names(self) -> tuple[str, ...]:
        return ("left", "right")

    @property
    def active_arm(self) -> str:
        return self._active_arm

    def arm_arm_clearance_m(self, mj_data=None) -> float:
        """Exact 3D minimum surface-to-surface clearance (meters) between left and right arm capsules."""
        d = self._data if mj_data is None else mj_data
        l_pts = [np.asarray(d.xpos[b], dtype=np.float64) for b in self._l_chain_ids] + [
            np.asarray(d.site_xpos[self._tcp_l_sid], dtype=np.float64)
        ]
        r_pts = [np.asarray(d.xpos[b], dtype=np.float64) for b in self._r_chain_ids] + [
            np.asarray(d.site_xpos[self._tcp_r_sid], dtype=np.float64)
        ]
        # (upper_arm, forearm, wrist, grasper_tip) radii
        radii = (0.046, 0.040, 0.040, 0.042)
        min_clr = float("inf")
        for i in range(len(radii)):
            for j in range(len(radii)):
                dist = _seg_seg_dist(l_pts[i], l_pts[i + 1], r_pts[j], r_pts[j + 1])
                clr = dist - (radii[i] + radii[j])
                if clr < min_clr:
                    min_clr = clr
        return float(min_clr)

    def has_arm_arm_contact(self) -> bool:
        """Check MuJoCo active contacts for ANY physical contact between left-arm and right-arm geoms."""
        for k in range(int(self._data.ncon)):
            c = self._data.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._l_col_gids and g2 in self._r_col_gids) or (g1 in self._r_col_gids and g2 in self._l_col_gids):
                return True
        return False

    def _retract_arm_to_standby(self, arm: str, *, max_steps: int = 12) -> None:
        """Smoothly park an idle arm back at its safe lateral standby pose before the other arm enters center."""
        jids = self._arm_jids[arm]
        aids = self._arm_aids[arm]
        q_cur = np.array([float(self._data.qpos[self._model.jnt_qposadr[j]]) for j in jids], dtype=np.float64)
        q_home = self._home_q[arm]
        max_d = float(np.max(np.abs(q_home - q_cur)))
        if max_d < 0.08 or self._step_count >= self._max_steps:
            return
        n_steps = max(4, min(int(max_steps), int(math.ceil(max_d / 0.18)), self._max_steps - self._step_count))
        for step_i in range(1, n_steps + 1):
            alpha = float(step_i) / float(n_steps)
            q_cmd = (1.0 - alpha) * q_cur + alpha * q_home
            for aid, val in zip(aids, q_cmd):
                self._data.ctrl[aid] = float(val)
            self._step_physics(1)
            if self._step_count >= self._max_steps:
                break

    def set_active_arm(self, arm: str) -> None:
        self.select_arm(arm)

    def select_arm(self, arm: str) -> None:
        if arm not in ("left", "right"):
            raise ValueError(f"Unknown arm '{arm}'")
        prev = self._active_arm
        self._active_arm = arm
        # Real-world dual-arm safety rule: before handing control to the opposite arm, retract the
        # previously active arm out of the shared central workspace if it is open & lingering near center!
        if prev != arm and self._step_count < self._max_steps - 12:
            prev_tcp = self._site_pose(f"tcp_{prev}")[:3, 3]
            prev_open = self._jaw_width_m(prev) > 0.045
            if prev_open and abs(float(prev_tcp[1])) < 0.22:
                self._retract_arm_to_standby(prev, max_steps=10)

    def arm_limits(self, arm: str) -> WorkspaceLimits:
        return self._arm_limits[arm]

    @property
    def limits(self) -> WorkspaceLimits:
        return self._arm_limits[self._active_arm]

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def _jaw_width_m(self, side: str) -> float:
        # grasper_{L,R}_jaw_left_Joint slide range [-0.0045, +0.0375] per finger -> 2x half-opening [0, 0.084]
        val = float(self._data.qpos[self._model.jnt_qposadr[self._jaw_ref_jids[side]]])
        return float(np.clip((val + 0.0045) * 2.0, 0.0, 0.084))

    def observe(self) -> SensorFrame:
        views = {"d455_depth": self._render_camera("d455_depth", include_depth=True)}
        arm_wrist_views: dict[str, str] = {}
        if self._include_wrist:
            views["cam_left_wrist"] = self._render_camera("cam_left_wrist", include_depth=True)
            views["cam_right_wrist"] = self._render_camera("cam_right_wrist", include_depth=True)
            arm_wrist_views = {"left": "cam_left_wrist", "right": "cam_right_wrist"}
        arm_poses = {"left": self._site_pose("tcp_left"), "right": self._site_pose("tcp_right")}
        arm_jaws = {"left": self._jaw_width_m("left"), "right": self._jaw_width_m("right")}
        active = self._active_arm
        return SensorFrame(
            views=views,
            tcp_pose=arm_poses[active],
            jaw_width_m=arm_jaws[active],
            step_count=self._step_count,
            primary_view="d455_depth",
            wrist_view=arm_wrist_views.get(active),
            active_arm=active,
            arm_tcp_poses=arm_poses,
            arm_jaw_widths_m=arm_jaws,
            arm_wrist_views=arm_wrist_views,
            metadata={"platform": "limx_tron2_dach_bimanual"},
        )

    def move_dual_tcp(
        self,
        left_pose: np.ndarray | None,
        right_pose: np.ndarray | None,
        *,
        max_steps: int = 16,
        pos_tol_m: float = 0.007,
        rot_tol_rad: float = 0.09,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        del vel_scale
        # Proactive collision avoidance: if one arm is moving near the shared workspace while the idle
        # arm is close to the target trajectory, park the idle arm safely outward BEFORE moving!
        if left_pose is not None and right_pose is None:
            tgt_l = validate_pose(left_pose)[:3, 3]
            r_pos = self._site_pose("tcp_right")[:3, 3]
            if float(np.linalg.norm(tgt_l[:2] - r_pos[:2])) < 0.24 or (float(tgt_l[1]) < 0.12 and float(r_pos[1]) > -0.22):
                if self._jaw_width_m("right") > 0.045:
                    self._retract_arm_to_standby("right", max_steps=10)
        elif right_pose is not None and left_pose is None:
            tgt_r = validate_pose(right_pose)[:3, 3]
            l_pos = self._site_pose("tcp_left")[:3, 3]
            if float(np.linalg.norm(tgt_r[:2] - l_pos[:2])) < 0.24 or (float(tgt_r[1]) > -0.12 and float(l_pos[1]) < 0.22):
                if self._jaw_width_m("left") > 0.045:
                    self._retract_arm_to_standby("left", max_steps=10)

        specs = []
        if left_pose is not None:
            specs.append(("tcp_left", left_pose, self._arm_jids["left"], self._arm_aids["left"], self._home_q["left"]))
        if right_pose is not None:
            specs.append(("tcp_right", right_pose, self._arm_jids["right"], self._arm_aids["right"], self._home_q["right"]))
        if not specs:
            return self.observe()

        # Solve IK and enforce hard geometric capsule-to-capsule clearance along EVERY waypoint!
        mj = self._mj
        solved = []
        max_delta = 0.0
        for site_name, tgt_pose, jids, aids, home_q in specs:
            side_key = "left" if site_name == "tcp_left" else "right"
            q_cur = np.array([float(self._data.qpos[self._model.jnt_qposadr[j]]) for j in jids], dtype=np.float64)
            q_tgt, _, _ = self._solve_kinematic_ik(
                site_name,
                tgt_pose,
                jids,
                home_q,
                extra_seeds=[self._reach_seed_q[side_key]],
            )
            max_delta = max(max_delta, float(np.max(np.abs(q_tgt - q_cur))))
            solved.append((site_name, validate_pose(tgt_pose), jids, aids, q_cur, q_tgt))

        n_interp = max(4, min(int(max_steps), max(5, int(math.ceil(max_delta / 0.14))), self._max_steps - self._step_count))
        for step_i in range(1, n_interp + 1):
            alpha = float(step_i) / float(n_interp)
            self._ik_data.qpos[:] = self._data.qpos[:]
            cmds = []
            for _, _, jids, aids, q_cur, q_tgt in solved:
                q_cmd = (1.0 - alpha) * q_cur + alpha * q_tgt
                cmds.append((aids, q_cmd))
                for jid, val in zip(jids, q_cmd):
                    self._ik_data.qpos[self._model.jnt_qposadr[jid]] = float(val)
            mj.mj_forward(self._model, self._ik_data)
            # Hard safety gate: NEVER step into an arm-arm clearance violation!
            if self.arm_arm_clearance_m(self._ik_data) < self._min_safe_clearance_m:
                break
            for aids, q_cmd in cmds:
                for aid, val in zip(aids, q_cmd):
                    self._data.ctrl[aid] = float(val)
            self._step_physics(1)
            if self._step_count >= self._max_steps:
                return self.observe()

        for _ in range(min(7, self._max_steps - self._step_count)):
            if self.arm_arm_clearance_m() < self._min_safe_clearance_m:
                break
            done = True
            for site_name, tgt_pose, _, _, _, _ in solved:
                ep, er = pose_error(self._site_pose(site_name), tgt_pose)
                t_flip = tgt_pose.copy()
                t_flip[:3, :3] = tgt_pose[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
                ep2, er2 = pose_error(self._site_pose(site_name), t_flip)
                if min(ep, ep2) > pos_tol_m or min(er, er2) > rot_tol_rad:
                    done = False
            if done:
                break
            self._step_physics(1)
        return self.observe()

    def move_tcp(
        self,
        target_pose: np.ndarray,
        *,
        max_steps: int = 16,
        pos_tol_m: float = 0.009,
        rot_tol_rad: float = 0.10,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        if self._active_arm == "left":
            return self.move_dual_tcp(target_pose, None, max_steps=max_steps, pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, vel_scale=vel_scale)
        return self.move_dual_tcp(None, target_pose, max_steps=max_steps, pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, vel_scale=vel_scale)

    def set_dual_gripper(
        self,
        left_close: bool | None,
        right_close: bool | None,
        *,
        steps: int = 8,
    ) -> SensorFrame:
        if left_close is not None:
            self._data.ctrl[self._grip_aids["left"]] = -0.09 if left_close else 0.76
        if right_close is not None:
            self._data.ctrl[self._grip_aids["right"]] = -0.09 if right_close else 0.76
        n_ticks = max(1, min(int(steps), 8, self._max_steps - self._step_count))
        self._step_physics(n_ticks)
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 8) -> SensorFrame:
        if self._active_arm == "left":
            return self.set_dual_gripper(close, None, steps=steps)
        return self.set_dual_gripper(None, close, steps=steps)


class RealRobotEvalShell:
    """External zero-leakage evaluation shell for Piper+Pika and LimX TRON 2 tabletop tasks."""

    def __init__(
        self,
        platform: str,
        task_name: str,
        *,
        assets_root: str | Path,
        seed: int = 0,
        image_size: int = 384,
        max_steps: int = 260,
        include_wrist: bool = True,
        record_video_frames: bool = False,
        video_stride: int = 2,
    ) -> None:
        reg = get_task_registry(platform)
        if task_name not in reg:
            raise KeyError(f"Unknown task '{task_name}' for platform '{platform}'; valid: {sorted(reg)}")
        self.platform = platform
        self.task = reg[task_name]
        self.seed = int(seed)
        self.instruction = self.task.instruction
        self._button_latched: dict[str, bool] = {}
        self._drawer_max_open_q: dict[str, float] = {}
        self._first_success_step: int | None = None
        self._record_video_frames = bool(record_video_frames)
        self._video_stride = max(1, int(video_stride))
        self._video_frames: list[np.ndarray] = []
        self._min_arm_arm_clearance_m: float = float("inf")
        self._arm_arm_collision_steps: int = 0

        if platform == "piper_pika":
            xml_str = build_piper_pika_scene_xml(assets_root, self.task, seed=self.seed)
            self.adapter: PiperPikaAdapter | Tron2DualArmAdapter = PiperPikaAdapter(
                xml_str,
                image_size=image_size,
                max_steps=max_steps,
                include_wrist=include_wrist,
                on_step=self._on_step,
            )
        else:
            xml_str = build_tron2_dach_scene_xml(assets_root, self.task, seed=self.seed)
            self.adapter = Tron2DualArmAdapter(
                xml_str,
                image_size=image_size,
                max_steps=max_steps,
                include_wrist=include_wrist,
                on_step=self._on_step,
            )

        # Initialize any open-start drawer_cabinet slide joints to OPEN (0.100 m)
        mj = self.adapter._mj
        changed_q = False
        for prop in self.task.props:
            if prop.kind == "drawer_cabinet":
                jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{prop.name}_slide")
                if jid >= 0:
                    self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]] = 0.100
                    changed_q = True
        if changed_q:
            mj.mj_forward(self.adapter._model, self.adapter._data)

    def _body_pos(self, name: str) -> np.ndarray:
        mj = self.adapter._mj
        bid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_BODY, name)
        return np.asarray(self.adapter._data.xpos[bid], dtype=np.float64).copy()

    def _on_step(self, step_idx: int) -> None:
        mj = self.adapter._mj
        for prop in self.task.props:
            if prop.kind == "button":
                jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{prop.name}_slide")
                if jid >= 0:
                    disp = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]])
                    if disp <= -0.0045:
                        self._button_latched[prop.name] = True
            elif prop.kind in ("drawer", "drawer_cabinet", "drawer_closed_cabinet"):
                jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{prop.name}_slide")
                if jid >= 0:
                    q_open = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]])
                    if q_open > self._drawer_max_open_q.get(prop.name, 0.0):
                        self._drawer_max_open_q[prop.name] = q_open
        if isinstance(self.adapter, Tron2DualArmAdapter):
            clr = self.adapter.arm_arm_clearance_m()
            if clr < self._min_arm_arm_clearance_m:
                self._min_arm_arm_clearance_m = clr
            if self.adapter.has_arm_arm_contact() or clr <= 0.0:
                self._arm_arm_collision_steps += 1
        if self._first_success_step is None and self._check_success() and self._arm_arm_collision_steps == 0:
            self._first_success_step = int(step_idx)
        if self._record_video_frames and (step_idx % self._video_stride == 0):
            self.capture_video_frame(step_idx)

    def capture_video_frame(self, step_idx: int | None = None, *, banner: str | None = None) -> None:
        """Capture one side-by-side (Robot Camera | 3rd-Person Overview) RGB frame for MP4 export."""
        from PIL import Image, ImageDraw

        primary_cam = "head_camera" if self.platform == "piper_pika" else "d455_depth"
        cam_rgb = self.adapter._render_camera(primary_cam, include_depth=False).rgb
        ov_rgb = self.adapter._render_camera("overview_camera", include_depth=False).rgb
        sz = (448, 448)
        canvas = Image.new("RGB", (sz[0] * 2 + 24, sz[1] + 56), (18, 22, 26))
        pen = ImageDraw.Draw(canvas)
        st = self.adapter.step_count if step_idx is None else int(step_idx)
        plat_lbl = "AgileX Piper + Pika Gripper" if self.platform == "piper_pika" else "LimX TRON 2 (DACH_TRON2A)"
        safety_tag = ""
        if isinstance(self.adapter, Tron2DualArmAdapter):
            clr_cm = self.adapter.arm_arm_clearance_m() * 100.0
            safety_tag = f" | arm_clr={clr_cm:.1f}cm col={self._arm_arm_collision_steps}"
        hdr = f"Parallax (v34b) | {plat_lbl} | {self.task.task_name} | step={st}{safety_tag}"
        if banner:
            hdr = f"{hdr}  [{banner}]"
        col = (255, 110, 110) if self._arm_arm_collision_steps > 0 else (
            (120, 245, 160) if (banner and "SUCCESS" in banner) else (238, 244, 250)
        )
        pen.text((12, 10), hdr, fill=col)
        pen.text((12, 32), "Robot Egocentric / Head RGB-D Cam", fill=(180, 200, 215))
        pen.text((sz[0] + 16, 32), "3rd-Person Lab Overview", fill=(180, 200, 215))
        canvas.paste(Image.fromarray(cam_rgb).resize(sz, Image.Resampling.BILINEAR), (8, 50))
        canvas.paste(Image.fromarray(ov_rgb).resize(sz, Image.Resampling.BILINEAR), (sz[0] + 16, 50))
        self._video_frames.append(np.asarray(canvas, dtype=np.uint8))

    def save_video(self, out_mp4: str | Path, *, fps: int = 15) -> Path | None:
        if not self._video_frames:
            return None
        import imageio.v2 as imageio

        out_p = Path(out_mp4)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            str(out_p),
            fps=int(fps),
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
            macro_block_size=1,
        ) as writer:
            for fr in self._video_frames:
                writer.append_data(fr)
        return out_p

    def _check_success(self) -> bool:
        ck = self.task.check_kind
        args = self.task.check_args
        if ck == "in_bin":
            bin_p = self._body_pos(str(args["bin"]))
            for item in args["items"]:  # type: ignore[index]
                p = self._body_pos(str(item))
                if abs(p[0] - bin_p[0]) > 0.072 or abs(p[1] - bin_p[1]) > 0.072 or p[2] > TABLE_Z + 0.11:
                    return False
            return True
        if ck == "on_plate":
            tol = float(args.get("tol_xy", 0.082))
            for item, plate in args["pairs"]:  # type: ignore[index]
                pi = self._body_pos(str(item))
                pp = self._body_pos(str(plate))
                if float(np.linalg.norm(pi[:2] - pp[:2])) > tol or pi[2] > TABLE_Z + 0.075:
                    return False
            return True
        if ck == "on_coaster":
            tol = float(args.get("tol_xy", 0.068))
            for item, coaster in args["pairs"]:  # type: ignore[index]
                pi = self._body_pos(str(item))
                pc = self._body_pos(str(coaster))
                if float(np.linalg.norm(pi[:2] - pc[:2])) > tol or pi[2] > TABLE_Z + 0.072:
                    return False
            return True
        if ck == "in_holder":
            hp = self._body_pos(str(args["holder"]))
            for item in args["items"]:  # type: ignore[index]
                p = self._body_pos(str(item))
                if abs(p[0] - hp[0]) > 0.056 or abs(p[1] - hp[1]) > 0.056 or p[2] > TABLE_Z + 0.145:
                    return False
            return True
        if ck == "on_tray":
            tp = self._body_pos(str(args["tray"]))
            for item in args["items"]:  # type: ignore[index]
                p = self._body_pos(str(item))
                if abs(p[0] - tp[0]) > 0.095 or abs(p[1] - tp[1]) > 0.085 or p[2] > TABLE_Z + 0.125:
                    return False
            return True
        if ck == "open_put_close_drawer":
            dname = str(args["drawer"])
            mj = self.adapter._mj
            jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{dname}_slide")
            slide_q = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]]) if jid >= 0 else 1.0
            max_open = float(self._drawer_max_open_q.get(dname, 0.0))
            if max_open < 0.055:
                return False
            tbid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_BODY, f"{dname}_tray")
            pt = np.asarray(self.adapter._data.xpos[tbid], dtype=np.float64)
            Rt = np.asarray(self.adapter._data.xmat[tbid], dtype=np.float64).reshape(3, 3)
            pi = self._body_pos(str(args["item"]))
            loc = Rt.T @ (pi - pt)
            in_tray = abs(float(loc[0])) <= 0.066 and abs(float(loc[1])) <= 0.070 and float(loc[2]) >= -0.015 and float(loc[2]) <= 0.075
            return bool(in_tray and slide_q <= 0.038)
        if ck == "block_in_closed_drawer":
            dname = str(args["drawer"])
            mj = self.adapter._mj
            jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{dname}_slide")
            slide_q = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]]) if jid >= 0 else 1.0
            tbid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_BODY, f"{dname}_tray")
            pt = np.asarray(self.adapter._data.xpos[tbid], dtype=np.float64)
            Rt = np.asarray(self.adapter._data.xmat[tbid], dtype=np.float64).reshape(3, 3)
            pi = self._body_pos(str(args["item"]))
            loc = Rt.T @ (pi - pt)
            in_tray = abs(float(loc[0])) <= 0.066 and abs(float(loc[1])) <= 0.070 and float(loc[2]) >= -0.015 and float(loc[2]) <= 0.075
            return bool(in_tray and slide_q <= 0.038)
        if ck == "in_drawer":
            dname = str(args["drawer"])
            mj = self.adapter._mj
            jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{dname}_slide")
            opened = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]]) if jid >= 0 else 0.0
            if opened < 0.042:
                return False
            pt = self._body_pos(f"{dname}_tray")
            pi = self._body_pos(str(args["item"]))
            return abs(pi[0] - pt[0]) <= 0.064 and abs(pi[1] - pt[1]) <= 0.066 and pi[2] < TABLE_Z + 0.095
        if ck == "stack":
            pt = self._body_pos(str(args["top"]))
            pb = self._body_pos(str(args["bottom"]))
            return float(np.linalg.norm(pt[:2] - pb[:2])) < 0.046 and (pt[2] - pb[2]) > 0.028 and pt[2] < TABLE_Z + 0.12
        if ck == "button":
            return bool(self._button_latched.get(str(args["button"]), False))
        if ck == "button_and_plate":
            if not self._button_latched.get(str(args["button"]), False):
                return False
            tol = float(args.get("tol_xy", 0.085))
            for item, plate in args["pairs"]:  # type: ignore[index]
                pi = self._body_pos(str(item))
                pp = self._body_pos(str(plate))
                if float(np.linalg.norm(pi[:2] - pp[:2])) > tol or pi[2] > TABLE_Z + 0.075:
                    return False
            return True
        return False

    def render_overview_rgb(self) -> np.ndarray:
        return self.adapter._render_camera("overview_camera", include_depth=False).rgb

    def evaluate_official(self) -> dict[str, object]:
        ok_task = self._check_success() or (self._first_success_step is not None and self.task.check_kind == "button")
        is_bimanual = isinstance(self.adapter, Tron2DualArmAdapter)
        arm_collision_free = (not is_bimanual) or (self._arm_arm_collision_steps == 0 and self._min_arm_arm_clearance_m > 0.0)
        ok = bool(ok_task and arm_collision_free)
        prop_positions = {p.name: [round(float(v), 4) for v in self._body_pos(p.name)] for p in self.task.props}
        res: dict[str, object] = {
            "platform": self.platform,
            "task_name": self.task.task_name,
            "seed": self.seed,
            "instruction": self.instruction,
            "official_check_success": ok,
            "task_goal_met": bool(ok_task),
            "arm_collision_free": bool(arm_collision_free),
            "first_official_success_step": self._first_success_step,
            "total_steps": self.adapter.step_count,
            "button_latched": dict(self._button_latched),
            "final_prop_positions": prop_positions,
        }
        if is_bimanual:
            res["arm_arm_collision_steps"] = int(self._arm_arm_collision_steps)
            res["min_arm_arm_clearance_m"] = round(
                float(self._min_arm_arm_clearance_m if math.isfinite(self._min_arm_arm_clearance_m) else self.adapter.arm_arm_clearance_m()),
                4,
            )
        if self.task.check_kind in ("block_in_closed_drawer", "open_put_close_drawer"):
            dname = str(self.task.check_args["drawer"])
            mj = self.adapter._mj
            jid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_JOINT, f"{dname}_slide")
            slide_q = float(self.adapter._data.qpos[self.adapter._model.jnt_qposadr[jid]]) if jid >= 0 else 1.0
            tbid = mj.mj_name2id(self.adapter._model, mj.mjtObj.mjOBJ_BODY, f"{dname}_tray")
            pt = np.asarray(self.adapter._data.xpos[tbid], dtype=np.float64)
            Rt = np.asarray(self.adapter._data.xmat[tbid], dtype=np.float64).reshape(3, 3)
            pi = self._body_pos(str(self.task.check_args["item"]))
            loc = Rt.T @ (pi - pt)
            max_open = float(self._drawer_max_open_q.get(dname, 0.0))
            res["drawer_max_open_q_m"] = round(max_open, 4)
            res["drawer_was_opened"] = bool(max_open >= 0.055)
            res["drawer_slide_q_m"] = round(slide_q, 4)
            res["drawer_closed"] = bool(slide_q <= 0.038)
            res["block_in_drawer"] = bool(abs(float(loc[0])) <= 0.066 and abs(float(loc[1])) <= 0.070 and float(loc[2]) >= -0.015 and float(loc[2]) <= 0.075)
        return res

    def close(self) -> None:
        self.adapter.close()

    def __enter__(self) -> "RealRobotEvalShell":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
