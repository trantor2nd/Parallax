"""Domain-Agnostic Synthetic Visual ICL Demonstration Generator.

Generates generic few-shot Visual In-Context Learning boards using abstract
geometric primitives (synthetic cube/cylinder in an empty tabletop frame) that
have ZERO overlap with LIBERO tasks, objects, textures, or initial states.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from .geometry import gripper_frame, make_pose
from .imagination import Real2SimImagination, RenderedOption
from .proposals import generate_direction_candidates, generate_magnitude_candidates
from .sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


def _synthetic_scene_frame(width: int = 256, height: int = 256) -> tuple[SensorFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Create a purely synthetic geometric calibration scene (zero benchmark overlap)."""
    # Camera looking obliquely down at origin tabletop
    eye = np.array([0.45, 0.0, 0.42])
    target = np.array([0.0, 0.0, 0.03])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R_opt = np.column_stack((right, down, fwd))
    T_wc = make_pose(R_opt, eye)
    focal = 280.0
    K = np.array([[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]])
    cam = PinholeCamera(K=K, T_world_camera=T_wc, width=width, height=height)

    # Abstract red target cube centered at (0, 0, 0.025) of side 0.045m
    rng = np.random.RandomState(42)
    pts = rng.uniform([-0.022, -0.022, 0.002], [0.022, 0.022, 0.048], size=(600, 3))
    cols = np.tile(np.array([[215, 65, 55]], dtype=np.uint8), (len(pts), 1))

    # Render a clean synthetic RGB tabletop + cube projection
    img = Image.new("RGB", (width, height), (195, 198, 202))
    pen = ImageDraw.Draw(img)
    uv = cam.project(pts)
    for u, v in uv:
        if 2 <= u < width - 2 and 2 <= v < height - 2:
            pen.rectangle([int(u) - 1, int(v) - 1, int(u) + 1, int(v) + 1], fill=(210, 62, 52))
    rgb = np.asarray(img, dtype=np.uint8)
    view = CameraView(name="agentview", rgb=rgb, depth_m=None, camera=cam)

    # Current TCP offset by (-4cm, +3cm, +7cm) from cube top
    R_tcp = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
    tcp = make_pose(R_tcp, np.array([-0.04, 0.03, 0.11]))
    goal = make_pose(R_tcp, np.array([0.0, 0.0, 0.035]))
    frame = SensorFrame(views={"agentview": view}, tcp_pose=tcp, jaw_width_m=0.065)
    return frame, pts, cols, goal


def generate_domain_agnostic_icl(output_dir: str | Path, tile_size: int = 200) -> Path:
    """Write synthetic direction + magnitude Visual ICL boards and manifest.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame, pts, cols, goal = _synthetic_scene_frame()
    limits = WorkspaceLimits(
        xyz_min=(-0.5, -0.5, -0.1),
        xyz_max=(0.5, 0.5, 0.6),
        robot_base_xyz=(-0.55, 0.0, 0.05),
        max_reach_radius_m=0.95,
    )
    dir_cands = generate_direction_candidates(
        frame.tcp_pose, goal, frame.primary.camera, limits, iteration=0, include_yaw=False, include_stay=True, max_candidates=5
    )
    # Ground-truth best direction on this synthetic calibration scene
    best_dir = min(dir_cands, key=lambda c: float(np.linalg.norm(c.target_pose[:3, 3] - goal[:3, 3])))
    mag_cands = generate_magnitude_candidates(frame.tcp_pose, best_dir, limits)
    best_mag = min(mag_cands, key=lambda c: float(np.linalg.norm(c.target_pose[:3, 3] - goal[:3, 3])))

    with Real2SimImagination(tile_size=tile_size, enable_mujoco=True) as imagine:
        imagine.set_observed_scene(pts, cols, focus_center=goal[:3, 3])
        dir_rendered = [
            RenderedOption(
                label=c.label,
                subtitle=c.description,
                overlay_rgb=imagine.render_ghost_overlay(
                    frame.primary.rgb, frame.primary.camera, c.target_pose, frame.jaw_width_m,
                    current_pose=frame.tcp_pose, contact_point=goal[:3, 3],
                ),
                imagined_rgb=imagine.render_imagined_side_view(
                    frame.primary.camera, c.target_pose, frame.jaw_width_m, contact_point=goal[:3, 3]
                ),
            )
            for c in dir_cands
        ]
        dir_board = imagine.build_choice_board(
            frame, dir_rendered, title="Calibration example: align open jaws above the red block", include_wrist=False
        )
        dir_board.save(out / "icl_direction.png")

        mag_rendered = [
            RenderedOption(
                label=c.label,
                subtitle=c.description,
                overlay_rgb=imagine.render_ghost_overlay(
                    frame.primary.rgb, frame.primary.camera, c.target_pose, frame.jaw_width_m,
                    current_pose=frame.tcp_pose, contact_point=goal[:3, 3],
                ),
                imagined_rgb=imagine.render_imagined_side_view(
                    frame.primary.camera, c.target_pose, frame.jaw_width_m, contact_point=goal[:3, 3]
                ),
            )
            for c in mag_cands
        ]
        mag_board = imagine.build_choice_board(
            frame, mag_rendered, title="Calibration example: choose step distance along chosen direction", include_wrist=False
        )
        mag_board.save(out / "icl_magnitude.png")

    manifest = {
        "provenance": "Domain-agnostic synthetic geometric cube calibration (zero overlap with LIBERO or real benchmarks)",
        "direction": [
            {
                "image": "icl_direction.png",
                "prompt": (
                    "Instruction: Grasp the red block.\nActive subgoal: Align open gripper with the red block.\n"
                    f"Valid IDs: {', '.join(c.label for c in dir_cands)}.\n"
                    'Reply ONLY with JSON: {"choice": "<ID>"}'
                ),
                "choice": best_dir.label,
            }
        ],
        "magnitude": [
            {
                "image": "icl_magnitude.png",
                "prompt": (
                    "Instruction: Grasp the red block.\nActive subgoal: Choose step distance toward the red block.\n"
                    f"Valid IDs: {', '.join(c.label for c in mag_cands)}.\n"
                    'Reply ONLY with JSON: {"choice": "<ID>"}'
                ),
                "choice": best_mag.label,
            }
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
