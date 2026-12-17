"""Decoupled Coarse-to-Fine SE(3) Action Proposals & 2D-PIVOT Baseline Board.

Implements:
  1. Stage 1 (Direction / Contact Candidates): camera-aligned & local-frame SE(3)
     rays plus yaw refinement and an explicit `STAY` option when aligned.
  2. Stage 2 (Magnitude / Step-Size Candidates): adaptive step scales along the
     chosen direction, shrinking coarse-to-fine as alignment converges to mm precision.
  3. 2D Visual Prompting Baseline (`render_2d_pivot_board`): fair PIVOT-style
     numbered 2D arrow/dot overlay on RGB (without 3D ghost gripper or imagination)
     for direct ICML ablation comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .affordance import FeasibilityFilter
from .geometry import apply_delta_6d, pose_delta_6d, unit
from .imagination import _load_font
from .sensor_contract import PinholeCamera, SensorFrame, WorkspaceLimits


ROTATION_ARC_RADIUS_M = 0.065  # 1 rad ~= 65 mm arc length at fingertips
LABELS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


@dataclass(frozen=True)
class ActionCandidate:
    label: str
    target_pose: np.ndarray  # (4, 4) candidate world SE(3) pose
    delta6_world: np.ndarray  # (6,) [dx, dy, dz, rx_body, ry_body, rz_body]
    step_m: float
    rot_deg: float
    is_stay: bool = False
    description: str = ""


def _coupled_norm(delta6: np.ndarray) -> float:
    return float(np.linalg.norm(np.r_[delta6[:3], ROTATION_ARC_RADIUS_M * delta6[3:]]))


def _scale_delta(delta6: np.ndarray, target_arc: float) -> np.ndarray:
    n = _coupled_norm(delta6)
    if n < 1e-10:
        return np.zeros(6, dtype=np.float64)
    return delta6 * (target_arc / n)


def adaptive_step_radius(remaining_m: float, iteration: int) -> float:
    """Coarse-to-fine step scale schedule (bridges pre-approach quickly, then refines to mm)."""
    if remaining_m > 0.075:
        base = min(remaining_m * 0.90, 0.072)
    elif remaining_m > 0.035:
        base = min(remaining_m * 0.92, 0.048)
    elif remaining_m > 0.015:
        base = 0.022
    else:
        base = 0.010
    decay = 0.88 ** max(0, iteration - 1)
    return float(np.clip(base * decay, 0.006, 0.075))


def generate_direction_candidates(
    current_tcp: np.ndarray,
    nominal_goal: np.ndarray,
    camera: PinholeCamera,
    limits: WorkspaceLimits,
    *,
    iteration: int = 0,
    include_yaw: bool = True,
    include_stay: bool = True,
    scene_points: np.ndarray | None = None,
    target_points: np.ndarray | None = None,
    support_z: float | None = None,
    max_candidates: int = 6,
) -> list[ActionCandidate]:
    """Generate feasible, visually distinct SE(3) direction options around nominal_goal."""
    filt = FeasibilityFilter(limits)
    delta_direct = pose_delta_6d(current_tcp, nominal_goal, frame="world")
    rem_pos = float(np.linalg.norm(delta_direct[:3]))
    rem_arc = _coupled_norm(delta_direct)
    step = adaptive_step_radius(rem_pos, iteration)

    # Camera horizontal right, camera forward projected onto XY, and world Z
    cam_axes = camera.axes_world
    cam_right = cam_axes[:, 0].copy()
    cam_right[2] = 0.0
    cam_right = unit(cam_right) if np.linalg.norm(cam_right) > 0.1 else np.array([1.0, 0.0, 0.0])
    cam_fwd = cam_axes[:, 2].copy()
    cam_fwd[2] = 0.0
    cam_fwd = unit(cam_fwd) if np.linalg.norm(cam_fwd) > 0.1 else np.array([0.0, 1.0, 0.0])
    world_up = np.array([0.0, 0.0, 1.0])

    # Build candidate direction vectors (nominal + orthogonal camera-aligned corrections + yaw)
    proposals_raw: list[tuple[str, np.ndarray]] = []
    if rem_arc > 0.003:
        d_nom = _scale_delta(delta_direct, min(step, rem_arc))
        proposals_raw.append(("Direct toward target", d_nom))
    else:
        proposals_raw.append(("Fine descend", np.array([0.0, 0.0, -step, 0.0, 0.0, 0.0])))

    lat_scale = max(step * 0.85, 0.012)
    base_d = proposals_raw[0][1] if rem_arc > 0.008 else np.zeros(6)
    proposals_raw.extend([
        ("Shift left", _scale_delta(base_d - np.r_[cam_right * lat_scale, 0, 0, 0], step)),
        ("Shift right", _scale_delta(base_d + np.r_[cam_right * lat_scale, 0, 0, 0], step)),
        ("Shift closer/forward", _scale_delta(base_d + np.r_[cam_fwd * lat_scale, 0, 0, 0], step)),
        ("Shift back/away", _scale_delta(base_d - np.r_[cam_fwd * lat_scale, 0, 0, 0], step)),
        ("Adjust height lower", _scale_delta(base_d - np.r_[world_up * lat_scale * 0.8, 0, 0, 0], step)),
    ])
    if include_yaw:
        yaw_rad = np.deg2rad(12.0 if rem_pos < 0.04 else 18.0)
        proposals_raw.append(("Rotate yaw +", _scale_delta(base_d + np.array([0, 0, 0, 0, 0, yaw_rad]), step)))
        proposals_raw.append(("Rotate yaw -", _scale_delta(base_d + np.array([0, 0, 0, 0, 0, -yaw_rad]), step)))

    accepted_raw: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for _desc, d6 in proposals_raw:
        if len(accepted_raw) >= (max_candidates - (1 if include_stay else 0)):
            break
        pose = apply_delta_6d(current_tcp, d6, frame="world")
        ok, _ = filt.check(pose, scene_points=scene_points, target_points=target_points, support_z=support_z)
        if not ok:
            continue
        if any(float(np.linalg.norm(pose[:3, 3] - a[0][:3, 3])) < 0.004 and
               float(np.linalg.norm(d6[3:] - a[1][3:])) < 0.04 for a in accepted_raw):
            continue
        accepted_raw.append((
            pose,
            d6,
            float(np.linalg.norm(d6[:3])),
            float(np.rad2deg(np.linalg.norm(d6[3:]))),
        ))

    # Zero-option crash guard: when dense fixture points reject all motions at iter=0,
    # fall back to workspace-valid motions (relaxing background clearance) or STAY.
    if not accepted_raw:
        for _desc, d6 in proposals_raw:
            if len(accepted_raw) >= 2:
                break
            pose = apply_delta_6d(current_tcp, d6, frame="world")
            ok_ws, _ = filt.check(pose, scene_points=None, target_points=None)
            if not ok_ws:
                continue
            accepted_raw.append((
                pose,
                d6,
                float(np.linalg.norm(d6[:3])),
                float(np.rad2deg(np.linalg.norm(d6[3:]))),
            ))
        if not accepted_raw:
            include_stay = True

    # Deterministically shuffle candidate order per iteration to eliminate label-position bias
    rng = np.random.RandomState(1009 + iteration * 97 + int(round(current_tcp[0, 3] * 1000)) % 97)
    perm = rng.permutation(len(accepted_raw)) if accepted_raw else []
    accepted: list[ActionCandidate] = []
    for slot, src_i in enumerate(perm):
        pose, d6, step_m, rot_deg = accepted_raw[int(src_i)]
        rot_tag = f" / {rot_deg:.0f}deg" if rot_deg >= 1.5 else ""
        accepted.append(
            ActionCandidate(
                label=LABELS[slot],
                target_pose=pose,
                delta6_world=d6,
                step_m=step_m,
                rot_deg=rot_deg,
                is_stay=False,
                description=f"Move {step_m * 1000:.0f}mm{rot_tag}",
            )
        )

    if include_stay:
        accepted.append(
            ActionCandidate(
                label="S",
                target_pose=current_tcp.copy(),
                delta6_world=np.zeros(6, dtype=np.float64),
                step_m=0.0,
                rot_deg=0.0,
                is_stay=True,
                description="STAY (aligned)",
            )
        )
    return accepted


def generate_magnitude_candidates(
    current_tcp: np.ndarray,
    chosen_direction: ActionCandidate,
    limits: WorkspaceLimits,
    *,
    fractions: Sequence[float] = (0.45, 0.80, 1.08),
    scene_points: np.ndarray | None = None,
    target_points: np.ndarray | None = None,
    support_z: float | None = None,
) -> list[ActionCandidate]:
    """Generate 3 concrete step magnitudes along the selected SE(3) direction."""
    if chosen_direction.is_stay:
        return [chosen_direction]
    filt = FeasibilityFilter(limits)
    base_d = chosen_direction.delta6_world
    out: list[ActionCandidate] = []
    names = ("Small step", "Medium step", "Full step")
    for idx, frac in enumerate(fractions):
        d6 = base_d * float(frac)
        # Respect single-command safety cap
        pos_len = float(np.linalg.norm(d6[:3]))
        if pos_len > limits.max_single_translation_m:
            d6 = d6 * (limits.max_single_translation_m / pos_len)
        pose = apply_delta_6d(current_tcp, d6, frame="world")
        ok, _ = filt.check(pose, scene_points=scene_points, target_points=target_points, support_z=support_z)
        if not ok and idx > 0:
            continue
        mm = float(np.linalg.norm(d6[:3]) * 1000.0)
        deg = float(np.rad2deg(np.linalg.norm(d6[3:])))
        tag = names[idx] if idx < len(names) else f"{int(frac * 100)}%"
        out.append(
            ActionCandidate(
                label=LABELS[len(out)],
                target_pose=pose,
                delta6_world=d6,
                step_m=mm / 1000.0,
                rot_deg=deg,
                is_stay=False,
                description=f"{tag}: {mm:.1f}mm / {deg:.1f}deg",
            )
        )
    if not out:
        out.append(chosen_direction)
    return out


def render_2d_pivot_board(
    frame: SensorFrame,
    candidates: Sequence[ActionCandidate],
    *,
    title: str,
    size: int = 384,
) -> Image.Image:
    """PIVOT-style 2D visual prompting baseline: numbered 2D arrows on RGB only (no 3D ghost/imagination)."""
    cam = frame.primary.camera
    img = Image.fromarray(frame.primary.rgb).resize((size, size), Image.Resampling.BILINEAR)
    pen = ImageDraw.Draw(img)
    font = _load_font(16)
    sx = size / max(float(cam.width), 1.0)
    sy = size / max(float(cam.height), 1.0)

    def _proj(p3: np.ndarray) -> tuple[int, int] | None:
        uv = cam.project(p3.reshape(1, 3))[0]
        if not np.isfinite(uv).all():
            return None
        return int(round(uv[0] * sx)), int(round(uv[1] * sy))

    p0 = _proj(frame.tcp_pose[:3, 3])
    palette = [(255, 90, 90), (80, 230, 120), (80, 190, 255), (255, 210, 60), (220, 120, 255), (255, 145, 50)]
    for i, cand in enumerate(candidates):
        p1 = _proj(cand.target_pose[:3, 3])
        if p1 is None:
            continue
        col = palette[i % len(palette)]
        if p0 is not None and not cand.is_stay:
            pen.line([p0, p1], fill=(15, 15, 15), width=5)
            pen.line([p0, p1], fill=col, width=3)
        r = 12
        pen.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=col, outline=(15, 15, 15), width=2)
        pen.text((p1[0] - 5, p1[1] - 9), cand.label, font=font, fill=(10, 10, 10))
    # Add compact header banner
    canvas = Image.new("RGB", (size, size + 36), (22, 28, 32))
    canvas.paste(img, (0, 36))
    hpen = ImageDraw.Draw(canvas)
    hpen.text((8, 9), f"2D Visual Prompt | {title[:44]}", font=_load_font(14), fill=(245, 245, 240))
    return canvas
