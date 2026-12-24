"""3D Real2Sim MuJoCo Imagination Engine & High-Resolution Visual Choice Boards.

Core scientific contribution over 2D visual prompting (e.g., PIVOT / MOKA):
  Given ONLY real-world sensor streams (calibrated RGB-D + robot TCP pose + jaw width),
  this module projects each candidate 6-DoF end-effector pose into a lightweight
  independent MuJoCo imagination scene containing ONLY the kinematic gripper and the
  observed 3D surface points/mesh.

  For every candidate option, we render a paired dual-view visualization:
    1. Real-Camera 3D Ghost Overlay: Semi-transparent 3D gripper rendered from the
       exact calibrated camera intrinsics/extrinsics and composited directly onto
       the real RGB observation (crystal-clear semantic + geometric comparison).
    2. Focused 3D Imagination Oblique View: Zoomed-in oblique side view in MuJoCo
       showing the colored observed 3D surface and solid 3D candidate gripper,
       resolving depth/height/contact-clearance ambiguity along the camera ray.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import rot_to_quat_wxyz, unit, validate_pose
from .sensor_contract import PinholeCamera, SensorFrame


_IMAGINATION_XML = """
<mujoco model="real2sim_imagination">
  <statistic extent="1.5"/>
  <visual>
    <global offwidth="{size}" offheight="{size}"/>
    <quality shadowsize="1024"/>
    <map znear="0.005" zfar="10"/>
    <headlight ambient="0.48 0.48 0.48" diffuse="0.72 0.72 0.72" specular="0.15 0.15 0.15"/>
    <rgba haze="0.14 0.18 0.20 1"/>
  </visual>
  <worldbody>
    <light pos="0 0 2.5" dir="-0.2 -0.2 -1" directional="true" castshadow="false"/>
    <camera name="view" pos="0.6 0 1.2" fovy="45"/>
    <body name="hand" mocap="true" pos="0 0 1">
      <!-- Palm & wrist mount in standard TCP frame (+Z toward fingertips, X along jaw closing) -->
      <geom name="wrist" type="cylinder" pos="0 0 -0.095" size="0.026 0.024" rgba="0.68 0.74 0.76 1"/>
      <geom name="palm" type="box" pos="0 0 -0.062" size="0.048 0.020 0.014" rgba="0.80 0.85 0.87 1"/>
      <geom name="left_finger" type="box" pos="-0.036 0 -0.020" size="0.006 0.009 0.030" rgba="0.08 0.82 0.88 1"/>
      <geom name="right_finger" type="box" pos="0.036 0 -0.020" size="0.006 0.009 0.030" rgba="0.08 0.82 0.88 1"/>
      <geom name="tcp_tip" type="sphere" pos="0 0 0.0" size="0.0045" rgba="1.0 0.75 0.15 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


@dataclass(frozen=True)
class RenderedOption:
    label: str
    subtitle: str
    overlay_rgb: np.ndarray  # Real camera RGB + 3D ghost gripper overlay
    imagined_rgb: np.ndarray | None  # Focused oblique 3D MuJoCo view (None when ablated)


def _compute_keypoint_visibility(
    kpts_world: np.ndarray,
    eye: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    scene_points: np.ndarray | None,
    *,
    occ_radius_norm: float = 0.055,
    depth_margin_m: float = 0.015,
) -> float:
    """Exact Eq.(4) occlusion visibility V_occ(v; P_t) in [0, 1].

    Computes the fraction of canonical 3D gripper keypoints unoccluded by foreground
    points in the observed 3D scene point cloud P_t along viewpoint v's rays.
    Pure vectorized projective geometry (< 0.2 ms, zero simulator privilege).
    """
    if scene_points is None or len(scene_points) == 0 or len(kpts_world) == 0:
        return 1.0
    pts_s = np.asarray(scene_points, dtype=np.float64)
    if len(pts_s) > 450:
        step = max(1, len(pts_s) // 450)
        pts_s = pts_s[::step]
    rel_s = pts_s - eye
    z_s = rel_s @ fwd
    in_front = z_s > 0.04
    if not np.any(in_front):
        return 1.0
    rel_s = rel_s[in_front]
    z_s = z_s[in_front]
    uv_s = np.column_stack(((rel_s @ right) / z_s, (rel_s @ up) / z_s))

    rel_k = kpts_world - eye
    z_k = np.maximum(rel_k @ fwd, 0.05)
    uv_k = np.column_stack(((rel_k @ right) / z_k, (rel_k @ up) / z_k))

    # Keypoint i is occluded if any scene point lies strictly closer (> depth_margin_m)
    # within normalized image cone radius occ_radius_norm.
    r2 = float(occ_radius_norm * occ_radius_norm)
    unoccluded = 0
    for i in range(len(uv_k)):
        closer = z_s < (z_k[i] - depth_margin_m)
        if not np.any(closer):
            unoccluded += 1
            continue
        duv = uv_s[closer] - uv_k[i]
        d2 = duv[:, 0] * duv[:, 0] + duv[:, 1] * duv[:, 1]
        if not np.any(d2 < r2):
            unoccluded += 1
    return float(unoccluded) / float(len(uv_k))


def select_max_separation_azimuth(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    source_eye: np.ndarray,
    focus: np.ndarray,
    *,
    jaw_width_m: float = 0.06,
    candidate_azimuths: Sequence[float] = (-55.0, -38.0, 0.0, 55.0),
    default_azimuth_deg: float = 38.0,
    scene_points: np.ndarray | None = None,
) -> float:
    """Select the virtual oblique camera azimuth maximizing V_occ(v; P_t) * d_sep(v)
    strictly inside the observed front-hemisphere visibility cone (|az| <= 58 deg).

    Pure deterministic projective geometry (zero simulator privilege): restricting virtual
    viewpoints to the front-hemisphere visibility cone guarantees dense RGB-D point-cloud
    coverage (preventing back-face holes) while avoiding foreground clutter occlusion
    and maximizing fingertip/palm separation.
    """
    half = float(np.clip(jaw_width_m * 0.5, 0.006, 0.044))
    local_kpts = np.array([
        [0.0, 0.0, 0.0],
        [-half, 0.0, 0.0],
        [half, 0.0, 0.0],
        [0.0, 0.0, -0.055],
        [0.0, 0.0, -0.095],
    ], dtype=np.float64)
    pts_a = local_kpts @ pose_a[:3, :3].T + pose_a[:3, 3]
    pts_b = local_kpts @ pose_b[:3, :3].T + pose_b[:3, 3]
    all_kpts = np.vstack((pts_a, pts_b))

    horiz = (np.asarray(source_eye, dtype=np.float64) - np.asarray(focus, dtype=np.float64))[:2]
    hn = float(np.linalg.norm(horiz))
    horiz = (horiz / hn) if hn >= 0.02 else np.array([1.0, 0.0], dtype=np.float64)

    best_az = -55.0
    best_score = -1.0
    for az in candidate_azimuths:
        if abs(((float(az) - default_azimuth_deg + 180.0) % 360.0) - 180.0) < 15.0:
            continue
        ang = np.deg2rad(float(az))
        rot_xy = np.array([
            horiz[0] * np.cos(ang) - horiz[1] * np.sin(ang),
            horiz[0] * np.sin(ang) + horiz[1] * np.cos(ang),
        ])
        eye = np.asarray(focus, dtype=np.float64) + np.array([rot_xy[0] * 0.30, rot_xy[1] * 0.30, 0.17])
        fwd = unit(np.asarray(focus, dtype=np.float64) - eye)
        right = unit(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
        up = np.cross(right, fwd)

        def _proj_norm(pts: np.ndarray) -> np.ndarray:
            rel = pts - eye
            z = np.maximum(rel @ fwd, 0.05)
            u = (rel @ right) / z
            v = (rel @ up) / z
            return np.column_stack((u, v))

        d_sep = float(np.mean(np.linalg.norm(_proj_norm(pts_a) - _proj_norm(pts_b), axis=1)))
        v_occ = _compute_keypoint_visibility(all_kpts, eye, fwd, right, up, scene_points)
        score = max(v_occ, 0.05) * d_sep
        if score > best_score:
            best_score = score
            best_az = float(az)
    return best_az


def select_optimal_board_azimuth(
    poses: Sequence[np.ndarray],
    source_eye: np.ndarray,
    focus: np.ndarray,
    *,
    jaw_width_m: float = 0.06,
    candidate_azimuths: Sequence[float] = (-55.0, -38.0, 38.0, 55.0),
    canonical_azimuth_deg: float = 38.0,
    canonical_bonus: float = 1.08,
    scene_points: np.ndarray | None = None,
) -> float:
    """One-pass occlusion-weighted active viewpoint selection over a candidate pose set.

    Evaluates a discrete set of front-hemisphere oblique azimuths (|az| <= 58 deg) in < 0.3 ms
    BEFORE rendering any side-view tile, maximizing V_occ(v; P_t) * d_sep(v) with a gentle
    canonical prior at 38 deg so Visual-ICL alignment is preserved unless occlusion or
    line-of-sight degeneracy makes an alternative front-hemisphere angle strictly clearer.
    """
    if len(poses) < 2:
        return float(canonical_azimuth_deg)
    half = float(np.clip(jaw_width_m * 0.5, 0.006, 0.044))
    local_kpts = np.array([
        [0.0, 0.0, 0.0],
        [-half, 0.0, 0.0],
        [half, 0.0, 0.0],
        [0.0, 0.0, -0.055],
        [0.0, 0.0, -0.095],
    ], dtype=np.float64)
    pose_pts = [local_kpts @ np.asarray(p, dtype=np.float64)[:3, :3].T + np.asarray(p, dtype=np.float64)[:3, 3] for p in poses]
    all_kpts = np.vstack(pose_pts)
    focus_arr = np.asarray(focus, dtype=np.float64)
    horiz = (np.asarray(source_eye, dtype=np.float64) - focus_arr)[:2]
    hn = float(np.linalg.norm(horiz))
    horiz = (horiz / hn) if hn >= 0.02 else np.array([1.0, 0.0], dtype=np.float64)

    best_az = float(canonical_azimuth_deg)
    best_score = -1.0
    for az in candidate_azimuths:
        ang = np.deg2rad(float(az))
        rot_xy = np.array([
            horiz[0] * np.cos(ang) - horiz[1] * np.sin(ang),
            horiz[0] * np.sin(ang) + horiz[1] * np.cos(ang),
        ])
        eye = focus_arr + np.array([rot_xy[0] * 0.30, rot_xy[1] * 0.30, 0.17])
        fwd = unit(focus_arr - eye)
        right = unit(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
        up = np.cross(right, fwd)

        proj_all = []
        for pts in pose_pts:
            rel = pts - eye
            z = np.maximum(rel @ fwd, 0.05)
            proj_all.append(np.column_stack(((rel @ right) / z, (rel @ up) / z)))

        pair_seps = []
        n_p = len(proj_all)
        for i in range(n_p):
            for j in range(i + 1, n_p):
                pair_seps.append(float(np.mean(np.linalg.norm(proj_all[i] - proj_all[j], axis=1))))
        if not pair_seps:
            continue
        d_sep = 0.55 * float(min(pair_seps)) + 0.45 * float(np.mean(pair_seps))
        v_occ = _compute_keypoint_visibility(all_kpts, eye, fwd, right, up, scene_points)
        score = max(v_occ, 0.05) * d_sep
        if abs(float(az) - float(canonical_azimuth_deg)) < 1.0:
            score *= float(canonical_bonus)
        if score > best_score:
            best_score = score
            best_az = float(az)
    return best_az


class Real2SimImagination:
    """Lightweight MuJoCo 3D gripper + observed point-cloud imagination renderer."""

    def __init__(self, tile_size: int = 224, *, enable_mujoco: bool = True) -> None:
        self.tile_size = int(tile_size)
        self._mj = None
        self._model = None
        self._data = None
        self._renderer = None
        self._surface_pts: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._surface_rgb: np.ndarray = np.empty((0, 3), dtype=np.uint8)
        self._surface_rgba: np.ndarray = np.empty((0, 4), dtype=np.float32)
        self._surface_span: float = 0.14
        self._z_floor: float = 0.0
        self._bg_pts: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._bg_rgb: np.ndarray = np.empty((0, 3), dtype=np.uint8)
        self._focus_center: np.ndarray = np.zeros(3, dtype=np.float64)
        self._scene_version: int = 0
        self._overlay_cache: dict[tuple, np.ndarray] = {}
        self.render_stats: dict[str, int] = {
            "scene_builds": 0,
            "overlay_renders": 0,
            "overlay_cache_hits": 0,
            "side_renders": 0,
        }

        if enable_mujoco:
            try:
                import mujoco

                self._mj = mujoco
                self._model = mujoco.MjModel.from_xml_string(_IMAGINATION_XML.format(size=self.tile_size))
                self._data = mujoco.MjData(self._model)
                self._renderer = mujoco.Renderer(self._model, height=self.tile_size, width=self.tile_size, max_geom=4096)
                self._cam_id = self._model.camera("view").id
                self._left_id = self._model.geom("left_finger").id
                self._right_id = self._model.geom("right_finger").id
            except Exception:
                self._mj = None
                self._renderer = None

    def close(self) -> None:
        if self._renderer is not None:
            try:
                if hasattr(self._renderer, "close"):
                    self._renderer.close()
                else:
                    self._renderer._gl_context.make_current()
                    self._renderer._mjr_context.free()
                    self._renderer._gl_context.free()
            except Exception:
                pass
            self._renderer = None

    def __enter__(self) -> "Real2SimImagination":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def set_observed_scene(
        self,
        target_points: np.ndarray,
        target_colors: np.ndarray,
        *,
        background_points: np.ndarray | None = None,
        background_colors: np.ndarray | None = None,
        focus_center: np.ndarray | None = None,
    ) -> None:
        """Load strictly sensor-observed 3D surface points into the imagination buffer."""
        pts = np.asarray(target_points, dtype=np.float64)
        cols = np.asarray(target_colors, dtype=np.uint8)
        if len(pts) > 900:
            rng = np.random.RandomState(0)
            idx = rng.choice(len(pts), 900, replace=False)
            pts, cols = pts[idx], cols[idx]
        self._surface_pts = pts.copy()
        self._surface_rgb = cols.copy()
        if len(pts) > 0:
            self._surface_rgba = np.column_stack(
                (cols.astype(np.float32) / 255.0, np.ones((len(cols), 1), dtype=np.float32))
            )
            self._surface_span = max(0.14, float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))))
            self._z_floor = float(np.quantile(pts[:, 2], 0.02)) - 0.006
        else:
            self._surface_rgba = np.empty((0, 4), dtype=np.float32)
            self._surface_span = 0.14
            self._z_floor = 0.0
        self._scene_version += 1
        self._overlay_cache.clear()
        self.render_stats["scene_builds"] += 1
        if background_points is not None and background_colors is not None and len(background_points) > 0:
            bg_p = np.asarray(background_points, dtype=np.float64)
            bg_c = np.asarray(background_colors, dtype=np.uint8)
            if len(bg_p) > 700:
                rng = np.random.RandomState(1)
                idx = rng.choice(len(bg_p), 700, replace=False)
                bg_p, bg_c = bg_p[idx], bg_c[idx]
            self._bg_pts = bg_p.copy()
            self._bg_rgb = bg_c.copy()
        else:
            self._bg_pts = np.empty((0, 3), dtype=np.float64)
            self._bg_rgb = np.empty((0, 3), dtype=np.uint8)
        if focus_center is not None:
            self._focus_center = np.asarray(focus_center, dtype=np.float64).reshape(3).copy()
        elif len(pts) > 0:
            self._focus_center = np.median(pts, axis=0)

    @property
    def observed_scene_points(self) -> np.ndarray:
        """Cached foreground + background 3D scene point cloud P_t (zero duplicate reconstruction)."""
        if len(self._surface_pts) > 0 and len(self._bg_pts) > 0:
            return np.vstack((self._surface_pts, self._bg_pts))
        if len(self._surface_pts) > 0:
            return self._surface_pts
        return self._bg_pts

    def _set_gripper(self, tcp_pose: np.ndarray, jaw_width_m: float) -> None:
        T = validate_pose(tcp_pose)
        half = float(np.clip(jaw_width_m * 0.5, 0.004, 0.042))
        self._model.geom_pos[self._left_id, 0] = -half - 0.005
        self._model.geom_pos[self._right_id, 0] = half + 0.005
        self._data.mocap_pos[0] = T[:3, 3]
        self._data.mocap_quat[0] = rot_to_quat_wxyz(T[:3, :3])
        self._mj.mj_forward(self._model, self._data)

    def _set_camera_from_pinhole(self, camera: PinholeCamera) -> None:
        # Optical [right, down, forward] -> MuJoCo camera [right, up, -forward]
        R_opt = camera.T_world_camera[:3, :3]
        R_mj = R_opt @ np.diag([1.0, -1.0, -1.0])
        self._model.cam_pos[self._cam_id] = camera.T_world_camera[:3, 3]
        self._model.cam_quat[self._cam_id] = rot_to_quat_wxyz(R_mj)
        fy = float(camera.K[1, 1])
        fovy_deg = float(np.rad2deg(2.0 * np.arctan2(0.5 * camera.height, fy)))
        self._model.cam_fovy[self._cam_id] = fovy_deg
        self._mj.mj_forward(self._model, self._data)

    def _set_oblique_camera(
        self, source_eye: np.ndarray, focus: np.ndarray, span_m: float, *, azimuth_deg: float = 38.0
    ) -> None:
        """Place an oblique side camera viewing the target at `azimuth_deg` horizontal offset."""
        horiz = (source_eye - focus)[:2]
        n = float(np.linalg.norm(horiz))
        if n < 0.02:
            horiz = np.array([1.0, 0.0])
        else:
            horiz = horiz / n
        ang = np.deg2rad(float(azimuth_deg))
        rot_xy = np.array([
            horiz[0] * np.cos(ang) - horiz[1] * np.sin(ang),
            horiz[0] * np.sin(ang) + horiz[1] * np.cos(ang),
        ])
        dist = float(np.clip(span_m * 2.1, 0.24, 0.48))
        eye = focus + np.array([rot_xy[0] * dist * 0.88, rot_xy[1] * dist * 0.88, dist * 0.50])
        forward = unit(focus - eye)
        right = unit(np.cross(forward, np.array([0.0, 0.0, 1.0])))
        up = np.cross(right, forward)
        # MuJoCo camera axes: X=right, Y=up, Z=-forward
        R_mj = np.column_stack((right, up, -forward))
        self._model.cam_pos[self._cam_id] = eye
        self._model.cam_quat[self._cam_id] = rot_to_quat_wxyz(R_mj)
        self._model.cam_fovy[self._cam_id] = 42.0
        self._mj.mj_forward(self._model, self._data)

    def _inject_point_cloud_geoms(
        self,
        scene,
        pts: np.ndarray,
        cols: np.ndarray,
        radius: float,
        alpha: float = 1.0,
        *,
        precomputed_rgba: np.ndarray | None = None,
    ) -> None:
        mj = self._mj
        eye3 = np.eye(3, dtype=np.float64).ravel()
        size = np.array([radius, radius, radius], dtype=np.float64)
        if precomputed_rgba is not None and len(precomputed_rgba) == len(pts):
            for p, rgba in zip(pts, precomputed_rgba):
                if scene.ngeom >= scene.maxgeom:
                    break
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, size, p, eye3, rgba)
                scene.ngeom += 1
            return
        for p, c in zip(pts, cols):
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]
            rgba = np.array([c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, alpha], dtype=np.float32)
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, size, p.astype(np.float64), eye3, rgba)
            scene.ngeom += 1

    def render_ghost_overlay(
        self,
        rgb: np.ndarray,
        camera: PinholeCamera,
        candidate_pose: np.ndarray,
        jaw_width_m: float,
        *,
        current_pose: np.ndarray | None = None,
        contact_point: np.ndarray | None = None,
        alpha: float = 0.58,
        crop_center_world: np.ndarray | None = None,
    ) -> np.ndarray:
        """Composite 3D MuJoCo ghost gripper onto real RGB using exact calibrated camera.

        Results are memoized per (scene_version, rgb_id, candidate_pose, jaw, crop) so
        Active Viewpoint azimuth changes or overlapping magnitude candidates NEVER repeat
        expensive MuJoCo overlay/segmentation rendering.
        """
        cache_key = (
            self._scene_version,
            id(rgb),
            tuple(np.round(np.asarray(candidate_pose, dtype=np.float64).ravel(), 4).tolist()),
            round(float(jaw_width_m), 4),
            tuple(np.round(np.asarray(current_pose, dtype=np.float64)[:3, 3], 4).tolist()) if current_pose is not None else None,
            tuple(np.round(np.asarray(contact_point, dtype=np.float64), 4).tolist()) if contact_point is not None else None,
            tuple(np.round(np.asarray(crop_center_world, dtype=np.float64), 4).tolist()) if crop_center_world is not None else None,
            round(float(alpha), 3),
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            self.render_stats["overlay_cache_hits"] += 1
            return cached.copy()
        self.render_stats["overlay_renders"] += 1
        base_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(
            (self.tile_size, self.tile_size), Image.Resampling.BILINEAR
        )
        base_arr = np.asarray(base_img, dtype=np.float32)

        if self._renderer is not None:
            self._set_gripper(candidate_pose, jaw_width_m)
            self._set_camera_from_pinhole(camera)
            self._renderer.update_scene(self._data, camera="view")
            self._renderer.enable_segmentation_rendering()
            seg = self._renderer.render()
            self._renderer.disable_segmentation_rendering()
            ghost_rgb = self._renderer.render().astype(np.float32)
            # Foreground mask = any valid gripper geom (geom id >= 0)
            mask = (seg[:, :, 0] >= 0)
            # Tint ghost slightly cyan-bright for effortless separation from real robot
            tinted = np.clip(ghost_rgb * np.array([0.55, 1.15, 1.20], dtype=np.float32), 0, 255)
            out = base_arr.copy()
            out[mask] = (1.0 - alpha) * base_arr[mask] + alpha * tinted[mask]
            img = Image.fromarray(out.astype(np.uint8))
        else:
            # Pure-2D analytic wireframe fallback (used in headless unit tests without GL)
            img = Image.fromarray(base_arr.astype(np.uint8))
            self._draw_wireframe_gripper(img, camera, candidate_pose, jaw_width_m, color=(40, 240, 245))

        # Overlay motion arrow from current TCP to candidate TCP + target contact dot
        pen = ImageDraw.Draw(img)
        sx = self.tile_size / max(float(camera.width), 1.0)
        sy = self.tile_size / max(float(camera.height), 1.0)

        def _proj(pt3: np.ndarray) -> tuple[int, int] | None:
            uv = camera.project(pt3.reshape(1, 3))[0]
            if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 5000:
                return None
            return int(round(uv[0] * sx)), int(round(uv[1] * sy))

        if current_pose is not None:
            p0 = _proj(current_pose[:3, 3])
            p1 = _proj(candidate_pose[:3, 3])
            if p0 and p1:
                pen.line([p0, p1], fill=(20, 40, 45), width=4)
                pen.line([p0, p1], fill=(80, 255, 240), width=2)
                pen.ellipse([p1[0] - 3, p1[1] - 3, p1[0] + 3, p1[1] + 3], fill=(255, 200, 40), outline=(20, 20, 20))
        if contact_point is not None:
            pc = _proj(contact_point)
            if pc:
                pen.ellipse([pc[0] - 5, pc[1] - 5, pc[0] + 5, pc[1] + 5], outline=(255, 165, 30), width=2)

        # Optional local zoom around the interaction zone so millimeter shifts are clearly visible
        if crop_center_world is not None:
            center_px = _proj(crop_center_world)
            if center_px is not None:
                half_crop = int(self.tile_size * 0.34)
                cx = int(np.clip(center_px[0], half_crop, self.tile_size - half_crop))
                cy = int(np.clip(center_px[1], half_crop, self.tile_size - half_crop))
                crop = img.crop((cx - half_crop, cy - half_crop, cx + half_crop, cy + half_crop))
                img = crop.resize((self.tile_size, self.tile_size), Image.Resampling.BICUBIC)
        out_arr = np.asarray(img, dtype=np.uint8)
        if len(self._overlay_cache) > 64:
            self._overlay_cache.clear()
        self._overlay_cache[cache_key] = out_arr
        return out_arr.copy()

    def _draw_wireframe_gripper(
        self,
        img: Image.Image,
        camera: PinholeCamera,
        pose: np.ndarray,
        jaw_width_m: float,
        color: tuple[int, int, int],
    ) -> None:
        pen = ImageDraw.Draw(img)
        sx = self.tile_size / max(float(camera.width), 1.0)
        sy = self.tile_size / max(float(camera.height), 1.0)
        half = 0.5 * jaw_width_m
        local_pts = np.array([
            [-half, 0.0, 0.0],
            [-half, 0.0, -0.048],
            [half, 0.0, -0.048],
            [half, 0.0, 0.0],
            [0.0, 0.0, -0.048],
            [0.0, 0.0, -0.095],
        ])
        world_pts = local_pts @ pose[:3, :3].T + pose[:3, 3]
        uv = camera.project(world_pts)
        if not np.isfinite(uv).all():
            return
        pts = [(int(round(u * sx)), int(round(v * sy))) for u, v in uv]
        pen.line(pts[:4], fill=(15, 30, 35), width=5)
        pen.line(pts[:4], fill=color, width=3)
        pen.line(pts[4:6], fill=color, width=3)

    def render_imagined_side_view(
        self,
        source_camera: PinholeCamera,
        candidate_pose: np.ndarray,
        jaw_width_m: float,
        *,
        contact_point: np.ndarray | None = None,
        azimuth_deg: float = 38.0,
    ) -> np.ndarray:
        """Render the cached observed 3D surface cloud + candidate 3D gripper from an oblique side angle."""
        self.render_stats["side_renders"] += 1
        if self._renderer is None:
            # High-clarity 3D perspective software fallback (used when MuJoCo GL is unavailable, e.g. RoboTwin env)
            canvas = Image.new("RGB", (self.tile_size, self.tile_size), (26, 32, 36))
            pen = ImageDraw.Draw(canvas)
            focus = 0.5 * (self._focus_center + candidate_pose[:3, 3]) if len(self._surface_pts) > 0 else candidate_pose[:3, 3]
            span = self._surface_span
            if len(self._surface_pts) > 0:
                span = max(span, float(np.linalg.norm(candidate_pose[:3, 3] - self._focus_center)) * 1.8)
            horiz = (source_camera.position_world - focus)[:2]
            hn = float(np.linalg.norm(horiz))
            horiz = (horiz / hn) if hn >= 0.02 else np.array([1.0, 0.0])
            ang = np.deg2rad(float(azimuth_deg))
            rot_xy = np.array([horiz[0] * np.cos(ang) - horiz[1] * np.sin(ang), horiz[0] * np.sin(ang) + horiz[1] * np.cos(ang)])
            dist = float(np.clip(span * 2.1, 0.24, 0.48))
            eye = focus + np.array([rot_xy[0] * dist * 0.88, rot_xy[1] * dist * 0.88, dist * 0.50])
            fwd = unit(focus - eye)
            right = unit(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
            up = np.cross(right, fwd)
            focal = self.tile_size * 1.18

            def _proj3(p: np.ndarray) -> tuple[int, int, float] | None:
                rel = p - eye
                z = float(np.dot(rel, fwd))
                if z < 0.03:
                    return None
                u = int(round(self.tile_size * 0.5 + (float(np.dot(rel, right)) / z) * focal))
                v = int(round(self.tile_size * 0.5 - (float(np.dot(rel, up)) / z) * focal))
                return u, v, z

            # Draw clean support plane quad underneath target (reuses cached _z_floor)
            if len(self._surface_pts) > 0:
                z_floor = self._z_floor + 0.001
                cxy = self._focus_center[:2]
                quad_w = [
                    np.array([cxy[0] - 0.16, cxy[1] - 0.16, z_floor]),
                    np.array([cxy[0] + 0.16, cxy[1] - 0.16, z_floor]),
                    np.array([cxy[0] + 0.16, cxy[1] + 0.16, z_floor]),
                    np.array([cxy[0] - 0.16, cxy[1] + 0.16, z_floor]),
                ]
                q2 = [_proj3(q) for q in quad_w]
                if all(p is not None for p in q2):
                    pen.polygon([(p[0], p[1]) for p in q2], fill=(78, 86, 92), outline=(105, 115, 122))

                # Painter's-order colored observed 3D surface cloud
                pts_sub = self._surface_pts[::2]
                cols_sub = self._surface_rgb[::2]
                proj_list = []
                for p, c in zip(pts_sub, cols_sub):
                    pr = _proj3(p)
                    if pr is not None and -4 <= pr[0] < self.tile_size + 4 and -4 <= pr[1] < self.tile_size + 4:
                        proj_list.append((pr[2], pr[0], pr[1], (int(c[0]), int(c[1]), int(c[2]))))
                proj_list.sort(key=lambda t: -t[0])
                for _, u, v, col in proj_list:
                    pen.ellipse([u - 2, v - 2, u + 2, v + 2], fill=col)

            # Draw solid 3D candidate gripper (wrist + palm bar + left/right cyan fingers + gold tip)
            half = float(np.clip(jaw_width_m * 0.5, 0.006, 0.044))
            R, t = candidate_pose[:3, :3], candidate_pose[:3, 3]
            local = {
                "l_tip": np.array([-half, 0.0, 0.0]),
                "l_top": np.array([-half, 0.0, -0.052]),
                "r_top": np.array([half, 0.0, -0.052]),
                "r_tip": np.array([half, 0.0, 0.0]),
                "palm": np.array([0.0, 0.0, -0.056]),
                "wrist": np.array([0.0, 0.0, -0.105]),
                "tip": np.array([0.0, 0.0, 0.0]),
            }
            pr_g = {k: _proj3(R @ v + t) for k, v in local.items()}
            if all(pr_g[k] is not None for k in ("l_tip", "l_top", "r_top", "r_tip", "palm", "wrist")):
                p2 = {k: (pr_g[k][0], pr_g[k][1]) for k in pr_g if pr_g[k] is not None}
                pen.line([p2["palm"], p2["wrist"]], fill=(210, 222, 228), width=12)
                pen.line([p2["l_top"], p2["r_top"]], fill=(232, 240, 244), width=10)
                pen.line([p2["l_top"], p2["l_tip"]], fill=(20, 225, 240), width=7)
                pen.line([p2["r_top"], p2["r_tip"]], fill=(20, 225, 240), width=7)
                pen.ellipse([p2["tip"][0] - 4, p2["tip"][1] - 4, p2["tip"][0] + 4, p2["tip"][1] + 4], fill=(255, 195, 45), outline=(15, 15, 15))
            if contact_point is not None:
                pc = _proj3(np.asarray(contact_point, dtype=np.float64))
                if pc is not None:
                    pen.ellipse([pc[0] - 5, pc[1] - 5, pc[0] + 5, pc[1] + 5], fill=(255, 165, 30), outline=(20, 20, 20))
            return np.asarray(canvas, dtype=np.uint8)

        focus = 0.5 * (self._focus_center + candidate_pose[:3, 3]) if len(self._surface_pts) > 0 else candidate_pose[:3, 3]
        span = self._surface_span
        if len(self._surface_pts) > 0:
            span = max(span, float(np.linalg.norm(candidate_pose[:3, 3] - self._focus_center)) * 1.8)
        self._set_gripper(candidate_pose, jaw_width_m)
        self._set_oblique_camera(source_camera.position_world, focus, span, azimuth_deg=azimuth_deg)
        self._renderer.update_scene(self._data, camera="view")
        # Render cached observed target surface ONLY (zero recomputation of quantile/RGBA/span)
        if len(self._surface_pts) > 0:
            self._inject_point_cloud_geoms(
                self._renderer.scene,
                self._surface_pts,
                self._surface_rgb,
                radius=0.0052,
                alpha=1.0,
                precomputed_rgba=self._surface_rgba,
            )
            # Clean reference support plane underneath target for effortless height/clearance judgment
            if self._renderer.scene.ngeom < self._renderer.scene.maxgeom:
                z_floor = self._z_floor
                g = self._renderer.scene.geoms[self._renderer.scene.ngeom]
                self._mj.mjv_initGeom(
                    g,
                    self._mj.mjtGeom.mjGEOM_BOX,
                    np.array([0.22, 0.22, 0.004], dtype=np.float64),
                    np.array([self._focus_center[0], self._focus_center[1], z_floor], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.36, 0.40, 0.42, 0.90], dtype=np.float32),
                )
                self._renderer.scene.ngeom += 1
        if contact_point is not None and self._renderer.scene.ngeom < self._renderer.scene.maxgeom:
            g = self._renderer.scene.geoms[self._renderer.scene.ngeom]
            self._mj.mjv_initGeom(
                g,
                self._mj.mjtGeom.mjGEOM_SPHERE,
                np.array([0.007, 0.007, 0.007], dtype=np.float64),
                np.asarray(contact_point, dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array([1.0, 0.65, 0.12, 0.95], dtype=np.float32),
            )
            self._renderer.scene.ngeom += 1
        img = self._renderer.render()
        return np.asarray(img, dtype=np.uint8)

    def build_choice_board(
        self,
        frame: SensorFrame,
        options: Sequence[RenderedOption],
        *,
        title: str,
        legend: str = "Cyan = candidate 3D gripper pose | Gold dot = target contact | Compare real overlay (L) + 3D side view (R)",
        include_wrist: bool = True,
    ) -> Image.Image:
        """Assemble a crisp, high-resolution visual choice board for the VLM."""
        if not options:
            raise ValueError("Cannot build choice board with zero options")
        ts = self.tile_size
        has_side = any(o.imagined_rgb is not None for o in options)
        card_w = (ts * 2 + 6) if has_side else ts
        card_h = ts + 30
        cols = 2 if has_side else min(3, len(options))
        rows = (len(options) + cols - 1) // cols
        pad = 12
        header_h = ts + 28 if include_wrist or True else 72
        board_w = max(cols * card_w + (cols + 1) * pad, ts * 2 + 3 * pad + 260)
        board_h = header_h + rows * card_h + (rows + 1) * pad

        canvas = Image.new("RGB", (board_w, board_h), (20, 26, 30))
        pen = ImageDraw.Draw(canvas)
        f_title = _load_font(18)
        f_sub = _load_font(14)
        f_badge = _load_font(20)

        # Header: Current primary view + optional wrist view + task prompt
        prim_img = Image.fromarray(frame.primary.rgb).resize((ts, ts), Image.Resampling.BILINEAR)
        canvas.paste(prim_img, (pad, pad))
        pen.rectangle([pad, pad, pad + 115, pad + 24], fill=(15, 20, 24))
        pen.text((pad + 6, pad + 4), "Current RGB", font=f_sub, fill=(240, 245, 245))

        text_x = pad + ts + pad
        if include_wrist:
            # Show active wrist camera plus up to 1 additional calibrated view (e.g. front_camera on RoboTwin)
            aux_names: list[str] = []
            if frame.wrist_view and frame.wrist_view in frame.views and frame.wrist_view != frame.primary_view:
                aux_names.append(frame.wrist_view)
            for vname in frame.views.keys():
                if vname != frame.primary_view and vname not in aux_names:
                    aux_names.append(vname)
            max_aux = 2 if board_w >= ts * 3 + 4 * pad + 240 else 1
            for vname in aux_names[:max_aux]:
                v_img = Image.fromarray(frame.views[vname].rgb).resize((ts, ts), Image.Resampling.BILINEAR)
                canvas.paste(v_img, (text_x, pad))
                tag = "Wrist Cam" if vname == frame.wrist_view else vname.replace("_camera", "").replace("_", " ").title()
                pen.rectangle([text_x, pad, min(text_x + 125, text_x + ts), pad + 24], fill=(15, 20, 24))
                pen.text((text_x + 6, pad + 4), tag[:16], font=f_sub, fill=(240, 245, 245))
                text_x += ts + pad

        max_text_w = board_w - text_x - pad

        def _draw_wrapped(text: str, y_start: int, font: ImageFont.ImageFont, fill: tuple[int, int, int]) -> int:
            words = text.split()
            lines: list[str] = []
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if cur and pen.textlength(cand, font=font) > max_text_w:
                    lines.append(cur)
                    cur = w
                else:
                    cur = cand
            if cur:
                lines.append(cur)
            y = y_start
            for ln in lines:
                pen.text((text_x, y), ln, font=font, fill=fill)
                y += 22
            return y

        y_next = _draw_wrapped(title, pad + 6, f_title, (250, 248, 240))
        y_next = _draw_wrapped(legend, y_next + 6, f_sub, (145, 225, 225))
        _draw_wrapped(
            f"Jaw opening: {frame.jaw_width_m * 1000:.1f} mm | Valid IDs: {', '.join(o.label for o in options)}",
            y_next + 8,
            f_sub,
            (210, 215, 215),
        )

        # Option cards
        for idx, opt in enumerate(options):
            r, c = divmod(idx, cols)
            x0 = pad + c * (card_w + pad)
            y0 = header_h + pad + r * (card_h + pad)
            pen.rectangle([x0 - 2, y0 - 2, x0 + card_w + 2, y0 + card_h + 2], outline=(65, 85, 92), width=2)
            # Label header bar
            pen.rectangle([x0, y0, x0 + card_w, y0 + 28], fill=(32, 46, 52))
            pen.rectangle([x0, y0, x0 + 34, y0 + 28], fill=(245, 185, 45))
            pen.text((x0 + 10, y0 + 3), opt.label, font=f_badge, fill=(15, 20, 22))
            pen.text((x0 + 42, y0 + 6), opt.subtitle[:48], font=f_sub, fill=(235, 242, 244))

            ov = Image.fromarray(opt.overlay_rgb).resize((ts, ts), Image.Resampling.BILINEAR)
            canvas.paste(ov, (x0, y0 + 30))
            if has_side and opt.imagined_rgb is not None:
                im = Image.fromarray(opt.imagined_rgb).resize((ts, ts), Image.Resampling.BILINEAR)
                canvas.paste(im, (x0 + ts + 6, y0 + 30))
        return canvas


def build_grounding_choice_board(
    frame: SensorFrame,
    proposals: Sequence,
    *,
    title: str,
    crop_size: int = 224,
    include_none: bool = True,
) -> Image.Image:
    """Build a crisp Grounding-by-Choice board: full annotated RGB + enlarged high-res object crops.

    Allows a frozen VLM to inspect fine-grained text labels (e.g., 'ALPHABET SOUP' vs 'Milk')
    and shapes on zoomed-in crops and pick a single letter via single-pass logit scoring.
    """
    if not proposals:
        raise ValueError("Cannot build grounding board with zero proposals")
    rgb = frame.primary.rgb
    h, w = rgb.shape[:2]
    full = Image.fromarray(rgb).convert("RGB")
    fpen = ImageDraw.Draw(full)
    f_tag = _load_font(16)
    palette = [
        (255, 190, 40), (60, 235, 240), (110, 245, 130), (255, 115, 115),
        (215, 135, 255), (255, 155, 70), (120, 185, 255), (245, 245, 110),
    ]
    for i, prop in enumerate(proposals):
        col = palette[i % len(palette)]
        x0, y0, x1, y1 = prop.bbox_px
        fpen.rectangle([x0, y0, x1, y1], outline=col, width=3)
        fpen.rectangle([x0, max(0, y0 - 20), x0 + 22, y0 + 2], fill=col)
        fpen.text((x0 + 5, max(0, y0 - 19)), prop.label, font=f_tag, fill=(10, 14, 16))

    full_sz = min(384, max(crop_size * 2, 320))
    full_disp = full.resize((full_sz, full_sz), Image.Resampling.BILINEAR)

    # Zero-leakage Top-Down 3D RGB-D Metric Map (camera-aligned Left/Right vs Front/Back)
    map_h = 176
    cam_axes = frame.primary.camera.axes_world
    r_ax = cam_axes[:2, 0].astype(np.float64)
    r_ax = r_ax / max(float(np.linalg.norm(r_ax)), 1e-6)
    f_ax = cam_axes[:2, 2].astype(np.float64)
    f_ax = f_ax / max(float(np.linalg.norm(f_ax)), 1e-6)
    centers_xy = np.array([np.asarray(p.center[:2], dtype=np.float64) for p in proposals], dtype=np.float64)
    ref_xy = np.mean(centers_xy, axis=0)
    proj_r = (centers_xy - ref_xy) @ r_ax
    proj_f = (centers_xy - ref_xy) @ f_ax

    n = len(proposals)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    pad = 10
    card_w = crop_size
    card_h = crop_size + 26
    right_w = cols * card_w + (cols + 1) * pad
    right_h = rows * card_h + (rows + 1) * pad
    left_h = full_sz + pad + map_h + 2 * pad
    board_w = full_sz + 2 * pad + right_w
    f_title = _load_font(18)
    f_sub = _load_font(14)
    f_badge = _load_font(18)
    f_tiny = _load_font(12)

    # Wrap full grounding title cleanly (never silently truncate the target noun!)
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_tw = board_w - 2 * pad
    title_lines: list[str] = []
    cur = ""
    for word in f"Grounding Choice: {title}".split():
        cand = f"{cur} {word}".strip()
        if cur and tmp_draw.textlength(cand, font=f_title) > max_tw:
            title_lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        title_lines.append(cur)
    header_h = 34 + 24 * len(title_lines)
    board_h = header_h + max(left_h, right_h)

    canvas = Image.new("RGB", (board_w, board_h), (18, 24, 28))
    pen = ImageDraw.Draw(canvas)

    ty = 8
    for ln in title_lines:
        pen.text((pad, ty), ln, font=f_title, fill=(248, 250, 250))
        ty += 24
    none_note = ", or N if target is NOT boxed (e.g., cabinet/drawer/elevated surface)" if include_none else ""
    pen.text(
        (pad, ty + 2),
        f"Inspect full scene (L), top-down 3D RGB-D map (bottom-L) & crops (R). Pick ONE letter ({', '.join(p.label for p in proposals)}{none_note}).",
        font=f_sub,
        fill=(145, 225, 228),
    )
    canvas.paste(full_disp, (pad, header_h + pad))

    # Draw Top-Down 3D RGB-D Metric Map directly under full scene
    mx0, my0 = pad, header_h + pad + full_sz + pad
    mx1, my1 = mx0 + full_sz, my0 + map_h
    pen.rectangle([mx0, my0, mx1, my1], fill=(24, 32, 37), outline=(72, 92, 100), width=2)
    pen.rectangle([mx0, my0, mx1, my0 + 22], fill=(32, 44, 50))
    pen.text((mx0 + 6, my0 + 4), "Top-Down 3D Metric Map (10cm grid | Back=top, Front=bottom)", font=f_tiny, fill=(175, 232, 235))
    plot_x0, plot_y0, plot_x1, plot_y1 = mx0 + 18, my0 + 28, mx1 - 18, my1 - 18
    r_half = max(0.24, float(np.max(np.abs(proj_r))) + 0.08)
    f_half = max(0.18, float(np.max(np.abs(proj_f))) + 0.08)
    scale = min((plot_x1 - plot_x0) / (2.0 * r_half), (plot_y1 - plot_y0) / (2.0 * f_half))
    mid_x = 0.5 * (plot_x0 + plot_x1)
    mid_y = 0.5 * (plot_y0 + plot_y1)
    # 10 cm metric gridlines
    for step_m in np.arange(-0.6, 0.61, 0.10):
        gx = mid_x + step_m * scale
        if plot_x0 <= gx <= plot_x1:
            pen.line([(gx, plot_y0), (gx, plot_y1)], fill=(42, 54, 60), width=1)
        gy = mid_y - step_m * scale
        if plot_y0 <= gy <= plot_y1:
            pen.line([(plot_x0, gy), (plot_x1, gy)], fill=(42, 54, 60), width=1)
    pen.text((plot_x0 + 2, plot_y1 + 2), "LEFT", font=f_tiny, fill=(150, 170, 175))
    pen.text((plot_x1 - 36, plot_y1 + 2), "RIGHT", font=f_tiny, fill=(150, 170, 175))
    pen.text((int(mid_x) - 18, plot_y0 - 2), "BACK", font=f_tiny, fill=(150, 170, 175))
    pen.text((int(mid_x) - 20, plot_y1 + 2), "FRONT", font=f_tiny, fill=(150, 170, 175))
    for i, prop in enumerate(proposals):
        col = palette[i % len(palette)]
        px = float(np.clip(mid_x + proj_r[i] * scale, plot_x0 + 10, plot_x1 - 10))
        py = float(np.clip(mid_y - proj_f[i] * scale, plot_y0 + 10, plot_y1 - 10))
        rad = 11
        pen.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col, outline=(12, 16, 18), width=2)
        pen.text((px - 4, py - 7), prop.label, font=f_tiny, fill=(10, 14, 16))

    base_x = full_sz + 2 * pad
    for i, prop in enumerate(proposals):
        r, c = divmod(i, cols)
        cx = base_x + pad + c * (card_w + pad)
        cy = header_h + pad + r * (card_h + pad)
        col = palette[i % len(palette)]
        x0, y0, x1, y1 = prop.bbox_px
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        m = max(6, int(0.18 * max(bw, bh)))
        crop = Image.fromarray(rgb).crop((max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)))
        crop = crop.resize((crop_size, crop_size), Image.Resampling.BICUBIC)
        # Zero-leakage 3D metric geometry badge from RGB-D points (distinguishes tall bottles vs cans & elevated bowls)
        geom_tag = f"Object {prop.label}"
        pts_w = getattr(prop, "points_world", None)
        if pts_w is not None and len(pts_w) >= 8:
            lo_q, hi_q = np.quantile(pts_w, [0.05, 0.95], axis=0)
            h_cm = max(1.0, float(hi_q[2] - lo_q[2]) * 100.0)
            w_cm = max(1.0, float(max(hi_q[0] - lo_q[0], hi_q[1] - lo_q[1])) * 100.0)
            elev_cm = float(lo_q[2] - getattr(prop, "support_z", float(lo_q[2]))) * 100.0
            if elev_cm >= 4.0:
                geom_tag = f"H{h_cm:.0f}xW{w_cm:.0f}cm +{elev_cm:.0f}cm"
            else:
                geom_tag = f"H{h_cm:.0f}xW{w_cm:.0f}cm"
        pen.rectangle([cx - 2, cy - 2, cx + card_w + 2, cy + card_h + 2], outline=col, width=2)
        pen.rectangle([cx, cy, cx + card_w, cy + 26], fill=(30, 42, 48))
        pen.rectangle([cx, cy, cx + 30, cy + 26], fill=col)
        pen.text((cx + 8, cy + 3), prop.label, font=f_badge, fill=(10, 14, 16))
        pen.text((cx + 36, cy + 5), geom_tag, font=f_sub, fill=(235, 240, 242))
        canvas.paste(crop, (cx, cy + 26))
    return canvas


def build_active_inspect_board(
    frame: SensorFrame,
    proposals: Sequence,
    *,
    title: str,
    wrist_closeups: dict[str, np.ndarray] | None = None,
    wrist_target_uv: dict[str, tuple[float, float]] | None = None,
    crop_size: int = 240,
    include_none: bool = True,
) -> Image.Image:
    """Build an uncertainty-triggered Active Perception Inspection board for top-K ambiguous targets.

    Displays an uncluttered overview scene highlighting ONLY the competing candidates on the left,
    and large side-by-side overview crops + optional live physical wrist-camera close-ups on the right.
    """
    if not proposals:
        raise ValueError("Cannot build active inspection board with zero proposals")
    rgb = frame.primary.rgb
    h, w = rgb.shape[:2]
    full = Image.fromarray(rgb).convert("RGB")
    fpen = ImageDraw.Draw(full)
    f_tag = _load_font(18)
    palette = [(255, 190, 40), (60, 235, 240), (110, 245, 130), (255, 115, 115)]
    for i, prop in enumerate(proposals):
        col = palette[i % len(palette)]
        x0, y0, x1, y1 = prop.bbox_px
        fpen.rectangle([x0, y0, x1, y1], outline=col, width=4)
        fpen.rectangle([x0, max(0, y0 - 22), x0 + 26, y0 + 2], fill=col)
        fpen.text((x0 + 6, max(0, y0 - 21)), prop.label, font=f_tag, fill=(10, 14, 16))

    closeups = wrist_closeups or {}
    has_any_wrist = any(p.label in closeups for p in proposals)
    pad = 10
    card_w = crop_size
    card_h = (crop_size * 2 + 48) if has_any_wrist else (crop_size + 28)
    full_sz = min(400, max(card_h, 320))
    full_disp = full.resize((full_sz, full_sz), Image.Resampling.BILINEAR)

    n = len(proposals)
    right_w = n * card_w + (n + 1) * pad
    board_w = full_sz + 2 * pad + right_w
    f_title = _load_font(18)
    f_sub = _load_font(14)
    f_badge = _load_font(18)

    tmp_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_tw = board_w - 2 * pad
    title_lines: list[str] = []
    cur = ""
    for word in f"Active Close-Up Inspection: {title}".split():
        cand = f"{cur} {word}".strip()
        if cur and tmp_draw.textlength(cand, font=f_title) > max_tw:
            title_lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        title_lines.append(cur)
    header_h = 34 + 24 * len(title_lines)
    board_h = header_h + max(full_sz + 2 * pad, card_h + 2 * pad)

    canvas = Image.new("RGB", (board_w, board_h), (16, 22, 26))
    pen = ImageDraw.Draw(canvas)
    ty = 8
    for ln in title_lines:
        pen.text((pad, ty), ln, font=f_title, fill=(248, 250, 250))
        ty += 24
    none_note = ", or N if none match" if include_none else ""
    pen.text(
        (pad, ty + 2),
        f"Compare competing candidates ({', '.join(p.label for p in proposals)}{none_note}): label, shape, color & landmarks.",
        font=f_sub,
        fill=(145, 225, 228),
    )
    canvas.paste(full_disp, (pad, header_h + pad))

    base_x = full_sz + 2 * pad
    for i, prop in enumerate(proposals):
        cx = base_x + pad + i * (card_w + pad)
        cy = header_h + pad
        col = palette[i % len(palette)]
        x0, y0, x1, y1 = prop.bbox_px
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        m = max(6, int(0.16 * max(bw, bh)))
        crop = Image.fromarray(rgb).crop((max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)))
        crop = crop.resize((crop_size, crop_size), Image.Resampling.BICUBIC)

        geom_tag = f"Candidate {prop.label}"
        pts_w = getattr(prop, "points_world", None)
        if pts_w is not None and len(pts_w) >= 8:
            lo_q, hi_q = np.quantile(pts_w, [0.05, 0.95], axis=0)
            h_cm = max(1.0, float(hi_q[2] - lo_q[2]) * 100.0)
            w_cm = max(1.0, float(max(hi_q[0] - lo_q[0], hi_q[1] - lo_q[1])) * 100.0)
            elev_cm = float(lo_q[2] - getattr(prop, "support_z", float(lo_q[2]))) * 100.0
            geom_tag = f"H{h_cm:.0f}xW{w_cm:.0f}cm +{elev_cm:.0f}cm" if elev_cm >= 4.0 else f"H{h_cm:.0f}xW{w_cm:.0f}cm"

        pen.rectangle([cx - 2, cy - 2, cx + card_w + 2, cy + card_h + 2], outline=col, width=3)
        pen.rectangle([cx, cy, cx + card_w, cy + 28], fill=(30, 42, 48))
        pen.rectangle([cx, cy, cx + 32, cy + 28], fill=col)
        pen.text((cx + 9, cy + 4), prop.label, font=f_badge, fill=(10, 14, 16))
        pen.text((cx + 38, cy + 6), geom_tag, font=f_sub, fill=(235, 240, 242))
        canvas.paste(crop, (cx, cy + 28))

        if has_any_wrist:
            wy = cy + 28 + crop_size
            pen.rectangle([cx, wy, cx + card_w, wy + 20], fill=(24, 36, 42))
            if prop.label in closeups:
                pen.text((cx + 6, wy + 3), "Active Wrist Close-Up (crosshair=target)", font=f_sub, fill=(145, 235, 238))
                raw_w = np.asarray(closeups[prop.label], dtype=np.uint8)
                wh, ww = raw_w.shape[:2]
                w_im = Image.fromarray(raw_w).convert("RGB").resize((crop_size, crop_size), Image.Resampling.BICUBIC)
                # Draw calibrated target crosshair directly onto the candidate object in the wrist close-up
                uv_map = wrist_target_uv or {}
                if prop.label in uv_map:
                    u_px, v_px = uv_map[prop.label]
                    ux = int(round(u_px * crop_size / max(float(ww), 1.0)))
                    vy = int(round(v_px * crop_size / max(float(wh), 1.0)))
                    if 4 <= ux < crop_size - 4 and 4 <= vy < crop_size - 4:
                        wpen = ImageDraw.Draw(w_im)
                        r_c = 18
                        wpen.ellipse([ux - r_c, vy - r_c, ux + r_c, vy + r_c], outline=(10, 14, 16), width=5)
                        wpen.ellipse([ux - r_c, vy - r_c, ux + r_c, vy + r_c], outline=col, width=3)
                        wpen.line([(ux - r_c - 6, vy), (ux - 6, vy)], fill=col, width=2)
                        wpen.line([(ux + 6, vy), (ux + r_c + 6, vy)], fill=col, width=2)
                        wpen.line([(ux, vy - r_c - 6), (ux, vy - 6)], fill=col, width=2)
                        wpen.line([(ux, vy + 6), (ux, vy + r_c + 6)], fill=col, width=2)
                canvas.paste(w_im, (cx, wy + 20))
            else:
                pen.text((cx + 6, wy + 3), "(Overview crop only)", font=f_sub, fill=(150, 160, 165))
    return canvas


def compose_multiview_strip(
    frame: SensorFrame,
    *,
    include_primary: bool = False,
    tile_size: int = 224,
) -> Image.Image | None:
    """Compose ALL available calibrated auxiliary cameras (wrist cams + front/side cams) into one crisp labeled strip.

    Works identically for single-arm (1 wrist cam) and multi-camera bimanual setups (front + left wrist + right wrist),
    ensuring the VLM sees EVERY available viewpoint for planning, grounding, and grasp verification!
    """
    selected: list[tuple[str, np.ndarray]] = []
    if include_primary:
        selected.append((frame.primary_view, frame.primary.rgb))
    # Prioritize active wrist camera first, then other wrist cams, then front/other calibrated cameras
    ordered_names: list[str] = []
    if frame.wrist_view and frame.wrist_view in frame.views and frame.wrist_view != frame.primary_view:
        ordered_names.append(frame.wrist_view)
    for vname in frame.views.keys():
        if vname != frame.primary_view and vname not in ordered_names:
            ordered_names.append(vname)
    for vname in ordered_names[:3]:
        selected.append((vname, frame.views[vname].rgb))
    if not selected:
        return None
    if len(selected) == 1 and not include_primary:
        return Image.fromarray(selected[0][1]).convert("RGB")
    pad = 6
    w = len(selected) * tile_size + (len(selected) + 1) * pad
    h = tile_size + 2 * pad
    canvas = Image.new("RGB", (w, h), (18, 24, 28))
    pen = ImageDraw.Draw(canvas)
    font = _load_font(13)
    for i, (name, rgb) in enumerate(selected):
        x0 = pad + i * (tile_size + pad)
        im = Image.fromarray(rgb).convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, pad))
        label = name.replace("_camera", "").replace("_", " ").title()
        if frame.wrist_view == name:
            label = f"{label} (Active)"
        pen.rectangle([x0, pad, min(x0 + 160, x0 + tile_size), pad + 20], fill=(15, 20, 24))
        pen.text((x0 + 5, pad + 3), label[:22], font=font, fill=(145, 235, 238))
    return canvas
