"""Unit tests for Uncertainty-Driven Active Counterfactual Viewpoint Selection & Adaptive Early Stopping."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.geometry import make_pose
from icml_harness.harness_policy import HarnessConfig, HarnessRunReport, VisualChoiceHarness
from icml_harness.imagination import (
    Real2SimImagination,
    select_max_separation_azimuth,
    select_optimal_board_azimuth,
)
from icml_harness.perception import GroundedSurface
from icml_harness.sensor_contract import CameraView, PinholeCamera, RobotAdapter, SensorFrame, WorkspaceLimits


def _make_dummy_camera() -> PinholeCamera:
    K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera at (+0.6, 0, +1.2) looking roughly toward origin (-X, -Z)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.array([0.60, 0.0, 1.25])
    fwd = np.array([-0.60, 0.0, -0.35]); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T[:3, :3] = np.column_stack((right, down, fwd))
    return PinholeCamera(K=K, T_world_camera=T, width=128, height=128)


class _ToyAdapter(RobotAdapter):
    def __init__(self, start_xyz: np.ndarray) -> None:
        self._cam = _make_dummy_camera()
        self._pose = make_pose(np.diag([1.0, -1.0, -1.0]), start_xyz)
        self._limits = WorkspaceLimits()
        self._steps = 0

    @property
    def limits(self) -> WorkspaceLimits:
        return self._limits

    @property
    def step_count(self) -> int:
        return self._steps

    @property
    def max_steps(self) -> int:
        return 200

    def observe(self) -> SensorFrame:
        rgb = np.full((128, 128, 3), 140, dtype=np.uint8)
        return SensorFrame(
            views={"agentview": CameraView("agentview", rgb, None, self._cam)},
            tcp_pose=self._pose.copy(),
            jaw_width_m=0.075,
            primary_view="agentview",
        )

    def move_tcp(self, target_pose: np.ndarray, *, max_steps: int = 20, pos_tol_m: float = 0.008, rot_tol_rad: float = 0.08, vel_scale: float = 1.0) -> SensorFrame:
        self._pose = target_pose.copy()
        self._steps += 4
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame:
        self._steps += 2
        return self.observe()


class _MarginMockVLM:
    """Mock VLM returning deterministic calibrated logit margins."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.dir_calls = 0
        self.dir_call_meta: list[dict] = []

    def choose_option_with_scores(self, kind, board_img, instruction, subgoal, valid_ids, *, use_icl=True, retrieved_icl=None):
        if self.mode == "ambiguous_then_clear" and kind == "direction":
            self.dir_calls += 1
            self.dir_call_meta.append({"valid_ids": list(valid_ids), "use_icl": bool(use_icl)})
            if self.dir_calls == 1:
                # Ambiguous top-2 margin = 0.20 (< 0.65) -> must trigger active viewpoint re-render!
                scores = {lab: 18.0 for lab in valid_ids}
                scores[valid_ids[0]] = 22.0
                if len(valid_ids) > 1:
                    scores[valid_ids[1]] = 21.8
                return valid_ids[0], scores
            # After active re-render, option 1 wins clearly with margin = 2.40!
            scores = {lab: 18.0 for lab in valid_ids}
            winner = valid_ids[1] if len(valid_ids) > 1 else valid_ids[0]
            scores[winner] = 24.4
            scores[valid_ids[0]] = 22.0
            return winner, scores

        # High-confidence margin = 3.0 (>= 1.80) -> should trigger adaptive early stop!
        scores = {lab: 19.0 for lab in valid_ids}
        scores[valid_ids[0]] = 25.0
        if len(valid_ids) > 1:
            scores[valid_ids[1]] = 22.0
        return valid_ids[0], scores

    def choose_option(self, *args, **kwargs):
        return self.choose_option_with_scores(*args, **kwargs)[0]


class TestActiveImagination(unittest.TestCase):
    def test_max_separation_azimuth_resolves_depth_ray_ambiguity(self) -> None:
        cam = _make_dummy_camera()
        focus = np.array([0.0, 0.0, 0.90])
        R = np.diag([1.0, -1.0, -1.0])
        # Two poses separated purely along the camera X-ray (monocular depth blind spot)
        pose_a = make_pose(R, np.array([-0.03, 0.0, 0.90]))
        pose_b = make_pose(R, np.array([+0.03, 0.0, 0.90]))
        az = select_max_separation_azimuth(pose_a, pose_b, cam.position_world, focus)
        # Must select a strong oblique angle inside the front-hemisphere visibility cone (|az| <= 58 deg)
        self.assertGreaterEqual(abs(az), 35.0)
        self.assertLessEqual(abs(az), 58.0)
        self.assertGreaterEqual(abs(az - 38.0), 15.0)

    def test_rotated_side_view_renders_distinct_images(self) -> None:
        cam = _make_dummy_camera()
        R = np.diag([1.0, -1.0, -1.0])
        pose = make_pose(R, np.array([0.0, 0.0, 0.95]))
        pts = np.random.RandomState(0).uniform([-0.04, -0.04, 0.88], [0.04, 0.04, 0.94], size=(120, 3))
        cols = np.full((120, 3), 200, dtype=np.uint8)
        with Real2SimImagination(tile_size=128) as img:
            img.set_observed_scene(pts, cols, focus_center=np.array([0.0, 0.0, 0.91]))
            v1 = img.render_imagined_side_view(cam, pose, 0.06, azimuth_deg=38.0)
            v2 = img.render_imagined_side_view(cam, pose, 0.06, azimuth_deg=-90.0)
        self.assertEqual(v1.shape, (128, 128, 3))
        self.assertGreater(float(np.abs(v1.astype(np.float32) - v2.astype(np.float32)).mean()), 1.0)

    def test_active_viewpoint_triggers_on_low_margin_and_early_stops_on_high_margin(self) -> None:
        pts = np.random.RandomState(1).uniform([-0.04, -0.04, 0.88], [0.04, 0.04, 0.94], size=(120, 3))
        cols = np.full((120, 3), 180, dtype=np.uint8)
        surf = GroundedSurface(
            label="obj",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((128, 128), dtype=bool),
            points_world=pts,
            colors_rgb=cols,
            normal_points_world=pts[:32],
            normals_world=np.tile([0.0, 0.0, 1.0], (32, 1)),
            center=np.array([0.0, 0.0, 0.91]),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            support_z=0.88,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
        )
        R = np.diag([1.0, -1.0, -1.0])
        goal = make_pose(R, np.array([0.0, 0.0, 0.95]))

        # Case 1: Low logit margin triggers active re-render and switches to higher-margin option
        vlm_amb = _MarginMockVLM("ambiguous_then_clear")
        cfg = HarnessConfig(max_refine_iters=1, save_boards=False, use_active_viewpoint=True, use_adaptive_early_stop=False)
        harness = VisualChoiceHarness(vlm_amb, MultiOrientationAffordance(None), cfg)
        rep = HarnessRunReport("pick up object", {})
        ad = _ToyAdapter(np.array([0.05, 0.0, 0.96]))
        with Real2SimImagination(tile_size=128) as img:
            img.set_observed_scene(pts, cols, focus_center=surf.center)
            harness._refine_visual_choice(ad, goal, surf.center, surf, np.zeros((0, 3)), img, "pick up", "Grasp obj", rep)
        self.assertEqual(vlm_amb.dir_calls, 2)
        self.assertTrue(any("active_view" in t for t in rep.trace))
        av = next(t["active_view"] for t in rep.trace if "active_view" in t)
        self.assertGreater(av["margin_after"], av["margin_before"])

        # Case 2: High logit margin + small residual early-stops after iter 0 (skipping iters 1 & 2)
        vlm_hi = _MarginMockVLM("high_conf")
        cfg2 = HarnessConfig(max_refine_iters=3, save_boards=False, use_active_viewpoint=True, use_adaptive_early_stop=True)
        harness2 = VisualChoiceHarness(vlm_hi, MultiOrientationAffordance(None), cfg2)
        rep2 = HarnessRunReport("pick up object", {})
        ad2 = _ToyAdapter(np.array([0.015, 0.0, 0.95]))
        with Real2SimImagination(tile_size=128) as img:
            img.set_observed_scene(pts, cols, focus_center=surf.center)
            harness2._refine_visual_choice(ad2, goal, surf.center, surf, np.zeros((0, 3)), img, "pick up", "Grasp obj", rep2)
        self.assertEqual(rep2.decisions, 1)
        self.assertTrue(rep2.trace[-1].get("early_stopped", False))

    def test_default_config_enables_active_viewpoint_and_early_stop_iters(self) -> None:
        cfg = HarnessConfig()
        self.assertTrue(cfg.use_active_viewpoint)
        self.assertEqual(cfg.max_refine_iters, 2)
        self.assertTrue(cfg.use_adaptive_early_stop)

    def test_occlusion_weighted_viewpoint_avoids_foreground_clutter(self) -> None:
        cam = _make_dummy_camera()
        focus = np.array([0.0, 0.0, 0.90])
        R = np.diag([1.0, -1.0, -1.0])
        pose_a = make_pose(R, np.array([0.0, -0.025, 0.90]))
        pose_b = make_pose(R, np.array([0.0, +0.025, 0.90]))
        # Place dense foreground clutter directly along the +38 deg and +55 deg viewing rays
        horiz = (cam.position_world - focus)[:2]
        horiz /= np.linalg.norm(horiz)
        clutter_pts = []
        for az_block in (38.0, 55.0):
            ang = np.deg2rad(az_block)
            rxy = np.array([
                horiz[0] * np.cos(ang) - horiz[1] * np.sin(ang),
                horiz[0] * np.sin(ang) + horiz[1] * np.cos(ang),
            ])
            eye = focus + np.array([rxy[0] * 0.30, rxy[1] * 0.30, 0.17])
            # Dense occluder slab halfway between camera eye and gripper keypoints
            mid = 0.55 * focus + 0.45 * eye
            for dx in np.linspace(-0.07, 0.07, 7):
                for dy in np.linspace(-0.07, 0.07, 7):
                    for dz in np.linspace(-0.07, 0.07, 5):
                        clutter_pts.append(mid + np.array([dx, dy, dz]))
        clutter = np.asarray(clutter_pts, dtype=np.float64)
        az_opt = select_optimal_board_azimuth([pose_a, pose_b], cam.position_world, focus, scene_points=clutter)
        az_pair = select_max_separation_azimuth(
            pose_a, pose_b, cam.position_world, focus, default_azimuth_deg=38.0, scene_points=clutter
        )
        # Must strictly avoid occluded positive azimuths (+38, +55) and choose unobstructed negative side
        self.assertLess(az_opt, 0.0)
        self.assertLess(az_pair, 0.0)

    def test_proactive_multicandidate_azimuth_resolves_38deg_degeneracy(self) -> None:
        cam = _make_dummy_camera()
        focus = np.array([0.0, 0.0, 0.90])
        R = np.diag([1.0, -1.0, -1.0])
        # Construct two poses lying directly along the +38 deg oblique viewing ray (degenerate at +38 deg!)
        horiz = (cam.position_world - focus)[:2]
        horiz /= np.linalg.norm(horiz)
        ang38 = np.deg2rad(38.0)
        ray38 = np.array([
            horiz[0] * np.cos(ang38) - horiz[1] * np.sin(ang38),
            horiz[0] * np.sin(ang38) + horiz[1] * np.cos(ang38),
            0.0,
        ])
        poses_deg = [
            make_pose(R, focus + 0.03 * ray38),
            make_pose(R, focus - 0.03 * ray38),
        ]
        az_deg = select_optimal_board_azimuth(poses_deg, cam.position_world, focus)
        # Must proactively switch away from degenerate +38 deg while staying in front hemisphere (|az| <= 58)
        self.assertNotAlmostEqual(az_deg, 38.0, places=1)
        self.assertLessEqual(abs(az_deg), 58.0)

    def test_active_viewpoint_zero_duplicate_modeling_and_top2_icl_free(self) -> None:
        pts = np.random.RandomState(2).uniform([-0.04, -0.04, 0.88], [0.04, 0.04, 0.94], size=(120, 3))
        cols = np.full((120, 3), 180, dtype=np.uint8)
        surf = GroundedSurface(
            label="obj",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((128, 128), dtype=bool),
            points_world=pts,
            colors_rgb=cols,
            normal_points_world=pts[:32],
            normals_world=np.tile([0.0, 0.0, 1.0], (32, 1)),
            center=np.array([0.0, 0.0, 0.91]),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            support_z=0.88,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
        )
        R = np.diag([1.0, -1.0, -1.0])
        goal = make_pose(R, np.array([0.0, 0.0, 0.95]))

        vlm = _MarginMockVLM("ambiguous_then_clear")
        cfg = HarnessConfig(
            max_refine_iters=1,
            save_boards=False,
            use_active_viewpoint=True,
            use_magnitude_stage=False,
            use_adaptive_early_stop=False,
        )
        harness = VisualChoiceHarness(vlm, MultiOrientationAffordance(None), cfg)
        rep = HarnessRunReport("pick up object", {})
        ad = _ToyAdapter(np.array([0.05, 0.0, 0.96]))
        with Real2SimImagination(tile_size=128, enable_mujoco=False) as img:
            img.set_observed_scene(pts, cols, focus_center=surf.center)
            harness._refine_visual_choice(ad, goal, surf.center, surf, np.zeros((0, 3)), img, "pick up", "Grasp obj", rep)
            stats = dict(img.render_stats)

        # 1. Single 3D scene build (zero duplicate point-cloud / floor modeling)
        self.assertEqual(stats["scene_builds"], 1)
        # 2. Tier-2 active disambiguation queried ONLY top-2 options with use_icl=False
        self.assertEqual(len(vlm.dir_call_meta), 2)
        n_pass1 = len(vlm.dir_call_meta[0]["valid_ids"])
        self.assertGreaterEqual(n_pass1, 3)
        self.assertEqual(len(vlm.dir_call_meta[1]["valid_ids"]), 2)
        self.assertFalse(vlm.dir_call_meta[1]["use_icl"])
        # 3. ZERO duplicate ghost overlay renders (exact count == pass-1 candidates!)
        self.assertEqual(stats["overlay_renders"], n_pass1)
        # 4. Side views rendered ONLY n_pass1 + 2 (top-2 only, NOT 2 * n_pass1!)
        self.assertEqual(stats["side_renders"], n_pass1 + 2)


if __name__ == "__main__":
    unittest.main()
