"""Unit tests for SE(3) geometry, multi-orientation affordance, and feasibility filter."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import FeasibilityFilter, MultiOrientationAffordance
from icml_harness.geometry import (
    apply_delta_6d,
    estimate_point_cloud_normals,
    gripper_frame,
    make_pose,
    pose_delta_6d,
    pose_error,
    rot_to_quat_wxyz,
    quat_wxyz_to_rot,
)
from icml_harness.perception import GroundedSurface
from icml_harness.sensor_contract import WorkspaceLimits


class TestGeometryAndAffordance(unittest.TestCase):
    def test_se3_delta_and_quaternion_roundtrip(self) -> None:
        R1 = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        R2 = gripper_frame(np.array([0.3, -0.2, -0.9]), np.array([0.2, 1.0, 0.0]))
        T1 = make_pose(R1, np.array([0.05, -0.10, 0.95]))
        T2 = make_pose(R2, np.array([0.11, -0.04, 0.89]))

        q = rot_to_quat_wxyz(R2)
        self.assertTrue(np.allclose(quat_wxyz_to_rot(q), R2, atol=1e-6))

        d6 = pose_delta_6d(T1, T2, frame="world")
        T2_rec = apply_delta_6d(T1, d6, frame="world")
        p_err, r_err = pose_error(T2, T2_rec)
        self.assertLess(p_err, 1e-9)
        self.assertLess(r_err, 1e-6)

    def test_feasibility_rejects_unreachable_and_colliding_poses(self) -> None:
        limits = WorkspaceLimits(
            xyz_min=(-0.4, -0.4, 0.80),
            xyz_max=(0.45, 0.45, 1.40),
            robot_base_xyz=(-0.56, 0.0, 0.912),
            max_reach_radius_m=0.85,
        )
        filt = FeasibilityFilter(limits)
        # Valid top-down pose
        R_ok = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
        ok, reason = filt.check(make_pose(R_ok, np.array([0.05, 0.05, 0.95])))
        self.assertTrue(ok, reason)

        # Upward approach should be rejected
        R_up = gripper_frame(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
        ok_up, _ = filt.check(make_pose(R_up, np.array([0.05, 0.05, 0.95])))
        self.assertFalse(ok_up)

        # Palm colliding with obstacle wall points should be rejected
        wall_pts = np.column_stack((
            np.linspace(-0.04, 0.04, 20),
            np.zeros(20),
            np.full(20, 0.95 + 0.06),  # sits inside palm at z=-0.06 in TCP frame
        ))
        ok_col, col_reason = filt.check(make_pose(R_ok, np.array([0.0, 0.0, 0.95])), scene_points=wall_pts)
        self.assertFalse(ok_col)
        self.assertIn("palm_collision", col_reason)

    def test_multi_orientation_proposes_side_grasp_for_vertical_drawer_handle(self) -> None:
        rng = np.random.RandomState(7)
        # Simulate a vertical cabinet handle face at x=0.12 facing robot at (-0.56, 0, 1.0)
        pts = np.column_stack((
            np.full(200, 0.12) + rng.normal(0.0, 0.002, 200),
            rng.uniform(-0.04, 0.04, 200),
            rng.uniform(0.96, 1.02, 200),
        ))
        vp = np.array([-0.45, 0.0, 1.15])
        n_pts, normals = estimate_point_cloud_normals(pts, vp, k=16)
        dom_n = normals.mean(axis=0)
        dom_n /= np.linalg.norm(dom_n)
        surf = GroundedSurface(
            label="handle",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((16, 16), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 120, dtype=np.uint8),
            normals_world=normals,
            normal_points_world=n_pts,
            center=pts.mean(axis=0),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            dominant_normal=dom_n,
            support_z=0.90,
        )
        limits = WorkspaceLimits(xyz_min=(-0.4, -0.4, 0.80), xyz_max=(0.45, 0.45, 1.40))
        aff = MultiOrientationAffordance(weights_npz=None)
        tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([-0.10, 0.0, 1.10]))
        props = aff.propose(surf, tcp, np.eye(3), limits, interaction_op="pull", max_proposals=5)
        self.assertGreaterEqual(len(props), 1)
        # Must include side-angled approach (approach_z has strong horizontal component toward +X)
        side_props = [p for p in props if p.mode == "side"]
        self.assertGreaterEqual(len(side_props), 1, f"Expected side-approach proposal, got {[p.mode for p in props]}")
        self.assertGreater(side_props[0].pose[0, 2], 0.5)

    def test_multi_orientation_auto_proposes_rim_grasp_for_wide_bowl(self) -> None:
        # 10 cm diameter hollow ring (wider than 8 cm parallel jaw)
        theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        pts = np.column_stack((0.05 * np.cos(theta), 0.05 * np.sin(theta), np.full(180, 0.94)))
        pts = np.vstack((pts, np.column_stack((0.048 * np.cos(theta), 0.048 * np.sin(theta), np.full(180, 0.90)))))
        vp = np.array([0.45, 0.0, 1.35])
        n_pts, normals = estimate_point_cloud_normals(pts, vp, k=16)
        surf = GroundedSurface(
            label="bowl",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((16, 16), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 30, dtype=np.uint8),
            normals_world=normals,
            normal_points_world=n_pts,
            center=pts.mean(axis=0),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            support_z=0.90,
        )
        limits = WorkspaceLimits(xyz_min=(-0.4, -0.4, 0.80), xyz_max=(0.45, 0.45, 1.40))
        aff = MultiOrientationAffordance(weights_npz=None)
        tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([-0.10, 0.0, 1.15]))
        props = aff.propose(surf, tcp, np.eye(3), limits, interaction_op="grasp", max_proposals=5)
        self.assertTrue(any(p.mode == "rim" for p in props), f"Expected automatic rim proposal, got {[p.mode for p in props]}")

    def test_narrow_tall_can_ranks_topdown_pinch_ahead_of_side(self) -> None:
        # 6.4 cm diameter x 10 cm tall tabletop can (fits cleanly inside 8 cm parallel jaws)
        rng = np.random.RandomState(11)
        theta = rng.uniform(0, 2 * np.pi, 240)
        z = rng.uniform(0.90, 1.00, 240)
        pts = np.column_stack((0.032 * np.cos(theta), 0.032 * np.sin(theta), z))
        vp = np.array([0.45, 0.0, 1.35])
        n_pts, normals = estimate_point_cloud_normals(pts, vp, k=16)
        surf = GroundedSurface(
            label="can",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((16, 16), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 80, dtype=np.uint8),
            normals_world=normals,
            normal_points_world=n_pts,
            center=pts.mean(axis=0),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            dominant_normal=np.array([1.0, 0.0, 0.0]),
            support_z=0.90,
        )
        limits = WorkspaceLimits(xyz_min=(-0.4, -0.4, 0.80), xyz_max=(0.45, 0.45, 1.40))
        aff = MultiOrientationAffordance(weights_npz=None)
        tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([-0.10, 0.0, 1.18]))
        props = aff.propose(surf, tcp, np.eye(3), limits, interaction_op="grasp", max_proposals=5)
        self.assertGreaterEqual(len(props), 1)
        self.assertEqual(props[0].mode, "pinch", f"Expected top-down pinch first for narrow can, got {[p.mode for p in props]}")

    def test_flat_rectangular_box_uses_pinch_not_rim(self) -> None:
        # 10.5 cm x 4.8 cm x 2.6 cm flat rectangular box (e.g., butter / cream cheese)
        rng = np.random.RandomState(23)
        x = rng.uniform(-0.052, 0.052, 240)
        y = rng.uniform(-0.024, 0.024, 240)
        z = rng.uniform(0.90, 0.926, 240)
        pts = np.column_stack((x, y, z))
        vp = np.array([0.45, 0.0, 1.35])
        n_pts, normals = estimate_point_cloud_normals(pts, vp, k=16)
        surf = GroundedSurface(
            label="butter",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((16, 16), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 200, dtype=np.uint8),
            normals_world=normals,
            normal_points_world=n_pts,
            center=pts.mean(axis=0),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            support_z=0.90,
        )
        limits = WorkspaceLimits(xyz_min=(-0.4, -0.4, 0.80), xyz_max=(0.45, 0.45, 1.40))
        aff = MultiOrientationAffordance(weights_npz=None)
        tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([-0.10, 0.0, 1.15]))
        props = aff.propose(surf, tcp, np.eye(3), limits, interaction_op="grasp", max_proposals=5)
        self.assertGreaterEqual(len(props), 1)
        self.assertEqual(props[0].mode, "pinch", f"Expected pinch for flat rectangular box, got {[p.mode for p in props]}")
        self.assertFalse(any(p.mode == "rim" for p in props), "Flat narrow-width box should not generate rim grasps")
        self.assertLess(props[0].pose[2, 3], 0.916, "Flat box grasp should descend below top face")

    def test_half_observed_monocular_bowl_crescent_proposes_rim_grasp(self) -> None:
        # 12 cm diameter bowl where a single camera sees only the front 180-deg crescent
        theta = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 140)
        pts = np.column_stack((0.06 * np.cos(theta), 0.06 * np.sin(theta), np.full(140, 0.94)))
        pts = np.vstack((pts, np.column_stack((0.056 * np.cos(theta), 0.056 * np.sin(theta), np.full(140, 0.91)))))
        vp = np.array([0.45, 0.0, 1.35])
        n_pts, normals = estimate_point_cloud_normals(pts, vp, k=16)
        surf = GroundedSurface(
            label="bowl_crescent",
            bbox_norm=(400, 400, 600, 600),
            point_norm=(500, 500),
            mask_primary=np.ones((16, 16), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 30, dtype=np.uint8),
            normals_world=normals,
            normal_points_world=n_pts,
            center=pts.mean(axis=0),
            low=pts.min(axis=0),
            high=pts.max(axis=0),
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            support_z=0.90,
        )
        limits = WorkspaceLimits(xyz_min=(-0.4, -0.4, 0.80), xyz_max=(0.45, 0.45, 1.40))
        aff = MultiOrientationAffordance(weights_npz=None)
        tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([-0.10, 0.0, 1.15]))
        props = aff.propose(surf, tcp, np.eye(3), limits, interaction_op="grasp", max_proposals=5)
        self.assertGreaterEqual(len(props), 1)
        self.assertEqual(props[0].mode, "rim", f"Expected rim grasp for half-observed bowl crescent, got {[p.mode for p in props]}")


if __name__ == "__main__":
    unittest.main()
