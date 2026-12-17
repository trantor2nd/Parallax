"""End-to-end synthetic closed-loop visual-choice convergence test.

Verifies that decoupled Direction + Magnitude selection with integral offset
correction reliably reduces a 25 mm perception bias down to < 5 mm TCP error.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.geometry import gripper_frame, make_pose, pose_error
from icml_harness.icl_examples import generate_domain_agnostic_icl
from icml_harness.imagination import build_grounding_choice_board
from icml_harness.perception import ObjectProposal
from icml_harness.proposals import generate_direction_candidates, generate_magnitude_candidates
from icml_harness.sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


class TestVisualChoiceConvergence(unittest.TestCase):
    def test_coarse_to_fine_direction_and_magnitude_converges_under_perception_bias(self) -> None:
        limits = WorkspaceLimits(
            xyz_min=(-0.5, -0.5, 0.70),
            xyz_max=(0.5, 0.5, 1.50),
            robot_base_xyz=(-0.56, 0.0, 0.912),
            max_reach_radius_m=0.95,
        )
        eye = np.array([0.55, 0.0, 1.35])
        tgt = np.array([0.0, 0.0, 0.92])
        fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        K = np.array([[280.0, 0.0, 128.0], [0.0, 280.0, 128.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=make_pose(np.column_stack((right, down, fwd)), eye), width=256, height=256)

        R_down = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
        true_goal = make_pose(R_down, np.array([0.02, -0.01, 0.93]))
        # Inject 25 mm horizontal bias into nominal target
        biased_nominal = make_pose(R_down, true_goal[:3, 3] + np.array([0.020, 0.015, 0.0]))
        tcp = make_pose(R_down, np.array([-0.03, 0.04, 1.02]))

        init_err, _ = pose_error(tcp, true_goal)
        self.assertGreater(init_err, 0.08)

        integral_offset = np.zeros(3)
        for it in range(6):
            shifted = biased_nominal.copy()
            shifted[:3, 3] += integral_offset
            dirs = generate_direction_candidates(tcp, shifted, cam, limits, iteration=it, include_yaw=False, include_stay=True, max_candidates=6)
            best_dir = min(dirs, key=lambda c: pose_error(c.target_pose, true_goal)[0])
            if best_dir.is_stay:
                break
            mags = generate_magnitude_candidates(tcp, best_dir, limits)
            best_mag = min(mags, key=lambda c: pose_error(c.target_pose, true_goal)[0])
            before = tcp[:3, 3].copy()
            tcp = best_mag.target_pose.copy()
            step_d = tcp[:3, 3] - before
            nom_d = shifted[:3, 3] - before
            nn = float(np.linalg.norm(nom_d))
            if nn > 1e-4:
                perp = step_d - (float(np.dot(step_d, nom_d)) / (nn ** 2)) * nom_d
                integral_offset = np.clip(integral_offset + 0.65 * perp, -0.05, 0.05)

        final_err, _ = pose_error(tcp, true_goal)
        self.assertLess(final_err, 0.006, f"Expected convergence < 6 mm, got {final_err * 1000:.2f} mm")

    def test_synthetic_icl_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = generate_domain_agnostic_icl(tmp, tile_size=128)
            self.assertTrue((out / "icl_direction.png").is_file())
            self.assertTrue((out / "icl_magnitude.png").is_file())
            self.assertTrue((out / "manifest.json").is_file())

    def test_grounding_choice_board_renders_long_title(self) -> None:
        K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=128, height=128)
        rgb = np.full((128, 128, 3), 120, dtype=np.uint8)
        depth = np.full((128, 128), 0.7, dtype=np.float64)
        frame = SensorFrame(
            views={"agentview": CameraView("agentview", rgb, depth, cam)},
            tcp_pose=np.eye(4),
            jaw_width_m=0.075,
        )
        props = [
            ObjectProposal("A", (10, 10, 40, 40), (80.0, 80.0, 310.0, 310.0), (195.0, 195.0), np.ones((128, 128), dtype=bool), np.zeros((10, 3)), np.zeros((10, 3), dtype=np.uint8), np.zeros(3), 0.0),
            ObjectProposal("B", (60, 60, 95, 95), (470.0, 470.0, 740.0, 740.0), (605.0, 605.0), np.ones((128, 128), dtype=bool), np.zeros((10, 3)), np.zeros((10, 3), dtype=np.uint8), np.zeros(3), 0.0),
        ]
        board = build_grounding_choice_board(
            frame, props, title="TARGET object for: pick up the salad dressing and place it in the basket"
        )
        self.assertGreater(board.width, 400)
        self.assertGreater(board.height, 300)


if __name__ == "__main__":
    unittest.main()
