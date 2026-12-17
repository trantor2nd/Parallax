"""Zero-Leakage Audit Tests (Static AST + Runtime Sandbox Proxy).

Certifies that NO policy, perception, affordance, imagination, proposal, or VLM
module ever reads simulator object ground-truth poses, instance segmentation IDs,
BDDL goal predicates, or `check_success()`.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.geometry import gripper_frame, make_pose
from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
from icml_harness.sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


POLICY_MODULES = [
    "geometry.py",
    "sensor_contract.py",
    "memory.py",
    "perception.py",
    "affordance.py",
    "imagination.py",
    "proposals.py",
    "icl_examples.py",
    "vlm_backend.py",
    "harness_policy.py",
]

FORBIDDEN_IDENTIFIERS = {
    "check_success",
    "instance_ids",
    "instances_to_ids",
    "instance_masks",
    "goal_objects",
    "object_state",
    "body_xpos",
    "geom_xpos",
    "make_twin",
    "bddl_file_name",
    "get_sim_state",
    "set_init_state",
    "enable_instance_segmentation",
}


class TestZeroLeakageStatic(unittest.TestCase):
    def test_ast_no_privileged_simulator_symbols_in_policy_code(self) -> None:
        pkg = ROOT / "icml_harness"
        for fname in POLICY_MODULES:
            path = pkg / fname
            self.assertTrue(path.is_file(), f"Missing module {path}")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            found = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS:
                    found.add(node.id)
                elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_IDENTIFIERS:
                    found.add(node.attr)
                elif isinstance(node, ast.ImportFrom) and node.module and ("libero" in node.module or "robosuite" in node.module):
                    found.add(f"import:{node.module}")
            self.assertEqual(found, set(), f"Zero-leakage violation in {fname}: {sorted(found)}")


class _StrictSandboxAdapter:
    """Mock RobotAdapter that fails immediately if any privileged simulator attribute is accessed."""

    def __init__(self) -> None:
        self._limits = WorkspaceLimits(
            xyz_min=(-0.5, -0.5, -0.05),
            xyz_max=(0.5, 0.5, 0.8),
            robot_base_xyz=(-0.55, 0.0, 0.10),
            max_reach_radius_m=0.95,
        )
        self._step_count = 0
        self._max_steps = 120
        self._tcp = make_pose(gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])), np.array([0.0, 0.0, 0.25]))
        self._jaw = 0.075
        self._cam = self._make_cam()

    def _make_cam(self) -> PinholeCamera:
        eye = np.array([0.45, 0.0, 0.40])
        tgt = np.array([0.0, 0.0, 0.03])
        fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]])
        return PinholeCamera(K=K, T_world_camera=make_pose(np.column_stack((right, down, fwd)), eye), width=128, height=128)

    def __getattr__(self, name: str):
        raise AssertionError(f"Policy attempted forbidden attribute access on adapter: '{name}'")

    @property
    def limits(self) -> WorkspaceLimits:
        return self._limits

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def observe(self) -> SensorFrame:
        h, w = 128, 128
        rgb = np.full((h, w, 3), 180, dtype=np.uint8)
        depth = np.full((h, w), 0.62, dtype=np.float64)
        # Render a small foreground cube patch at center of image
        rgb[50:78, 50:78] = [210, 50, 45]
        depth[50:78, 50:78] = 0.56
        view = CameraView(name="agentview", rgb=rgb, depth_m=depth, camera=self._cam)
        return SensorFrame(views={"agentview": view}, tcp_pose=self._tcp.copy(), jaw_width_m=self._jaw, step_count=self._step_count, wrist_view=None)

    def move_tcp(self, target_pose: np.ndarray, *, max_steps: int = 20, pos_tol_m: float = 0.004, rot_tol_rad: float = 0.05, vel_scale: float = 1.0) -> SensorFrame:
        self._tcp = target_pose.copy()
        self._step_count += 4
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame:
        self._jaw = 0.032 if close else 0.075
        self._step_count += 2
        return self.observe()


class _DummyVLM:
    def __init__(self) -> None:
        self._calls = 0

    def plan_and_ground(self, instruction, primary_rgb, wrist_rgb, history):
        self._calls += 1
        if self._calls == 1:
            return {
                "op": "grasp",
                "subgoal": "Grasp the red block",
                "target": {"bbox_2d": [380, 380, 620, 620], "point_2d": [500, 500]},
                "destination": None,
            }
        return {"op": "done", "subgoal": "Done", "target": None, "destination": None}

    def choose_option(self, kind, board_img, instruction, subgoal, valid_ids, *, use_icl=True):
        return "S" if ("S" in valid_ids and kind == "direction") else valid_ids[0]

    def verify_progress(self, instruction, subgoal, before_rgb, after_rgb, jaw_width_m):
        return {"succeeded": True, "task_complete": True, "observation": "Grasped cleanly"}


class TestZeroLeakageRuntime(unittest.TestCase):
    def test_policy_runs_strictly_through_sandboxed_adapter(self) -> None:
        adapter = _StrictSandboxAdapter()
        vlm = _DummyVLM()
        aff = MultiOrientationAffordance(weights_npz=None)
        cfg = HarnessConfig(mode="real2sim_3d", use_wrist_camera=False, save_boards=False, max_skills=3, max_refine_iters=2)
        harness = VisualChoiceHarness(vlm, aff, cfg)
        report = harness.run_episode(adapter, "Pick up the red block")
        self.assertIsNone(report.error)
        self.assertTrue(len(report.completed_skills) >= 1)
        self.assertGreater(report.total_osc_steps, 0)

    def test_bimanual_policy_selects_both_arms_through_sandbox(self) -> None:
        class _BimanualSandbox(_StrictSandboxAdapter):
            def __init__(self) -> None:
                super().__init__()
                self._active = "left"
                self._arm_lim = {
                    "left": WorkspaceLimits(xyz_min=(-0.5, -0.5, -0.05), xyz_max=(0.5, 0.5, 0.8), robot_base_xyz=(-0.30, -0.42, 0.10), max_reach_radius_m=0.95),
                    "right": WorkspaceLimits(xyz_min=(-0.5, -0.5, -0.05), xyz_max=(0.5, 0.5, 0.8), robot_base_xyz=(0.30, -0.42, 0.10), max_reach_radius_m=0.95),
                }
                R_down = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
                self._tcps = {
                    "left": make_pose(R_down, np.array([-0.18, 0.0, 0.25])),
                    "right": make_pose(R_down, np.array([0.18, 0.0, 0.25])),
                }
                self._jaws = {"left": 0.075, "right": 0.075}
                self.arms_used: list[str] = []

            @property
            def arm_names(self) -> tuple[str, ...]:
                return ("left", "right")

            @property
            def active_arm(self) -> str:
                return self._active

            def select_arm(self, arm: str) -> None:
                self._active = arm
                self.arms_used.append(arm)

            def arm_limits(self, arm: str) -> WorkspaceLimits:
                return self._arm_lim[arm]

            @property
            def limits(self) -> WorkspaceLimits:
                return self._arm_lim[self._active]

            def observe(self) -> SensorFrame:
                base = super().observe()
                return SensorFrame(
                    views=base.views,
                    tcp_pose=self._tcps[self._active],
                    jaw_width_m=self._jaws[self._active],
                    step_count=self._step_count,
                    primary_view="agentview",
                    wrist_view=None,
                    active_arm=self._active,
                    arm_tcp_poses=dict(self._tcps),
                    arm_jaw_widths_m=dict(self._jaws),
                )

            def move_tcp(self, target_pose: np.ndarray, *, max_steps: int = 20, pos_tol_m: float = 0.004, rot_tol_rad: float = 0.05, vel_scale: float = 1.0) -> SensorFrame:
                self._tcps[self._active] = target_pose.copy()
                self._step_count += 2
                return self.observe()

            def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame:
                self._jaws[self._active] = 0.030 if close else 0.075
                self._step_count += 1
                return self.observe()

            def move_dual_tcp(self, left_pose, right_pose, *, max_steps: int = 20, vel_scale: float = 1.0) -> SensorFrame:
                if left_pose is not None:
                    self._tcps["left"] = left_pose.copy()
                if right_pose is not None:
                    self._tcps["right"] = right_pose.copy()
                self._step_count += 2
                return self.observe()

            def set_dual_gripper(self, left_close, right_close, *, steps: int = 12) -> SensorFrame:
                if left_close is not None:
                    self._jaws["left"] = 0.030 if left_close else 0.075
                if right_close is not None:
                    self._jaws["right"] = 0.030 if right_close else 0.075
                self._step_count += 1
                return self.observe()

        class _BimanualVLM(_DummyVLM):
            def plan_and_ground(self, instruction, primary_rgb, wrist_rgb, history):
                self._calls += 1
                if self._calls == 1:
                    return {"op": "grasp", "arm": "left", "subgoal": "Grasp left block", "target": {"bbox_2d": [380, 380, 620, 620], "point_2d": [500, 500]}, "destination": None}
                if self._calls == 2:
                    return {"op": "grasp", "arm": "right", "subgoal": "Grasp right block", "target": {"bbox_2d": [380, 380, 620, 620], "point_2d": [500, 500]}, "destination": None}
                return {"op": "done", "subgoal": "Done", "target": None, "destination": None}

            def verify_progress(self, instruction, subgoal, before_rgb, after_rgb, jaw_width_m):
                return {"succeeded": True, "task_complete": self._calls >= 2, "observation": "Held cleanly"}

        adapter = _BimanualSandbox()
        harness = VisualChoiceHarness(_BimanualVLM(), MultiOrientationAffordance(None), HarnessConfig(use_wrist_camera=False, save_boards=False, max_skills=4, max_refine_iters=1))
        report = harness.run_episode(adapter, "Pick up both blocks")
        self.assertIsNone(report.error)
        self.assertEqual(len(report.completed_skills), 2)
        self.assertIn("left", adapter.arms_used)
        self.assertIn("right", adapter.arms_used)


if __name__ == "__main__":
    unittest.main()
