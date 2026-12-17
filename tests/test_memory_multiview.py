"""Unit tests for Hierarchical Working/Long-Term Memory and Multi-View Camera Composition."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.imagination import compose_multiview_strip
from icml_harness.memory import EpisodicExperienceBank, WorkingMemory
from icml_harness.sensor_contract import CameraView, PinholeCamera, SensorFrame


class TestMemoryAndMultiview(unittest.TestCase):
    def test_working_memory_tracks_long_horizon_subgoals_and_3d_objects(self) -> None:
        wm = WorkingMemory("Open the top drawer and put the black bowl inside", ["left", "right"])
        wm.set_plan_steps([
            {"op": "pull", "subgoal": "Open the top drawer", "arm": "left"},
            {"op": "grasp", "subgoal": "Grasp the black bowl", "arm": "right"},
            {"op": "place", "subgoal": "Place the black bowl inside the top drawer", "arm": "right"},
        ])
        wm.record_object("black bowl", np.array([0.1, 0.05, 0.92]), np.array([0.1, 0.1, 0.05]), step_count=10)
        wm.record_skill_outcome(
            op="pull", arm="left", subgoal="Open the top drawer", succeeded=True,
            jaw_mm=75.0, note="Drawer pulled open", step_count=120,
        )
        ctx = wm.build_planner_context({"left": 75.0, "right": 75.0}, is_bimanual=True)
        ledger = ctx[0]["working_memory_subgoal_ledger"]
        self.assertEqual(ledger[0]["status"], "done")
        self.assertEqual(ledger[1]["status"], "pending")
        self.assertEqual(len(ctx[1]["known_3d_objects"]), 1)

    def test_long_term_experience_bank_persists_and_retrieves_relevant_visual_icl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank = EpisodicExperienceBank(tmp)
            img1 = Image.new("RGB", (64, 64), (10, 120, 140))
            img2 = Image.new("RGB", (64, 64), (140, 60, 20))
            bank.add_experience(
                kind="direction", board_img=img1,
                instruction="pick up the black bowl and place it on the plate",
                subgoal="Grasp the black bowl rim", choice="B", valid_ids=["A", "B", "C"],
                verified_success=True, grasp_mode="rim",
            )
            bank.add_experience(
                kind="direction", board_img=img2,
                instruction="open the middle drawer of the cabinet",
                subgoal="Pull the middle drawer handle", choice="A", valid_ids=["A", "B", "C"],
                verified_success=True, grasp_mode="side",
            )
            # Unverified failures must not pollute positive retrieval bank
            bank.add_experience(
                kind="direction", board_img=img2,
                instruction="open the drawer", subgoal="Pull drawer",
                choice="C", valid_ids=["A", "B", "C"], verified_success=False,
            )
            self.assertEqual(len(bank), 2)

            # Reload from disk to verify cross-episode persistence
            bank2 = EpisodicExperienceBank(tmp)
            self.assertEqual(len(bank2), 2)
            hits = bank2.retrieve("direction", "pick up the metal bowl onto the plate", "Grasp the bowl rim", k=1, grasp_mode="rim")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["choice"], "B")
            self.assertTrue(Path(hits[0]["image_path"]).is_file())
            # Cross-mode & unrelated-geometry queries must be gated out to avoid negative transfer
            self.assertEqual(
                bank2.retrieve("direction", "pick up the butter box into basket", "Grasp butter", k=2, grasp_mode="pinch"),
                [],
            )

    def test_compose_multiview_strip_includes_all_auxiliary_cameras(self) -> None:
        K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=64, height=64)
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        views = {
            "head_camera": CameraView("head_camera", rgb, None, cam),
            "left_camera": CameraView("left_camera", rgb, None, cam),
            "right_camera": CameraView("right_camera", rgb, None, cam),
            "front_camera": CameraView("front_camera", rgb, None, cam),
        }
        frame = SensorFrame(
            views=views,
            tcp_pose=np.eye(4),
            jaw_width_m=0.075,
            primary_view="head_camera",
            wrist_view="left_camera",
            active_arm="left",
            arm_tcp_poses={"left": np.eye(4), "right": np.eye(4)},
            arm_jaw_widths_m={"left": 0.075, "right": 0.075},
            arm_wrist_views={"left": "left_camera", "right": "right_camera"},
        )
        strip = compose_multiview_strip(frame, tile_size=128)
        self.assertIsNotNone(strip)
        # 3 auxiliary cameras (left_camera + right_camera + front_camera) tiled horizontally
        self.assertGreater(strip.width, 3 * 128)

    def test_working_memory_anti_overlap_place_offset(self) -> None:
        wm = WorkingMemory("put both moka pots on the stove", ["arm"])
        stove_center = np.array([0.0, 0.20])
        stove_lo = np.array([-0.12, 0.10])
        stove_hi = np.array([0.12, 0.30])
        # First moka pot lands at nominal stove center
        p1 = wm.resolve_non_overlapping_place_xy(stove_center, stove_lo, stove_hi, held_radius_m=0.042)
        np.testing.assert_allclose(p1, stove_center, atol=1e-6)
        wm.record_placement("moka pot 1", np.array([p1[0], p1[1], 0.92]), np.array([0.08, 0.08, 0.14]), step_count=200)
        # Second moka pot must shift away from pot 1 while remaining strictly inside stove interior
        p2 = wm.resolve_non_overlapping_place_xy(stove_center, stove_lo, stove_hi, held_radius_m=0.042)
        self.assertGreater(float(np.linalg.norm(p2 - p1)), 0.07)
        self.assertTrue(np.all(p2 >= stove_lo + 0.015))
        self.assertTrue(np.all(p2 <= stove_hi - 0.015))

    def test_working_memory_episodic_visual_notes_persist_across_long_horizon(self) -> None:
        wm = WorkingMemory("Cover RGB blocks then uncover in red, green, blue order", ["left", "right"])
        wm.add_note("Initial blocks left-to-right: left=blue, middle=red, right=green")
        wm.add_note("Initial blocks left-to-right: left=blue, middle=red, right=green")  # dedup
        for i in range(12):
            wm.record_skill_outcome(
                op="place", arm="left", subgoal=f"Step {i}", succeeded=True,
                jaw_mm=70.0, note=f"Done {i}", step_count=(i + 1) * 10,
            )
        ctx = wm.build_planner_context({"left": 70.0, "right": 70.0}, is_bimanual=True)
        self.assertEqual(ctx[0]["episodic_visual_notes"], ["Initial blocks left-to-right: left=blue, middle=red, right=green"])
        # Planner context stays compact (<= 10 entries) so episodic notes are never truncated by [-10:]
        self.assertLessEqual(len(ctx), 10)

    def test_working_memory_target_consistency_lock_and_unlock(self) -> None:
        wm = WorkingMemory("Pick the black bowl between plate and ramekin and place on plate", ["single"])
        anchor = np.array([0.12, -0.04, 0.92])
        wm.lock_grasp_target("Grasp black bowl between plate and ramekin", anchor)
        self.assertIsNotNone(wm.active_grasp_anchor_xyz)
        # First failure keeps target locked and emits retry hint in planner context
        wm.record_grasp_failure(wrong_object=False)
        self.assertEqual(wm.active_grasp_failures, 1)
        self.assertIsNotNone(wm.active_grasp_anchor_xyz)
        ctx = wm.build_planner_context({"single": 75.0}, is_bimanual=False)
        self.assertTrue(any("locked_grasp_retry" in item for item in ctx))
        # Second consecutive failure unlocks so planner can re-ground
        wm.record_grasp_failure(wrong_object=False)
        self.assertIsNone(wm.active_grasp_anchor_xyz)
        # Wrong-object flag unlocks immediately on first failure
        wm.lock_grasp_target("Grasp black bowl", anchor)
        wm.record_grasp_failure(wrong_object=True)
        self.assertIsNone(wm.active_grasp_anchor_xyz)

    def test_rgbd_surface_lift_verification_zero_leakage(self) -> None:
        from icml_harness.harness_policy import VisualChoiceHarness
        from icml_harness.perception import GroundedSurface

        # Top-down camera at z=1.60 looking straight down (-Z) onto table at z=0.90
        K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]])
        T_wc = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.60],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        cam = PinholeCamera(K=K, T_world_camera=T_wc, width=64, height=64)
        # Bowl rim observed at z=0.955 (5.5 cm above table z=0.90)
        xs = np.linspace(-0.04, 0.04, 8)
        ys = np.linspace(-0.04, 0.04, 8)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, 0.955)))
        surf = GroundedSurface(
            label="grasp",
            bbox_norm=(400.0, 400.0, 600.0, 600.0),
            point_norm=(500.0, 500.0),
            mask_primary=np.ones((64, 64), dtype=bool),
            points_world=pts,
            colors_rgb=np.full((len(pts), 3), 30, dtype=np.uint8),
            normals_world=np.tile(np.array([[0.0, 0.0, 1.0]]), (len(pts), 1)),
            normal_points_world=pts,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            center=np.array([0.0, 0.0, 0.955]),
            low=np.array([-0.04, -0.04, 0.90]),
            high=np.array([0.04, 0.04, 0.955]),
            support_z=0.90,
        )
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        tcp_away = np.eye(4)
        tcp_away[:3, 3] = np.array([0.25, 0.25, 1.15])
        # Case 1: bowl lifted away -> table depth = 1.60 - 0.90 = 0.70 m
        depth_table = np.full((64, 64), 0.70, dtype=np.float64)
        f_lifted = SensorFrame(
            views={"agentview": CameraView("agentview", rgb, depth_table, cam)},
            tcp_pose=tcp_away, jaw_width_m=0.0046, primary_view="agentview",
        )
        self.assertTrue(VisualChoiceHarness._check_rgbd_surface_lifted(f_lifted, surf))
        # Case 2: bowl still sitting at z=0.955 -> depth = 1.60 - 0.955 = 0.645 m
        depth_still = np.full((64, 64), 0.645, dtype=np.float64)
        f_still = SensorFrame(
            views={"agentview": CameraView("agentview", rgb, depth_still, cam)},
            tcp_pose=tcp_away, jaw_width_m=0.0010, primary_view="agentview",
        )
        self.assertFalse(VisualChoiceHarness._check_rgbd_surface_lifted(f_still, surf))

    def test_verify_progress_prompt_explains_thin_rim_jaw_scale(self) -> None:
        from icml_harness.vlm_backend import LocalQwenVLM

        captured: list[str] = []
        vlm = LocalQwenVLM.__new__(LocalQwenVLM)
        vlm._generate = lambda messages, max_new_tokens=96: (  # type: ignore[method-assign]
            captured.append(messages[0]["content"][-1]["text"]) or '{"succeeded": true, "task_complete": false, "observation": "ok"}'
        )
        img = Image.new("RGB", (32, 32), (80, 80, 80))
        vlm.verify_progress("pick bowl", "grasp bowl", img, img, 0.0046, min_held_jaw_width_m=0.0022, max_jaw_width_m=0.080, rgbd_lifted=True)
        self.assertIn("CLOSED ON A THIN RIM/WALL (NOT open!)", captured[0])
        self.assertIn("physically lifted", captured[0])
        vlm.verify_progress("pick bowl", "grasp bowl", img, img, 0.0010, min_held_jaw_width_m=0.0022, max_jaw_width_m=0.080, rgbd_lifted=False)
        self.assertIn("FULLY CLOSED & EMPTY", captured[1])

    def test_openai_vlm_client_prefill_logprobs_and_generate(self) -> None:
        from icml_harness.vlm_backend import OpenAIVLMClient

        client = OpenAIVLMClient("http://127.0.0.1:9999", served_model="qwen38-27b")
        seen_payloads: list[dict] = []

        def _fake_post(endpoint: str, payload: dict) -> dict:
            seen_payloads.append({"endpoint": endpoint, "payload": payload})
            if payload.get("logprobs"):
                return {
                    "choices": [{
                        "message": {"content": "B"},
                        "logprobs": {
                            "content": [{
                                "token": "B",
                                "logprob": -0.12,
                                "top_logprobs": [
                                    {"token": "B", "logprob": -0.12},
                                    {"token": "A", "logprob": -2.40},
                                    {"token": "C", "logprob": -3.10},
                                ],
                            }]
                        },
                    }]
                }
            return {
                "choices": [{
                    "message": {
                        "content": '{"op": "grasp", "subgoal": "Grasp bowl", "target": {"bbox_2d": [100,100,200,200], "point_2d": [150,150]}, "destination": null, "reason": "ok"}'
                    }
                }]
            }

        client._post_json = _fake_post  # type: ignore[method-assign]
        img = Image.new("RGB", (32, 32), (50, 90, 120))
        choice, scores = client.choose_option_with_scores("direction", img, "pick bowl", "align", ["A", "B", "C"], use_icl=False)
        self.assertEqual(choice, "B")
        self.assertAlmostEqual(scores["B"], -0.12, places=3)
        self.assertGreater(scores["B"], scores["A"])
        p0 = seen_payloads[0]["payload"]
        self.assertTrue(p0["continue_final_message"])
        self.assertFalse(p0["add_generation_prompt"])
        self.assertEqual(p0["messages"][-1], {"role": "assistant", "content": '{"choice":"'})
        self.assertEqual(p0["chat_template_kwargs"], {"enable_thinking": False})

        plan = client.plan_and_ground("pick bowl", img, None, [])
        self.assertEqual(plan["op"], "grasp")

    def test_proposals_zero_option_crash_guard(self) -> None:
        from icml_harness.proposals import generate_direction_candidates
        from icml_harness.sensor_contract import WorkspaceLimits

        K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=64, height=64)
        limits = WorkspaceLimits(
            xyz_min=(-0.5, -0.5, 0.5),
            xyz_max=(0.5, 0.5, 1.5),
            robot_base_xyz=(-0.6, 0.0, 0.9),
            max_reach_radius_m=1.2,
        )
        cur = np.eye(4)
        cur[:3, 3] = np.array([0.0, 0.0, 1.0])
        goal = cur.copy()
        goal[:3, 3] = np.array([0.05, 0.0, 1.0])
        # Dense cloud enveloping every candidate motion around cur TCP
        grid = np.mgrid[-0.12:0.12:7j, -0.12:0.12:7j, -0.12:0.12:7j].reshape(3, -1).T + cur[:3, 3]
        cands = generate_direction_candidates(
            cur, goal, cam, limits, iteration=0, include_stay=False, scene_points=grid, max_candidates=6
        )
        self.assertGreaterEqual(len(cands), 1)

    def test_merge_plan_proposal_injects_elevated_or_merged_bbox(self) -> None:
        from icml_harness.imagination import build_grounding_choice_board
        from icml_harness.perception import ObjectProposal, merge_plan_proposal

        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        T_wc = np.eye(4)
        T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T_wc[:3, 3] = np.array([0.0, 0.0, 1.5])
        cam = PinholeCamera(K=K, T_world_camera=T_wc, width=64, height=64)
        rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
        depth = np.full((64, 64), 0.70, dtype=np.float64)
        # Elevated bowl on cabinet top in upper-left box
        depth[8:20, 8:20] = 0.45
        rgb[8:20, 8:20] = (20, 20, 25)
        frame = SensorFrame(
            views={"agentview": CameraView("agentview", rgb, depth, cam)},
            tcp_pose=np.eye(4),
            jaw_width_m=0.075,
            primary_view="agentview",
        )
        # Simulate tabletop segmentation merging cabinet+bowl into one giant box (0..40, 0..40)
        giant_cabinet = ObjectProposal(
            label="A",
            bbox_px=(0, 0, 40, 40),
            bbox_norm=(0.0, 0.0, 625.0, 625.0),
            point_norm=(312.5, 312.5),
            mask=np.zeros((64, 64), dtype=bool),
            points_world=np.array([[0.0, 0.0, 0.85]] * 20),
            colors_rgb=np.zeros((20, 3), dtype=np.uint8),
            center=np.array([0.0, 0.0, 0.85]),
            support_z=0.80,
        )
        plan_item = {"bbox_2d": [125, 125, 312, 312], "point_2d": [218, 218]}
        merged = merge_plan_proposal(frame, [giant_cabinet], plan_item)
        self.assertEqual(len(merged), 2)
        self.assertEqual([p.label for p in merged], ["A", "B"])
        board = build_grounding_choice_board(frame, merged, title="TARGET: bowl on cabinet")
        self.assertGreater(board.width, 300)

    def test_allow_task_complete_guards_pending_subgoals_and_unopened_jaws(self) -> None:
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.sensor_contract import WorkspaceLimits

        class _DummyAdapter:
            limits = WorkspaceLimits(
                xyz_min=(-0.5, -0.5, 0.5),
                xyz_max=(0.5, 0.5, 1.5),
                max_jaw_width_m=0.080,
                has_physical_jaw_feedback=True,
            )

        h = VisualChoiceHarness(vlm=None, affordance=None, config=HarnessConfig())
        wm = WorkingMemory("put mug on plate and put pudding to right of plate", ["single"])
        wm.set_plan_steps([
            {"op": "grasp", "subgoal": "grasp mug"},
            {"op": "place", "subgoal": "place mug on plate"},
            {"op": "grasp", "subgoal": "grasp pudding"},
            {"op": "place", "subgoal": "place pudding right of plate"},
        ])
        wm.record_skill_outcome(op="grasp", arm="single", subgoal="grasp mug", succeeded=True, jaw_mm=35.0, note="ok", step_count=80)
        wm.record_skill_outcome(op="place", arm="single", subgoal="place mug on plate", succeeded=True, jaw_mm=79.0, note="ok", step_count=160)

        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=64, height=64)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        f_open = SensorFrame(views={"v": CameraView("v", rgb, None, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.079, primary_view="v")
        f_stuck = SensorFrame(views={"v": CameraView("v", rgb, None, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.037, primary_view="v")

        # Must block task_complete while pudding subgoals are still pending
        self.assertTrue(wm.has_pending_subgoals())
        self.assertFalse(h._allow_task_complete("place", {"succeeded": True, "task_complete": True}, f_open, _DummyAdapter(), wm, succeeded=True))

        # Finish remaining subgoals
        wm.record_skill_outcome(op="grasp", arm="single", subgoal="grasp pudding", succeeded=True, jaw_mm=40.0, note="ok", step_count=240)
        wm.record_skill_outcome(op="place", arm="single", subgoal="place pudding right of plate", succeeded=True, jaw_mm=79.0, note="ok", step_count=320)
        self.assertFalse(wm.has_pending_subgoals())
        # Still blocks place completion if jaws never opened (still holding bottle!)
        self.assertFalse(h._allow_task_complete("place", {"succeeded": True, "task_complete": True}, f_stuck, _DummyAdapter(), wm, succeeded=True))
        # Blocks pull/push/rotate completion if RGB-D shows zero scene change
        self.assertFalse(h._allow_task_complete("pull", {"succeeded": True, "task_complete": True}, f_open, _DummyAdapter(), wm, succeeded=True, region_changed=False))
        # Allows completion when ledger finished & jaws opened
        self.assertTrue(h._allow_task_complete("place", {"succeeded": True, "task_complete": True}, f_open, _DummyAdapter(), wm, succeeded=True))

    def test_safe_transit_linear_waypoints_and_rgbd_region_change(self) -> None:
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.perception import GroundedSurface

        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=64, height=64)
        rgb0 = np.full((64, 64, 3), 100, dtype=np.uint8)
        d0 = np.full((64, 64), 0.70, dtype=np.float64)
        rgb1 = rgb0.copy()
        d1 = d0.copy()
        d1[20:44, 20:44] = 0.62
        rgb1[20:44, 20:44] = 170

        f0 = SensorFrame(views={"v": CameraView("v", rgb0, d0, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.07, primary_view="v")
        f1 = SensorFrame(views={"v": CameraView("v", rgb1, d1, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.07, primary_view="v")
        surf = GroundedSurface(
            label="pull", bbox_norm=(300.0, 300.0, 700.0, 700.0), point_norm=(500.0, 500.0),
            mask_primary=np.ones((64, 64), dtype=bool), points_world=np.zeros((10, 3)),
            colors_rgb=np.zeros((10, 3), dtype=np.uint8), normals_world=np.zeros((10, 3)),
            normal_points_world=np.zeros((10, 3)), center=np.zeros(3), low=np.zeros(3),
            high=np.ones(3) * 0.1, dominant_normal=np.array([0.0, 0.0, 1.0]), support_z=0.0,
        )
        h = VisualChoiceHarness(vlm=None, affordance=None, config=HarnessConfig())
        self.assertFalse(h._check_rgbd_region_changed(f0, f0, surf))
        self.assertTrue(h._check_rgbd_region_changed(f0, f1, surf))

        # Verify _safe_transit interpolates linearly from fixed start_pose (equal x increments)
        visited_x: list[float] = []

        class _StepAdapter:
            step_count = 0
            max_steps = 100

            def __init__(self) -> None:
                self.pose = np.eye(4)

            def observe(self) -> SensorFrame:
                return SensorFrame(views={"v": CameraView("v", rgb0, d0, cam)}, tcp_pose=self.pose.copy(), jaw_width_m=0.07, primary_view="v")

            def move_tcp(self, target_pose: np.ndarray, **kwargs) -> SensorFrame:
                self.pose = target_pose.copy()
                visited_x.append(float(self.pose[0, 3]))
                self.step_count += 4
                return self.observe()

        ad = _StepAdapter()
        goal = np.eye(4)
        goal[0, 3] = 0.30
        h._safe_transit(ad, goal, max_segment_m=0.10)
        np.testing.assert_allclose(visited_x, [0.10, 0.20, 0.30], atol=1e-6)

    def test_active_grounding_inspection_tool_physical_wrist_and_board(self) -> None:
        from icml_harness.harness_policy import HarnessConfig, HarnessRunReport, VisualChoiceHarness
        from icml_harness.imagination import build_active_inspect_board
        from icml_harness.perception import ObjectProposal
        from icml_harness.sensor_contract import WorkspaceLimits

        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=64, height=64)
        rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
        wrist_rgb = np.full((64, 64, 3), 160, dtype=np.uint8)

        class _InspectAdapter:
            step_count = 0
            max_steps = 480
            limits = WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.6), xyz_max=(0.5, 0.5, 1.5))

            def __init__(self) -> None:
                self.pose = np.eye(4)
                self.pose[:3, 3] = np.array([0.0, 0.0, 1.1])
                self.visited: list[np.ndarray] = []

            def observe(self) -> SensorFrame:
                return SensorFrame(
                    views={
                        "agentview": CameraView("agentview", rgb, None, cam),
                        "eye_in_hand": CameraView("eye_in_hand", wrist_rgb, None, cam),
                    },
                    tcp_pose=self.pose.copy(),
                    jaw_width_m=0.078,
                    primary_view="agentview",
                    wrist_view="eye_in_hand",
                )

            def move_tcp(self, target_pose: np.ndarray, **kwargs) -> SensorFrame:
                self.pose = target_pose.copy()
                self.visited.append(self.pose[:3, 3].copy())
                self.step_count += 6
                return self.observe()

        class _InspectVLM:
            def __init__(self) -> None:
                self.calls = 0

            def inspect_and_choose_grounding(self, board_img, instruction, subgoal, valid_ids):
                self.calls += 1
                self.assert_valid = (board_img.width > 400 and "B" in valid_ids)
                return {"choice": "B", "candidates": {"A": "red ketchup", "B": "brown bbq"}, "reason": "B is bbq sauce"}

        pA = ObjectProposal(
            label="A", bbox_px=(4, 4, 24, 24), bbox_norm=(62.0, 62.0, 375.0, 375.0), point_norm=(218.0, 218.0),
            mask=np.zeros((64, 64), dtype=bool), points_world=np.array([[0.10, -0.10, 0.90]] * 10),
            colors_rgb=np.zeros((10, 3), dtype=np.uint8), center=np.array([0.10, -0.10, 0.90]), support_z=0.80,
        )
        pB = ObjectProposal(
            label="B", bbox_px=(30, 10, 52, 34), bbox_norm=(468.0, 156.0, 812.0, 531.0), point_norm=(640.0, 343.0),
            mask=np.zeros((64, 64), dtype=bool), points_world=np.array([[0.15, 0.12, 0.90]] * 10),
            colors_rgb=np.zeros((10, 3), dtype=np.uint8), center=np.array([0.15, 0.12, 0.90]), support_z=0.80,
        )
        ad = _InspectAdapter()
        vlm = _InspectVLM()
        h = VisualChoiceHarness(vlm=vlm, affordance=None, config=HarnessConfig(save_boards=False))
        rep = HarnessRunReport(instruction="pick bbq sauce", config={})
        picked, _f = h._active_inspect_grounding(
            ad, ad.observe(), [pA, pB], [("A", -0.8), ("B", -1.1), ("N", -5.0)],
            op="grasp", holding=False, is_bimanual=False,
            instruction="pick bbq sauce", prompt_goal="TARGET: bbq sauce", report=rep,
        )
        self.assertEqual(picked, "B")
        self.assertEqual(vlm.calls, 1)
        self.assertTrue(vlm.assert_valid)
        self.assertGreaterEqual(len(ad.visited), 2)
        self.assertEqual(rep.trace[-1]["stage"], "active_inspect_grounding")
        self.assertEqual(rep.trace[-1]["physical_wrist"], ["A", "B"])
        board = build_active_inspect_board(ad.observe(), [pA, pB], title="test", wrist_closeups={"A": wrist_rgb, "B": wrist_rgb})
        self.assertGreater(board.height, 450)

        # Elevation-difference gate: > 8 cm vertical separation must skip both physical wrist fly-over
        # and redundant text override (preserves primary board's +elev cm elevated pick in 0 extra steps)
        pHigh = ObjectProposal(
            label="C", bbox_px=(4, 4, 24, 24), bbox_norm=(62.0, 62.0, 375.0, 375.0), point_norm=(218.0, 218.0),
            mask=np.zeros((64, 64), dtype=bool), points_world=np.array([[0.10, -0.10, 1.08]] * 10),
            colors_rgb=np.zeros((10, 3), dtype=np.uint8), center=np.array([0.10, -0.10, 1.08]), support_z=0.80,
        )
        ad2 = _InspectAdapter()
        picked_hi, _ = h._active_inspect_grounding(
            ad2, ad2.observe(), [pHigh, pB], [("C", -0.8), ("B", -1.1), ("N", -5.0)],
            op="grasp", holding=False, is_bimanual=False,
            instruction="pick bowl on cabinet", prompt_goal="TARGET: bowl on cabinet", report=rep,
        )
        self.assertEqual(len(ad2.visited), 0)
        self.assertEqual(picked_hi, "C")

    def test_v5_floor_halo_flat_box_pinch_and_held_object_exclusion(self) -> None:
        from icml_harness.affordance import MultiOrientationAffordance
        from icml_harness.perception import GroundedSurface, ObjectProposal, extract_tabletop_proposals, surface_from_proposal
        from icml_harness.sensor_contract import WorkspaceLimits

        # 1. Flat 4.8x10x3.5 cm butter box surrounded by an inflated 2 cm white floor halo must STILL get pinch (not rim!)
        rng = np.random.RandomState(7)
        box_pts = np.column_stack([
            rng.uniform(-0.024, 0.024, 220),
            rng.uniform(-0.050, 0.050, 220),
            rng.uniform(0.810, 0.836, 220),
        ])
        floor_halo = np.column_stack([
            rng.uniform(-0.045, 0.045, 160),
            rng.uniform(-0.070, 0.070, 160),
            rng.uniform(0.800, 0.804, 160),
        ])
        pts = np.vstack([box_pts, floor_halo])
        cols = np.full((len(pts), 3), 120, dtype=np.uint8)
        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
        T_wc = np.eye(4)
        T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T_wc[:3, 3] = np.array([0.0, 0.0, 1.6])
        cam = PinholeCamera(K=K, T_world_camera=T_wc, width=64, height=64)
        rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
        depth = np.full((64, 64), 0.80, dtype=np.float64)
        # Put a real plate on the right and a held bowl hanging 6 cm BELOW top-down TCP on the left
        depth[20:32, 42:54] = 0.77  # plate at +x (z=0.83)
        depth[20:32, 10:22] = 0.62  # held bowl hovering at -x (z=0.98)
        tcp = np.eye(4)
        tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])  # standard top-down gripper pointing -Z
        tcp[:3, 3] = np.array([-0.10, 0.04, 1.04])  # bowl hangs at rel_tcp z = +0.06 m below fingertips
        frame = SensorFrame(
            views={"agentview": CameraView("agentview", rgb, depth, cam)},
            tcp_pose=tcp,
            jaw_width_m=0.004,
            primary_view="agentview",
        )
        prop = ObjectProposal(
            label="A", bbox_px=(10, 10, 30, 30), bbox_norm=(150.0, 150.0, 470.0, 470.0), point_norm=(310.0, 310.0),
            mask=np.zeros((64, 64), dtype=bool), points_world=pts, colors_rgb=cols,
            center=np.array([0.0, 0.0, 0.82]), support_z=0.80,
        )
        surf = surface_from_proposal(frame, prop, label="grasp", fuse_wrist=False)
        limits = WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.75), xyz_max=(0.5, 0.5, 1.5), max_jaw_width_m=0.080)
        aff = MultiOrientationAffordance(weights_npz=None)
        cands = aff.propose(surf, np.eye(4), cam.axes_world, limits, interaction_op="grasp", scene_points=floor_halo)
        self.assertTrue(any(c.mode == "pinch" for c in cands), f"Expected pinch on flat box, got {[c.mode for c in cands]}")

        # 2. extract_tabletop_proposals with exclude_tcp_sphere_m=0.15 must exclude the held bowl near TCP
        props_all = extract_tabletop_proposals(frame, height_above_table_m=0.008, exclude_tcp_sphere_m=0.0)
        props_place = extract_tabletop_proposals(frame, height_above_table_m=0.008, exclude_tcp_sphere_m=0.16)
        self.assertGreaterEqual(len(props_all), 2)
        self.assertEqual(len(props_place), 1)
        self.assertGreater(float(np.linalg.norm(props_place[0].center - tcp[:3, 3])), 0.16)

    def test_v8_world_z_rotate_face_normal_and_verify_guards(self) -> None:
        from icml_harness.affordance import MultiOrientationAffordance
        from icml_harness.geometry import gripper_frame, orthonormalize_rotation, rotvec_to_rot
        from icml_harness.harness_policy import VisualChoiceHarness
        from icml_harness.perception import GroundedSurface
        from icml_harness.sensor_contract import WorkspaceLimits

        # 1. World-Z left-multiplication rotates a top-down gripper +48 deg around world +Z (CCW),
        # unlike body-frame right-multiplication which flipped sign because gripper +Z points down!
        R_down = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        R_ccw = orthonormalize_rotation(rotvec_to_rot(np.array([0.0, 0.0, np.deg2rad(48.0)])) @ R_down)
        # Gripper X axis [1, 0, 0] rotated +48 deg CCW around world +Z must point to [+cos48, +sin48, 0]
        self.assertGreater(float(R_ccw[1, 0]), 0.70)
        R_cw = orthonormalize_rotation(rotvec_to_rot(np.array([0.0, 0.0, -np.deg2rad(48.0)])) @ R_down)
        self.assertLess(float(R_cw[1, 0]), -0.70)

        # 2. Horizontal face normal extracts -Y front opening even when roof/top normals (+Z) dominate
        n_top = np.tile(np.array([0.0, 0.0, 1.0]), (20, 1))
        n_front = np.tile(np.array([0.0, -1.0, 0.05]), (12, 1))
        surf = GroundedSurface(
            label="microwave",
            points_world=np.zeros((32, 3)),
            colors_rgb=np.zeros((32, 3), dtype=np.uint8),
            normal_points_world=np.zeros((32, 3)),
            normals_world=np.vstack([n_top, n_front]),
            center=np.array([0.0, 0.35, 1.00]),
            low=np.array([-0.15, 0.25, 0.90]),
            high=np.array([0.15, 0.45, 1.12]),
            support_z=0.90,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            bbox_norm=(500.0, 300.0, 800.0, 700.0),
            point_norm=(650.0, 500.0),
            mask_primary=np.zeros((8, 8), dtype=bool),
        )
        out_dir = VisualChoiceHarness._estimate_horizontal_face_normal(
            surf, camera_pos_world=np.array([0.55, 0.0, 1.35]), robot_base_xyz=np.array([-0.66, 0.0, 0.91])
        )
        self.assertLess(float(out_dir[1]), -0.95)

        # 3. Verifier incomplete-observation detector catches multi-part unfinished remarks
        self.assertTrue(VisualChoiceHarness._verify_obs_reports_incomplete("The butter is in, but the alphabet soup is still on the table."))
        self.assertTrue(VisualChoiceHarness._verify_obs_reports_incomplete("The first part of the instruction has not been completed."))
        self.assertFalse(VisualChoiceHarness._verify_obs_reports_incomplete("Both objects are cleanly inside the basket."))

        # 4. Elongated handled pan prioritizes tangential handle-straddling rim grasp over radial
        rng = np.random.RandomState(42)
        theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        pan_ring = np.column_stack([0.08 * np.cos(theta), 0.08 * np.sin(theta), rng.uniform(0.905, 0.925, 180)])
        handle = np.column_stack([rng.uniform(0.08, 0.21, 90), rng.uniform(-0.012, 0.012, 90), rng.uniform(0.915, 0.928, 90)])
        pan_pts = np.vstack([pan_ring, handle])
        pan_surf = GroundedSurface(
            label="grasp",
            points_world=pan_pts,
            colors_rgb=np.full((len(pan_pts), 3), 80, dtype=np.uint8),
            normal_points_world=pan_pts[:30],
            normals_world=np.tile(np.array([0.0, 0.0, 1.0]), (30, 1)),
            center=np.median(pan_pts, axis=0),
            low=pan_pts.min(axis=0),
            high=pan_pts.max(axis=0),
            support_z=0.90,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            bbox_norm=(200.0, 400.0, 500.0, 650.0),
            point_norm=(350.0, 525.0),
            mask_primary=np.zeros((8, 8), dtype=bool),
        )
        aff = MultiOrientationAffordance(weights_npz=None)
        limits = WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.85), xyz_max=(0.5, 0.5, 1.5), max_jaw_width_m=0.080)
        tcp0 = np.eye(4)
        tcp0[:3, :3] = R_down
        tcp0[:3, 3] = np.array([0.0, 0.0, 1.15])
        cands = aff.propose(pan_surf, tcp0, np.eye(3), limits, interaction_op="grasp")
        self.assertTrue(len(cands) >= 1 and cands[0].mode == "rim")
        # Top candidate on protruding +X handle should have jaw closing axis roughly along Y (perpendicular to +X handle!)
        self.assertGreater(abs(float(cands[0].pose[1, 0])), 0.70)

    def test_v9_horizontal_pull_circular_plate_rim_and_verifier_reopen(self) -> None:
        from icml_harness.affordance import MultiOrientationAffordance
        from icml_harness.geometry import gripper_frame
        from icml_harness.memory import WorkingMemory
        from icml_harness.perception import GroundedSurface
        from icml_harness.sensor_contract import WorkspaceLimits

        aff = MultiOrientationAffordance(weights_npz=None)
        limits = WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.85), xyz_max=(0.5, 0.5, 1.5), max_jaw_width_m=0.080)
        R_down = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        tcp0 = np.eye(4)
        tcp0[:3, :3] = R_down
        tcp0[:3, 3] = np.array([0.0, 0.0, 1.15])

        # 1. Drawer pull with upward-facing handle-top normals must STILL stay horizontal with vertical closing!
        rng = np.random.RandomState(9)
        handle_pts = np.column_stack([
            rng.uniform(-0.04, 0.04, 40),
            rng.uniform(-0.20, -0.18, 40),
            rng.uniform(0.94, 0.96, 40),
        ])
        up_normals = np.tile(np.array([0.0, 0.2, 0.98]), (25, 1))
        front_normals = np.tile(np.array([0.0, 1.0, 0.0]), (15, 1))
        drawer_surf = GroundedSurface(
            label="pull",
            points_world=handle_pts,
            colors_rgb=np.full((40, 3), 100, dtype=np.uint8),
            normal_points_world=handle_pts,
            normals_world=np.vstack([up_normals, front_normals]),
            center=np.mean(handle_pts, axis=0),
            low=handle_pts.min(axis=0),
            high=handle_pts.max(axis=0),
            support_z=0.90,
            dominant_normal=np.array([0.0, 0.2, 0.98]),
            bbox_norm=(280.0, 630.0, 330.0, 680.0),
            point_norm=(305.0, 655.0),
            mask_primary=np.zeros((8, 8), dtype=bool),
        )
        pull_cands = aff.propose(drawer_surf, tcp0, np.eye(3), limits, interaction_op="pull")
        self.assertGreaterEqual(len(pull_cands), 1)
        for c in pull_cands:
            # Approach must be predominantly horizontal (|z_axis[2]| < 0.30), never top-down!
            self.assertLess(abs(float(c.pose[2, 2])), 0.30)
            # Jaw closing axis must be vertical (straddling above & below the horizontal bar!)
            self.assertGreater(abs(float(c.pose[2, 0])), 0.85)

        # 2. Circular 22 cm plate (aspect ~ 1.0) must strictly get RADIAL rim grasps (never tangential air-pinch!)
        theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        plate_pts = np.column_stack([0.11 * np.cos(theta), 0.11 * np.sin(theta), rng.uniform(0.902, 0.922, 200)])
        plate_surf = GroundedSurface(
            label="grasp",
            points_world=plate_pts,
            colors_rgb=np.full((200, 3), 220, dtype=np.uint8),
            normal_points_world=plate_pts[:30],
            normals_world=np.tile(np.array([0.0, 0.0, 1.0]), (30, 1)),
            center=np.array([0.0, 0.0, 0.912]),
            low=plate_pts.min(axis=0),
            high=plate_pts.max(axis=0),
            support_z=0.90,
            dominant_normal=np.array([0.0, 0.0, 1.0]),
            bbox_norm=(350.0, 600.0, 550.0, 780.0),
            point_norm=(450.0, 690.0),
            mask_primary=np.zeros((8, 8), dtype=bool),
        )
        plate_cands = aff.propose(plate_surf, tcp0, np.eye(3), limits, interaction_op="grasp")
        self.assertGreaterEqual(len(plate_cands), 1)
        for c in plate_cands:
            rad_xy = c.contact[:2] - plate_surf.center[:2]
            rad_xy = rad_xy / max(float(np.linalg.norm(rad_xy)), 1e-6)
            # Jaw closing X axis must align radially with the plate rim (|dot| > 0.90), NOT tangentially!
            self.assertGreater(abs(float(np.dot(c.pose[:2, 0], rad_xy))), 0.90)

        # 3. WorkingMemory.reopen_from_verifier reopens unfinished item & puts urgent override in planner context
        wm = WorkingMemory("put both the ketchup and the cream cheese in the basket", ["single"])
        wm.set_plan_steps([
            {"op": "grasp", "subgoal": "Grasp the ketchup bottle"},
            {"op": "place", "subgoal": "Place the ketchup bottle in the basket"},
            {"op": "grasp", "subgoal": "Grasp the cream cheese box"},
            {"op": "place", "subgoal": "Place the cream cheese box in the basket"},
        ])
        for s in wm.subgoals:
            s.status = "done"
        self.assertFalse(wm.has_pending_subgoals())
        wm.reopen_from_verifier(
            "The cream cheese box is in the basket. However, the ketchup bottle is still lying on the table."
        )
        self.assertTrue(wm.has_pending_subgoals())
        pending_descs = [s.description for s in wm.pending_subgoals()]
        self.assertTrue(any("ketchup" in d.lower() for d in pending_descs))
        self.assertFalse(any("cream cheese" in d.lower() for d in pending_descs))
        ctx = wm.build_planner_context({"single": 78.0}, is_bimanual=False)
        self.assertIn("URGENT_UNFINISHED_FROM_VERIFIER", ctx[-1])

    def test_v10_cot_grounding_wrist_place_align_and_verify_parsing(self):
        from PIL import Image
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.sensor_contract import PinholeCamera
        from icml_harness.vlm_backend import LocalQwenVLM

        # 1. HarnessConfig defaults for v10/v11
        cfg = HarnessConfig()
        self.assertEqual(cfg.max_skills, 12)
        self.assertTrue(cfg.use_cot_grounding)
        self.assertFalse(cfg.use_wrist_place_align)

        # 2. verify_progress tolerant parsing (typo keys 'success'/'successed' and truncated JSON)
        vlm = LocalQwenVLM("dummy")
        img = Image.new("RGB", (32, 32), (80, 90, 100))

        vlm._generate = lambda msgs, max_new_tokens=180: '{"successed": true, "task_complete": false, "observation": "Held cleanly."}'
        r1 = vlm.verify_progress("pick soup", "grasp soup", img, img, 0.032)
        self.assertTrue(r1["succeeded"])
        self.assertFalse(r1["task_complete"])

        vlm._generate = lambda msgs, max_new_tokens=180: '{"succeeded": true, "task_complete": true, "observation": "Both objects are now inside the bas'
        r2 = vlm.verify_progress("put both in basket", "place ketchup", img, img, 0.078)
        self.assertTrue(r2["succeeded"])
        self.assertTrue(r2["task_complete"])
        self.assertIn("Both objects", r2["observation"])

        # 3. ground_and_reason CoT parsing (valid JSON + truncated regex fallback)
        vlm._generate = lambda msgs, max_new_tokens=280: (
            '{"reason": "A is on top of the cabinet while C is on the table; target is bowl on cabinet.", '
            '"choice": "A", "confidence": "high", "runner_up": "C"}'
        )
        g1 = vlm.ground_and_reason(img, "pick bowl on cabinet", "grasp bowl", ["A", "B", "C", "N"], is_place=False)
        self.assertEqual(g1["choice"], "A")
        self.assertEqual(g1["confidence"], "high")
        self.assertEqual(g1["runner_up"], "C")

        # 4. plan_and_ground preserves URGENT_UNFINISHED_FROM_VERIFIER even with >12 history items
        captured_prompts = []
        def _capture_gen(msgs, max_new_tokens=320):
            captured_prompts.append(msgs[0]["content"][-1]["text"])
            return '{"op": "grasp", "subgoal": "Grasp ketchup", "direction": null, "target": null, "destination": null, "memory_note": "", "reason": "ok"}'
        vlm._generate = _capture_gen
        long_hist = [{"step": i} for i in range(15)] + [{"URGENT_UNFINISHED_FROM_VERIFIER": "ketchup still on table"}]
        vlm.plan_and_ground("put both in basket", img, None, long_hist)
        self.assertIn("URGENT_UNFINISHED_FROM_VERIFIER", captured_prompts[-1])
        self.assertIn("ketchup still on table", captured_prompts[-1])

        # 5. Calibrated wrist-camera 2D shift -> world XY projection & 4.5cm clamp
        # Camera looking straight down (-Z): right (+u) = +X_world, down (+v) = -Y_world
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = np.array([
            [1.0,  0.0,  0.0],
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0],
        ])
        T_wc[:3, 3] = np.array([0.0, 0.0, 1.1])
        cam = PinholeCamera(K=np.eye(3) * 200.0, T_world_camera=T_wc, width=128, height=128)
        # right (+u) -> +X; up (-v) -> +Y (since +v = -Y); aligned -> 0
        d_right = VisualChoiceHarness._project_wrist_shift_to_world_xy(cam, "right", 3.0)
        np.testing.assert_allclose(d_right, [0.03, 0.0], atol=1e-6)
        d_up = VisualChoiceHarness._project_wrist_shift_to_world_xy(cam, "up", 10.0)  # clamped to 4.5 cm
        np.testing.assert_allclose(d_up, [0.0, 0.045], atol=1e-6)
        d_aligned = VisualChoiceHarness._project_wrist_shift_to_world_xy(cam, "aligned", 3.0)
        np.testing.assert_allclose(d_aligned, [0.0, 0.0], atol=1e-6)

    def test_v11_dest_clause_extraction(self):
        from icml_harness.harness_policy import VisualChoiceHarness
        fn = VisualChoiceHarness._extract_place_destination_clause
        self.assertEqual(
            fn("place the akita black bowl not between the plate and the ramekin on the plate"),
            "on the plate",
        )
        self.assertEqual(
            fn("place the akita black bowl on the cookie box on the plate"),
            "on the plate",
        )
        self.assertEqual(
            fn("Place the held object according to: Pick the bowl on the top of the cabinet and place it on the plate"),
            "on the plate",
        )
        self.assertEqual(
            fn("put the cream cheese in the top layer of the drawer"),
            "in the top layer of the drawer",
        )
        self.assertEqual(
            fn("put the bottle in the bottom drawer of the cabinet and close it"),
            "in the bottom drawer of the cabinet and close it",
        )
        self.assertEqual(
            fn("Put the plate on the top of the drawer"),
            "on the top of the drawer",
        )

    def test_v12_case_sensitive_extract_choice_and_parsed_ok(self):
        from PIL import Image
        from icml_harness.vlm_backend import LocalQwenVLM, _extract_choice

        # Lowercase English article "a" must NEVER match option "A", and LAST uppercase conclusion letter wins!
        truncated_prose = '{"reason": "In the scene, the plate is E and there is a black bowl labeled F to the right'
        self.assertEqual(_extract_choice(truncated_prose, ["A", "B", "C", "D", "E", "F", "N"]), "F")

        vlm = LocalQwenVLM("dummy")
        img = Image.new("RGB", (32, 32), (80, 90, 100))
        vlm._generate = lambda msgs, max_new_tokens=420: truncated_prose
        res_trunc = vlm.ground_and_reason(img, "pick bowl", "grasp bowl", ["A", "B", "C", "D", "E", "F", "N"])
        self.assertFalse(res_trunc["parsed_ok"])
        self.assertEqual(res_trunc["choice"], "F")

        vlm._generate = lambda msgs, max_new_tokens=420: '{"reason": "F is on the right", "choice": "F", "confidence": "high", "runner_up": "D"}'
        res_ok = vlm.ground_and_reason(img, "pick bowl", "grasp bowl", ["A", "B", "C", "D", "E", "F", "N"])
        self.assertTrue(res_ok["parsed_ok"])
        self.assertEqual(res_ok["choice"], "F")

    def test_v13_domain_general_prompts_no_benchmark_nouns(self):
        from pathlib import Path
        vlm_src = (Path(__file__).resolve().parents[1] / "icml_harness" / "vlm_backend.py").read_text(encoding="utf-8").lower()
        for banned in ("ketchup", "alphabet soup", "cream cheese", "salad dressing", "cookie box", "ramekin"):
            self.assertNotIn(banned, vlm_src, f"Benchmark-specific noun {banned!r} leaked into vlm_backend.py prompts!")

    def test_v24_same_dest_multi_and_reopen_ttl(self):
        from icml_harness.harness_policy import VisualChoiceHarness

        # 1. Single-object pick-and-place and distinct-destination multi-object must NEVER trigger multi-object split
        wm_single = WorkingMemory("Pick the black bowl on the cookies box and place it on the plate", ["single"])
        wm_single.set_plan_steps([
            {"op": "grasp", "subgoal": "grasp the black bowl on the cookies box"},
            {"op": "place", "subgoal": "place the black bowl on the plate"},
        ])
        self.assertFalse(VisualChoiceHarness._wants_multi_on_same_dest(wm_single.instruction, wm_single, "on the plate"))

        wm_two_plates = WorkingMemory(
            "put the white mug on the left plate and put the yellow and white mug on the right plate", ["single"]
        )
        wm_two_plates.set_plan_steps([
            {"op": "grasp", "subgoal": "grasp the white mug"},
            {"op": "place", "subgoal": "put the white mug on the left plate"},
            {"op": "grasp", "subgoal": "grasp the yellow and white mug"},
            {"op": "place", "subgoal": "put the yellow and white mug on the right plate"},
        ])
        self.assertFalse(VisualChoiceHarness._wants_multi_on_same_dest(wm_two_plates.instruction, wm_two_plates, "on the left plate"))
        self.assertFalse(VisualChoiceHarness._wants_multi_on_same_dest(wm_two_plates.instruction, wm_two_plates, "on the right plate"))

        # 2. True same-destination multi-object ("both ... on ..." or 2 places to same container) MUST trigger split
        wm_both = WorkingMemory("put both pots on the stove", ["single"])
        self.assertTrue(VisualChoiceHarness._wants_multi_on_same_dest(wm_both.instruction, wm_both, "on the stove"))

        wm_same_basket = WorkingMemory("place dairy box and butter into basket", ["single"])
        wm_same_basket.set_plan_steps([
            {"op": "grasp", "subgoal": "grasp dairy box"},
            {"op": "place", "subgoal": "place dairy box into basket"},
            {"op": "grasp", "subgoal": "grasp butter"},
            {"op": "place", "subgoal": "place butter into basket"},
        ])
        self.assertTrue(VisualChoiceHarness._wants_multi_on_same_dest(wm_same_basket.instruction, wm_same_basket, "into basket"))

        # 3. WorkingMemory urgent_unfinished_note TTL expires after 2 skills and total_reopens caps at 2
        wm_cap = WorkingMemory("put both items in basket", ["single"])
        wm_cap.set_plan_steps([
            {"op": "grasp", "subgoal": "grasp item alpha"},
            {"op": "place", "subgoal": "place item alpha in basket"},
            {"op": "grasp", "subgoal": "grasp item beta"},
            {"op": "place", "subgoal": "place item beta in basket"},
            {"op": "grasp", "subgoal": "grasp item gamma"},
            {"op": "place", "subgoal": "place item gamma in basket"},
        ])
        for s in wm_cap.subgoals:
            s.status = "done"
        wm_cap.reopen_from_verifier("Done; however item alpha is missing")
        self.assertEqual(wm_cap.total_reopens, 1)
        self.assertTrue(bool(wm_cap.urgent_unfinished_note))
        wm_cap.record_skill_outcome(op="grasp", arm="single", subgoal="grasp item alpha", succeeded=True, jaw_mm=30.0, note="ok", step_count=10)
        wm_cap.record_skill_outcome(op="place", arm="single", subgoal="place item alpha in basket", succeeded=True, jaw_mm=78.0, note="ok", step_count=20)
        self.assertEqual(wm_cap.urgent_unfinished_note, "")
        wm_cap.reopen_from_verifier("Done; however item beta is missing")
        self.assertEqual(wm_cap.total_reopens, 2)
        wm_cap.reopen_from_verifier("Done; however item gamma is missing")
        self.assertEqual(wm_cap.total_reopens, 2)
        self.assertFalse(any(s.status == "pending" and "gamma" in s.description for s in wm_cap.subgoals))

    def test_v27_bimanual_arm_selection_initial_recall_and_counts(self):
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.sensor_contract import WorkspaceLimits

        # 1. WorkingMemory preserves initial_center_world across placements & exposes completed_action_counts
        wm = WorkingMemory("put block in center, press button, put block back in original position", ["left", "right"])
        wm.record_object("red block", np.array([0.15, -0.10, 0.76]), np.array([0.04, 0.04, 0.04]), 10, held_by_arm="right")
        wm.record_placement("red block", np.array([0.00, 0.00, 0.76]), np.array([0.04, 0.04, 0.04]), 30)
        recalled = wm.recall_initial_position("Put the block back in its original position", held_name="red block")
        self.assertIsNotNone(recalled)
        np.testing.assert_allclose(recalled, [0.15, -0.10, 0.76], atol=1e-6)
        for step_i in range(3):
            wm.record_skill_outcome(op="push", arm="left", subgoal="Press the left button", succeeded=True, jaw_mm=0.0, note="ok", step_count=40 + step_i)
        ctx = wm.build_planner_context({"left": 70.0, "right": 70.0}, is_bimanual=True)
        counts_entries = [c["completed_action_counts"] for c in ctx if "completed_action_counts" in c]
        self.assertTrue(counts_entries)
        self.assertEqual(counts_entries[0]["push: press the left button"], 3)

        # 2. _select_arm_for_surface rejects cross-table plan_arm outside workspace box
        class _BiAd:
            _lim = {
                "left": WorkspaceLimits(xyz_min=(-0.46, -0.36, 0.72), xyz_max=(0.20, 0.36, 1.26), robot_base_xyz=(-0.30, -0.42, 0.78), max_reach_radius_m=0.74),
                "right": WorkspaceLimits(xyz_min=(-0.20, -0.36, 0.72), xyz_max=(0.46, 0.36, 1.26), robot_base_xyz=(0.30, -0.42, 0.78), max_reach_radius_m=0.74),
            }
            def arm_limits(self, arm):
                return self._lim[arm]

        K = np.eye(3)
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=32, height=32)
        f = SensorFrame(
            views={"head": CameraView("head", np.zeros((32, 32, 3), dtype=np.uint8), None, cam)},
            tcp_pose=np.eye(4), jaw_width_m=0.08, primary_view="head", active_arm="left",
            arm_tcp_poses={"left": np.eye(4), "right": np.eye(4)}, arm_jaw_widths_m={"left": 0.08, "right": 0.08},
        )
        h = VisualChoiceHarness(vlm=None, affordance=None, config=HarnessConfig())
        # Target at x=-0.25 is outside right arm box (min=-0.20); must pick left even if plan_arm='right'!
        self.assertEqual(h._select_arm_for_surface(_BiAd(), f, np.array([-0.25, -0.10, 0.76]), "grasp", "right", {"left": False, "right": False}), "left")
        # Target at x=+0.24 is outside left arm box (max=+0.20); must pick right even if plan_arm='left'!
        self.assertEqual(h._select_arm_for_surface(_BiAd(), f, np.array([0.24, -0.10, 0.76]), "grasp", "left", {"left": False, "right": False}), "right")

    def test_v29_inter_skill_reset_and_keyframe_multiturn_cap(self):
        from PIL import Image
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.sensor_contract import WorkspaceLimits
        from icml_harness.vlm_backend import LocalQwenVLM

        # 1. v30 defaults: flexible VLM-callable reset tool + keyframe multi-turn enabled; rigid auto-reset off
        cfg_def = HarnessConfig()
        self.assertTrue(cfg_def.use_reset_tool)
        self.assertFalse(cfg_def.use_inter_skill_reset)
        self.assertTrue(cfg_def.use_keyframe_multiturn)

        # 2. plan_and_ground multi-turn keyframes strictly cap total images <= 4 while keeping Turn 0 + latest
        captured_msgs = []
        vlm = LocalQwenVLM("dummy")
        def _fake_gen(msgs, max_new_tokens=320):
            captured_msgs.append(msgs)
            return '{"op": "grasp", "subgoal": "grasp block", "direction": null, "target": null, "destination": null, "memory_note": "", "reason": "ok"}'
        vlm._generate = _fake_gen  # type: ignore[method-assign]
        im0 = Image.new("RGB", (32, 32), (10, 20, 30))
        im1 = Image.new("RGB", (32, 32), (40, 50, 60))
        im2 = Image.new("RGB", (32, 32), (70, 80, 90))
        im_cur = Image.new("RGB", (32, 32), (100, 110, 120))
        im_aux = Image.new("RGB", (32, 32), (130, 140, 150))
        kf_turns = [
            {"image": im0, "caption": "INITIAL scene (step 0)", "assistant_summary": {"initial_plan_op": "grasp"}},
            {"image": im1, "caption": "Milestone 1", "assistant_summary": {"completed": "place 1"}},
            {"image": im2, "caption": "Milestone 2", "assistant_summary": {"completed": "place 2"}},
        ]
        vlm.plan_and_ground("put both objects in basket", im_cur, im_aux, [], keyframe_turns=kf_turns)
        msgs = captured_msgs[-1]
        img_items = [it for m in msgs for it in m.get("content", []) if isinstance(it, dict) and it.get("type") == "image"]
        self.assertLessEqual(len(img_items), 4)
        # Turn 0 initial scene + Milestone 2 + current primary + current aux = 4 images
        self.assertEqual(len(img_items), 4)
        self.assertIn("INITIAL scene", msgs[0]["content"][-1]["text"])
        self.assertIn("Milestone 2", msgs[2]["content"][-1]["text"])

        # 3. _reset_arm_to_home lifts vertically first then transits to home_pose
        K = np.eye(3) * 100.0
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=32, height=32)
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        visited_z = []

        class _ResetAd:
            step_count = 0
            max_steps = 200
            limits = WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.7), xyz_max=(0.5, 0.5, 1.3))
            def __init__(self):
                self.pose = np.eye(4); self.pose[:3, 3] = [0.20, 0.15, 0.85]
            def observe(self):
                return SensorFrame(views={"v": CameraView("v", rgb, None, cam)}, tcp_pose=self.pose.copy(), jaw_width_m=0.08, primary_view="v")
            def move_tcp(self, target_pose, **kwargs):
                self.pose = target_pose.copy()
                visited_z.append(float(self.pose[2, 3]))
                self.step_count += 4
                return self.observe()

        ad = _ResetAd()
        home = np.eye(4); home[:3, 3] = [-0.10, 0.0, 1.05]
        h = VisualChoiceHarness(vlm=None, affordance=None, config=HarnessConfig(use_inter_skill_reset=True))
        h._reset_arm_to_home(ad, home, is_bimanual=False)
        self.assertGreater(visited_z[0], 0.90)
        np.testing.assert_allclose(ad.pose[:3, 3], home[:3, 3], atol=1e-6)

    def test_v30_enhanced_memory_and_vlm_reset_tool(self):
        from types import SimpleNamespace
        from PIL import Image
        from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
        from icml_harness.sensor_contract import WorkspaceLimits
        from icml_harness.vlm_backend import LocalQwenVLM

        # 1. WorkingMemory: Turn-0 initial scene snapshot (L->R sorted, idempotent) + state_memory + feedback + verifier summary
        wm = WorkingMemory("Swap two items between three trays moving one at a time.", ["left", "right"])
        p_right = SimpleNamespace(center=np.array([0.20, 0.0, 0.80]), span=np.array([0.05, 0.05, 0.05]))
        p_left = SimpleNamespace(center=np.array([-0.20, 0.0, 0.80]), span=np.array([0.06, 0.06, 0.04]))
        wm.record_initial_scene([p_right, p_left], cam_right_xy=np.array([1.0, 0.0]))
        self.assertEqual(len(wm.initial_scene_entities), 2)
        self.assertEqual(wm.initial_scene_entities[0]["slot"], "E1")
        self.assertAlmostEqual(wm.initial_scene_entities[0]["xyz_m"][0], -0.20, places=3)
        # Idempotent: calling again does not overwrite Step-0 snapshot
        wm.record_initial_scene([p_right], cam_right_xy=np.array([1.0, 0.0]))
        self.assertEqual(len(wm.initial_scene_entities), 2)

        wm.update_state_memory({"covered_L_to_R": ["red", "green", "blue"], "phase": "1/2", "temp": "remove_me"})
        wm.update_state_memory({"phase": "2/2", "temp": ""})
        self.assertEqual(wm.state_memory["phase"], "2/2")
        self.assertNotIn("temp", wm.state_memory)
        self.assertEqual(wm.state_memory["covered_L_to_R"], ["red", "green", "blue"])

        wm.record_skill_outcome(op="place", arm="left", subgoal="move item to empty tray", succeeded=True, jaw_mm=80.0, note="placed in empty slot", step_count=10)
        self.assertEqual(wm.completed_op_count("place"), 1)
        self.assertEqual(len(wm.feedback_history), 1)
        v_sum = wm.build_verifier_memory_summary()
        self.assertIn("covered_L_to_R", v_sum)
        self.assertIn("move item to empty tray", v_sum)

        # Multi-phase plan_steps append when prior ledger is complete
        wm.set_plan_steps([{"op": "grasp", "subgoal": "step 2"}], allow_append=True)
        self.assertTrue(wm.has_pending_subgoals())
        ctx_ps = wm.build_planner_context(
            {"left": 80.0, "right": 80.0},
            is_bimanual=True,
            arm_pose_status={"left": {"at_home": False, "dist_from_home_cm": 24.5, "rot_from_home_deg": 40.0}},
        )
        self.assertEqual(ctx_ps[-1]["arm_pose_status"]["left"]["dist_from_home_cm"], 24.5)

        # 2. LocalQwenVLM: plan_and_ground accepts 'reset' when enabled, rejects when disabled; verify_progress caps <= 4 imgs
        vlm = LocalQwenVLM("dummy")
        captured = []
        def _gen_reset(msgs, max_new_tokens=384):
            captured.append(msgs)
            return '{"op": "reset", "arm": "left", "subgoal": "clear occluding arm", "direction": null, "target": null, "destination": null, "memory_note": "", "memory_update": {"cleared": true}, "reason": "arm blocks view"}'
        vlm._generate = _gen_reset  # type: ignore[method-assign]
        im = Image.new("RGB", (32, 32), (20, 30, 40))
        res = vlm.plan_and_ground("pick item", im, None, [], allow_reset_tool=True)
        self.assertEqual(res["op"], "reset")
        self.assertEqual(res["memory_update"], {"cleared": True})
        with self.assertRaises(ValueError):
            vlm.plan_and_ground("pick item", im, None, [], allow_reset_tool=False)

        def _gen_ver(msgs, max_new_tokens=220):
            captured.append(msgs)
            return '{"succeeded": true, "task_complete": false, "observation": "still needs swap"}'
        vlm._generate = _gen_ver  # type: ignore[method-assign]
        v_out = vlm.verify_progress("swap items", "place A", im, im, 0.08, aux_after_rgb=im, init_rgb=im, memory_summary=v_sum)
        self.assertTrue(v_out["succeeded"])
        ver_imgs = [it for m in captured[-1] for it in m.get("content", []) if isinstance(it, dict) and it.get("type") == "image"]
        self.assertEqual(len(ver_imgs), 4)
        self.assertIn("INITIAL scene", captured[-1][0]["content"][-1]["text"])
        self.assertIn("Episodic Memory Summary", captured[-1][0]["content"][-1]["text"])

        # 3. _allow_task_complete guards: iterative 'until' + capacity-constrained swap
        K = np.eye(3) * 100.0
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=32, height=32)
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        f_dummy = SensorFrame(views={"v": CameraView("v", rgb, None, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.08, primary_view="v")
        ad_dummy = SimpleNamespace(limits=WorkspaceLimits(xyz_min=(-0.5, -0.5, 0.0), xyz_max=(0.5, 0.5, 1.0)))
        h = VisualChoiceHarness(vlm=None, affordance=None, config=HarnessConfig())
        wm_iter = WorkingMemory("Rearrange the cubes and press the button until the arrangement is successful.", ["left", "right"])
        self.assertFalse(h._allow_task_complete("push", {"task_complete": True}, f_dummy, ad_dummy, wm_iter, succeeded=True))
        wm_iter.record_skill_outcome(op="place", arm="left", subgoal="rearrange cube", succeeded=True, jaw_mm=80.0, note="moved", step_count=5)
        self.assertTrue(h._allow_task_complete("push", {"task_complete": True}, f_dummy, ad_dummy, wm_iter, succeeded=True))

        wm_swap = WorkingMemory("Move one block at a time and swap the two blocks.", ["left", "right"])
        wm_swap.record_skill_outcome(op="place", arm="left", subgoal="move 1", succeeded=True, jaw_mm=80.0, note="ok", step_count=5)
        wm_swap.record_skill_outcome(op="place", arm="right", subgoal="move 2", succeeded=True, jaw_mm=80.0, note="ok", step_count=10)
        self.assertFalse(h._allow_task_complete("place", {"task_complete": True}, f_dummy, ad_dummy, wm_swap, succeeded=True))
        wm_swap.record_skill_outcome(op="place", arm="left", subgoal="move 3", succeeded=True, jaw_mm=80.0, note="ok", step_count=15)
        self.assertTrue(h._allow_task_complete("place", {"task_complete": True}, f_dummy, ad_dummy, wm_swap, succeeded=True))

    def test_v32_memory_augmented_grounding_and_multi_return(self):
        from types import SimpleNamespace
        from icml_harness.harness_policy import VisualChoiceHarness

        # 1. Memory-augmented spatial hint tags [JUST PLACED HERE] vs [STILL AT INITIAL SLOT E2] and clears on re-grasp
        wm = WorkingMemory("Move the first block onto the empty mat, then move the other block.", ["left", "right"])
        p1 = SimpleNamespace(label="A", center=np.array([-0.15, 0.0, 0.80]), span=np.array([0.04, 0.04, 0.04]), support_z=0.78)
        p2 = SimpleNamespace(label="B", center=np.array([0.15, 0.0, 0.80]), span=np.array([0.04, 0.04, 0.04]), support_z=0.78)
        wm.record_initial_scene([p2, p1], cam_right_xy=np.array([1.0, 0.0]))
        wm.record_placement("first block", np.array([-0.15, 0.0, 0.80]), np.array([0.04, 0.04, 0.04]), step_count=10)
        wm.update_state_memory({"covered_L_to_R": ["red", "green", "blue"]})
        K = np.eye(3) * 100.0
        cam = PinholeCamera(K=K, T_world_camera=np.eye(4), width=32, height=32)
        f = SensorFrame(views={"v": CameraView("v", np.zeros((32, 32, 3), dtype=np.uint8), None, cam)}, tcp_pose=np.eye(4), jaw_width_m=0.08, primary_view="v")
        hint = VisualChoiceHarness._format_spatial_hint(f, [p1, p2], wmem=wm)
        self.assertIn("JUST PLACED HERE", hint)
        self.assertIn("STILL AT INITIAL SLOT E2", hint)
        self.assertIn("covered_L_to_R", hint)

        # Clearing placed site on re-grasp removes JUST PLACED HERE tag
        wm.clear_placed_site_near(np.array([-0.15, 0.0, 0.80]))
        self.assertEqual(len(wm.placed_sites), 0)
        self.assertNotIn("JUST PLACED HERE", wm.annotate_candidate_memory(np.array([-0.15, 0.0, 0.80])))

        # 2. Multi-object return to "original mat" selects distinct unoccupied initial slots L->R without stacking
        wm_m = WorkingMemory("Move blocks to green mat then put them back on the original mat.", ["left", "right"])
        wm_m.record_object("block 1", np.array([-0.18, 0.0, 0.80]), np.array([0.04, 0.04, 0.04]), step_count=2)
        wm_m.record_object("block 2", np.array([0.00, 0.0, 0.80]), np.array([0.04, 0.04, 0.04]), step_count=6)
        wm_m.record_object("block 3", np.array([0.18, 0.0, 0.80]), np.array([0.04, 0.04, 0.04]), step_count=10)
        s1 = wm_m.recall_initial_position("its original mat")
        self.assertAlmostEqual(float(s1[0]), -0.18, places=3)
        wm_m.record_placement("ret 1", s1, np.array([0.04, 0.04, 0.04]), step_count=20)
        s2 = wm_m.recall_initial_position("its original mat")
        self.assertAlmostEqual(float(s2[0]), 0.00, places=3)
        wm_m.record_placement("ret 2", s2, np.array([0.04, 0.04, 0.04]), step_count=25)
        s3 = wm_m.recall_initial_position("its original mat")
        self.assertAlmostEqual(float(s3[0]), 0.18, places=3)

        # 3. _min_progress_block_reason blocks premature op='done' on <3 swap placements
        wm_s = WorkingMemory("Move only one block at a time and swap the two blocks.", ["left", "right"])
        wm_s.record_skill_outcome(op="place", arm="left", subgoal="p1", succeeded=True, jaw_mm=80.0, note="ok", step_count=5)
        wm_s.record_skill_outcome(op="place", arm="left", subgoal="p2", succeeded=True, jaw_mm=80.0, note="ok", step_count=10)
        self.assertIsNotNone(VisualChoiceHarness._min_progress_block_reason(wm_s.instruction, wm_s))
        wm_s.record_skill_outcome(op="place", arm="left", subgoal="p3", succeeded=True, jaw_mm=80.0, note="ok", step_count=15)
        self.assertIsNone(VisualChoiceHarness._min_progress_block_reason(wm_s.instruction, wm_s))

    def test_v33_snap_flat_landmark_surface_single_and_between_centroid(self):
        from icml_harness.perception import GroundedSurface, snap_flat_landmark_surface

        # Synthetic overhead calibrated camera looking straight down at z=0.0 from z=0.80
        h, w = 160, 160
        fx = fy = 200.0
        cx, cy = 80.0, 80.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera optical axis +Z points downward (-Z world), +X right (+X world), +Y down (-Y world)
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        T_wc[:3, 3] = [0.0, 0.0, 0.80]
        cam = PinholeCamera(K=K, T_world_camera=T_wc, width=w, height=h)

        # Neutral grey tabletop at z=0.0 with two blue flat mats centered at (-0.12, 0.04) and (+0.12, 0.04)
        # (each 10 cm x 10 cm => 25x25 px at depth=0.80, scale=0.004 m/px)
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        depth = np.full((h, w), 0.80, dtype=np.float64)

        def _paint_mat(mx: float, my: float, half_m: float = 0.05):
            u0 = int(round(cx + (mx - half_m) * fx / 0.80))
            u1 = int(round(cx + (mx + half_m) * fx / 0.80))
            v0 = int(round(cy - (my + half_m) * fy / 0.80))
            v1 = int(round(cy - (my - half_m) * fy / 0.80))
            rgb[v0:v1, u0:u1] = [40, 80, 220]
            depth[v0:v1, u0:u1] = 0.798  # 2 mm thin flat mat

        _paint_mat(-0.12, 0.04)
        _paint_mat(0.12, 0.04)
        tcp_far = np.eye(4); tcp_far[:3, 3] = [0.0, -0.40, 0.40]
        frame = SensorFrame(
            views={"v": CameraView("v", rgb, depth, cam)},
            tcp_pose=tcp_far,
            jaw_width_m=0.08,
            primary_view="v",
        )

        def _make_raw(xy):
            c = np.array([xy[0], xy[1], 0.0], dtype=np.float64)
            return GroundedSurface(
                label="place", bbox_norm=(0, 0, 100, 100), point_norm=(50, 50),
                mask_primary=np.zeros((h, w), dtype=bool),
                points_world=np.array([c]), colors_rgb=np.array([[200, 200, 200]], dtype=np.uint8),
                normals_world=np.array([[0.0, 0.0, 1.0]]), normal_points_world=np.array([c]),
                center=c, low=c - 0.02, high=c + 0.02, dominant_normal=np.array([0.0, 0.0, 1.0]), support_z=0.0,
            )

        # 1. Single-mat snap corrects a 4.5 cm off-center click to < 0.6 cm of true mat center (-0.12, 0.04)
        snapped_single = snap_flat_landmark_surface(frame, _make_raw((-0.08, 0.02)), mode="single")
        self.assertLess(float(np.linalg.norm(snapped_single.center[:2] - np.array([-0.12, 0.04]))), 0.008)
        self.assertEqual(len(snapped_single.points_world), len(snapped_single.colors_rgb))

        # 2. Between-centroid snap corrects a 5 cm off-center click to < 0.6 cm of exact midpoint (0.0, 0.04)
        snapped_mid = snap_flat_landmark_surface(frame, _make_raw((0.04, 0.00)), mode="between_centroid")
        self.assertLess(float(np.linalg.norm(snapped_mid.center[:2] - np.array([0.0, 0.04]))), 0.008)

    def test_v34_shallow_tray_floor_z_and_cover_hang_offset(self):
        from icml_harness.perception import GroundedSurface, snap_flat_landmark_surface

        wm = WorkingMemory("cover the blocks and swap trays", ["left", "right"])
        self.assertIn("left", wm.held_bottom_offset_z)
        self.assertIn("right", wm.held_bottom_offset_z)

        # Synthetic 4.5 cm walled shallow tray (interior floor at z=0.002, outer 2px rim at z=0.045)
        h, w = 160, 160
        fx = fy = 200.0
        cx, cy = 80.0, 80.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        T_wc[:3, 3] = [0.0, 0.0, 0.80]
        cam = PinholeCamera(K=K, T_world_camera=T_wc, width=w, height=h)
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        depth = np.full((h, w), 0.80, dtype=np.float64)
        # Paint 12 cm x 12 cm shallow colored tray centered at (0.0, 0.0)
        rgb[65:95, 65:95] = [60, 150, 90]
        depth[65:95, 65:95] = 0.798  # floor z=0.002
        # Raise 2-px rim to z=0.045 (depth=0.755)
        depth[65:67, 65:95] = 0.755
        depth[93:95, 65:95] = 0.755
        depth[65:95, 65:67] = 0.755
        depth[65:95, 93:95] = 0.755
        tcp_far = np.eye(4); tcp_far[:3, 3] = [0.0, -0.40, 0.40]
        frame = SensorFrame(views={"v": CameraView("v", rgb, depth, cam)}, tcp_pose=tcp_far, jaw_width_m=0.08, primary_view="v")
        c0 = np.array([0.04, -0.03, 0.0], dtype=np.float64)
        raw = GroundedSurface(
            label="place", bbox_norm=(0, 0, 100, 100), point_norm=(50, 50),
            mask_primary=np.zeros((h, w), dtype=bool),
            points_world=np.array([c0]), colors_rgb=np.array([[200, 200, 200]], dtype=np.uint8),
            normals_world=np.array([[0.0, 0.0, 1.0]]), normal_points_world=np.array([c0]),
            center=c0, low=c0 - 0.02, high=c0 + 0.02, dominant_normal=np.array([0.0, 0.0, 1.0]), support_z=0.0,
        )
        sn = snap_flat_landmark_surface(frame, raw, mode="single")
        self.assertLess(float(np.linalg.norm(sn.center[:2])), 0.008)
        # Interior floor Z (~0.002), NOT top-of-rim Z (0.045)
        self.assertLess(float(sn.high[2]), 0.015)

    def test_rmbench_official_seeds_file_and_max_reward_summary(self):
        import json
        from scripts.eval_robotwin import aggregate_robotwin_summary, load_task_seeds_map

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "official_seeds.json"
            p.write_text(
                json.dumps({
                    "protocol": "RMBench official",
                    "tasks": {
                        "observe_and_pickup": {"seeds": [100000, 100002, 100005]},
                        "put_back_block": [100001, 100003],
                    },
                }),
                encoding="utf-8",
            )
            smap = load_task_seeds_map(p)
            self.assertEqual(smap["observe_and_pickup"], [100000, 100002, 100005])
            self.assertEqual(smap["put_back_block"], [100001, 100003])

        ordered = [
            {"official": {"platform": "rmbench_aloha_bimanual", "task_name": "observe_and_pickup", "seed": 100000, "official_check_success": True, "max_reward": 1.0}},
            {"official": {"platform": "rmbench_aloha_bimanual", "task_name": "observe_and_pickup", "seed": 100002, "official_check_success": False, "max_reward": 0.5}},
            {"official": {"platform": "rmbench_aloha_bimanual", "task_name": "put_back_block", "seed": 100001, "official_check_success": False, "max_reward": 0.6}},
        ]
        summary = aggregate_robotwin_summary(ordered, task_config="demo_clean", mode="real2sim_3d", cfg_dict={})
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["total_tasks"], 3)
        self.assertAlmostEqual(summary["avg_max_reward"], 0.7, places=4)
        self.assertAlmostEqual(summary["per_task"]["observe_and_pickup"]["avg_max_reward"], 0.75, places=4)
        self.assertAlmostEqual(summary["per_task"]["put_back_block"]["avg_max_reward"], 0.6, places=4)


if __name__ == "__main__":
    unittest.main()
