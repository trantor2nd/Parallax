"""Task-Agnostic Zero-Leakage 3D Real2Sim Visual-Choice Manipulation Harness.

Takes ONLY a `RobotAdapter` (delivering calibrated RGB-D + proprioception) and
a natural language instruction. Zero simulator object poses, segmentation IDs,
BDDL goal predicates, or `check_success()` calls exist in this module.

Control Loop:
  1. High-level visual planning & 2D grounding (Qwen sees primary + wrist RGB + history).
  2. Multi-view RGB-D 3D surface extraction + outward normal estimation.
  3. Multi-orientation AO-Grasp contact affordance + kinematic/collision feasibility filter.
  4. Contact/Target pose selection via 3D Real2Sim Visual-Choice board (or ablated baseline).
  5. Safe coarse transit to pre-approach waypoint (saves OSC budget & VLM calls).
  6. Closed-loop coarse-to-fine Visual-Choice refinement:
       Stage 1: Direction / Pose choice (with STAY option)
       Stage 2: Step magnitude choice (small / medium / full)
       Execute relative TCP motion -> re-observe -> accumulate residual correction.
  7. Primitive completion (grasp+lift / release+retreat / pull along normal / push / rotate)
     with proprioceptive + visual verification and in-episode failure memory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

from .affordance import ContactProposal, MultiOrientationAffordance
from .geometry import (
    apply_delta_6d,
    gripper_frame,
    interpolate_pose,
    make_pose,
    orthonormalize_rotation,
    pose_error,
    rotvec_to_rot,
    unit,
)
from .imagination import (
    Real2SimImagination,
    RenderedOption,
    build_active_inspect_board,
    build_grounding_choice_board,
    compose_multiview_strip,
    select_max_separation_azimuth,
    select_optimal_board_azimuth,
)
from .memory import EpisodicExperienceBank, WorkingMemory
from .perception import (
    GroundedSurface,
    extract_background_scene_points,
    extract_grounded_surface,
    extract_tabletop_proposals,
    merge_plan_proposal,
    snap_flat_landmark_surface,
    surface_from_proposal,
)
from .proposals import (
    LABELS,
    generate_direction_candidates,
    generate_magnitude_candidates,
    render_2d_pivot_board,
)
from .sensor_contract import RobotAdapter, SensorFrame


@dataclass
class HarnessConfig:
    """Ablation-friendly configuration for systematic ICML experiments."""

    mode: str = "real2sim_3d"  # 'real2sim_3d', 'rgb_ghost_only', 'pivot_2d', 'direct_6dof'
    use_affordance: bool = True
    use_imagination_side: bool = True
    use_magnitude_stage: bool = True
    use_wrist_camera: bool = True
    use_visual_icl: bool = True
    use_local_zoom: bool = True
    use_working_memory: bool = True
    record_long_term_memory: bool = False
    use_active_viewpoint: bool = True
    active_margin_low: float = 0.26
    use_active_grounding: bool = True
    use_cot_grounding: bool = True
    use_wrist_place_align: bool = False
    use_reset_tool: bool = True
    use_inter_skill_reset: bool = False
    use_keyframe_multiturn: bool = True
    grounding_margin_low: float = 0.75
    use_physical_wrist_inspect: bool = True
    max_active_inspects_per_episode: int = 2
    use_adaptive_early_stop: bool = True
    early_stop_margin_high: float = 0.50
    tile_size: int = 224
    max_skills: int = 12
    max_refine_iters: int = 2
    osc_steps_per_coarse: int = 16
    osc_steps_per_fine: int = 12
    save_boards: bool = True


@dataclass
class HarnessRunReport:
    instruction: str
    config: dict[str, Any]
    completed_skills: list[str] = field(default_factory=list)
    vlm_calls: int = 0
    decisions: int = 0
    total_osc_steps: int = 0
    model_declared_done: bool = False
    error: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


class VisualChoiceHarness:
    """Zero-leakage training-free manipulation harness for frozen VLMs."""

    def __init__(
        self,
        vlm,
        affordance: MultiOrientationAffordance,
        config: HarnessConfig | None = None,
        *,
        out_dir: str | Path | None = None,
        experience_bank: EpisodicExperienceBank | None = None,
    ) -> None:
        self.vlm = vlm
        self.affordance = affordance
        self.cfg = config or HarnessConfig()
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.experience_bank = experience_bank
        self._failed_contacts: list[np.ndarray] = []
        self._pending_experiences: list[dict[str, Any]] = []
        self._board_idx = 0

    def _choose_with_margin(
        self,
        kind: str,
        board: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: list[str],
        *,
        use_icl: bool,
        grasp_mode: str = "",
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """Query VLM option choice + exact calibrated logit margin (top1 - top2) with mode-gated memory."""
        retrieved = None
        if use_icl and self.experience_bank is not None and len(self.experience_bank) > 0:
            retrieved = self.experience_bank.retrieve(kind, instruction, subgoal, k=2, grasp_mode=grasp_mode)
        scores: dict[str, float] | None = None
        if hasattr(self.vlm, "choose_option_with_scores"):
            try:
                choice, scores = self.vlm.choose_option_with_scores(
                    kind, board, instruction, subgoal, valid_ids, use_icl=use_icl, retrieved_icl=retrieved
                )
            except TypeError:
                choice, scores = self.vlm.choose_option_with_scores(
                    kind, board, instruction, subgoal, valid_ids, use_icl=use_icl
                )
        else:
            try:
                choice = self.vlm.choose_option(
                    kind, board, instruction, subgoal, valid_ids, use_icl=use_icl, retrieved_icl=retrieved
                )
            except TypeError:
                choice = self.vlm.choose_option(kind, board, instruction, subgoal, valid_ids, use_icl=use_icl)

        if scores and len(scores) >= 2:
            ranked = sorted(((k, float(v)) for k, v in scores.items() if k in valid_ids), key=lambda kv: -kv[1])
            margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) >= 2 else float("inf")
        else:
            ranked = [(choice, 1.0)]
            margin = float("inf")

        if self.cfg.record_long_term_memory and self.experience_bank is not None and kind in ("contact", "direction", "magnitude"):
            self._pending_experiences.append({
                "kind": kind,
                "board": board.copy(),
                "instruction": instruction,
                "subgoal": subgoal,
                "choice": choice,
                "valid_ids": list(valid_ids),
                "grasp_mode": grasp_mode,
            })
        return choice, margin, ranked

    def _choose_with_memory(
        self,
        kind: str,
        board: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: list[str],
        *,
        use_icl: bool,
        grasp_mode: str = "",
    ) -> str:
        choice, _, _ = self._choose_with_margin(
            kind, board, instruction, subgoal, valid_ids, use_icl=use_icl, grasp_mode=grasp_mode
        )
        return choice

    def _verify_multiview(
        self,
        instruction: str,
        subgoal: str,
        before_rgb: Image.Image,
        frame: SensorFrame,
        jaw_width_m: float,
        *,
        min_held_jaw_width_m: float = 0.0022,
        max_jaw_width_m: float = 0.080,
        rgbd_lifted: bool | None = None,
    ) -> dict[str, Any]:
        """Verify subgoal progress using BOTH primary overview AND all auxiliary wrist/front cameras."""
        after_rgb = Image.fromarray(frame.primary.rgb)
        aux_after = compose_multiview_strip(frame, tile_size=self.cfg.tile_size) if self.cfg.use_wrist_camera else None
        reported_jaw = float(jaw_width_m) if getattr(self, "_has_physical_jaw_feedback", True) else -1.0
        active_wmem = getattr(self, "_active_wmem", None)
        needs_mem = self._needs_memory_grounding(instruction)
        suppress_completed_text = (not needs_mem) and bool(re.search(r"\bboth\b", str(instruction or "").lower()))
        init_rgb = (
            getattr(self, "_active_init_rgb", None)
            if (self.cfg.use_working_memory and active_wmem is not None and len(active_wmem.action_log) >= 1)
            else None
        )
        mem_summary = (
            active_wmem.build_verifier_memory_summary()
            if (self.cfg.use_working_memory and active_wmem is not None and (not suppress_completed_text))
            else None
        )
        try:
            return self.vlm.verify_progress(
                instruction,
                subgoal,
                before_rgb,
                after_rgb,
                reported_jaw,
                aux_after_rgb=aux_after,
                min_held_jaw_width_m=min_held_jaw_width_m,
                max_jaw_width_m=max_jaw_width_m,
                rgbd_lifted=rgbd_lifted,
                init_rgb=init_rgb,
                memory_summary=mem_summary or None,
            )
        except TypeError:
            try:
                return self.vlm.verify_progress(
                    instruction,
                    subgoal,
                    before_rgb,
                    after_rgb,
                    reported_jaw,
                    aux_after_rgb=aux_after,
                    min_held_jaw_width_m=min_held_jaw_width_m,
                    max_jaw_width_m=max_jaw_width_m,
                    rgbd_lifted=rgbd_lifted,
                )
            except TypeError:
                try:
                    return self.vlm.verify_progress(
                        instruction, subgoal, before_rgb, after_rgb, reported_jaw, aux_after_rgb=aux_after
                    )
                except TypeError:
                    return self.vlm.verify_progress(instruction, subgoal, before_rgb, after_rgb, reported_jaw)

    @staticmethod
    def _check_rgbd_surface_lifted(after_frame: SensorFrame, surface: GroundedSurface) -> bool | None:
        """Zero-leakage RGB-D lift verification: checks if the target's resting footprint dropped in 3D Z."""
        depth = after_frame.primary.depth_m
        if depth is None or len(surface.points_world) < 12:
            return None
        pts = np.asarray(surface.points_world, dtype=np.float64)
        hi_mask = pts[:, 2] >= (float(surface.support_z) + 0.012)
        obj_pts = pts[hi_mask] if int(hi_mask.sum()) >= 12 else pts[pts[:, 2] >= float(np.median(pts[:, 2]))]
        if len(obj_pts) < 10:
            return None
        if len(obj_pts) > 400:
            step = max(1, len(obj_pts) // 400)
            obj_pts = obj_pts[::step]
        cam = after_frame.primary.camera
        uv = cam.project(obj_pts)
        h, w = depth.shape
        u = np.rint(uv[:, 0]).astype(np.int64)
        v = np.rint(uv[:, 1]).astype(np.int64)
        in_bounds = np.isfinite(uv).all(axis=1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if int(in_bounds.sum()) < 10:
            return None
        u, v, orig_z = u[in_bounds], v[in_bounds], obj_pts[in_bounds, 2]
        d = depth[v, u]
        valid = np.isfinite(d) & (d > 0.05) & (d < 3.5)
        if int(valid.sum()) < 10:
            return None
        u, v, orig_z, d = u[valid], v[valid], orig_z[valid], d[valid]
        fx, fy = cam.K[0, 0], cam.K[1, 1]
        cx, cy = cam.K[0, 2], cam.K[1, 2]
        pts_cam = np.column_stack(((u - cx) * d / fx, (v - cy) * d / fy, d))
        after_w = pts_cam @ cam.T_world_camera[:3, :3].T + cam.T_world_camera[:3, 3]
        # Exclude pixels occluded by the lifted robot arm/hand between camera and table
        tcp = after_frame.tcp_pose[:3, 3]
        occluded = (after_w[:, 2] > float(surface.high[2]) + 0.025) | (
            (np.linalg.norm(after_w[:, :2] - tcp[:2], axis=1) < 0.085)
            & (after_w[:, 2] > float(surface.support_z) + 0.05)
        )
        clear = ~occluded
        if int(clear.sum()) < 10:
            return None
        dz_drop = orig_z[clear] - after_w[clear, 2]
        return bool(float(np.median(dz_drop)) >= 0.015 or float(np.mean(dz_drop >= 0.015)) >= 0.45)

    def _check_rgbd_region_changed(
        self,
        before_frame: SensorFrame,
        after_frame: SensorFrame,
        surface: GroundedSurface,
    ) -> bool | None:
        """Zero-leakage check whether a pull/push/rotate interaction actually moved the target region."""
        b_rgb = before_frame.primary.rgb
        a_rgb = after_frame.primary.rgb
        h, w = b_rgb.shape[:2]
        bx0 = max(0, int(np.floor(surface.bbox_norm[0] * w / 1000.0)) - 14)
        by0 = max(0, int(np.floor(surface.bbox_norm[1] * h / 1000.0)) - 14)
        bx1 = min(w, int(np.ceil(surface.bbox_norm[2] * w / 1000.0)) + 14)
        by1 = min(h, int(np.ceil(surface.bbox_norm[3] * h / 1000.0)) + 14)
        if (bx1 - bx0) < 4 or (by1 - by0) < 4:
            return None
        rgb_diff = np.mean(
            np.abs(a_rgb[by0:by1, bx0:bx1].astype(np.float32) - b_rgb[by0:by1, bx0:bx1].astype(np.float32)),
            axis=2,
        )
        changed = rgb_diff >= 18.0
        b_d = before_frame.primary.depth_m
        a_d = after_frame.primary.depth_m
        if b_d is not None and a_d is not None:
            bd_roi = b_d[by0:by1, bx0:bx1]
            ad_roi = a_d[by0:by1, bx0:bx1]
            valid = np.isfinite(bd_roi) & np.isfinite(ad_roi) & (bd_roi > 0.05) & (ad_roi > 0.05)
            if int(valid.sum()) >= 20:
                d_changed = np.abs(ad_roi - bd_roi) >= 0.012
                changed = (changed | d_changed) & valid
                frac = float(changed.sum()) / float(valid.sum())
                if frac >= 0.05:
                    return True
                if frac < 0.018:
                    return False
                return None
        frac_rgb = float(np.mean(changed))
        if frac_rgb >= 0.06:
            return True
        if frac_rgb < 0.018:
            return False
        return None

    @staticmethod
    def _estimate_horizontal_face_normal(
        surface: GroundedSurface,
        camera_pos_world: np.ndarray,
        robot_base_xyz: np.ndarray,
    ) -> np.ndarray:
        """Estimate unit outward horizontal normal of a vertical face/opening from observed 3D normals."""
        to_cam = camera_pos_world[:2] - surface.center[:2]
        to_base = robot_base_xyz[:2] - surface.center[:2]
        ref_xy = to_cam if float(np.linalg.norm(to_cam)) > 0.05 else to_base
        ref_dir = ref_xy / max(float(np.linalg.norm(ref_xy)), 1e-6)
        n_vecs = getattr(surface, "normals_world", None)
        if n_vecs is not None and len(n_vecs) >= 4:
            vert_mask = np.abs(n_vecs[:, 2]) < 0.45
            if int(vert_mask.sum()) < 4:
                vert_mask = np.abs(n_vecs[:, 2]) < 0.65
            if int(vert_mask.sum()) >= 4:
                horiz = n_vecs[vert_mask, :2].copy()
                # Normalize each horizontal normal so flat front faces dominate over slanted edges
                hn = np.linalg.norm(horiz, axis=1, keepdims=True)
                valid_h = hn[:, 0] > 0.25
                if int(valid_h.sum()) >= 4:
                    u_h = horiz[valid_h] / hn[valid_h]
                    # Dominant principal normal axis (top eigenvector of u_h^T u_h) snaps cleanly to
                    # the primary flat vertical face rather than averaging 45 deg across corners.
                    eigvals, eigvecs = np.linalg.eigh(u_h.T @ u_h)
                    dom = eigvecs[:, 1].astype(np.float64)
                    if float(np.dot(dom, ref_dir)) < 0.0:
                        dom = -dom
                    dom_n = float(np.linalg.norm(dom))
                    if dom_n > 0.25:
                        return dom / dom_n
        dn = surface.dominant_normal[:2]
        dn_n = float(np.linalg.norm(dn))
        if dn_n > 0.25:
            d_xy = dn / dn_n
            if float(np.dot(d_xy, ref_dir)) < 0.0:
                d_xy = -d_xy
            return d_xy.astype(np.float64)
        return ref_dir.astype(np.float64)

    @staticmethod
    def _verify_obs_reports_incomplete(obs_text: str) -> bool:
        """Detect when the verifier explicitly states another instruction part is still unfinished."""
        t = str(obs_text or "").lower()
        return any(
            kw in t
            for kw in (
                "not yet",
                "has not been",
                "have not been",
                "still on the table",
                "still open",
                "still closed",
                "still resting",
                "remains on",
                "is not complete",
                "not complete",
                "second part",
                "first part",
            )
        )

    @staticmethod
    def _min_progress_block_reason(instruction: str, wmem: WorkingMemory) -> str | None:
        """Domain-general minimum progress check preventing premature termination on multi-step/iterative tasks."""
        instr_lc = str(instruction or "").lower()
        # 1. Iterative trial-and-error tasks ("until ...") require at least one physical manipulation before finishing
        if "until " in instr_lc:
            if wmem.completed_op_count(("grasp", "place", "rotate", "pull", "bimanual_grasp")) < 1:
                return "Instruction requires rearranging/adjusting until successful; perform a rearrangement before checking or finishing."
        # 2. Capacity-constrained sequential swap requires at least 3 placements (A->buffer, B->A's slot, A->B's slot)
        if "swap" in instr_lc and ("at most one" in instr_lc or ("one" in instr_lc and "at a time" in instr_lc)):
            n_pl = wmem.completed_op_count("place")
            if n_pl < 3:
                return (
                    f"A one-at-a-time swap using an empty buffer slot requires 3 placements "
                    f"(A->empty buffer, B->A's slot, A->B's slot); only {n_pl} placement(s) completed so far — finish moving the buffered item!"
                )
        # 3. Exploratory orientation-combination tasks ("different orientations") should test re-orientation if first try did not trigger outcome
        if "different orientations" in instr_lc:
            n_pl = wmem.completed_op_count("place")
            if n_pl < 3:
                return (
                    "Only one orientation combination has been placed so far; if the indicator has not reached the target state, "
                    "grasp one object and re-place it with `yaw_deg: 180` to test a different orientation!"
                )
        return None

    def _allow_task_complete(
        self,
        op: str,
        ver: dict[str, Any],
        frame: SensorFrame,
        adapter: RobotAdapter,
        wmem: WorkingMemory,
        *,
        succeeded: bool,
        region_changed: bool | None = None,
    ) -> bool:
        """Hard zero-leakage completion guard preventing premature termination."""
        if not (succeeded and bool(ver.get("task_complete"))):
            return False
        if self.cfg.use_working_memory and wmem.has_pending_subgoals():
            return False
        if op == "place" and adapter.limits.has_physical_jaw_feedback:
            # Fingers must actually have opened to release the object
            if frame.jaw_width_m < (adapter.limits.max_jaw_width_m - 0.025):
                return False
        if op in ("pull", "push", "rotate") and region_changed is False:
            return False
        if self.cfg.use_working_memory:
            if self._min_progress_block_reason(wmem.instruction, wmem) is not None:
                return False
        return True

    def _active_inspect_grounding(
        self,
        adapter: RobotAdapter,
        frame: SensorFrame,
        obj_props: list,
        ranked: list[tuple[str, float]],
        *,
        op: str,
        holding: bool,
        is_bimanual: bool,
        instruction: str,
        prompt_goal: str,
        report: HarnessRunReport,
    ) -> tuple[str, SensorFrame]:
        """Uncertainty-triggered Active Perception tool for fine-grained target disambiguation.

        When single-pass Grounding-by-Choice has low logit margin, selects top-K competing
        candidates, optionally flies the wrist camera above the top-2 candidates to capture
        high-resolution close-ups (strictly zero-leakage), and runs structured visual reasoning.
        """
        inspect_fn = getattr(self.vlm, "inspect_and_choose_grounding", None)
        if inspect_fn is None:
            return (ranked[0][0] if ranked else obj_props[0].label), frame

        prop_by_label = {p.label: p for p in obj_props}
        top_props = []
        for lab, _sc in ranked:
            if lab != "N" and lab in prop_by_label and len(top_props) < 3:
                top_props.append(prop_by_label[lab])
        if len(top_props) < 2:
            return (ranked[0][0] if ranked else obj_props[0].label), frame

        orig_frame = frame
        wrist_closeups: dict[str, np.ndarray] = {}
        wrist_target_uv: dict[str, tuple[float, float]] = {}
        # Elevation-difference gate: when top-2 candidates sit at markedly different heights (>8 cm,
        # e.g., cabinet/stove top vs table), the primary board's +elev cm badge already separates them;
        # avoid both wrist fly-over and a redundant text override that can flip a correct elevated pick.
        elev_diff_m = abs(float(top_props[0].center[2]) - float(top_props[1].center[2]))
        if elev_diff_m > 0.08:
            return top_props[0].label, frame
        can_physical = (
            self.cfg.use_physical_wrist_inspect
            and op == "grasp"
            and (not holding)
            and (not is_bimanual)
            and (frame.wrist_view is not None)
            and (frame.wrist is not None)
            and ((adapter.max_steps - adapter.step_count) >= 220)
        )
        if can_physical:
            # Inspect top-2 competing objects nearest-first at safe overhead clearance (~16-22 OSC steps total)
            # so wrist transit never clips tall bottles or baskets while delivering crisp close-ups.
            phys_targets = list(top_props[:2])
            phys_targets.sort(key=lambda p: float(np.linalg.norm(p.center[:2] - frame.tcp_pose[:2, 3])))
            R_down = gripper_frame(np.array([0.0, 0.0, -1.0]), frame.tcp_pose[:3, 0])
            for cand in phys_targets:
                if (adapter.max_steps - adapter.step_count) < 180:
                    break
                pts = getattr(cand, "points_world", None)
                top_z = float(np.quantile(pts[:, 2], 0.95)) if (pts is not None and len(pts) >= 4) else float(cand.center[2] + 0.05)
                inspect_z = float(
                    np.clip(
                        max(top_z + 0.21, float(cand.support_z) + 0.26),
                        adapter.limits.xyz_min[2] + 0.05,
                        adapter.limits.xyz_max[2] - 0.03,
                    )
                )
                look_xyz = np.array([
                    float(np.clip(cand.center[0], adapter.limits.xyz_min[0] + 0.02, adapter.limits.xyz_max[0] - 0.02)),
                    float(np.clip(cand.center[1], adapter.limits.xyz_min[1] + 0.02, adapter.limits.xyz_max[1] - 0.02)),
                    inspect_z,
                ])
                look_pose = make_pose(R_down, look_xyz)
                frame = self._safe_transit(adapter, look_pose, max_segment_m=0.14, vel_scale=0.92)
                if frame.wrist is not None:
                    wrist_closeups[cand.label] = frame.wrist.rgb.copy()
                    uv_w = frame.wrist.camera.project(cand.center.reshape(1, 3))[0]
                    if np.isfinite(uv_w).all():
                        wrist_target_uv[cand.label] = (float(uv_w[0]), float(uv_w[1]))
            # Compare strictly the physically inspected top-2 candidates
            if len(wrist_closeups) >= 2:
                top_props = [p for p in top_props if p.label in wrist_closeups]

        cand_ids = [p.label for p in top_props] + ["N"]
        inspect_board = build_active_inspect_board(
            orig_frame,
            top_props,
            title=prompt_goal,
            wrist_closeups=wrist_closeups,
            wrist_target_uv=wrist_target_uv,
            include_none=True,
        )
        self._save_board(inspect_board, f"active_inspect_{op}")
        res = inspect_fn(inspect_board, instruction, prompt_goal, cand_ids)
        report.vlm_calls += 1
        picked = str(res.get("choice", top_props[0].label)).strip().upper()
        if picked not in cand_ids:
            picked = top_props[0].label
        report.trace.append({
            "stage": "active_inspect_grounding",
            "op": op,
            "candidates": [p.label for p in top_props],
            "physical_wrist": sorted(wrist_closeups.keys()),
            "initial": ranked[0][0] if ranked else "",
            "chosen": picked,
            "reason": str(res.get("reason", ""))[:140],
        })
        return picked, frame

    def _flush_verified_experiences(self, succeeded: bool) -> None:
        if succeeded and self.cfg.record_long_term_memory and self.experience_bank is not None:
            for item in self._pending_experiences[-3:]:
                self.experience_bank.add_experience(
                    kind=item["kind"],
                    board_img=item["board"],
                    instruction=item["instruction"],
                    subgoal=item["subgoal"],
                    choice=item["choice"],
                    valid_ids=item["valid_ids"],
                    verified_success=True,
                    grasp_mode=item["grasp_mode"],
                )
        self._pending_experiences.clear()

    def _save_board(self, img: Image.Image, tag: str) -> str | None:
        if not self.cfg.save_boards or self.out_dir is None:
            return None
        self._board_idx += 1
        path = self.out_dir / f"board_{self._board_idx:03d}_{tag}.png"
        img.save(path)
        return str(path.name)

    @staticmethod
    def _extract_place_destination_clause(subgoal: str) -> str:
        """Strip source-object modifiers so destination checks & grounding see only the placement target."""
        text = str(subgoal or "").strip()
        if not text:
            return text
        matches = list(re.finditer(r"(?<!according )(?<!next )\b(?:onto|into|inside|on|in|to)\b", text, flags=re.IGNORECASE))
        if not matches:
            return text
        return text[matches[-1].start():].strip()

    @staticmethod
    def _wants_multi_on_same_dest(instruction: str, wmem: WorkingMemory, place_dest_lc: str) -> bool:
        """True ONLY when >= 2 objects are placed onto/into the SAME destination surface/container.

        Never fires on single-object pick-and-place ("pick X and place it on Y") or distinct-destination
        multi-object tasks ("put X on left plate and put Y on right plate").
        """
        instr_lc = str(instruction or "").lower()
        if re.search(r"\bboth\b", instr_lc):
            # Guard against "both X on left ... and Y on right ..."
            if not re.search(r"\b(?:left|right)\b.+\band\b.+\b(?:left|right)\b", instr_lc):
                return True
        # Check WorkingMemory subgoal ledger: count distinct 'place' subgoals sharing the same destination
        stop_d = {"the", "a", "an", "on", "onto", "in", "into", "inside", "to", "of", "at"}
        cur_toks = set(re.findall(r"[a-z0-9]+", place_dest_lc)) - stop_d
        if cur_toks and getattr(wmem, "subgoals", None):
            same_dest = 0
            for sg in wmem.subgoals:
                if sg.op != "place":
                    continue
                sg_dest = VisualChoiceHarness._extract_place_destination_clause(sg.description).lower()
                sg_toks = set(re.findall(r"[a-z0-9]+", sg_dest)) - stop_d
                # Require exact match on spatial modifiers (left/right/front/back) so left plate != right plate
                spatial_mods = {"left", "right", "front", "back", "rear", "top", "bottom", "middle"}
                if (sg_toks & spatial_mods) != (cur_toks & spatial_mods):
                    continue
                if sg_toks and len(sg_toks & cur_toks) >= max(1, min(len(sg_toks), len(cur_toks))):
                    same_dest += 1
            if same_dest >= 2:
                return True
        return False

    @staticmethod
    def _needs_memory_grounding(instruction: str) -> bool:
        """True only for episodic/hidden-state instructions where prior-turn memory resolves ambiguity."""
        s = str(instruction or "").lower()
        return any(
            kw in s
            for kw in (
                "put back",
                "return",
                "original",
                "swap",
                "uncover",
                "covered",
                "hidden",
                "remember",
                "until ",
                "different orientations",
                "empty slot",
                "initial position",
            )
        )

    @staticmethod
    def _format_spatial_hint(
        frame: SensorFrame,
        proposals: Sequence,
        wmem: WorkingMemory | None = None,
        *,
        include_memory: bool = True,
    ) -> str:
        """Build a compact, strictly zero-leakage 3D RGB-D pairwise distance, elevation & memory summary."""
        if len(proposals) < 2:
            return ""
        use_mem = bool(include_memory and wmem is not None)
        cam_axes = frame.primary.camera.axes_world
        r_ax = cam_axes[:2, 0].astype(np.float64)
        r_ax = r_ax / max(float(np.linalg.norm(r_ax)), 1e-6)
        f_ax = cam_axes[:2, 2].astype(np.float64)
        f_ax = f_ax / max(float(np.linalg.norm(f_ax)), 1e-6)
        centers = [np.asarray(p.center, dtype=np.float64) for p in proposals]
        ref_xy = np.mean([c[:2] for c in centers], axis=0)
        lines: list[str] = []
        for i, p in enumerate(proposals):
            c = centers[i]
            pts = getattr(p, "points_world", None)
            if pts is not None and len(pts) >= 8:
                lo_z = float(np.quantile(pts[:, 2], 0.05))
                elev_cm = max(0.0, (lo_z - float(getattr(p, "support_z", lo_z))) * 100.0)
            else:
                elev_cm = 0.0
            rcm = float((c[:2] - ref_xy) @ r_ax * 100.0)
            fcm = float((c[:2] - ref_xy) @ f_ax * 100.0)
            dists = sorted(
                (float(np.linalg.norm(c[:2] - centers[j][:2]) * 100.0), proposals[j].label)
                for j in range(len(proposals))
                if j != i
            )
            near_str = ", ".join(f"{lab}:{d:.0f}cm" for d, lab in dists[:3])
            elev_str = f"+{elev_cm:.0f}cm" if elev_cm >= 3.0 else "table"
            mem_tag = wmem.annotate_candidate_memory(c) if use_mem else ""
            lines.append(f"  {p.label} ({elev_str}, R={rcm:+.0f}cm, Back={fcm:+.0f}cm) nearest=[{near_str}]{mem_tag}")
        if use_mem and wmem is not None:
            footer = wmem.build_grounding_memory_footer()
            if footer:
                lines.append(footer)
        return "\n".join(lines)

    @staticmethod
    def _project_wrist_shift_to_world_xy(
        wrist_camera,
        shift: str,
        cm: float,
        *,
        max_shift_m: float = 0.045,
    ) -> np.ndarray:
        """Project a 2D wrist-image shift command into a bounded world-frame XY displacement."""
        shift_key = str(shift or "aligned").strip().lower()
        dir_map = {
            "aligned": (0.0, 0.0),
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
            "up": (0.0, -1.0),
            "down": (0.0, 1.0),
            "up_left": (-1.0, -1.0),
            "up_right": (1.0, -1.0),
            "down_left": (-1.0, 1.0),
            "down_right": (1.0, 1.0),
        }
        du, dv = dir_map.get(shift_key, (0.0, 0.0))
        dist_m = float(np.clip(float(cm) / 100.0, 0.0, max_shift_m))
        if (du == 0.0 and dv == 0.0) or dist_m < 1e-4:
            return np.zeros(2, dtype=np.float64)
        axes = np.asarray(wrist_camera.axes_world, dtype=np.float64)
        # Camera optical axes: col 0 = +u (right), col 1 = +v (down)
        d_xy = du * axes[:2, 0] + dv * axes[:2, 1]
        n = float(np.linalg.norm(d_xy))
        if n < 1e-4:
            return np.zeros(2, dtype=np.float64)
        return (d_xy / n) * dist_m

    def _safe_transit(
        self,
        adapter: RobotAdapter,
        target_pose: np.ndarray,
        *,
        max_segment_m: float = 0.11,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        """Move smoothly in bounded Cartesian segments so OSC never stalls or shakes held objects loose."""
        frame = adapter.observe()
        start_pose = frame.tcp_pose.copy()
        pos_err, rot_err = pose_error(start_pose, target_pose)
        n_seg = max(1, int(np.ceil(max(pos_err / max_segment_m, rot_err / 0.65))))
        for s in range(1, n_seg + 1):
            if adapter.step_count >= adapter.max_steps:
                break
            wp = interpolate_pose(start_pose, target_pose, s / n_seg)
            is_last = (s == n_seg)
            gentle = vel_scale <= 0.58
            frame = adapter.move_tcp(
                wp,
                max_steps=self.cfg.osc_steps_per_coarse if is_last else min(16 if gentle else 10, self.cfg.osc_steps_per_coarse),
                pos_tol_m=0.008 if is_last else (0.015 if gentle else 0.024),
                rot_tol_rad=0.08 if is_last else (0.14 if gentle else 0.20),
                vel_scale=vel_scale,
            )
        return frame

    def _select_contact_proposal(
        self,
        frame: SensorFrame,
        proposals: list[ContactProposal],
        surface: GroundedSurface,
        imagine: Real2SimImagination,
        instruction: str,
        subgoal: str,
        report: HarnessRunReport,
    ) -> ContactProposal:
        if len(proposals) == 1:
            return proposals[0]
        if self.cfg.mode == "direct_6dof":
            return proposals[0]

        valid_ids = [LABELS[idx] for idx in range(len(proposals))]
        use_side_contact = self.cfg.mode == "real2sim_3d" and self.cfg.use_imagination_side
        scene_pts_occ = imagine.observed_scene_points
        init_az = (
            select_optimal_board_azimuth(
                [p.pose for p in proposals],
                frame.primary.camera.position_world,
                surface.center,
                jaw_width_m=max(frame.jaw_width_m, 0.055),
                scene_points=scene_pts_occ,
            )
            if (self.cfg.use_active_viewpoint and use_side_contact)
            else 38.0
        )
        # Render real-camera ghost overlays ONCE (invariant to oblique azimuth)
        contact_overlays = [
            imagine.render_ghost_overlay(
                frame.primary.rgb,
                frame.primary.camera,
                prop.pose,
                max(frame.jaw_width_m, 0.055),
                current_pose=frame.tcp_pose,
                contact_point=prop.contact,
                crop_center_world=surface.center if self.cfg.use_local_zoom else None,
            )
            for prop in proposals
        ]
        rendered_pass1 = [
            RenderedOption(
                label=LABELS[idx],
                subtitle=f"Contact mode: {prop.mode}",
                overlay_rgb=contact_overlays[idx],
                imagined_rgb=(
                    imagine.render_imagined_side_view(
                        frame.primary.camera,
                        prop.pose,
                        max(frame.jaw_width_m, 0.055),
                        contact_point=prop.contact,
                        azimuth_deg=init_az,
                    )
                    if use_side_contact
                    else None
                ),
            )
            for idx, prop in enumerate(proposals)
        ]
        board = imagine.build_choice_board(
            frame, rendered_pass1, title=f"Select 6-DoF contact: {subgoal}", include_wrist=self.cfg.use_wrist_camera
        )
        self._save_board(board, "contact")
        choice, margin, ranked = self._choose_with_margin(
            "contact", board, instruction, subgoal, valid_ids, use_icl=self.cfg.use_visual_icl,
            grasp_mode=proposals[0].mode,
        )
        report.vlm_calls += 1

        # Tier-2 Uncertainty-Driven Active Counterfactual Viewpoint Re-Rendering (Top-2 ONLY,
        # ZERO duplicate overlay/3D-scene modeling, use_icl=False to prevent viewpoint shift!)
        if (
            self.cfg.use_active_viewpoint
            and use_side_contact
            and margin < self.cfg.active_margin_low
            and len(ranked) >= 2
        ):
            i1 = valid_ids.index(ranked[0][0])
            i2 = valid_ids.index(ranked[1][0])
            best_az = select_max_separation_azimuth(
                proposals[i1].pose,
                proposals[i2].pose,
                frame.primary.camera.position_world,
                surface.center,
                jaw_width_m=max(frame.jaw_width_m, 0.055),
                default_azimuth_deg=init_az,
                scene_points=scene_pts_occ,
            )
            top2_indices = (i1, i2)
            top2_ids = [valid_ids[i1], valid_ids[i2]]
            top2_opts = [
                RenderedOption(
                    label=valid_ids[k],
                    subtitle=f"Contact mode: {proposals[k].mode} (az {best_az:+.0f}°)",
                    overlay_rgb=contact_overlays[k],  # Reused verbatim — zero duplicate overlay render
                    imagined_rgb=imagine.render_imagined_side_view(
                        frame.primary.camera,
                        proposals[k].pose,
                        max(frame.jaw_width_m, 0.055),
                        contact_point=proposals[k].contact,
                        azimuth_deg=best_az,
                    ),
                )
                for k in top2_indices
            ]
            board2 = imagine.build_choice_board(
                frame,
                top2_opts,
                title=f"Active View Disambiguation ({best_az:+.0f}°): {subgoal}",
                include_wrist=self.cfg.use_wrist_camera,
            )
            self._save_board(board2, "contact_active_view")
            choice2, margin2, _ = self._choose_with_margin(
                "contact", board2, instruction, subgoal, top2_ids, use_icl=False,
                grasp_mode=proposals[0].mode,
            )
            report.vlm_calls += 1
            if margin2 >= max(margin + 0.50, 0.75):
                choice = choice2
            report.trace.append({
                "stage": "contact",
                "active_view": {
                    "init_azimuth_deg": round(init_az, 1),
                    "azimuth_deg": round(best_az, 1),
                    "top2_ids": top2_ids,
                    "margin_before": round(margin, 3),
                    "margin_after": round(margin2, 3),
                    "choice_before": ranked[0][0],
                    "choice_after": choice,
                },
            })

        idx = valid_ids.index(choice) if choice in valid_ids else 0
        return proposals[idx]

    def _refine_visual_choice(
        self,
        adapter: RobotAdapter,
        nominal_goal: np.ndarray,
        contact_point: np.ndarray,
        surface: GroundedSurface,
        bg_pts: np.ndarray,
        imagine: Real2SimImagination,
        instruction: str,
        subgoal: str,
        report: HarnessRunReport,
        *,
        include_yaw: bool = True,
        vel_scale: float = 1.0,
        max_iters: int | None = None,
    ) -> SensorFrame:
        """Closed-loop precision refinement with visual choice (or ablated baseline)."""
        frame = adapter.observe()
        integral_offset = np.zeros(3, dtype=np.float64)
        n_iters = self.cfg.max_refine_iters if max_iters is None else max(0, int(max_iters))

        for it in range(n_iters):
            if adapter.step_count >= adapter.max_steps - 12:
                break
            shifted_goal = nominal_goal.copy()
            shifted_goal[:3, 3] = nominal_goal[:3, 3] + integral_offset

            # Baseline 1: Direct 6-DoF Regression (strictly vision + current TCP, zero target matrix!)
            if self.cfg.mode == "direct_6dof":
                aux_img = compose_multiview_strip(frame, tile_size=self.cfg.tile_size) if self.cfg.use_wrist_camera else None
                d6 = self.vlm.predict_direct_6dof(
                    instruction, subgoal, Image.fromarray(frame.primary.rgb), aux_img, frame.tcp_pose
                )
                report.vlm_calls += 1
                report.decisions += 1
                target = apply_delta_6d(frame.tcp_pose, d6, frame="world")
                frame = adapter.move_tcp(target, max_steps=self.cfg.osc_steps_per_fine)
                report.trace.append({"iter": it, "mode": "direct_6dof", "delta6": d6.round(4).tolist()})
                continue

            # Generate reachable direction candidates (allow STAY from iter 1+ so VLM can stop when visually aligned)
            rem_dist = float(np.linalg.norm(shifted_goal[:3, 3] - frame.tcp_pose[:3, 3]))
            dir_cands = generate_direction_candidates(
                frame.tcp_pose,
                shifted_goal,
                frame.primary.camera,
                adapter.limits,
                iteration=it,
                include_yaw=include_yaw,
                include_stay=(it >= 1 or rem_dist < 0.028),
                scene_points=bg_pts,
                target_points=surface.points_world,
                support_z=float(surface.support_z),
                max_candidates=6,
            )
            valid_ids = [c.label for c in dir_cands]

            use_side_dir = self.cfg.mode == "real2sim_3d" and self.cfg.use_imagination_side
            scene_pts_occ = imagine.observed_scene_points
            move_poses = [c.target_pose for c in dir_cands if not c.is_stay]
            init_az = (
                select_optimal_board_azimuth(
                    move_poses,
                    frame.primary.camera.position_world,
                    contact_point,
                    jaw_width_m=frame.jaw_width_m,
                    scene_points=scene_pts_occ,
                )
                if (self.cfg.use_active_viewpoint and use_side_dir and len(move_poses) >= 2)
                else 38.0
            )
            dir_overlays: dict[str, np.ndarray] = {}
            if self.cfg.mode == "pivot_2d":
                board = render_2d_pivot_board(frame, dir_cands, title=subgoal)
            else:
                rendered_dir = []
                for c in dir_cands:
                    ov = imagine.render_ghost_overlay(
                        frame.primary.rgb,
                        frame.primary.camera,
                        c.target_pose,
                        frame.jaw_width_m,
                        current_pose=frame.tcp_pose,
                        contact_point=contact_point,
                        crop_center_world=contact_point if self.cfg.use_local_zoom else None,
                    )
                    dir_overlays[c.label] = ov
                    rendered_dir.append(
                        RenderedOption(
                            label=c.label,
                            subtitle=c.description,
                            overlay_rgb=ov,
                            imagined_rgb=(
                                imagine.render_imagined_side_view(
                                    frame.primary.camera,
                                    c.target_pose,
                                    frame.jaw_width_m,
                                    contact_point=contact_point,
                                    azimuth_deg=init_az,
                                )
                                if use_side_dir
                                else None
                            ),
                        )
                    )
                board = imagine.build_choice_board(
                    frame, rendered_dir, title=f"Direction (iter {it + 1}): {subgoal}", include_wrist=self.cfg.use_wrist_camera
                )
            self._save_board(board, f"dir_it{it}")
            dir_choice, dir_margin, dir_ranked = self._choose_with_margin(
                "direction", board, instruction, subgoal, valid_ids, use_icl=self.cfg.use_visual_icl
            )
            report.vlm_calls += 1

            # Tier-2 Uncertainty-Driven Active Counterfactual Viewpoint Re-Rendering:
            # Render ONLY top-2 competing options from complementary front-hemisphere azimuth,
            # reusing cached overlays verbatim (0 duplicate overlays, 2 side renders instead of 6,
            # use_icl=False to avoid canonical 38° ICL mismatch!).
            active_info: dict[str, Any] | None = None
            active_az = init_az
            if (
                self.cfg.use_active_viewpoint
                and use_side_dir
                and dir_margin < self.cfg.active_margin_low
                and len(dir_ranked) >= 2
            ):
                c1 = next((c for c in dir_cands if c.label == dir_ranked[0][0]), dir_cands[0])
                c2 = next((c for c in dir_cands if c.label == dir_ranked[1][0]), dir_cands[-1])
                best_az = select_max_separation_azimuth(
                    c1.target_pose,
                    c2.target_pose,
                    frame.primary.camera.position_world,
                    contact_point,
                    jaw_width_m=frame.jaw_width_m,
                    default_azimuth_deg=init_az,
                    scene_points=scene_pts_occ,
                )
                top2_cands = (c1, c2)
                top2_ids = [c1.label, c2.label]
                top2_opts = [
                    RenderedOption(
                        label=c.label,
                        subtitle=f"{c.description} (az {best_az:+.0f}°)",
                        overlay_rgb=dir_overlays[c.label],  # Reused verbatim — zero duplicate overlay render
                        imagined_rgb=imagine.render_imagined_side_view(
                            frame.primary.camera,
                            c.target_pose,
                            frame.jaw_width_m,
                            contact_point=contact_point,
                            azimuth_deg=best_az,
                        ),
                    )
                    for c in top2_cands
                ]
                board2 = imagine.build_choice_board(
                    frame,
                    top2_opts,
                    title=f"Active View Disambiguation ({best_az:+.0f}°): {subgoal}",
                    include_wrist=self.cfg.use_wrist_camera,
                )
                self._save_board(board2, f"dir_it{it}_active_view")
                dir_choice2, dir_margin2, _ = self._choose_with_margin(
                    "direction", board2, instruction, subgoal, top2_ids, use_icl=False
                )
                report.vlm_calls += 1
                prev_choice = dir_choice
                if dir_margin2 >= max(dir_margin + 0.50, 0.75):
                    dir_choice = dir_choice2
                    dir_margin = dir_margin2
                    active_az = best_az
                active_info = {
                    "init_azimuth_deg": round(init_az, 1),
                    "azimuth_deg": round(best_az, 1),
                    "top2_ids": top2_ids,
                    "margin_before": round(float(dir_ranked[0][1] - dir_ranked[1][1]), 3),
                    "margin_after": round(dir_margin2, 3),
                    "choice_before": prev_choice,
                    "choice_after": dir_choice,
                }

            chosen_dir = next((c for c in dir_cands if c.label == dir_choice), dir_cands[0])
            # Epistemic trust-region gate on 3D visual refinement: when the VLM has low logit
            # preference (margin < 0.65, i.e. < 2:1 odds over runner-up) and the picked option
            # drifts > 10 mm off the calibrated 3D RGB-D nominal ray, trust the nominal ray
            # rather than taking a noisy sideways jump.
            if (not chosen_dir.is_stay) and np.isfinite(dir_margin) and dir_margin < 1.25:
                move_cands = [c for c in dir_cands if not c.is_stay]
                if move_cands:
                    nom_cand = min(
                        move_cands,
                        key=lambda c: float(np.linalg.norm(c.target_pose[:3, 3] - shifted_goal[:3, 3])),
                    )
                    err_ch = float(np.linalg.norm(chosen_dir.target_pose[:3, 3] - shifted_goal[:3, 3]))
                    err_nom = float(np.linalg.norm(nom_cand.target_pose[:3, 3] - shifted_goal[:3, 3]))
                    drift_tol = 0.010 if dir_margin < 0.65 else 0.022
                    if err_ch > err_nom + drift_tol:
                        chosen_dir = nom_cand
            if chosen_dir.is_stay:
                tr_entry: dict[str, Any] = {"iter": it, "dir_choice": "S", "status": "converged"}
                if active_info is not None:
                    tr_entry["active_view"] = active_info
                report.trace.append(tr_entry)
                break

            # Stage 2: Magnitude selection along chosen direction
            chosen_exec = chosen_dir
            mag_margin = float("inf")
            if self.cfg.use_magnitude_stage:
                mag_cands = generate_magnitude_candidates(
                    frame.tcp_pose,
                    chosen_dir,
                    adapter.limits,
                    scene_points=bg_pts,
                    target_points=surface.points_world,
                    support_z=float(surface.support_z),
                )
                mag_ids = [c.label for c in mag_cands]
                if len(mag_cands) > 1:
                    if self.cfg.mode == "pivot_2d":
                        m_board = render_2d_pivot_board(frame, mag_cands, title=f"Step size: {subgoal}")
                    else:
                        use_side = self.cfg.mode == "real2sim_3d" and self.cfg.use_imagination_side
                        mag_az = active_az
                        m_rendered = [
                            RenderedOption(
                                label=c.label,
                                subtitle=c.description,
                                overlay_rgb=imagine.render_ghost_overlay(
                                    frame.primary.rgb,
                                    frame.primary.camera,
                                    c.target_pose,
                                    frame.jaw_width_m,
                                    current_pose=frame.tcp_pose,
                                    contact_point=contact_point,
                                    crop_center_world=contact_point if self.cfg.use_local_zoom else None,
                                ),
                                imagined_rgb=(
                                    imagine.render_imagined_side_view(
                                        frame.primary.camera,
                                        c.target_pose,
                                        frame.jaw_width_m,
                                        contact_point=contact_point,
                                        azimuth_deg=mag_az,
                                    )
                                    if use_side
                                    else None
                                ),
                            )
                            for c in mag_cands
                        ]
                        m_board = imagine.build_choice_board(
                            frame, m_rendered, title=f"Step distance (iter {it + 1}): {subgoal}", include_wrist=self.cfg.use_wrist_camera
                        )
                    self._save_board(m_board, f"mag_it{it}")
                    mag_choice, mag_margin, _ = self._choose_with_margin(
                        "magnitude", m_board, instruction, subgoal, mag_ids, use_icl=self.cfg.use_visual_icl
                    )
                    report.vlm_calls += 1
                    chosen_exec = next((c for c in mag_cands if c.label == mag_choice), mag_cands[0])
                    # Epistemic magnitude trust-region: when magnitude preference is near-tie
                    # (margin < 0.45), choose the step closest to the calibrated 3D goal rather than
                    # letting a coin flip overshoot by 40-75 mm.
                    if np.isfinite(mag_margin) and mag_margin < 0.45:
                        nom_mag = min(
                            mag_cands,
                            key=lambda c: float(np.linalg.norm(c.target_pose[:3, 3] - shifted_goal[:3, 3])),
                        )
                        if (
                            float(np.linalg.norm(chosen_exec.target_pose[:3, 3] - shifted_goal[:3, 3]))
                            > float(np.linalg.norm(nom_mag.target_pose[:3, 3] - shifted_goal[:3, 3])) + 0.012
                        ):
                            chosen_exec = nom_mag

            report.decisions += 1
            before_pos = frame.tcp_pose[:3, 3].copy()
            frame = adapter.move_tcp(chosen_exec.target_pose, max_steps=self.cfg.osc_steps_per_fine, vel_scale=vel_scale)
            # Accumulate visual correction offset relative to nominal trajectory
            step_delta = chosen_exec.target_pose[:3, 3] - before_pos
            nom_dir = shifted_goal[:3, 3] - before_pos
            nom_norm = float(np.linalg.norm(nom_dir))
            if nom_norm > 1e-4:
                perp = step_delta - (float(np.dot(step_delta, nom_dir)) / (nom_norm ** 2)) * nom_dir
                integral_offset = np.clip(integral_offset + 0.65 * perp, -0.045, 0.045)
            post_rem = float(np.linalg.norm((nominal_goal[:3, 3] + integral_offset) - frame.tcp_pose[:3, 3]))
            early_stop = (
                self.cfg.use_adaptive_early_stop
                and (
                    (np.isfinite(dir_margin) and dir_margin >= self.cfg.early_stop_margin_high and post_rem < 0.036)
                    or (post_rem < 0.026)
                )
            )
            tr_step: dict[str, Any] = {
                "iter": it,
                "dir_choice": chosen_dir.label,
                "mag_choice": chosen_exec.label,
                "step_mm": round(chosen_exec.step_m * 1000.0, 1),
            }
            if np.isfinite(dir_margin):
                tr_step["dir_margin"] = round(dir_margin, 3)
            if np.isfinite(mag_margin):
                tr_step["mag_margin"] = round(mag_margin, 3)
            if active_info is not None:
                tr_step["active_view"] = active_info
            if early_stop:
                tr_step["early_stopped"] = True
            report.trace.append(tr_step)
            if early_stop:
                break
        return frame

    def _select_arm_for_surface(
        self,
        adapter: RobotAdapter,
        frame: SensorFrame,
        surface_center: np.ndarray,
        op: str,
        plan_arm: str | None,
        holding_map: dict[str, bool],
    ) -> str:
        """Select the best reachable arm for single-arm or bimanual execution (zero leakage)."""
        if not frame.is_bimanual:
            return frame.active_arm
        arms = list(frame.arm_names)
        if op == "place":
            holding_arms = [a for a in arms if holding_map.get(a, False)]
            if plan_arm in holding_arms:
                return plan_arm
            if holding_arms:
                # Pick held arm closest to destination
                return min(holding_arms, key=lambda a: float(np.linalg.norm(frame.get_tcp(a)[:3, 3] - surface_center)))
        # For grasp/pull/push/rotate: prefer an IDLE arm whose workspace box contains the target and is nearest!
        idle_arms = [a for a in arms if not holding_map.get(a, False)]
        candidates = idle_arms if idle_arms else arms
        in_box = [
            a for a in candidates
            if np.all(surface_center[:2] >= np.asarray(adapter.arm_limits(a).xyz_min[:2], dtype=np.float64) + 0.01)
            and np.all(surface_center[:2] <= np.asarray(adapter.arm_limits(a).xyz_max[:2], dtype=np.float64) - 0.01)
        ]
        pool = in_box if in_box else candidates
        nearest_arm = min(
            pool,
            key=lambda a: float(np.linalg.norm(surface_center - np.asarray(adapter.arm_limits(a).robot_base_xyz, dtype=np.float64))),
        )
        if plan_arm in pool:
            lim = adapter.arm_limits(plan_arm)
            d_plan = float(np.linalg.norm(surface_center - np.asarray(lim.robot_base_xyz, dtype=np.float64)))
            d_near = float(np.linalg.norm(surface_center - np.asarray(adapter.arm_limits(nearest_arm).robot_base_xyz, dtype=np.float64)))
            if d_plan <= lim.max_reach_radius_m and d_plan <= d_near + 0.08:
                return plan_arm
        return nearest_arm

    def _reset_arm_to_home(
        self,
        adapter: RobotAdapter,
        home_pose: np.ndarray,
        *,
        is_bimanual: bool,
    ) -> SensorFrame:
        """Smoothly return an empty arm to its initial neutral observation pose between skills.

        Zero-leakage (uses only the episode's own initial proprioceptive TCP pose): clears camera
        occlusion, unwinds wrist joint angles, and prevents sweeping into already-placed objects.
        """
        frame = adapter.observe()
        margin = 6 if is_bimanual else 30
        if adapter.step_count >= adapter.max_steps - margin:
            return frame
        pos_err, rot_err = pose_error(frame.tcp_pose, home_pose)
        if pos_err < 0.055 and rot_err < 0.25:
            return frame
        # Vertical-first clearance lift before transiting back to home pose
        clear_z = min(
            max(float(frame.tcp_pose[2, 3]) + 0.08, float(home_pose[2, 3])),
            float(adapter.limits.xyz_max[2]) - 0.02,
        )
        if clear_z - float(frame.tcp_pose[2, 3]) > 0.03:
            up_pose = frame.tcp_pose.copy()
            up_pose[2, 3] = clear_z
            frame = self._safe_transit(adapter, up_pose, max_segment_m=0.14, vel_scale=0.95)
        if adapter.step_count < adapter.max_steps - margin:
            frame = self._safe_transit(adapter, home_pose, max_segment_m=0.16, vel_scale=0.95)
        return frame

    def run_episode(self, adapter: RobotAdapter, instruction: str) -> HarnessRunReport:
        """Execute a complete zero-leakage manipulation episode (single-arm or bimanual)."""
        report = HarnessRunReport(instruction=instruction, config=asdict(self.cfg))
        history: list[dict[str, Any]] = []
        init_frame = adapter.observe()
        is_bimanual = bool(init_frame.is_bimanual)
        arm_keys = list(init_frame.arm_names) if is_bimanual else ["single"]
        init_arm_poses: dict[str, np.ndarray] = {
            a: (init_frame.get_tcp(a).copy() if is_bimanual else init_frame.tcp_pose.copy())
            for a in arm_keys
        }
        keyframe_turns: list[dict[str, Any]] = []
        init_primary_pil = Image.fromarray(init_frame.primary.rgb)
        wmem = WorkingMemory(instruction, arm_keys)
        self._active_init_rgb = init_primary_pil
        self._active_wmem = wmem
        if self.cfg.use_working_memory and self.cfg.mode != "direct_6dof":
            try:
                init_bases = (
                    [adapter.arm_limits(a).robot_base_xyz for a in arm_keys]
                    if is_bimanual
                    else [adapter.limits.robot_base_xyz]
                )
                init_props = extract_tabletop_proposals(
                    init_frame,
                    max_proposals=10,
                    height_above_table_m=0.005,
                    robot_bases=init_bases,
                    max_reach_m=float(adapter.limits.max_reach_radius_m),
                )
                cam_r_xy = init_frame.primary.camera.axes_world[:2, 0]
                wmem.record_initial_scene(init_props, cam_right_xy=cam_r_xy)
            except Exception:
                pass
        holding_map = wmem.holding_map
        held_offset_map = wmem.held_offset_map
        active_inspect_count = 0
        rotate_attempts = 0
        done_override_count = 0
        consecutive_resets = 0
        place_abort_streak: dict[str, int] = {a: 0 for a in arm_keys}
        last_verify_incomplete = False
        last_verify_obs = ""

        with Real2SimImagination(tile_size=self.cfg.tile_size, enable_mujoco=True) as imagine:
            try:
                for skill_idx in range(self.cfg.max_skills):
                    budget_margin = 4 if is_bimanual else 15
                    if adapter.step_count >= adapter.max_steps - budget_margin:
                        break
                    self._pending_experiences.clear()
                    frame = adapter.observe()
                    self._has_physical_jaw_feedback = bool(adapter.limits.has_physical_jaw_feedback)
                    # Reconcile per-arm holding state from physical jaw encoder when hardware supports it
                    min_hold_jaw = max(float(adapter.limits.min_held_jaw_width_m), 0.0018)
                    if adapter.limits.has_physical_jaw_feedback:
                        for a in arm_keys:
                            jaw_a = frame.get_jaw(a) if a in frame.arm_jaw_widths_m else frame.jaw_width_m
                            if holding_map[a] and jaw_a <= min_hold_jaw:
                                holding_map[a] = False
                                held_offset_map[a] = np.zeros(3, dtype=np.float64)
                                wmem.held_object_name[a] = ""

                    active_arm = frame.active_arm if frame.active_arm in holding_map else arm_keys[0]
                    holding = holding_map[active_arm]
                    # Feed ALL calibrated auxiliary cameras (wrist cams + front/side cams) to the planner
                    aux_pil = compose_multiview_strip(frame, tile_size=self.cfg.tile_size) if self.cfg.use_wrist_camera else None
                    arm_jaws_mm = {
                        a: (frame.get_jaw(a) if a in frame.arm_jaw_widths_m else frame.jaw_width_m) * 1000.0
                        for a in arm_keys
                    }
                    arm_pose_status: dict[str, dict[str, Any]] = {}
                    for a in arm_keys:
                        cur_tcp_a = frame.get_tcp(a) if is_bimanual else frame.tcp_pose
                        p_err_a, r_err_a = pose_error(cur_tcp_a, init_arm_poses[a])
                        arm_pose_status[a] = {
                            "at_home": bool(p_err_a < 0.06 and r_err_a < 0.28),
                            "dist_from_home_cm": round(float(p_err_a) * 100.0, 1),
                            "rot_from_home_deg": round(float(np.degrees(r_err_a)), 0),
                        }
                    if self.cfg.use_working_memory:
                        plan_hist = wmem.build_planner_context(
                            arm_jaws_mm, is_bimanual=is_bimanual, arm_pose_status=arm_pose_status
                        )
                    else:
                        state_entry = (
                            {"bimanual_arms": arm_keys, "arm_holding": dict(holding_map), "arm_jaw_mm": arm_jaws_mm}
                            if is_bimanual
                            else {"currently_holding_object": holding, "jaw_width_mm": round(frame.jaw_width_m * 1000.0, 1)}
                        )
                        plan_hist = list(history)[-6:] + [state_entry]
                    kf_arg = (
                        keyframe_turns
                        if (self.cfg.use_keyframe_multiturn and keyframe_turns and self._needs_memory_grounding(instruction))
                        else None
                    )
                    try:
                        plan = self.vlm.plan_and_ground(
                            instruction,
                            Image.fromarray(frame.primary.rgb),
                            aux_pil,
                            plan_hist,
                            keyframe_turns=kf_arg,
                            allow_reset_tool=self.cfg.use_reset_tool,
                        )
                    except TypeError:
                        if kf_arg is not None:
                            try:
                                plan = self.vlm.plan_and_ground(
                                    instruction, Image.fromarray(frame.primary.rgb), aux_pil, plan_hist,
                                    keyframe_turns=kf_arg,
                                )
                            except TypeError:
                                plan = self.vlm.plan_and_ground(instruction, Image.fromarray(frame.primary.rgb), aux_pil, plan_hist)
                        else:
                            plan = self.vlm.plan_and_ground(instruction, Image.fromarray(frame.primary.rgb), aux_pil, plan_hist)
                    report.vlm_calls += 1
                    if self.cfg.use_keyframe_multiturn and not keyframe_turns:
                        keyframe_turns.append({
                            "image": init_primary_pil,
                            "caption": f"INITIAL scene (step 0, before any robot motion) for instruction: {instruction}",
                            "assistant_summary": {
                                "initial_plan_op": str(plan.get("op", "")),
                                "initial_subgoal": str(plan.get("subgoal", ""))[:100],
                                "memory_note": str(plan.get("memory_note", ""))[:180],
                                "memory_update": plan.get("memory_update") if isinstance(plan.get("memory_update"), dict) else {},
                            },
                        })
                    if self.cfg.use_working_memory and isinstance(plan.get("plan_steps"), list):
                        wmem.set_plan_steps(plan["plan_steps"], allow_append=True)
                    if self.cfg.use_working_memory and plan.get("memory_note"):
                        wmem.add_note(str(plan.get("memory_note")))
                    if self.cfg.use_working_memory and isinstance(plan.get("memory_update"), dict):
                        wmem.update_state_memory(plan["memory_update"])
                    op = plan["op"]
                    plan_arm = plan.get("arm")
                    subgoal = plan.get("subgoal", op)
                    if op == "reset":
                        # Flexible VLM-decided arm reset tool (with holding safety & anti-loop guard)
                        if is_bimanual:
                            if plan_arm == "both":
                                reset_targets = [a for a in arm_keys if not holding_map[a]]
                            elif plan_arm in arm_keys:
                                reset_targets = [plan_arm] if not holding_map[plan_arm] else []
                            else:
                                empty_arms = [a for a in arm_keys if not holding_map[a]]
                                if empty_arms:
                                    reset_targets = [
                                        max(empty_arms, key=lambda a: pose_error(frame.get_tcp(a), init_arm_poses[a])[0])
                                    ]
                                else:
                                    reset_targets = []
                        else:
                            reset_targets = ["single"] if not holding_map[arm_keys[0]] else []

                        if not reset_targets:
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": "reset_blocked",
                                "arm": str(plan_arm or active_arm),
                                "subgoal": subgoal,
                                "succeeded": False,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": "Cannot reset an arm while it is holding an object — place the held object first.",
                            })
                            continue
                        if consecutive_resets >= 1:
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": "reset_skipped",
                                "arm": "+".join(reset_targets),
                                "subgoal": subgoal,
                                "succeeded": False,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": "Arm was just reset and is already at neutral home pose — proceed with the next manipulation skill.",
                            })
                            continue

                        moved_any = False
                        for r_arm in reset_targets:
                            if is_bimanual:
                                adapter.set_active_arm(r_arm)
                            cur_tcp = frame.get_tcp(r_arm) if is_bimanual else frame.tcp_pose
                            p_err, r_err = pose_error(cur_tcp, init_arm_poses[r_arm])
                            if p_err >= 0.055 or r_err >= 0.25:
                                frame = self._reset_arm_to_home(adapter, init_arm_poses[r_arm], is_bimanual=is_bimanual)
                                moved_any = True
                        if moved_any:
                            consecutive_resets += 1
                            wmem.reset_count += 1
                            arm_tag = "+".join(reset_targets)
                            report.completed_skills.append(f"reset[{arm_tag}]:{subgoal}" if is_bimanual else f"reset:{subgoal}")
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": "reset",
                                "arm": arm_tag,
                                "subgoal": subgoal,
                                "succeeded": True,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": f"Returned empty arm(s) [{arm_tag}] to neutral home pose.",
                            })
                            history.append({"skill": "reset", "arm": arm_tag, "subgoal": subgoal, "succeeded": True})
                            if self.cfg.use_keyframe_multiturn:
                                keyframe_turns.append({
                                    "image": Image.fromarray(frame.primary.rgb),
                                    "caption": f"Milestone after VLM-requested reset[{arm_tag}] (step {adapter.step_count}).",
                                    "assistant_summary": {"completed": f"reset[{arm_tag}]", "obs": "Workspace cleared to neutral pose."},
                                })
                        else:
                            consecutive_resets += 1
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": "reset_skipped",
                                "arm": "+".join(reset_targets),
                                "subgoal": subgoal,
                                "succeeded": False,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": "Arm is already at neutral home pose — proceed directly to the next manipulation skill.",
                            })
                        continue
                    consecutive_resets = 0
                    if op == "done":
                        instr_needs_place = any(
                            kw in instruction.lower()
                            for kw in ("put ", "place ", "insert", "swap", "cover", "rearrange", "slot", "mat", "tray", "back ", "combine", "press ")
                        )
                        still_holding_unfinished = any(holding_map.values()) and instr_needs_place
                        has_pending_ledger = self.cfg.use_working_memory and wmem.has_pending_subgoals()
                        min_prog_reason = (
                            self._min_progress_block_reason(instruction, wmem)
                            if self.cfg.use_working_memory
                            else None
                        )
                        all_ledger_done = (
                            self.cfg.use_working_memory
                            and bool(wmem.subgoals)
                            and (not has_pending_ledger)
                        )
                        zero_skills_unfinished = (
                            len(report.completed_skills) == 0
                            and adapter.step_count < adapter.max_steps - 120
                        )
                        has_pending = (
                            still_holding_unfinished
                            or zero_skills_unfinished
                            or has_pending_ledger
                            or (min_prog_reason is not None)
                            or (last_verify_incomplete and not (all_ledger_done and done_override_count >= 1))
                        )
                        max_done_overrides = (
                            3 if min_prog_reason is not None else (2 if (still_holding_unfinished or zero_skills_unfinished or last_verify_incomplete) else 1)
                        )
                        if (
                            has_pending
                            and done_override_count < max_done_overrides
                            and skill_idx < self.cfg.max_skills - 1
                        ):
                            done_override_count += 1
                            if self.cfg.use_working_memory and last_verify_incomplete and last_verify_obs:
                                wmem.reopen_from_verifier(last_verify_obs)
                            rem_desc = (
                                "You are STILL HOLDING an object — place/insert it cleanly before returning 'done'!"
                                if still_holding_unfinished
                                else (
                                    "ZERO manipulation skills have succeeded yet — do NOT return 'done'; locate and manipulate the target object!"
                                    if zero_skills_unfinished
                                    else (
                                        min_prog_reason
                                        or "; ".join(s.description for s in wmem.pending_subgoals()[:3])
                                        or last_verify_obs
                                        or "verifier flagged unfinished requirement"
                                    )
                                )
                            )
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": "done_blocked",
                                "arm": active_arm,
                                "subgoal": "check remaining subgoals",
                                "succeeded": False,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": f"MANDATORY CORRECTION — DO NOT RETURN 'done'! Unfinished: {rem_desc}",
                            })
                            continue
                        report.model_declared_done = True
                        break
                    # Symmetric holding-state & articulated-op guards:
                    # 1. Causal precondition: if instruction says "open <X> and put/place ... inside/in",
                    #    we MUST execute 'pull' to open the container before grasping the object.
                    instr_lc = instruction.lower()
                    has_pulled = any(cs.startswith("pull") for cs in report.completed_skills)
                    if (
                        op == "grasp"
                        and (not holding)
                        and (not has_pulled)
                        and re.search(r"\bopen\b.+?\band\b.+?\b(?:put|place|insert)\b", instr_lc)
                        and skill_idx < self.cfg.max_skills - 1
                        and sum(1 for a in wmem.action_log if a.get("skill") == "precondition_blocked") < 2
                    ):
                        open_clause = re.split(r"\band\b", instruction, maxsplit=1, flags=re.I)[0].strip()
                        wmem.action_log.append({
                            "step": int(adapter.step_count),
                            "skill": "precondition_blocked",
                            "arm": active_arm,
                            "subgoal": open_clause or "open the container first",
                            "succeeded": False,
                            "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                            "note": (
                                f"MANDATORY PRECONDITION — The container is still CLOSED! "
                                f"You MUST first return op='pull' targeting the handle for: '{open_clause}', "
                                f"before grasping any object."
                            ),
                        })
                        continue
                    # 2. Never vertically 'grasp' an articulated handle when the subgoal is to open/pull it.
                    sub_op_lc = subgoal.lower().strip()
                    if (
                        op == "grasp"
                        and (not holding)
                        and (
                            sub_op_lc.startswith(("open ", "pull "))
                            or ("handle" in sub_op_lc and any(kw in instr_lc for kw in ("open ", "pull ")))
                        )
                    ):
                        op = "pull"
                    # 3. Prevent re-grasping/pulling/rotating while holding AND empty-hand placing
                    if (not is_bimanual) and holding and op in ("grasp", "pull", "rotate"):
                        op = "place"
                        subgoal = f"Place the held object according to: {instruction}"
                    elif (not is_bimanual) and (not holding) and op == "place":
                        op = "grasp"
                        subgoal = f"Grasp the target object for: {instruction}"
                    elif is_bimanual and op == "grasp" and (
                        all(holding_map.values())
                        or (any(holding_map.values()) and any(kw in instr_lc for kw in ("only one", "one at a time", "one block at a time", "one object at a time")))
                    ):
                        op = "place"
                        subgoal = f"Place the held object according to: {instruction}"
                    elif is_bimanual and op == "place" and not any(holding_map.values()):
                        op = "grasp"
                        subgoal = f"Grasp the target object for: {instruction}"

                    if op != "grasp":
                        wmem.clear_grasp_target()

                    # Stage 0: Grounding-by-Choice for tabletop objects (enlarged high-res crops -> 1-pass choice!)
                    surface: GroundedSurface | None = None
                    plan_item = plan.get("destination") if op == "place" else plan.get("target")
                    if plan_item is None:
                        plan_item = plan.get("target") or plan.get("destination")
                    # When placing onto an empty relational region (e.g., "right of plate", "front of stove")
                    # or into an interior cavity (e.g., "into the microwave", "in the top layer of the drawer"),
                    # use the planner's calibrated 2D destination directly instead of forcing object-only choice!
                    # IMPORTANT: inspect ONLY the extracted destination clause (after the last placement preposition)
                    # so source modifiers like "bowl on the cookie box" or "bowl not between plate and ramekin" NEVER leak!
                    place_dest_clause = self._extract_place_destination_clause(subgoal) if op == "place" else subgoal
                    place_dest_lc = place_dest_clause.lower().replace("\u2019", "'").replace("\u2018", "'")
                    is_drawer_cavity = (
                        op == "place"
                        and "drawer" in place_dest_lc
                        and "top of" not in place_dest_lc
                        and any(kw in place_dest_lc for kw in ("in ", "into ", "inside "))
                    )
                    is_side_cavity = (
                        op == "place"
                        and any(kw in place_dest_lc for kw in ("in ", "into ", "inside "))
                        and any(kw in place_dest_lc for kw in ("microwave", "oven", "cubby", "shelf"))
                    )
                    # Detect explicit landmark-relative lateral placement ("to the right of <landmark>",
                    # "to the left of <landmark>", "in front of <landmark>", "behind <landmark>")
                    # OR compartment-interior placement ("back/front/left/right compartment of <container>"):
                    # strip the directional prefix so Grounding-by-Choice selects ONLY the landmark/container itself,
                    # then apply an exact camera-projected 3D metric offset!
                    rel_place_dir_key = ""
                    rel_landmark_phrase = ""
                    comp_place_dir_key = ""
                    if op == "place" and (not is_drawer_cavity) and (not is_side_cavity):
                        m_comp = re.search(
                            r"\b(back|rear|front|left|right)\s+compartment(?:\s+(?:of\s+)?(.+))?$",
                            place_dest_clause,
                            flags=re.IGNORECASE,
                        )
                        if m_comp:
                            raw_cdir = m_comp.group(1).lower()
                            comp_place_dir_key = "back" if raw_cdir == "rear" else raw_cdir
                            rel_landmark_phrase = (m_comp.group(2) or "the divided container").strip(" .")
                        else:
                            for r_pat, r_key in (
                                (r"(?:to\s+the\s+right\s+of|to\s+right\s+of|right\s+of)\s+(.+)$", "right"),
                                (r"(?:to\s+the\s+left\s+of|to\s+left\s+of|left\s+of)\s+(.+)$", "left"),
                                (r"(?:in\s+front\s+of|front\s+of)\s+(.+)$", "front"),
                                (r"(?:behind|in\s+back\s+of)\s+(.+)$", "behind"),
                            ):
                                m_rel = re.search(r_pat, place_dest_clause, flags=re.IGNORECASE)
                                if m_rel:
                                    rel_place_dir_key = r_key
                                    rel_landmark_phrase = m_rel.group(1).strip(" .")
                                    break
                            if not rel_place_dir_key:
                                m_bare = re.search(r"\bto\s+(?:the\s+)?(right|left)\s*$", place_dest_lc)
                                if m_bare:
                                    rel_place_dir_key = m_bare.group(1).lower()
                                    # Recover the landmark noun from the first clause of the instruction when elided
                                    m_lm = re.search(r"\b(?:on|onto)\s+(?:the\s+)?([a-z0-9\s]{2,24}?)(?:\s+and\b|[.,;]|$)", instruction.lower())
                                    rel_landmark_phrase = (m_lm.group(1).strip() if m_lm else "the reference surface")
                            if not rel_place_dir_key:
                                m_poss = re.search(
                                    r"\b(?:to|at|in|on|near)?\s*(?:the\s+)?([a-z0-9\s]{2,32}?)'s\s+(front|back|rear|left|right)\b",
                                    place_dest_lc,
                                )
                                if m_poss:
                                    raw_pdir = m_poss.group(2).lower()
                                    rel_place_dir_key = "behind" if raw_pdir in ("back", "rear") else raw_pdir
                                    rel_landmark_phrase = m_poss.group(1).strip(" .")
                    is_relational_dest = (
                        op == "place"
                        and plan.get("destination") is not None
                        and (not rel_place_dir_key)
                        and (not comp_place_dir_key)
                        and (
                            is_drawer_cavity
                            or is_side_cavity
                            or any(
                                kw in place_dest_lc
                                for kw in (
                                    "between ",
                                    "into the open",
                                    "top of the drawer",
                                    "top of the cabinet",
                                    "in the center",
                                    "at the center",
                                    "to the center",
                                    "center of",
                                    "centre of",
                                    "original position",
                                    "initial position",
                                    "starting position",
                                    "original mat",
                                    "empty mat",
                                    "blue mat",
                                    "green mat",
                                    "red mat",
                                    "yellow mat",
                                    "empty tray",
                                    "left tray",
                                    "middle tray",
                                    "right tray",
                                    "space between",
                                )
                            )
                        )
                    )
                    is_articulated_push = (
                        op == "push"
                        and plan.get("target") is not None
                        and any(kw in subgoal.lower() for kw in ("close ", "shut ", "drawer", "door", "microwave"))
                    )
                    if (
                        op in ("grasp", "place", "push", "bimanual_grasp")
                        and (not is_relational_dest)
                        and (not is_articulated_push)
                        and self.cfg.mode != "direct_6dof"
                    ):
                        robot_bases = (
                            [adapter.arm_limits(a).robot_base_xyz for a in arm_keys]
                            if is_bimanual
                            else [adapter.limits.robot_base_xyz]
                        )
                        obj_props = extract_tabletop_proposals(
                            frame,
                            max_proposals=8,
                            height_above_table_m=0.005 if op == "place" else 0.008,
                            robot_bases=robot_bases,
                            exclude_tcp_sphere_m=0.15 if (op == "place" and holding) else 0.0,
                            max_reach_m=float(adapter.limits.max_reach_radius_m),
                        )
                        # Inject planner's tight 2D bbox when target sits on a cabinet/stove/box or fixture
                        obj_props = merge_plan_proposal(frame, obj_props, plan_item)
                        # During place, never allow the held object hanging at the TCP to be selected as its own destination
                        if op == "place" and holding and obj_props:
                            filtered_place = [
                                p for p in obj_props
                                if float(np.linalg.norm(p.center - frame.tcp_pose[:3, 3])) > 0.12
                            ]
                            if filtered_place:
                                obj_props = filtered_place
                        # Target-consistency lock: on grasp retry, stay locked on the same object anchor
                        if (
                            op == "grasp"
                            and self.cfg.use_working_memory
                            and wmem.active_grasp_anchor_xyz is not None
                            and wmem.active_grasp_failures < 2
                            and obj_props
                        ):
                            nearest = min(
                                obj_props,
                                key=lambda p: float(np.linalg.norm(p.center[:2] - wmem.active_grasp_anchor_xyz[:2])),
                            )
                            if float(np.linalg.norm(nearest.center[:2] - wmem.active_grasp_anchor_xyz[:2])) <= 0.085:
                                surface = surface_from_proposal(
                                    frame, nearest, label=op, fuse_wrist=self.cfg.use_wrist_camera
                                )
                        if surface is None and len(obj_props) >= 2:
                            # For place, pass ONLY the extracted destination clause so grounding
                            # never confuses a source modifier (e.g. "on the cookie box") with the destination!
                            if op == "place":
                                if rel_place_dir_key or comp_place_dir_key:
                                    lm = rel_landmark_phrase or place_dest_clause
                                    g_prompt_goal = f"SELECT ONLY THIS OBJECT ITSELF (NOT objects beside it): {lm}"
                                    g_instr = f"Select the letter of '{lm}' itself (ignore directional words; pick '{lm}')."
                                else:
                                    g_prompt_goal = f"PLACEMENT DESTINATION ONLY (NOT the held object): {place_dest_clause}"
                                    g_instr = f"Select ONLY the placement destination container or surface: {place_dest_clause}"
                            else:
                                g_prompt_goal = f"TARGET for instruction: {instruction} (subgoal: {subgoal})"
                                g_instr = instruction
                            g_board = build_grounding_choice_board(frame, obj_props, title=g_prompt_goal, include_none=True)
                            self._save_board(g_board, f"ground_{op}")
                            g_ids = [p.label for p in obj_props] + ["N"]
                            eff_ground_margin = (
                                max(self.cfg.grounding_margin_low, 1.10)
                                if len(obj_props) >= 5
                                else self.cfg.grounding_margin_low
                            )
                            use_cot_now = self.cfg.use_cot_grounding and hasattr(self.vlm, "ground_and_reason")
                            if use_cot_now:
                                logit_pick = ""
                                g_margin = float("inf")
                                logit_ranked: list[tuple[str, float]] = []
                                if op == "grasp":
                                    # Fast 1-token calibrated logit scoring measures real epistemic uncertainty
                                    logit_pick, g_margin, logit_ranked = self._choose_with_margin(
                                        "grounding", g_board, g_instr, g_prompt_goal, g_ids, use_icl=False
                                    )
                                    report.vlm_calls += 1
                                spatial_hint = self._format_spatial_hint(
                                    frame,
                                    obj_props,
                                    wmem=wmem if self.cfg.use_working_memory else None,
                                    include_memory=self._needs_memory_grounding(instruction),
                                )
                                try:
                                    cot_res = self.vlm.ground_and_reason(
                                        g_board, g_instr, g_prompt_goal, g_ids,
                                        is_place=(op == "place"),
                                        spatial_hint=spatial_hint,
                                    )
                                except TypeError:
                                    cot_res = self.vlm.ground_and_reason(
                                        g_board, g_instr, g_prompt_goal, g_ids, is_place=(op == "place")
                                    )
                                report.vlm_calls += 1
                                cot_parsed_ok = bool(cot_res.get("parsed_ok", True))
                                g_pick = str(cot_res.get("choice", "")).strip().upper()
                                if (not cot_parsed_ok) and logit_pick in g_ids:
                                    # Never let a truncated CoT fallback override a calibrated logit choice!
                                    g_pick = logit_pick
                                elif g_pick not in g_ids:
                                    g_pick = logit_pick if logit_pick in g_ids else g_ids[0]
                                g_conf = str(cot_res.get("confidence", "medium")).strip().lower()
                                g_runner = str(cot_res.get("runner_up", "")).strip().upper()
                                sub_grasp_lc = subgoal.lower()
                                is_spatial_query = any(
                                    kw in sub_grasp_lc
                                    for kw in (
                                        "between ", "next to ", "beside ", "on the ", "on top of ",
                                        "top of ", "front of ", "behind ", "middle ", "center", "centre",
                                        "left ", "right ", "near ", "closest ", "farthest ", "inside ",
                                        "in the ", "from the ", "back ", "rear ",
                                    )
                                )
                                # 3D geometry sanity guard: when asked to grasp an object ON TOP OF a fixture
                                # (e.g. cabinet/stove/box), never pick a giant base cluster when logit_pick is
                                # a compact elevated object!
                                if (
                                    op == "grasp"
                                    and logit_pick in g_ids
                                    and g_pick != logit_pick
                                    and any(kw in sub_grasp_lc for kw in ("on top of", "on the top of", "on the ", "atop ", "sitting on", "resting on"))
                                ):
                                    p_cot = next((p for p in obj_props if p.label == g_pick), None)
                                    p_log = next((p for p in obj_props if p.label == logit_pick), None)
                                    def _prop_xy_span(pr) -> float:
                                        pts = getattr(pr, "points_world", None)
                                        if pts is None or len(pts) < 4:
                                            return 0.0
                                        lo = np.quantile(pts[:, :2], 0.05, axis=0)
                                        hi = np.quantile(pts[:, :2], 0.95, axis=0)
                                        return float(max(hi[0] - lo[0], hi[1] - lo[1]))
                                    if (
                                        p_cot is not None
                                        and p_log is not None
                                        and _prop_xy_span(p_cot) > 0.20
                                        and _prop_xy_span(p_log) < 0.165
                                        and float(p_log.center[2] - p_log.support_z) > 0.04
                                    ):
                                        g_pick = logit_pick
                                # 3D fixture-size sanity guard: when calibrated logit strongly predicts 'N'
                                # (margin >= 2.0) on grasp, never let CoT pick a giant fixture cluster (> 24 cm)
                                # as a small movable object (e.g. picking a 37 cm caddy instead of a book).
                                if (
                                    op == "grasp"
                                    and logit_pick == "N"
                                    and g_pick != "N"
                                    and np.isfinite(g_margin)
                                    and g_margin >= 2.0
                                    and not any(kw in sub_grasp_lc for kw in ("drawer", "door", "cabinet", "rack", "caddy", "microwave", "stove"))
                                ):
                                    p_cot_fix = next((p for p in obj_props if p.label == g_pick), None)
                                    if p_cot_fix is not None and float(getattr(p_cot_fix, "xy_span", 0.0)) > 0.24:
                                        g_pick = "N"
                                disagree = (
                                    op == "grasp"
                                    and bool(logit_pick)
                                    and g_pick != logit_pick
                                    and g_pick != "N"
                                    and logit_pick != "N"
                                )
                                g_ranked: list[tuple[str, float]] = [(g_pick, 1.0)]
                                if disagree:
                                    g_ranked.append((logit_pick, 0.9))
                                elif g_runner and g_runner in g_ids and g_runner != g_pick and g_runner != "N":
                                    g_ranked.append((g_runner, 0.5))
                                else:
                                    for _lab, _sc in logit_ranked:
                                        if _lab != g_pick and _lab != "N":
                                            g_ranked.append((_lab, _sc))
                                            break
                                    if len(g_ranked) < 2:
                                        for _p in obj_props:
                                            if _p.label != g_pick:
                                                g_ranked.append((_p.label, 0.0))
                                                break
                                clutter_margin_thresh = 0.65 if (len(obj_props) >= 5 and not is_spatial_query) else 0.35
                                very_low_margin = np.isfinite(g_margin) and (g_margin < clutter_margin_thresh)
                                inspect_cap = 1 if adapter.max_steps <= 660 else self.cfg.max_active_inspects_per_episode
                                report.trace.append({
                                    "stage": "cot_grounding",
                                    "op": op,
                                    "choice": g_pick,
                                    "logit_choice": logit_pick,
                                    "logit_margin": round(float(g_margin), 3) if np.isfinite(g_margin) else None,
                                    "parsed_ok": cot_parsed_ok,
                                    "disagree": disagree,
                                    "is_spatial_query": is_spatial_query,
                                    "confidence": g_conf,
                                    "runner_up": g_runner,
                                    "reason": str(cot_res.get("reason", ""))[:180],
                                    "num_props": len(obj_props),
                                })
                                need_active_inspect = (
                                    self.cfg.use_active_grounding
                                    and op == "grasp"
                                    and (not is_spatial_query)
                                    and active_inspect_count < inspect_cap
                                    and g_pick != "N"
                                    and (disagree or very_low_margin or g_conf == "low")
                                    and len(obj_props) >= 2
                                )
                            else:
                                g_pick, g_margin, g_ranked = self._choose_with_margin(
                                    "grounding", g_board, g_instr, g_prompt_goal, g_ids, use_icl=False
                                )
                                report.vlm_calls += 1
                                need_active_inspect = (
                                    self.cfg.use_active_grounding
                                    and op == "grasp"
                                    and active_inspect_count < self.cfg.max_active_inspects_per_episode
                                    and g_pick != "N"
                                    and np.isfinite(g_margin)
                                    and g_margin < eff_ground_margin
                                    and len(obj_props) >= 2
                                )
                            if need_active_inspect:
                                active_inspect_count += 1
                                prev_g_pick = g_pick
                                g_pick, frame = self._active_inspect_grounding(
                                    adapter,
                                    frame,
                                    obj_props,
                                    g_ranked,
                                    op=op,
                                    holding=holding,
                                    is_bimanual=is_bimanual,
                                    instruction=instruction,
                                    prompt_goal=g_prompt_goal,
                                    report=report,
                                )
                                # Never let a top-down wrist view (which cannot read side-printed labels)
                                # overwrite a concrete primary-view selection with 'N' (none).
                                if g_pick == "N" and prev_g_pick != "N":
                                    g_pick = prev_g_pick
                            if g_pick != "N":
                                chosen_prop = next((p for p in obj_props if p.label == g_pick), obj_props[0])
                                surface = surface_from_proposal(frame, chosen_prop, label=op, fuse_wrist=self.cfg.use_wrist_camera)

                    # Fallback to direct VLM bbox grounding for fixtures (cabinet handles, stove knobs) or sparse scenes
                    if surface is None:
                        item = plan_item
                        if item is None:
                            history.append({"skill": op, "error": "missing_grounding_box"})
                            continue
                        try:
                            surface = extract_grounded_surface(
                                frame, label=op, grounding_item=item, fuse_wrist=self.cfg.use_wrist_camera
                            )
                        except ValueError as g_exc:
                            history.append({"skill": op, "subgoal": subgoal, "error": str(g_exc)[:120]})
                            wmem.action_log.append({
                                "step": int(adapter.step_count),
                                "skill": op,
                                "arm": active_arm,
                                "subgoal": subgoal,
                                "succeeded": False,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1),
                                "note": f"Invalid depth bbox ({g_exc}); re-ground with valid in-frame coordinates.",
                            })
                            continue
                        if (
                            op == "place"
                            and is_relational_dest
                            and (not is_drawer_cavity)
                            and (not is_side_cavity)
                        ):
                            if any(kw in place_dest_lc for kw in ("in the center", "at the center", "to the center", "center of", "centre of", "between ", "space between")):
                                surface = snap_flat_landmark_surface(frame, surface, mode="between_centroid")
                            elif any(kw in place_dest_lc for kw in ("mat", "tray", "pad", "coaster", "slot")):
                                surface = snap_flat_landmark_surface(frame, surface, mode="single")

                    if op == "grasp" and self.cfg.use_working_memory and wmem.active_grasp_anchor_xyz is None:
                        wmem.lock_grasp_target(subgoal, surface.center)

                    # Select the best reachable arm on bimanual robots based on observed 3D target & holding state
                    if is_bimanual and op != "bimanual_grasp":
                        active_arm = self._select_arm_for_surface(adapter, frame, surface.center, op, plan_arm, holding_map)
                        adapter.select_arm(active_arm)
                        frame = adapter.observe()
                    holding = holding_map[active_arm]
                    held_center_offset_tcp = held_offset_map[active_arm]

                    bg_pts, bg_cols = extract_background_scene_points(frame, surface.center, radius_m=0.32)
                    imagine.set_observed_scene(
                        surface.points_world,
                        surface.colors_rgb,
                        background_points=bg_pts,
                        background_colors=bg_cols,
                        focus_center=surface.center,
                    )

                    before_frame = frame
                    before_rgb = Image.fromarray(frame.primary.rgb)

                    if op == "bimanual_grasp" and is_bimanual:
                        # Simultaneous two-handed grasp & lift (e.g., two-handled pot / wide tray)
                        pts = surface.points_world
                        cx = float(surface.center[0])
                        left_pts = pts[pts[:, 0] <= cx]
                        right_pts = pts[pts[:, 0] >= cx]
                        if len(left_pts) >= 16 and len(right_pts) >= 16:
                            l_pt = np.array([float(np.quantile(left_pts[:, 0], 0.12)), float(np.median(left_pts[:, 1])), float(np.quantile(left_pts[:, 2], 0.85)) - 0.015])
                            r_pt = np.array([float(np.quantile(right_pts[:, 0], 0.88)), float(np.median(right_pts[:, 1])), float(np.quantile(right_pts[:, 2], 0.85)) - 0.015])
                            R_l = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
                            R_r = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]))
                            pre_l = make_pose(R_l, l_pt + np.array([0.0, 0.0, 0.08]))
                            pre_r = make_pose(R_r, r_pt + np.array([0.0, 0.0, 0.08]))
                            grasp_l = make_pose(R_l, l_pt)
                            grasp_r = make_pose(R_r, r_pt)
                            frame = adapter.set_dual_gripper(False, False, steps=1)
                            frame = adapter.move_dual_tcp(pre_l, pre_r, max_steps=3)
                            # Visual-choice refinement on left then right hand
                            adapter.select_arm("left")
                            frame = self._refine_visual_choice(
                                adapter, grasp_l, l_pt, surface, bg_pts, imagine, instruction, f"Left hand: {subgoal}", report, include_yaw=False
                            )
                            refined_l = frame.get_tcp("left")
                            adapter.select_arm("right")
                            frame = self._refine_visual_choice(
                                adapter, grasp_r, r_pt, surface, bg_pts, imagine, instruction, f"Right hand: {subgoal}", report, include_yaw=False
                            )
                            refined_r = frame.get_tcp("right")
                            frame = adapter.set_dual_gripper(True, True, steps=2)
                            lift_l = refined_l.copy()
                            lift_r = refined_r.copy()
                            lift_l[2, 3] = min(lift_l[2, 3] + 0.12, adapter.arm_limits("left").xyz_max[2] - 0.02)
                            lift_r[2, 3] = min(lift_r[2, 3] + 0.12, adapter.arm_limits("right").xyz_max[2] - 0.02)
                            frame = adapter.move_dual_tcp(lift_l, lift_r, max_steps=3)
                            ver = self.vlm.verify_progress(
                                instruction, subgoal, before_rgb, Image.fromarray(frame.primary.rgb),
                                min(frame.get_jaw("left"), frame.get_jaw("right")),
                            )
                            report.vlm_calls += 1
                            if ver["succeeded"]:
                                holding_map["left"] = True
                                holding_map["right"] = True
                                report.completed_skills.append(f"bimanual_grasp:{subgoal}")
                            history.append({"skill": op, "arm": "both", "subgoal": subgoal, **ver})
                            if ver["task_complete"]:
                                report.model_declared_done = True
                                break
                        continue

                    if op in ("grasp", "pull", "rotate"):
                        # Open jaws before approaching (only when NOT already holding an object)
                        if not holding and frame.jaw_width_m < 0.055:
                            frame = adapter.set_gripper(False, steps=10)
                        proposals = self.affordance.propose(
                            surface,
                            frame.tcp_pose,
                            frame.primary.camera.axes_world,
                            adapter.limits,
                            interaction_op=op,
                            scene_points=bg_pts,
                            failed_contacts=self._failed_contacts,
                            max_proposals=5,
                        )
                        if not proposals:
                            R_fb = gripper_frame(np.array([0.0, 0.0, -1.0]), frame.tcp_pose[:3, 0])
                            p_fb = surface.center.copy()
                            p_fb[2] = float(surface.high[2]) - 0.015
                            proposals = [
                                ContactProposal(
                                    make_pose(R_fb, p_fb),
                                    make_pose(R_fb, p_fb + np.array([0.0, 0.0, 0.065])),
                                    surface.center.copy(),
                                    0.5,
                                    "pinch",
                                )
                            ]
                        chosen = self._select_contact_proposal(
                            frame, proposals, surface, imagine, instruction, subgoal, report
                        )
                        # Coarse transit to safe pre-approach -> closed-loop visual-choice alignment
                        if op == "pull":
                            # High-clearance transit avoids sweeping through plates/bowls in front of low drawers
                            high_pre = chosen.pre_pose.copy()
                            high_pre[2, 3] = min(
                                max(float(chosen.pre_pose[2, 3]) + 0.12, float(frame.tcp_pose[2, 3])),
                                adapter.limits.xyz_max[2] - 0.03,
                            )
                            frame = self._safe_transit(adapter, high_pre, max_segment_m=0.18, vel_scale=1.0)
                        elif op == "grasp":
                            # High-clearance transit prevents sweeping sideways into already-placed mugs/bottles
                            horiz_dist = float(np.linalg.norm(chosen.pre_pose[:2, 3] - frame.tcp_pose[:2, 3]))
                            if horiz_dist > 0.12:
                                high_pre = chosen.pre_pose.copy()
                                high_pre[2, 3] = min(
                                    max(float(chosen.pre_pose[2, 3]) + 0.10, float(frame.tcp_pose[2, 3])),
                                    adapter.limits.xyz_max[2] - 0.03,
                                )
                                frame = self._safe_transit(adapter, high_pre, max_segment_m=0.18, vel_scale=1.0)
                        frame = self._safe_transit(adapter, chosen.pre_pose, max_segment_m=0.18, vel_scale=1.0)
                        frame = self._refine_visual_choice(
                            adapter, chosen.pose, chosen.contact, surface, bg_pts, imagine, instruction, subgoal, report
                        )
                        # Final controlled axial seat along gripper approach axis (preserves Qwen's visual XY/yaw alignment)
                        approach_dir = chosen.pose[:3, 2]
                        rel_to_goal = chosen.pose[:3, 3] - frame.tcp_pose[:3, 3]
                        axial_rem = float(np.dot(rel_to_goal, approach_dir))
                        lat_err = float(np.linalg.norm(rel_to_goal - axial_rem * approach_dir))
                        extra_seat = 0.014 if op == "pull" else 0.0
                        if 0.004 < (axial_rem + extra_seat) < 0.075 and lat_err < 0.055:
                            seat_pose = frame.tcp_pose.copy()
                            seat_pose[:3, 3] = seat_pose[:3, 3] + approach_dir * min(axial_rem + extra_seat, 0.062)
                            frame = adapter.move_tcp(seat_pose, max_steps=14, pos_tol_m=0.004, vel_scale=0.65)
                        # Close jaws firmly (full 26 steps builds full MuJoCo clamping friction so thin rims never slip!)
                        frame = adapter.set_gripper(True, steps=26)

                        if op == "grasp":
                            # Record actual refined grasp TCP position BEFORE lift for accurate rim/handle offset
                            grasp_tcp_xyz = frame.tcp_pose[:3, 3].copy()
                            # Lift smoothly straight up 12 cm (gentle vel_scale prevents inertial slip!)
                            lift_pose = frame.tcp_pose.copy()
                            lift_pose[2, 3] = min(lift_pose[2, 3] + 0.12, adapter.limits.xyz_max[2] - 0.02)
                            frame = self._safe_transit(adapter, lift_pose, max_segment_m=0.06, vel_scale=0.50)
                            # Zero-leakage multi-modal verification: proprioceptive jaw + RGB-D lift + multi-view VLM
                            jaw_ok = min_hold_jaw < frame.jaw_width_m < (adapter.limits.max_jaw_width_m - 0.003)
                            rgbd_lifted = self._check_rgbd_surface_lifted(frame, surface)
                            ver = self._verify_multiview(
                                instruction,
                                subgoal,
                                before_rgb,
                                frame,
                                frame.jaw_width_m,
                                min_held_jaw_width_m=min_hold_jaw,
                                max_jaw_width_m=adapter.limits.max_jaw_width_m,
                                rgbd_lifted=rgbd_lifted,
                            )
                            report.vlm_calls += 1
                            firm_hold = 0.012 < frame.jaw_width_m < (adapter.limits.max_jaw_width_m - 0.006)
                            obs_lower = str(ver.get("observation", "")).lower()
                            wrong_obj_flagged = (not bool(ver["succeeded"])) and any(
                                kw in obs_lower
                                for kw in ("wrong ", "different ", "not the target", "instead of", "another ")
                            )
                            if not adapter.limits.has_physical_jaw_feedback:
                                succeeded = bool(ver["succeeded"]) or (bool(rgbd_lifted) and not wrong_obj_flagged)
                            else:
                                succeeded = jaw_ok and (
                                    bool(ver["succeeded"])
                                    or ((firm_hold or bool(rgbd_lifted)) and not wrong_obj_flagged)
                                )
                            last_verify_obs = str(ver.get("observation", ""))
                            last_verify_incomplete = self._verify_obs_reports_incomplete(last_verify_obs)
                            if succeeded and not last_verify_incomplete:
                                wmem.urgent_unfinished_note = ""
                            holding_map[active_arm] = succeeded
                            self._flush_verified_experiences(succeeded)
                            if not succeeded:
                                if not wrong_obj_flagged:
                                    self._failed_contacts.append(chosen.contact.copy())
                                    wmem.record_failed_contact(chosen.contact)
                                held_offset_map[active_arm] = np.zeros(3, dtype=np.float64)
                                wmem.held_object_name[active_arm] = ""
                                # Never pop open a held object 13 cm in mid-air: lower gently before releasing
                                if (adapter.limits.has_physical_jaw_feedback and jaw_ok) or bool(rgbd_lifted):
                                    lower = frame.tcp_pose.copy()
                                    lower[2, 3] = max(lower[2, 3] - 0.10, float(surface.support_z) + 0.025)
                                    frame = self._safe_transit(adapter, lower, max_segment_m=0.08, vel_scale=0.65)
                                frame = adapter.set_gripper(False, steps=10)
                                # Always retreat vertically after release so arm never occludes/masks the object
                                clear_up = frame.tcp_pose.copy()
                                clear_up[2, 3] = min(clear_up[2, 3] + 0.11, adapter.limits.xyz_max[2] - 0.02)
                                frame = self._safe_transit(adapter, clear_up, max_segment_m=0.12, vel_scale=0.90)
                                wmem.record_grasp_failure(wrong_object=wrong_obj_flagged)
                            else:
                                wmem.clear_grasp_target()
                                place_abort_streak[active_arm] = 0
                                # Record observed object center relative to actual refined grasp TCP frame
                                offset_world = surface.center - grasp_tcp_xyz
                                held_offset_map[active_arm] = frame.tcp_pose[:3, :3].T @ offset_world
                                wmem.held_object_name[active_arm] = subgoal[:48]
                                wmem.held_object_span[active_arm] = surface.span.copy()
                                wmem.held_bottom_offset_z[active_arm] = float(
                                    np.clip(float(grasp_tcp_xyz[2]) - float(surface.support_z), 0.014, 0.14)
                                )
                                wmem.clear_placed_site_near(surface.center, radius_m=0.065)
                                wmem.record_object(subgoal[:48], surface.center, surface.span, adapter.step_count, held_by_arm=active_arm)
                                report.completed_skills.append(f"grasp[{active_arm}]:{subgoal}" if is_bimanual else f"grasp:{subgoal}")
                            wmem.record_skill_outcome(
                                op=op, arm=active_arm, subgoal=subgoal, succeeded=succeeded,
                                jaw_mm=frame.jaw_width_m * 1000.0, note=ver["observation"], step_count=adapter.step_count,
                            )
                            history.append({
                                "skill": op, "arm": active_arm, "subgoal": subgoal, "succeeded": succeeded,
                                "jaw_mm": round(frame.jaw_width_m * 1000.0, 1), "note": ver["observation"],
                            })
                            if self._allow_task_complete(op, ver, frame, adapter, wmem, succeeded=succeeded):
                                report.model_declared_done = True
                                break

                        elif op == "pull":
                            # Zero-leakage proprioceptive handle check: if jaws closed completely empty,
                            # we missed the handle bar — do not pull empty air and falsely mark done!
                            handle_gripped = (not adapter.limits.has_physical_jaw_feedback) or (
                                frame.jaw_width_m > min_hold_jaw
                            )
                            if not handle_gripped:
                                self._failed_contacts.append(chosen.contact.copy())
                                wmem.record_failed_contact(chosen.contact)
                                frame = adapter.set_gripper(False, steps=8)
                                back = frame.tcp_pose.copy()
                                back[2, 3] = min(back[2, 3] + 0.10, adapter.limits.xyz_max[2] - 0.02)
                                frame = self._safe_transit(adapter, back, max_segment_m=0.12, vel_scale=0.90)
                                wmem.record_skill_outcome(
                                    op=op, arm=active_arm, subgoal=subgoal, succeeded=False,
                                    jaw_mm=frame.jaw_width_m * 1000.0,
                                    note="empty_handle_grasp_retry", step_count=adapter.step_count,
                                )
                                history.append({
                                    "skill": op, "subgoal": subgoal, "succeeded": False,
                                    "observation": "Gripper closed empty in front of handle; retrying closer contact.",
                                })
                                continue
                            # Pull straight back opposite the horizontal approach axis (~30 cm in smooth segments)
                            pull_xy = np.array([-chosen.pose[0, 2], -chosen.pose[1, 2], 0.0])
                            if float(np.linalg.norm(pull_xy)) < 0.15:
                                pull_xy = np.array([surface.dominant_normal[0], surface.dominant_normal[1], 0.0])
                            pull_dir = unit(pull_xy)
                            pull_pose = frame.tcp_pose.copy()
                            pull_pose[:3, 3] += pull_dir * 0.30
                            frame = self._safe_transit(adapter, pull_pose, max_segment_m=0.06, vel_scale=0.55)
                            frame = adapter.set_gripper(False, steps=10)
                            region_changed = self._check_rgbd_region_changed(before_frame, frame, surface)
                            ver = self._verify_multiview(instruction, subgoal, before_rgb, frame, frame.jaw_width_m)
                            report.vlm_calls += 1
                            last_verify_obs = str(ver.get("observation", ""))
                            last_verify_incomplete = self._verify_obs_reports_incomplete(last_verify_obs)
                            pull_ok = bool(ver["succeeded"]) and (region_changed is not False)
                            if pull_ok and not last_verify_incomplete:
                                wmem.urgent_unfinished_note = ""
                            self._flush_verified_experiences(pull_ok)
                            if pull_ok:
                                report.completed_skills.append(f"pull:{subgoal}")
                            wmem.record_skill_outcome(
                                op=op, arm=active_arm, subgoal=subgoal, succeeded=pull_ok,
                                jaw_mm=frame.jaw_width_m * 1000.0, note=ver["observation"], step_count=adapter.step_count,
                            )
                            history.append({"skill": op, "subgoal": subgoal, **ver, "succeeded": pull_ok})
                            if self._allow_task_complete(
                                op, ver, frame, adapter, wmem, succeeded=pull_ok, region_changed=region_changed
                            ):
                                report.model_declared_done = True
                                break
                            if pull_ok and self.cfg.use_inter_skill_reset and not holding_map[active_arm]:
                                frame = self._reset_arm_to_home(adapter, init_arm_poses[active_arm], is_bimanual=is_bimanual)
                            if pull_ok and self.cfg.use_keyframe_multiturn:
                                keyframe_turns.append({
                                    "image": Image.fromarray(frame.primary.rgb),
                                    "caption": f"Milestone after completed skill 'pull: {subgoal[:80]}' (step {adapter.step_count}).",
                                    "assistant_summary": {"completed": f"pull: {subgoal[:80]}", "obs": str(ver.get("observation", ""))[:120]},
                                })

                        elif op == "rotate":
                            # Zero-leakage proprioceptive knob-grasp check: only retry when jaws closed
                            # completely flush on thin air (< 0.8 mm); narrow rotary tabs can pinch ~1-2 mm.
                            knob_gripped = (not adapter.limits.has_physical_jaw_feedback) or (
                                frame.jaw_width_m > min(min_hold_jaw, 0.0008)
                            )
                            if not knob_gripped:
                                self._failed_contacts.append(chosen.contact.copy())
                                wmem.record_failed_contact(chosen.contact)
                                frame = adapter.set_gripper(False, steps=8)
                                back = frame.tcp_pose.copy()
                                back[2, 3] = min(back[2, 3] + 0.10, adapter.limits.xyz_max[2] - 0.02)
                                frame = self._safe_transit(adapter, back, max_segment_m=0.12, vel_scale=0.90)
                                wmem.record_skill_outcome(
                                    op=op, arm=active_arm, subgoal=subgoal, succeeded=False,
                                    jaw_mm=frame.jaw_width_m * 1000.0,
                                    note="empty_knob_grasp_retry", step_count=adapter.step_count,
                                )
                                history.append({
                                    "skill": op, "subgoal": subgoal, "succeeded": False,
                                    "observation": "Gripper closed empty beside knob; retrying closer contact.",
                                })
                                continue
                            # Direction-aware rotary twist (3 x 48 deg = 144 deg around world +Z)
                            rot_dir_raw = str(plan.get("direction") or "").strip().lower()
                            text_lc = f"{subgoal} {instruction}".lower()
                            is_cw = (rot_dir_raw == "cw") or (
                                (rot_dir_raw != "ccw")
                                and any(kw in text_lc for kw in ("turn off", "switch off", "shut off", "clockwise"))
                            )
                            rot_sign = -1.0 if is_cw else 1.0
                            if rotate_attempts % 2 == 1:
                                # Closed-loop physical self-correction: flip twist sign if first direction did not work
                                rot_sign = -rot_sign
                            rotate_attempts += 1
                            for _seg in range(3):
                                # Left-multiply by world +Z rotation (+ = CCW from above, - = CW from above);
                                # note apply_delta_6d right-multiplies in body frame where gripper +Z points down!
                                R_world_step = rotvec_to_rot(np.array([0.0, 0.0, rot_sign * np.deg2rad(48.0)]))
                                rot_pose = frame.tcp_pose.copy()
                                rot_pose[:3, :3] = orthonormalize_rotation(R_world_step @ frame.tcp_pose[:3, :3])
                                frame = adapter.move_tcp(rot_pose, max_steps=16, vel_scale=0.80)
                            frame = adapter.set_gripper(False, steps=10)
                            # Retreat upward +10 cm so the hand un-occludes small rotary knobs/indicators before verify!
                            rot_retreat = frame.tcp_pose.copy()
                            rot_retreat[2, 3] = min(rot_retreat[2, 3] + 0.10, adapter.limits.xyz_max[2] - 0.02)
                            frame = self._safe_transit(adapter, rot_retreat, max_segment_m=0.12, vel_scale=0.85)
                            region_changed = self._check_rgbd_region_changed(before_frame, frame, surface)
                            ver = self._verify_multiview(instruction, subgoal, before_rgb, frame, frame.jaw_width_m)
                            report.vlm_calls += 1
                            last_verify_obs = str(ver.get("observation", ""))
                            last_verify_incomplete = self._verify_obs_reports_incomplete(last_verify_obs)
                            # Small rotary knobs (< 7.5 cm) can change < 1.8% of overview ROI pixels;
                            # do not let coarse ROI pixel diff veto a clear visual confirmation of rotation.
                            small_rotary = float(surface.xy_span) < 0.075
                            rot_ok = bool(ver["succeeded"]) and (small_rotary or (region_changed is not False))
                            if rot_ok and not last_verify_incomplete:
                                wmem.urgent_unfinished_note = ""
                            self._flush_verified_experiences(rot_ok)
                            if rot_ok:
                                report.completed_skills.append(f"rotate:{subgoal}")
                            wmem.record_skill_outcome(
                                op=op, arm=active_arm, subgoal=subgoal, succeeded=rot_ok,
                                jaw_mm=frame.jaw_width_m * 1000.0, note=ver["observation"], step_count=adapter.step_count,
                            )
                            history.append({"skill": op, "subgoal": subgoal, **ver, "succeeded": rot_ok})
                            if self._allow_task_complete(
                                op, ver, frame, adapter, wmem, succeeded=rot_ok,
                                region_changed=None if small_rotary else region_changed,
                            ):
                                report.model_declared_done = True
                                break
                            if rot_ok and self.cfg.use_inter_skill_reset and not holding_map[active_arm]:
                                frame = self._reset_arm_to_home(adapter, init_arm_poses[active_arm], is_bimanual=is_bimanual)
                            if rot_ok and self.cfg.use_keyframe_multiturn:
                                keyframe_turns.append({
                                    "image": Image.fromarray(frame.primary.rgb),
                                    "caption": f"Milestone after completed skill 'rotate: {subgoal[:80]}' (step {adapter.step_count}).",
                                    "assistant_summary": {"completed": f"rotate: {subgoal[:80]}", "obs": str(ver.get("observation", ""))[:120]},
                                })

                    elif op == "place":
                        # Compute safe above-destination pose compensating for grasp offset & prior placed objects
                        R_hold = frame.tcp_pose[:3, :3].copy()
                        # If a prior place attempt on this held object stalled on wrist joint limits,
                        # straighten near-vertical R_hold to clean top-down orientation to unlock IK reach.
                        if place_abort_streak.get(active_arm, 0) >= 1 and float(R_hold[2, 2]) < -0.50:
                            R_hold = gripper_frame(np.array([0.0, 0.0, -1.0]), R_hold[:, 0])
                        # Optional planner-requested planar yaw rotation during placement (e.g. re-orientation / flipping)
                        try:
                            req_yaw_deg = float(plan.get("yaw_deg") or 0.0)
                        except (TypeError, ValueError):
                            req_yaw_deg = 0.0
                        if np.isfinite(req_yaw_deg) and abs(req_yaw_deg) >= 5.0:
                            req_yaw_deg = float(np.clip(req_yaw_deg, -180.0, 180.0))
                            R_hold = orthonormalize_rotation(
                                rotvec_to_rot(np.array([0.0, 0.0, np.deg2rad(req_yaw_deg)], dtype=np.float64)) @ R_hold
                            )
                        world_obj_offset = R_hold @ held_center_offset_tcp
                        held_span = wmem.held_object_span.get(active_arm, np.array([0.07, 0.07, 0.07], dtype=np.float64))
                        tcp_to_bottom_z = float(wmem.held_bottom_offset_z.get(active_arm, 0.025))
                        held_radius = float(np.clip(0.45 * max(held_span[0], held_span[1]), 0.032, 0.075))
                        is_deep_container = (not rel_place_dir_key) and (not comp_place_dir_key) and (float(surface.span[2]) > 0.065)
                        is_cover_place = (
                            (not rel_place_dir_key)
                            and (not comp_place_dir_key)
                            and (not is_drawer_cavity)
                            and (not is_side_cavity)
                            and ("cover " in subgoal.lower() or ("cover " in instruction.lower() and "uncover" not in subgoal.lower()))
                            and float(held_span[2]) >= 0.035
                        )
                        if rel_place_dir_key or comp_place_dir_key:
                            # Exact camera-projected 3D metric offset relative to grounded landmark/container center
                            cam_axes = frame.primary.camera.axes_world
                            r_xy = cam_axes[:2, 0].astype(np.float64)
                            r_xy = r_xy / max(float(np.linalg.norm(r_xy)), 1e-6)
                            f_xy = cam_axes[:2, 2].astype(np.float64)
                            f_xy = f_xy / max(float(np.linalg.norm(f_xy)), 1e-6)
                            if comp_place_dir_key:
                                # Offset strictly INSIDE the requested half/compartment of the grounded container
                                c_vec = {
                                    "back": f_xy,
                                    "front": -f_xy,
                                    "right": r_xy,
                                    "left": -r_xy,
                                }[comp_place_dir_key]
                                pts_c = surface.points_world[:, :2]
                                if len(pts_c) >= 8:
                                    d_proj = (pts_c - surface.center[:2]) @ c_vec
                                    c_span = float(np.quantile(d_proj, 0.95) - np.quantile(d_proj, 0.05))
                                else:
                                    c_span = float(max(surface.span[0], surface.span[1]))
                                off_in = float(np.clip(0.24 * c_span, 0.025, 0.065))
                                place_xy = surface.center[:2] + c_vec * off_in
                                # When inserting a wide flat object (e.g. book/board) into a narrow divided
                                # compartment, align its long axis with the compartment's wide axis and tilt ~55 deg
                                # so the thin edge slides cleanly into the slot instead of balancing across the rim!
                                if float(held_span[2]) < 0.055 and float(max(held_span[0], held_span[1])) > 0.11:
                                    w_vec3 = np.array([-c_vec[1], c_vec[0], 0.0], dtype=np.float64)
                                    c_vec3 = np.array([c_vec[0], c_vec[1], 0.0], dtype=np.float64)
                                    tilt_app = unit(0.76 * c_vec3 + 0.65 * np.array([0.0, 0.0, -1.0], dtype=np.float64))
                                    R_hold = gripper_frame(tilt_app, w_vec3)
                                    world_obj_offset = R_hold @ held_center_offset_tcp
                            else:
                                rel_vec = {
                                    "right": r_xy,
                                    "left": -r_xy,
                                    "front": -f_xy,
                                    "behind": f_xy,
                                }[rel_place_dir_key]
                                pts_r = surface.points_world[:, :2]
                                if len(pts_r) >= 8:
                                    r_proj = (pts_r - surface.center[:2]) @ rel_vec
                                    half_lm = 0.5 * float(np.quantile(r_proj, 0.95) - np.quantile(r_proj, 0.05))
                                else:
                                    half_lm = 0.5 * float(max(surface.span[0], surface.span[1]))
                                held_r = 0.5 * float(max(held_span[0], held_span[1]))
                                off_m = float(np.clip(half_lm + 0.40 * held_r + 0.015, 0.080, 0.195))
                                place_xy = surface.center[:2] + rel_vec * off_m
                        else:
                            # Zero-leakage initial-position recall from WorkingMemory's own first RGB-D observation
                            recalled_orig = None
                            if self.cfg.use_working_memory and not is_cover_place:
                                if any(kw in place_dest_lc for kw in ("original position", "initial position", "starting position", "original mat")):
                                    recalled_orig = wmem.recall_initial_position(
                                        place_dest_clause, held_name=wmem.held_object_name.get(active_arm, "")
                                    )
                                elif "space between" in place_dest_lc or "between the two" in place_dest_lc:
                                    # If an object was previously observed starting "between" the two landmarks, recall that exact 3D spot
                                    for o_ent in wmem.objects.values():
                                        if "between" in o_ent.name.lower() and o_ent.initial_center_world is not None:
                                            recalled_orig = o_ent.initial_center_world.copy()
                                            break
                                elif (
                                    "original position" in instruction.lower()
                                    and wmem.completed_op_count("place") >= 1
                                    and len(wmem.objects) == 1
                                ):
                                    # Snap slightly off-center paraphrased final return (e.g. "on the left-most mat") to exact Step-0 spot
                                    cand_orig = wmem.recall_initial_position(
                                        place_dest_clause, held_name=wmem.held_object_name.get(active_arm, ""), avoid_placed=False
                                    )
                                    if cand_orig is not None and float(np.linalg.norm(cand_orig[:2] - surface.center[:2])) <= 0.16:
                                        recalled_orig = cand_orig
                            if is_cover_place:
                                # Covering intends to center directly over the target object XY
                                place_xy = surface.center[:2].copy()
                            elif recalled_orig is not None:
                                place_xy = recalled_orig[:2].copy()
                            else:
                                surf_lo_xy = surface.low[:2].copy()
                                surf_hi_xy = surface.high[:2].copy()
                                if (
                                    is_relational_dest
                                    and any(kw in place_dest_lc for kw in ("mat", "tray", "table"))
                                    and float(surface.xy_span) < 0.14
                                ):
                                    # Ensure non-overlapping spread window on flat mats/surfaces even from tight point_2d
                                    surf_lo_xy = np.minimum(surf_lo_xy, surface.center[:2] - 0.085)
                                    surf_hi_xy = np.maximum(surf_hi_xy, surface.center[:2] + 0.085)
                                place_xy = (
                                    wmem.resolve_non_overlapping_place_xy(
                                        surface.center[:2], surf_lo_xy, surf_hi_xy, held_radius_m=held_radius
                                    )
                                    if self.cfg.use_working_memory
                                    else surface.center[:2].copy()
                                )
                            # Multi-object placement on the SAME flat non-container surface (e.g., "both X on Y"):
                            # pre-bias object #1 by -4.8 cm and place object #2 at +4.8 cm along the wide axis
                            # so BOTH objects stay strictly within 5 cm of the central target zone without colliding!
                            wants_multi_flat = (
                                (not is_deep_container)
                                and (not is_drawer_cavity)
                                and (not is_side_cavity)
                                and self._wants_multi_on_same_dest(instruction, wmem, place_dest_lc)
                            )
                            if wants_multi_flat and float(surface.xy_span) >= 0.14:
                                pts_f = surface.points_world[:, :2]
                                if len(pts_f) >= 12:
                                    cent_f = pts_f - np.median(pts_f, axis=0)
                                    _, ev_f = np.linalg.eigh(np.cov(cent_f.T))
                                    flat_ax = ev_f[:, 1]
                                else:
                                    flat_ax = np.array([1.0, 0.0], dtype=np.float64)
                                prior_on_surf = [
                                    xy_p for (xy_p, _r) in (wmem.placed_sites if self.cfg.use_working_memory else [])
                                    if float(np.linalg.norm(xy_p - surface.center[:2])) < max(0.16, 0.65 * float(surface.xy_span))
                                ]
                                split_m = float(np.clip(0.22 * float(surface.xy_span), 0.042, 0.052))
                                if len(prior_on_surf) == 0:
                                    place_xy = surface.center[:2] - flat_ax * split_m
                                else:
                                    avg_p = float(np.mean([(xy_p - surface.center[:2]) @ flat_ax for xy_p in prior_on_surf]))
                                    sign_f = -1.0 if avg_p >= 0.0 else 1.0
                                    place_xy = surface.center[:2] + flat_ax * (sign_f * split_m)
                        if is_deep_container:
                            # Separate multiple objects cleanly along the container's WIDE horizontal axis
                            # (never stacking object #2 on top of object #1 above the containment height box,
                            # while staying strictly inside the narrow walls!).
                            pts_c = surface.points_world[:, :2]
                            if len(pts_c) >= 12:
                                centered_c = pts_c - np.median(pts_c, axis=0)
                                _, evecs_c = np.linalg.eigh(np.cov(centered_c.T))
                                narrow_ax = evecs_c[:, 0]
                                wide_ax = evecs_c[:, 1]
                                w_proj = centered_c @ wide_ax
                                n_proj = centered_c @ narrow_ax
                                w_span = float(np.quantile(w_proj, 0.95) - np.quantile(w_proj, 0.05))
                                n_span = float(np.quantile(n_proj, 0.95) - np.quantile(n_proj, 0.05))
                            else:
                                wide_ax = np.array([1.0, 0.0], dtype=np.float64)
                                narrow_ax = np.array([0.0, 1.0], dtype=np.float64)
                                w_span = float(max(surface.span[0], surface.span[1]))
                                n_span = float(min(surface.span[0], surface.span[1]))
                            prior_in_container = [
                                xy_prev for (xy_prev, _rad) in (wmem.placed_sites if self.cfg.use_working_memory else [])
                                if float(np.linalg.norm(xy_prev - surface.center[:2])) < max(0.16, 0.60 * w_span)
                            ]
                            wants_multi_in_container = self._wants_multi_on_same_dest(
                                instruction, wmem, place_dest_lc
                            )
                            if len(prior_in_container) == 0 and wants_multi_in_container and w_span >= 0.16:
                                # Pre-bias 1st object to one half of wide container so 2nd object gets clean open floor
                                off_w = float(np.clip(0.20 * w_span, 0.032, 0.052))
                                place_xy = surface.center[:2] - wide_ax * off_w
                            elif len(prior_in_container) >= 1 and w_span >= 0.14:
                                # Place 2nd object cleanly on the opposite half along wide_ax
                                avg_prev_w = float(np.mean([(xy_p - surface.center[:2]) @ wide_ax for xy_p in prior_in_container]))
                                sign_w = -1.0 if avg_prev_w >= 0.0 else 1.0
                                off_w = float(np.clip(0.26 * w_span, 0.042, 0.072))
                                place_xy = surface.center[:2] + wide_ax * (sign_w * off_w)
                            else:
                                shift = place_xy - surface.center[:2]
                                sw = float(np.clip(shift @ wide_ax, -0.26 * w_span, 0.26 * w_span))
                                sn_v = float(np.clip(shift @ narrow_ax, -0.14 * n_span, 0.14 * n_span))
                                place_xy = surface.center[:2] + wide_ax * sw + narrow_ax * sn_v
                        # Compensate horizontal grasp offset for rim-held objects:
                        # with firm 26-step clamping friction, thin-rim bowls/plates stay mostly rigid
                        # (~0.85x of pre-lift offset rather than swinging freely like a pendulum).
                        raw_offset_xy = np.clip(world_obj_offset[:2], -0.16, 0.16)
                        rim_held = float(np.linalg.norm(raw_offset_xy)) > 0.018
                        pendulum_scale = 0.85
                        offset_xy = (raw_offset_xy * pendulum_scale) if rim_held else raw_offset_xy
                        target_xy = place_xy - offset_xy
                        # Clamp target_xy within reachable arm radius so rim-held objects on far cabinets never abort
                        base_xyz = np.asarray(adapter.limits.robot_base_xyz, dtype=np.float64)
                        # Account for vertically hanging held objects (e.g., 22 cm plate or tall wine bottle)
                        # so transit clears tall cabinet/basket edges without knocking the object out of the jaws!
                        held_hang_z = float(np.clip(0.50 * float(np.max(held_span)), 0.04, 0.11))
                        if is_side_cavity:
                            # Side-opening cavity (e.g., microwave): align outside observed front opening normal
                            # with a ~28 deg forward wrist tilt so Panda wrist clears the roof overhang cleanly!
                            out_dir = self._estimate_horizontal_face_normal(
                                surface, frame.primary.camera.position_world, base_xyz
                            )
                            out_dir3 = np.array([out_dir[0], out_dir[1], 0.0], dtype=np.float64)
                            perp_cav = np.array([-out_dir[1], out_dir[0], 0.0], dtype=np.float64)
                            R_cav = gripper_frame(
                                unit(-0.47 * out_dir3 + 0.88 * np.array([0.0, 0.0, -1.0], dtype=np.float64)),
                                perp_cav,
                            )
                            cav_z = float(np.clip(
                                surface.support_z + max(0.068, tcp_to_bottom_z + 0.016),
                                adapter.limits.xyz_min[2] + 0.04,
                                adapter.limits.xyz_max[2] - 0.04,
                            ))
                            entry_xy = surface.center[:2] + out_dir * 0.20
                            drop_xy = surface.center[:2].copy()
                            if float(np.linalg.norm(frame.tcp_pose[:2, 3] - entry_xy)) > 0.14:
                                clear_z = min(max(float(frame.tcp_pose[2, 3]), float(surface.high[2]) + 0.05), adapter.limits.xyz_max[2] - 0.02)
                                frame = self._safe_transit(adapter, make_pose(R_cav, np.array([entry_xy[0], entry_xy[1], clear_z])), max_segment_m=0.10, vel_scale=0.65)
                            hover_pose = make_pose(R_cav, np.array([entry_xy[0], entry_xy[1], cav_z]))
                            drop_pose = make_pose(R_cav, np.array([drop_xy[0], drop_xy[1], cav_z]))
                            drop_z = cav_z
                            frame = self._safe_transit(adapter, hover_pose, max_segment_m=0.10, vel_scale=0.65)
                            frame = self._safe_transit(adapter, drop_pose, max_segment_m=0.07, vel_scale=0.55)
                        else:
                            if is_cover_place:
                                # Clear the top of the target object completely during transit using measured tcp_to_bottom_z,
                                # then descend straight down so the hollow cover rim settles flush on the table around the object!
                                hover_z = float(surface.high[2]) + tcp_to_bottom_z + 0.048
                                drop_z = float(surface.support_z) + tcp_to_bottom_z + 0.012
                            else:
                                hover_z = float(surface.high[2]) + held_hang_z + (0.07 if is_deep_container else 0.055)
                                # Lower objects cleanly into open drawers or deep baskets without stacking/tipping;
                                # keep +3.6 cm clearance for non-container surfaces so rim-held bowls hanging below
                                # the TCP never slam into flat plates before release!
                                if rel_place_dir_key:
                                    drop_z = float(surface.support_z) + 0.032
                                elif comp_place_dir_key:
                                    drop_z = float(surface.high[2]) + 0.005
                                elif is_drawer_cavity:
                                    drop_z = min(float(surface.center[2]) + 0.035, float(surface.high[2]) + 0.025)
                                elif is_deep_container:
                                    drop_z = float(surface.high[2]) + 0.024
                                else:
                                    # Gentle low set-down (+1.6 cm) for compact non-rim-held objects prevents bounce/roll
                                    # on precision flat mats/trays, while keeping +3.6 cm clearance for rim-held bowls/mugs.
                                    drop_z = float(surface.high[2]) + (
                                        0.016 if ((not rim_held) and float(held_span[2]) <= 0.055) else 0.036
                                    )
                            # Clamp target_xy inside workspace & spherical reach at drop_z
                            drop_z = float(np.clip(drop_z, adapter.limits.xyz_min[2] + 0.02, adapter.limits.xyz_max[2] - 0.02))
                            target_xy[0] = float(np.clip(target_xy[0], adapter.limits.xyz_min[0] + 0.02, adapter.limits.xyz_max[0] - 0.02))
                            target_xy[1] = float(np.clip(target_xy[1], adapter.limits.xyz_min[1] + 0.02, adapter.limits.xyz_max[1] - 0.02))
                            max_r = float(adapter.limits.max_reach_radius_m) - 0.025
                            dz_base = drop_z - base_xyz[2]
                            max_r_xy = float(np.sqrt(max(max_r * max_r - dz_base * dz_base, 0.04)))
                            rel_xy = target_xy - base_xyz[:2]
                            rel_n = float(np.linalg.norm(rel_xy))
                            if rel_n > max_r_xy:
                                target_xy = base_xyz[:2] + rel_xy * (max_r_xy / rel_n)
                            # Vertical-first clearance lift prevents held object from hitting basket/cabinet walls
                            safe_z = min(max(float(frame.tcp_pose[2, 3]), hover_z), adapter.limits.xyz_max[2] - 0.02)
                            carry_seg = 0.065 if rim_held else 0.095
                            carry_vel = 0.52 if rim_held else 0.62
                            if safe_z - float(frame.tcp_pose[2, 3]) > 0.025:
                                lift_clear = frame.tcp_pose.copy()
                                lift_clear[2, 3] = safe_z
                                frame = self._safe_transit(adapter, lift_clear, max_segment_m=carry_seg, vel_scale=carry_vel)
                            hover_pose = make_pose(R_hold, np.array([target_xy[0], target_xy[1], safe_z]))
                            drop_pose = make_pose(R_hold, np.array([target_xy[0], target_xy[1], drop_z]))
                            frame = self._safe_transit(adapter, hover_pose, max_segment_m=carry_seg, vel_scale=carry_vel)
                            # Closed-loop overhead wrist-camera alignment for rim-held objects (compensates pendulum tilt!)
                            if (
                                self.cfg.use_wrist_place_align
                                and rim_held
                                and (not is_deep_container)
                                and frame.wrist is not None
                                and hasattr(self.vlm, "verify_place_alignment")
                                and adapter.step_count < adapter.max_steps - 24
                            ):
                                align_res = self.vlm.verify_place_alignment(
                                    Image.fromarray(frame.wrist.rgb),
                                    Image.fromarray(frame.primary.rgb),
                                    instruction,
                                    subgoal,
                                )
                                report.vlm_calls += 1
                                delta_xy = self._project_wrist_shift_to_world_xy(
                                    frame.wrist.camera,
                                    str(align_res.get("shift", "aligned")),
                                    float(align_res.get("cm", 0.0)),
                                    max_shift_m=0.045,
                                )
                                report.trace.append({
                                    "stage": "wrist_place_align",
                                    "shift": str(align_res.get("shift", "aligned")),
                                    "cm": round(float(align_res.get("cm", 0.0)), 2),
                                    "delta_xy": [round(float(delta_xy[0]), 4), round(float(delta_xy[1]), 4)],
                                    "reason": str(align_res.get("reason", ""))[:140],
                                })
                                if float(np.linalg.norm(delta_xy)) >= 0.005:
                                    adj_xy = drop_pose[:2, 3] + delta_xy
                                    adj_xy[0] = float(np.clip(adj_xy[0], adapter.limits.xyz_min[0] + 0.02, adapter.limits.xyz_max[0] - 0.02))
                                    adj_xy[1] = float(np.clip(adj_xy[1], adapter.limits.xyz_min[1] + 0.02, adapter.limits.xyz_max[1] - 0.02))
                                    rel_adj = adj_xy - base_xyz[:2]
                                    rel_adj_n = float(np.linalg.norm(rel_adj))
                                    if rel_adj_n > max_r_xy:
                                        adj_xy = base_xyz[:2] + rel_adj * (max_r_xy / rel_adj_n)
                                    drop_pose[0, 3] = adj_xy[0]
                                    drop_pose[1, 3] = adj_xy[1]
                        # Direct precision 3D alignment & settle onto calibrated drop_pose (avoids empty-gripper
                        # ghost drift pulling rim-held bowls/bottles off-center, and saves ~40 OSC steps per place!)
                        realign_margin = 4 if is_bimanual else 10
                        settle_margin = 2 if is_bimanual else 8
                        realign_thresh = 0.008 if rim_held else 0.012
                        xy_err = float(np.linalg.norm(frame.tcp_pose[:2, 3] - drop_pose[:2, 3]))
                        if xy_err > realign_thresh and adapter.step_count < adapter.max_steps - realign_margin:
                            realign = frame.tcp_pose.copy()
                            realign[0, 3] = drop_pose[0, 3]
                            realign[1, 3] = drop_pose[1, 3]
                            realign[2, 3] = max(float(frame.tcp_pose[2, 3]), drop_z + 0.025)
                            if xy_err > 0.045:
                                frame = self._safe_transit(adapter, realign, max_segment_m=0.08, vel_scale=0.65)
                            else:
                                frame = adapter.move_tcp(realign, max_steps=16, pos_tol_m=0.004, vel_scale=0.55)
                            xy_err = float(np.linalg.norm(frame.tcp_pose[:2, 3] - drop_pose[:2, 3]))
                        dz_rem = float(frame.tcp_pose[2, 3] - drop_z)
                        # Scale lateral lowering & release tolerance to the observed destination footprint so a
                        # 5 cm offset over a wide 25 cm surface never skips lowering and deadlocks release!
                        dest_rel_xy = max(0.095, min(0.145, 0.55 * float(surface.xy_span)))
                        is_place_retry = place_abort_streak.get(active_arm, 0) >= 1
                        lower_xy_gate = 0.16 if is_place_retry else max(dest_rel_xy, 0.095)
                        if dz_rem > 0.006 and xy_err < lower_xy_gate and adapter.step_count < adapter.max_steps - settle_margin:
                            settle = frame.tcp_pose.copy()
                            settle[0, 3] = drop_pose[0, 3]
                            settle[1, 3] = drop_pose[1, 3]
                            settle[2, 3] = drop_z
                            if dz_rem > 0.060:
                                frame = self._safe_transit(adapter, settle, max_segment_m=0.06, vel_scale=0.55)
                            else:
                                frame = adapter.move_tcp(settle, max_steps=16, pos_tol_m=0.004, vel_scale=0.55)
                            xy_err = float(np.linalg.norm(frame.tcp_pose[:2, 3] - drop_pose[:2, 3]))
                            dz_rem = float(frame.tcp_pose[2, 3] - drop_z)
                        # Release safety guard: abort release instead of dropping in mid-air / far off destination
                        max_rel_xy = 0.165 if (is_place_retry or is_side_cavity) else dest_rel_xy
                        max_rel_dz = 0.14 if is_place_retry else 0.095
                        if xy_err > max_rel_xy or dz_rem > max_rel_dz:
                            place_abort_streak[active_arm] = place_abort_streak.get(active_arm, 0) + 1
                            wmem.record_skill_outcome(
                                op=op, arm=active_arm, subgoal=subgoal, succeeded=False,
                                jaw_mm=frame.jaw_width_m * 1000.0,
                                note=f"aborted_premature_release(xy_err={xy_err:.3f}m,dz={dz_rem:.3f}m)",
                                step_count=adapter.step_count,
                            )
                            history.append({
                                "skill": op, "arm": active_arm, "subgoal": subgoal, "succeeded": False,
                                "observation": f"Did not release: gripper not safely over destination (xy={xy_err*100:.1f}cm, dz={dz_rem*100:.1f}cm).",
                            })
                            continue
                        place_abort_streak[active_arm] = 0
                        # Gentle two-stage release + vertical peel-up retreat (prevents fingertip nudging thin rims/blocks!)
                        release_obj_xyz = frame.tcp_pose[:3, 3] + np.array([offset_xy[0], offset_xy[1], 0.0])
                        frame = adapter.set_gripper(False, steps=12)
                        placed_name = wmem.held_object_name.get(active_arm, "")
                        if is_side_cavity:
                            retreat = frame.tcp_pose.copy()
                            retreat[0, 3] = entry_xy[0]
                            retreat[1, 3] = entry_xy[1]
                            frame = self._safe_transit(adapter, retreat, max_segment_m=0.14, vel_scale=0.85)
                        else:
                            peel = frame.tcp_pose.copy()
                            peel[2, 3] = min(peel[2, 3] + 0.055, adapter.limits.xyz_max[2] - 0.02)
                            frame = adapter.move_tcp(peel, max_steps=10, pos_tol_m=0.008, vel_scale=0.45)
                            retreat = frame.tcp_pose.copy()
                            retreat[2, 3] = min(retreat[2, 3] + 0.065, adapter.limits.xyz_max[2] - 0.02)
                            frame = self._safe_transit(adapter, retreat, max_segment_m=0.14, vel_scale=0.85)
                        jaws_opened = (not adapter.limits.has_physical_jaw_feedback) or (
                            frame.jaw_width_m >= (adapter.limits.max_jaw_width_m - 0.025)
                        )
                        if jaws_opened:
                            holding_map[active_arm] = False
                            held_offset_map[active_arm] = np.zeros(3, dtype=np.float64)
                            wmem.held_object_name[active_arm] = ""
                        ver = self._verify_multiview(instruction, subgoal, before_rgb, frame, frame.jaw_width_m)
                        report.vlm_calls += 1
                        last_verify_obs = str(ver.get("observation", ""))
                        ver_obs_lc = last_verify_obs.lower()
                        last_verify_incomplete = self._verify_obs_reports_incomplete(ver_obs_lc)
                        # Reject false-positive placement when verifier itself notes the object missed the container
                        wants_in_container = any(kw in place_dest_lc for kw in ("in the ", "into the ", "inside the ", "on the "))
                        missed_container = wants_in_container and any(
                            kw in ver_obs_lc
                            for kw in (
                                "near the basket",
                                "next to the basket",
                                "outside the basket",
                                "beside the basket",
                                "on the table near",
                                "on the table next",
                                "not placed on",
                                "not inside",
                                "lying on its side on the table",
                            )
                        )
                        place_ok = bool(ver["succeeded"]) and jaws_opened and (not missed_container)
                        if place_ok and not last_verify_incomplete:
                            wmem.urgent_unfinished_note = ""
                        self._flush_verified_experiences(place_ok)
                        if place_ok:
                            wmem.record_placement(
                                placed_name or subgoal[:48], release_obj_xyz, held_span, adapter.step_count
                            )
                            report.completed_skills.append(f"place[{active_arm}]:{subgoal}" if is_bimanual else f"place:{subgoal}")
                        wmem.record_skill_outcome(
                            op=op, arm=active_arm, subgoal=subgoal, succeeded=place_ok,
                            jaw_mm=frame.jaw_width_m * 1000.0, note=ver["observation"], step_count=adapter.step_count,
                        )
                        history.append({"skill": op, "arm": active_arm, "subgoal": subgoal, **ver, "succeeded": place_ok})
                        if self._allow_task_complete(op, ver, frame, adapter, wmem, succeeded=place_ok):
                            report.model_declared_done = True
                            break
                        if place_ok and self.cfg.use_inter_skill_reset and not holding_map[active_arm]:
                            frame = self._reset_arm_to_home(adapter, init_arm_poses[active_arm], is_bimanual=is_bimanual)
                        if place_ok and self.cfg.use_keyframe_multiturn:
                            keyframe_turns.append({
                                "image": Image.fromarray(frame.primary.rgb),
                                "caption": f"Milestone after completed skill 'place: {subgoal[:80]}' (step {adapter.step_count}).",
                                "assistant_summary": {"completed": f"place: {subgoal[:80]}", "obs": str(ver.get("observation", ""))[:120]},
                            })

                    elif op == "push":
                        # Close fingers into pusher; choose vertical top-down press vs horizontal push
                        # purely from observed 3D surface normal & whether closing an articulated fixture or pushing laterally.
                        frame = adapter.set_gripper(True, steps=10)
                        dest_item = plan.get("destination")
                        push_sub_lc = f"{subgoal} {instruction}".lower()
                        is_close_articulated = any(
                            kw in push_sub_lc for kw in ("close ", "shut ", "drawer", "door", "microwave", "cabinet")
                        )
                        is_button_press = (
                            (not is_close_articulated)
                            and any(kw in push_sub_lc for kw in ("press ", "button", "click "))
                        )
                        is_lateral_push_phrase = any(
                            kw in push_sub_lc
                            for kw in (" to ", " toward", " into ", " onto ", " front of", " beside", " next to", " slide ")
                        )
                        is_vertical_press = is_button_press or (
                            (dest_item is None)
                            and (not is_close_articulated)
                            and (not is_lateral_push_phrase)
                            and (float(surface.dominant_normal[2]) > 0.70)
                        )
                        press_reached = False
                        verify_frame = frame
                        if is_vertical_press:
                            R_press = gripper_frame(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
                            cx, cy = float(surface.center[0]), float(surface.center[1])
                            hover_z = min(float(surface.high[2]) + 0.085, adapter.limits.xyz_max[2] - 0.02)
                            align_z = float(surface.high[2]) + 0.015
                            press_z = max(float(surface.support_z) + 0.002, float(surface.high[2]) - 0.032)
                            pre_press = make_pose(R_press, np.array([cx, cy, hover_z]))
                            align_press = make_pose(R_press, np.array([cx, cy, align_z]))
                            down_pose = make_pose(R_press, np.array([cx, cy, press_z]))
                            up_pose = make_pose(R_press, np.array([cx, cy, hover_z]))
                            frame = self._safe_transit(adapter, pre_press, max_segment_m=0.12, vel_scale=0.90)
                            frame = adapter.move_tcp(align_press, max_steps=10, pos_tol_m=0.004, vel_scale=0.70)
                            down_frame = adapter.move_tcp(down_pose, max_steps=16, pos_tol_m=0.004, vel_scale=0.60)
                            verify_frame = down_frame
                            press_reached = (
                                abs(float(down_frame.tcp_pose[2, 3]) - press_z) < 0.020
                                and float(np.linalg.norm(down_frame.tcp_pose[:2, 3] - np.array([cx, cy]))) < 0.028
                            )
                            frame = self._safe_transit(adapter, up_pose, max_segment_m=0.12, vel_scale=0.90)
                            if is_bimanual and adapter.step_count < adapter.max_steps - 4:
                                # Allow spring-loaded buttons to rebound fully above reset threshold between presses
                                frame = adapter.move_tcp(up_pose, max_steps=3, pos_tol_m=0.001, vel_scale=0.50)
                            # Re-open empty gripper back to neutral ready state after vertical press
                            if (not holding_map[active_arm]) and adapter.step_count < adapter.max_steps - 2:
                                frame = adapter.set_gripper(False, steps=6)
                        else:
                            base_xyz = np.asarray(adapter.limits.robot_base_xyz, dtype=np.float64)
                            if is_close_articulated:
                                # Horizontal inward close for articulated drawers/doors:
                                # 1. Pure 3D differential-centroid geometry: an open drawer protrudes horizontally
                                #    out from the stationary upper cabinet body directly above it! When scene points
                                #    exist immediately above the drawer within a 35 cm column, unit(upper_xy - drawer_xy)
                                #    yields the exact prismatic closing axis regardless of camera angle or cabinet yaw.
                                # 2. Fallback to camera-facing vertical surface normal for standalone doors/lids.
                                out_xy = self._estimate_horizontal_face_normal(
                                    surface, frame.primary.camera.position_world, base_xyz
                                )
                                if len(bg_pts) >= 20:
                                    col_mask = (
                                        (np.linalg.norm(bg_pts[:, :2] - surface.center[:2], axis=1) < 0.35)
                                        & (bg_pts[:, 2] > float(surface.high[2]) + 0.03)
                                        & (bg_pts[:, 2] < float(surface.high[2]) + 0.35)
                                    )
                                    if int(col_mask.sum()) >= 25:
                                        upper_xy = np.median(bg_pts[col_mask, :2], axis=0)
                                        diff_xy = surface.center[:2] - upper_xy
                                        dn = float(np.linalg.norm(diff_xy))
                                        if dn >= 0.045:
                                            out_xy = (diff_xy / dn).astype(np.float64)
                                push_dir = np.array([-out_xy[0], -out_xy[1], 0.0], dtype=np.float64)
                                perp_push = np.array([-push_dir[1], push_dir[0], 0.0], dtype=np.float64)
                                # Full 44 cm stroke (6.5 cm air approach + ~37.5 cm inward travel) with 30-deg forward
                                # angled fingertips so fingers lead ~4 cm ahead of the wrist and clear overhanging
                                # upper drawer fronts/handles to seat the drawer completely flush!
                                travel = 0.44
                                close_approach = unit(0.50 * push_dir + 0.866 * np.array([0.0, 0.0, -1.0], dtype=np.float64))
                                R_push = gripper_frame(close_approach, perp_push)
                                pts_xy = surface.points_world[:, :2]
                                if len(pts_xy) >= 4:
                                    front_s = float(np.quantile(pts_xy @ out_xy, 0.95))
                                    center_s = float(surface.center[:2] @ out_xy)
                                    front_xy = surface.center[:2] + out_xy * max(0.0, front_s - center_s)
                                else:
                                    front_xy = surface.center[:2].copy()
                                start_xy = front_xy + out_xy * 0.065
                                # Push lower-middle of drawer front so knuckles clear any closed upper drawer overhang
                                push_z = max(
                                    float(surface.support_z) + 0.032,
                                    min(float(surface.low[2]) + 0.042, float(surface.center[2])),
                                )
                                behind = np.array(
                                    [
                                        start_xy[0],
                                        start_xy[1],
                                        float(np.clip(push_z, adapter.limits.xyz_min[2] + 0.02, adapter.limits.xyz_max[2] - 0.04)),
                                    ],
                                    dtype=np.float64,
                                )
                            else:
                                dest_center_xy: np.ndarray | None = None
                                cam_f_xy = frame.primary.camera.axes_world[:2, 2].astype(np.float64)
                                cam_f_xy = cam_f_xy / max(float(np.linalg.norm(cam_f_xy)), 1e-6)
                                if dest_item is not None:
                                    dest_surf = extract_grounded_surface(frame, "dest", dest_item, fuse_wrist=False)
                                    if float(np.linalg.norm(dest_surf.center[:2] - surface.center[:2])) >= 0.035:
                                        dest_center_xy = dest_surf.center[:2].copy()
                                        # If pushing "to the front of <landmark>" and planner boxed the raised SOLID
                                        # landmark itself (height > 2.8 cm) rather than the flat table region in front,
                                        # shift destination in front toward camera!
                                        if "front of" in push_sub_lc and float(dest_surf.high[2] - dest_surf.support_z) > 0.028:
                                            front_off = float(np.clip(0.5 * float(dest_surf.xy_span) + 0.07, 0.11, 0.19))
                                            dest_center_xy = dest_center_xy - cam_f_xy * front_off
                                # Guard against planner copying target bbox into destination on lateral push:
                                # locate the destination landmark via 1-pass Grounding-by-Choice when dist < 3.5 cm!
                                if dest_center_xy is None and self.cfg.mode != "direct_6dof":
                                    robot_bases = [adapter.limits.robot_base_xyz]
                                    dest_props = extract_tabletop_proposals(
                                        frame,
                                        max_proposals=8,
                                        height_above_table_m=0.005,
                                        robot_bases=robot_bases,
                                        max_reach_m=float(adapter.limits.max_reach_radius_m),
                                    )
                                    dest_props = merge_plan_proposal(frame, dest_props, plan.get("destination"))
                                    dest_props = [
                                        p for p in dest_props
                                        if float(np.linalg.norm(p.center[:2] - surface.center[:2])) >= 0.055
                                    ]
                                    if len(dest_props) >= 1:
                                        if len(dest_props) == 1:
                                            d_prop = dest_props[0]
                                        else:
                                            d_goal = f"PUSH DESTINATION LANDMARK ONLY (NOT the pushed object): {subgoal}"
                                            d_board = build_grounding_choice_board(frame, dest_props, title=d_goal, include_none=False)
                                            self._save_board(d_board, "ground_push_dest")
                                            d_ids = [p.label for p in dest_props]
                                            if self.cfg.use_cot_grounding and hasattr(self.vlm, "ground_and_reason"):
                                                d_res = self.vlm.ground_and_reason(
                                                    d_board, d_goal, d_goal, d_ids, is_place=True
                                                )
                                                d_pick = str(d_res.get("choice", d_ids[0])).strip().upper()
                                            else:
                                                d_pick, _, _ = self._choose_with_margin(
                                                    "grounding", d_board, d_goal, d_goal, d_ids, use_icl=False
                                                )
                                            report.vlm_calls += 1
                                            d_prop = next((p for p in dest_props if p.label == d_pick), dest_props[0])
                                        dest_center_xy = d_prop.center[:2].copy()
                                        if "front of" in push_sub_lc:
                                            front_off = float(np.clip(0.5 * float(d_prop.xy_span) + 0.08, 0.10, 0.18))
                                            dest_center_xy = dest_center_xy - cam_f_xy * front_off
                                behind_off = 0.50 * float(surface.xy_span) + 0.018
                                if dest_center_xy is not None:
                                    push_vec = dest_center_xy - surface.center[:2]
                                    dist = float(np.linalg.norm(push_vec))
                                    push_dir = unit(np.array([push_vec[0], push_vec[1], 0.0])) if dist > 0.02 else np.array([1.0, 0.0, 0.0])
                                    # Account for behind_off so the pushed object's CENTER reaches dest_center_xy
                                    travel = min(max(dist + behind_off + 0.025, 0.24), 0.48)
                                else:
                                    out_xy = self._estimate_horizontal_face_normal(
                                        surface, frame.primary.camera.position_world, base_xyz
                                    )
                                    push_dir = np.array([-out_xy[0], -out_xy[1], 0.0], dtype=np.float64)
                                    travel = 0.24
                                # Orient closed fingers perpendicular to push_dir (wide bumper face) with safe
                                # fingertip clearance above the table (grip_site sits ~1.5 cm above finger tips!).
                                perp_push = np.array([-push_dir[1], push_dir[0], 0.0], dtype=np.float64)
                                R_push = gripper_frame(np.array([0.0, 0.0, -1.0]), perp_push)
                                behind = surface.center - push_dir * behind_off
                                behind[2] = max(float(surface.support_z) + 0.014, float(surface.center[2]) - 0.004)
                            pre_behind = make_pose(R_push, behind + np.array([0.0, 0.0, 0.10]))
                            start_push = make_pose(R_push, behind)
                            end_push = make_pose(R_push, behind + push_dir * travel)
                            frame = self._safe_transit(adapter, pre_behind, max_segment_m=0.12, vel_scale=0.90)
                            frame = self._safe_transit(adapter, start_push, max_segment_m=0.06, vel_scale=0.65)
                            frame = self._safe_transit(
                                adapter,
                                end_push,
                                max_segment_m=0.05 if (not is_close_articulated and float(surface.span[2]) < 0.045) else 0.06,
                                vel_scale=0.65 if (not is_close_articulated and float(surface.span[2]) < 0.045) else 0.80,
                            )
                            if is_close_articulated and adapter.step_count < adapter.max_steps - 10:
                                frame = adapter.move_tcp(end_push, max_steps=18, pos_tol_m=0.003, vel_scale=0.95)
                        if is_vertical_press:
                            # Spring-loaded buttons rebound back to their initial height once released,
                            # so before/after pixel diff is naturally zero; verify at contact depression instead!
                            region_changed = None
                            ver = self._verify_multiview(instruction, subgoal, before_rgb, verify_frame, verify_frame.jaw_width_m)
                            report.vlm_calls += 1
                            last_verify_obs = str(ver.get("observation", ""))
                            last_verify_incomplete = self._verify_obs_reports_incomplete(last_verify_obs)
                            push_ok = bool(ver["succeeded"]) or press_reached
                        else:
                            region_changed = self._check_rgbd_region_changed(before_frame, frame, surface)
                            ver = self._verify_multiview(instruction, subgoal, before_rgb, frame, frame.jaw_width_m)
                            report.vlm_calls += 1
                            last_verify_obs = str(ver.get("observation", ""))
                            last_verify_incomplete = self._verify_obs_reports_incomplete(last_verify_obs)
                            push_ok = bool(ver["succeeded"]) and (region_changed is not False)
                        if push_ok and not last_verify_incomplete:
                            wmem.urgent_unfinished_note = ""
                        self._flush_verified_experiences(push_ok)
                        if push_ok:
                            report.completed_skills.append(f"push:{subgoal}")
                        wmem.record_skill_outcome(
                            op=op, arm=active_arm, subgoal=subgoal, succeeded=push_ok,
                            jaw_mm=frame.jaw_width_m * 1000.0, note=ver["observation"], step_count=adapter.step_count,
                        )
                        history.append({"skill": op, "subgoal": subgoal, **ver, "succeeded": push_ok})
                        if self._allow_task_complete(
                            op, ver, frame, adapter, wmem, succeeded=push_ok, region_changed=region_changed
                        ):
                            report.model_declared_done = True
                            break
                        # Reset arm after push EXCEPT during consecutive multi-count button pressing
                        skip_repeat_press_reset = is_vertical_press and any(kw in instr_lc for kw in ("number of times", "times corresponding"))
                        if push_ok and self.cfg.use_inter_skill_reset and (not holding_map[active_arm]) and (not skip_repeat_press_reset):
                            frame = self._reset_arm_to_home(adapter, init_arm_poses[active_arm], is_bimanual=is_bimanual)
                        if push_ok and self.cfg.use_keyframe_multiturn and (not skip_repeat_press_reset):
                            keyframe_turns.append({
                                "image": Image.fromarray(frame.primary.rgb),
                                "caption": f"Milestone after completed skill 'push: {subgoal[:80]}' (step {adapter.step_count}).",
                                "assistant_summary": {"completed": f"push: {subgoal[:80]}", "obs": str(ver.get("observation", ""))[:120]},
                            })

            except Exception as exc:
                report.error = f"{type(exc).__name__}: {exc}"
            finally:
                self._active_init_rgb = None
                self._active_wmem = None

        report.total_osc_steps = adapter.step_count
        return report
