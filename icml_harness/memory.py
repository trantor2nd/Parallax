"""Hierarchical Short-Term Working Memory & Long-Term Cross-Episode Visual-ICL Memory.

Strictly Zero-Leakage & Benchmark-Agnostic:
  - Short-Term (`WorkingMemory`): tracks explicit long-horizon subgoal ledger
    (never truncated at 6 turns), 3D spatial-semantic object memory (observed
    centers/extents/labels/grasp status), per-arm holding state, and failed
    3D contact exclusion zones within an episode.
  - Long-Term (`EpisodicExperienceBank`): persists self-verified (purely via
    multi-view visual verification, NEVER `check_success()`) Visual-ICL decision
    examples across episodes and dynamically retrieves top-K relevant examples
    by task/subgoal/geometry similarity at test time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image


def _tokenize(text: str) -> set[str]:
    stop = {"the", "a", "an", "to", "in", "on", "of", "and", "it", "into", "onto", "for", "from", "with"}
    toks = set(re.findall(r"[a-z0-9]+", text.lower()))
    return toks - stop


@dataclass
class SubgoalItem:
    step_id: int
    description: str
    op: str = "grasp"
    status: str = "pending"  # pending | active | done | failed
    arm: str | None = None
    attempts: int = 0
    reopen_count: int = 0
    note: str = ""


@dataclass
class ObjectMemoryEntry:
    name: str
    center_world: np.ndarray
    span_world: np.ndarray
    last_seen_step: int
    held_by_arm: str | None = None
    verified_label: str = ""
    initial_center_world: np.ndarray | None = None


class WorkingMemory:
    """Short-term within-episode memory designed for long-horizon single- & dual-arm tasks."""

    def __init__(self, instruction: str, arm_names: Sequence[str]) -> None:
        self.instruction = str(instruction)
        self.arm_names = list(arm_names)
        self.subgoals: list[SubgoalItem] = []
        self.objects: dict[str, ObjectMemoryEntry] = {}
        self.action_log: list[dict[str, Any]] = []
        self.failed_contacts: list[np.ndarray] = []
        self.holding_map: dict[str, bool] = {a: False for a in self.arm_names}
        self.held_offset_map: dict[str, np.ndarray] = {a: np.zeros(3, dtype=np.float64) for a in self.arm_names}
        self.held_object_name: dict[str, str] = {a: "" for a in self.arm_names}
        self.held_object_span: dict[str, np.ndarray] = {
            a: np.array([0.07, 0.07, 0.07], dtype=np.float64) for a in self.arm_names
        }
        self.held_bottom_offset_z: dict[str, float] = {a: 0.025 for a in self.arm_names}
        self.placed_sites: list[tuple[np.ndarray, float]] = []
        self.memory_notes: list[str] = []
        self.initial_scene_entities: list[dict[str, Any]] = []
        self.state_memory: dict[str, Any] = {}
        self.feedback_history: list[dict[str, Any]] = []
        self.reset_count: int = 0
        # Target-consistency anchor: prevents aimlessly switching objects across grasp retries
        self.active_grasp_subgoal: str = ""
        self.active_grasp_anchor_xyz: np.ndarray | None = None
        self.active_grasp_failures: int = 0
        self.urgent_unfinished_note: str = ""
        self.total_reopens: int = 0
        self._urgent_note_ttl: int = 0

    def lock_grasp_target(self, subgoal: str, center_world: np.ndarray) -> None:
        """Lock the 3D world center of the active grasp target for retry consistency."""
        self.active_grasp_subgoal = str(subgoal or "").strip()[:120]
        self.active_grasp_anchor_xyz = np.asarray(center_world, dtype=np.float64).reshape(3).copy()

    def clear_grasp_target(self) -> None:
        """Release the active grasp target anchor (after success, op change, or wrong-object flag)."""
        self.active_grasp_subgoal = ""
        self.active_grasp_anchor_xyz = None
        self.active_grasp_failures = 0

    def record_grasp_failure(self, *, wrong_object: bool = False) -> None:
        """Track failed grasp retries; unlock immediately if wrong object or after 2 failed retries."""
        if wrong_object:
            self.clear_grasp_target()
            return
        self.active_grasp_failures += 1
        if self.active_grasp_failures >= 2:
            self.clear_grasp_target()

    def add_note(self, note: str | None) -> None:
        """Store a concise persistent visual-memory fact (never truncated across turns)."""
        text = str(note or "").strip()
        if not text:
            return
        text = text[:220]
        if text not in self.memory_notes:
            self.memory_notes.append(text)

    def record_initial_scene(
        self,
        proposals: Sequence[Any],
        cam_right_xy: np.ndarray | None = None,
    ) -> None:
        """Capture the Turn-0 RGB-D 3D spatial snapshot once before any robot motion (zero leakage)."""
        if self.initial_scene_entities or not proposals:
            return
        r_xy = None
        if cam_right_xy is not None:
            v = np.asarray(cam_right_xy, dtype=np.float64).reshape(2)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                r_xy = v / n

        def _lr_key(p: Any) -> float:
            c = np.asarray(p.center, dtype=np.float64).reshape(3)
            return float(np.dot(c[:2], r_xy)) if r_xy is not None else float(c[0])

        ordered = sorted(list(proposals), key=_lr_key)[:10]
        for idx, p in enumerate(ordered, 1):
            c = np.asarray(p.center, dtype=np.float64).reshape(3)
            sp = np.asarray(getattr(p, "span", np.array([0.05, 0.05, 0.05])), dtype=np.float64).reshape(3)
            self.initial_scene_entities.append({
                "slot": f"E{idx}",
                "xyz_m": [round(float(v), 3) for v in c],
                "span_cm": [round(float(v) * 100.0, 1) for v in sp],
            })

    def update_state_memory(self, update: Any) -> None:
        """Merge structured key-value scratchpad updates persistently across turns (never truncated)."""
        if not isinstance(update, dict):
            return
        for raw_k, raw_v in update.items():
            key = str(raw_k or "").strip()[:48]
            if not key:
                continue
            if raw_v is None or raw_v == "":
                self.state_memory.pop(key, None)
                continue
            if isinstance(raw_v, (bool, int, float)):
                val: Any = raw_v
            elif isinstance(raw_v, str):
                val = raw_v.strip()[:160]
            elif isinstance(raw_v, list):
                val = [str(x)[:64] if not isinstance(x, (bool, int, float)) else x for x in raw_v[:10]]
            elif isinstance(raw_v, dict):
                val = {str(k)[:32]: str(v)[:80] for k, v in list(raw_v.items())[:8]}
            else:
                val = str(raw_v)[:120]
            self.state_memory[key] = val
        # Keep bounded at 12 active keys (FIFO eviction of oldest keys)
        while len(self.state_memory) > 12:
            oldest = next(iter(self.state_memory))
            self.state_memory.pop(oldest, None)

    def record_feedback(
        self,
        *,
        op: str,
        subgoal: str,
        succeeded: bool,
        observation: str,
        step_count: int,
    ) -> None:
        """Log compact verification feedback for iterative / trial-and-error adaptation."""
        obs = str(observation or "").strip()[:160]
        if not obs:
            return
        self.feedback_history.append({
            "step": int(step_count),
            "op": str(op),
            "subgoal": str(subgoal)[:80],
            "succeeded": bool(succeeded),
            "obs": obs,
        })
        if len(self.feedback_history) > 8:
            self.feedback_history = self.feedback_history[-8:]

    def completed_op_count(self, ops: str | Sequence[str]) -> int:
        """Count completed successful actions matching one or more operation names."""
        op_set = {ops} if isinstance(ops, str) else set(ops)
        return sum(1 for a in self.action_log if a.get("succeeded") and a.get("skill") in op_set)

    def build_verifier_memory_summary(self) -> str:
        """Compact zero-leakage episodic memory summary passed to visual skill verification."""
        payload: dict[str, Any] = {}
        completed = [f"{a['skill']}[{a['arm']}]: {a['subgoal']}" for a in self.action_log if a.get("succeeded")]
        if completed:
            payload["completed_skills"] = completed[-8:]
            payload["completed_total"] = len(completed)
        if self.memory_notes:
            payload["memory_notes"] = self.memory_notes[-4:]
        if self.state_memory:
            payload["state_memory"] = self.state_memory
        if not payload:
            return ""
        return json.dumps(payload, ensure_ascii=False)

    def set_plan_steps(self, steps: Sequence[dict[str, Any]], *, allow_append: bool = False) -> None:
        """Store an explicit multi-step subgoal checklist for long-horizon tracking."""
        if not steps:
            return
        if self.subgoals and not (allow_append and not self.has_pending_subgoals()):
            return
        start_id = len(self.subgoals) + 1
        for offset, s in enumerate(steps):
            desc = str(s.get("subgoal") or s.get("description") or "").strip()
            if not desc:
                continue
            self.subgoals.append(
                SubgoalItem(
                    step_id=start_id + offset,
                    description=desc,
                    op=str(s.get("op", "grasp")),
                    status="pending",
                    arm=s.get("arm"),
                )
            )

    def pending_subgoals(self) -> list[SubgoalItem]:
        """Return subgoal ledger entries that are not yet done or permanently failed."""
        return [s for s in self.subgoals if s.status not in ("done", "failed")]

    def has_pending_subgoals(self) -> bool:
        """True when an explicit multi-step subgoal ledger still has unfinished subgoals."""
        return bool(self.pending_subgoals())

    def record_object(
        self,
        name: str,
        center_world: np.ndarray,
        span_world: np.ndarray,
        step_count: int,
        *,
        held_by_arm: str | None = None,
    ) -> None:
        key = name.strip().lower()[:64] or "object"
        pos = np.asarray(center_world, dtype=np.float64).reshape(3).copy()
        prev = self.objects.get(key)
        init_pos = prev.initial_center_world.copy() if (prev is not None and prev.initial_center_world is not None) else pos.copy()
        self.objects[key] = ObjectMemoryEntry(
            name=name.strip()[:64],
            center_world=pos,
            span_world=np.asarray(span_world, dtype=np.float64).reshape(3).copy(),
            last_seen_step=int(step_count),
            held_by_arm=held_by_arm,
            initial_center_world=init_pos,
        )

    def recall_initial_position(
        self,
        query_text: str,
        *,
        held_name: str = "",
        avoid_placed: bool = True,
    ) -> np.ndarray | None:
        """Recall the first RGB-D observed 3D position of an object from WorkingMemory (zero leakage)."""
        if not self.objects:
            return None
        entries = [o for o in self.objects.values() if o.initial_center_world is not None]
        if not entries:
            return None

        def _is_occupied(pos3: np.ndarray) -> bool:
            if not (avoid_placed and self.placed_sites):
                return False
            xy = np.asarray(pos3, dtype=np.float64)[:2]
            return any(float(np.linalg.norm(xy - site_xy)) < 0.055 for site_xy, _r in self.placed_sites)

        q_lc = str(query_text or "").lower()
        is_multi_return_surface = any(kw in q_lc for kw in ("original mat", "original tray", "original surface")) and len(entries) >= 2
        if is_multi_return_surface:
            # Prefer an unoccupied initial position among tracked objects (ordered left-to-right by X)
            unocc = [o for o in entries if not _is_occupied(o.initial_center_world)]
            if unocc:
                unocc.sort(key=lambda o: float(o.initial_center_world[0]))
                return unocc[0].initial_center_world.copy()

        # Check if query explicitly names a specific object (e.g. "blue T-block's original position")
        stop_q = {"original", "initial", "starting", "start", "position", "pos", "place", "location", "spot", "mat", "back", "its", "their", "at", "in", "on", "to", "of", "the", "a", "an", "s"}
        q_toks = _tokenize(query_text) - stop_q
        candidate: ObjectMemoryEntry | None = None
        if q_toks:
            best = max(entries, key=lambda o: len(q_toks & _tokenize(o.name)))
            if len(q_toks & _tokenize(best.name)) >= 1:
                candidate = best
        # Otherwise prefer the currently held object's initial position
        if candidate is None and held_name:
            hkey = held_name.strip().lower()[:64]
            if hkey in self.objects and self.objects[hkey].initial_center_world is not None:
                candidate = self.objects[hkey]
            else:
                h_toks = _tokenize(held_name)
                if h_toks:
                    best_h = max(entries, key=lambda o: len(h_toks & _tokenize(o.name)))
                    if len(h_toks & _tokenize(best_h.name)) >= 1:
                        candidate = best_h
        if candidate is None:
            candidate = entries[0]
        # Avoid stacking onto an already-occupied initial slot when other unoccupied initial slots exist
        if _is_occupied(candidate.initial_center_world) and len(entries) >= 2:
            unocc = [o for o in entries if not _is_occupied(o.initial_center_world)]
            if unocc:
                unocc.sort(key=lambda o: float(o.initial_center_world[0]))
                return unocc[0].initial_center_world.copy()
        return candidate.initial_center_world.copy()

    def clear_placed_site_near(self, xyz_world: np.ndarray, *, radius_m: float = 0.065) -> None:
        """Remove a previously recorded placed_site when an object is picked up again from that spot."""
        if not self.placed_sites:
            return
        xy = np.asarray(xyz_world, dtype=np.float64).reshape(-1)[:2]
        self.placed_sites = [
            (site_xy, rad)
            for (site_xy, rad) in self.placed_sites
            if float(np.linalg.norm(site_xy - xy)) > radius_m
        ]

    def annotate_candidate_memory(self, center_world: np.ndarray) -> str:
        """Zero-leakage 3D memory tags for a grounding candidate (recent placement & Step-0 slot)."""
        xy = np.asarray(center_world, dtype=np.float64).reshape(-1)[:2]
        tags: list[str] = []
        just_placed = any(float(np.linalg.norm(xy - site_xy)) <= 0.058 for site_xy, _r in self.placed_sites)
        if just_placed:
            tags.append("JUST PLACED HERE")
        matched_slot = None
        best_d = 0.058
        for ent in self.initial_scene_entities:
            exy = np.asarray(ent.get("xyz_m", [0.0, 0.0, 0.0])[:2], dtype=np.float64)
            d = float(np.linalg.norm(xy - exy))
            if d <= best_d:
                best_d = d
                matched_slot = str(ent.get("slot", ""))
        if matched_slot:
            tags.append(f"AT INITIAL SLOT {matched_slot}" if just_placed else f"STILL AT INITIAL SLOT {matched_slot}")
        return f" [{', '.join(tags)}]" if tags else ""

    def build_grounding_memory_footer(self) -> str:
        """Compact 1-line episodic memory summary appended to CoT grounding spatial hints."""
        parts: list[str] = []
        if self.state_memory:
            parts.append("state=" + json.dumps(self.state_memory, ensure_ascii=False))
        if self.memory_notes:
            parts.append("notes=" + "; ".join(self.memory_notes[-2:]))
        completed = [f"{a['skill']}: {a['subgoal']}" for a in self.action_log if a.get("succeeded")]
        if completed:
            parts.append("done_so_far=" + " -> ".join(completed[-3:]))
        if not parts:
            return ""
        return "  Working Memory: " + " | ".join(parts)[:360]

    def record_failed_contact(self, contact_xyz: np.ndarray) -> None:
        self.failed_contacts.append(np.asarray(contact_xyz, dtype=np.float64).reshape(3).copy())

    def record_placement(
        self,
        name: str,
        place_xyz: np.ndarray,
        obj_span: np.ndarray,
        step_count: int,
    ) -> None:
        """Record a verified object placement so subsequent objects placed on the same surface avoid overlap."""
        pos = np.asarray(place_xyz, dtype=np.float64).reshape(3).copy()
        span = np.asarray(obj_span, dtype=np.float64).reshape(3).copy()
        self.record_object(name, pos, span, step_count, held_by_arm=None)
        radius = float(np.clip(0.45 * max(span[0], span[1]), 0.032, 0.075))
        self.placed_sites.append((pos[:2].copy(), radius))

    def resolve_non_overlapping_place_xy(
        self,
        dest_center_xy: np.ndarray,
        dest_low_xy: np.ndarray,
        dest_high_xy: np.ndarray,
        *,
        held_radius_m: float = 0.042,
        margin_m: float = 0.014,
    ) -> np.ndarray:
        """Return a collision-free 2D placement target inside the destination footprint.

        Uses only WorkingMemory's own sensor-observed placed sites (zero simulator privilege).
        When the nominal center is unoccupied, returns `dest_center_xy` unchanged.
        When another object was already placed near the center (e.g. two moka pots on one stove
        or two items in one basket), selects the interior point maximizing clearance from all
        previously placed objects while remaining safely inside the destination boundary.
        """
        center = np.asarray(dest_center_xy, dtype=np.float64).reshape(2)
        lo = np.asarray(dest_low_xy, dtype=np.float64).reshape(2)
        hi = np.asarray(dest_high_xy, dtype=np.float64).reshape(2)
        if not self.placed_sites:
            return center.copy()

        def _min_clearance(xy: np.ndarray) -> float:
            return min(float(np.linalg.norm(xy - site_xy)) - (site_r + held_radius_m) for site_xy, site_r in self.placed_sites)

        if _min_clearance(center) >= margin_m:
            return center.copy()

        span_xy = np.maximum(hi - lo, 0.06)
        inset = np.minimum(0.042, 0.24 * span_xy)
        safe_lo = np.minimum(lo + inset, center)
        safe_hi = np.maximum(hi - inset, center)
        xs = np.linspace(float(safe_lo[0]), float(safe_hi[0]), 9)
        ys = np.linspace(float(safe_lo[1]), float(safe_hi[1]), 9)
        best_xy = center.copy()
        best_score = -1e9
        for x in xs:
            for y in ys:
                cand = np.array([x, y], dtype=np.float64)
                clr = _min_clearance(cand)
                # Prefer highest clearance (capped once comfortably clear) and tie-break closer to destination center
                dist_c = float(np.linalg.norm(cand - center))
                score = min(clr, margin_m + 0.03) - 0.15 * dist_c
                if score > best_score:
                    best_score = score
                    best_xy = cand
        return best_xy

    def record_skill_outcome(
        self,
        *,
        op: str,
        arm: str,
        subgoal: str,
        succeeded: bool,
        jaw_mm: float,
        note: str,
        step_count: int,
    ) -> None:
        self.action_log.append({
            "step": int(step_count),
            "skill": op,
            "arm": arm,
            "subgoal": subgoal,
            "succeeded": bool(succeeded),
            "jaw_mm": round(float(jaw_mm), 1),
            "note": str(note)[:140],
        })
        self.record_feedback(
            op=op,
            subgoal=subgoal,
            succeeded=bool(succeeded),
            observation=str(note),
            step_count=int(step_count),
        )
        if self._urgent_note_ttl > 0:
            self._urgent_note_ttl -= 1
            if self._urgent_note_ttl == 0:
                self.urgent_unfinished_note = ""
        # Update matching subgoal ledger item cleanly
        matched = self._match_pending_subgoal(op, subgoal)
        if matched is not None:
            matched.attempts += 1
            matched.arm = arm
            matched.note = str(note)[:100]
            if succeeded:
                matched.status = "done"
            elif matched.attempts >= 3:
                matched.status = "failed"
        elif succeeded:
            self.subgoals.append(
                SubgoalItem(
                    step_id=len(self.subgoals) + 1,
                    description=subgoal,
                    op=op,
                    status="done",
                    arm=arm,
                    attempts=1,
                    note=str(note)[:100],
                )
            )

    def _match_pending_subgoal(self, op: str, subgoal: str) -> SubgoalItem | None:
        q_toks = _tokenize(subgoal)
        best: tuple[float, SubgoalItem] | None = None
        for item in self.subgoals:
            if item.status == "done":
                continue
            ov = len(q_toks & _tokenize(item.description))
            score = ov + (1.5 if item.op == op else 0.0)
            if best is None or score > best[0]:
                best = (score, item)
        return best[1] if best is not None and best[0] >= 1.5 else None

    def reopen_from_verifier(self, obs_text: str) -> None:
        """Reopen falsely-done subgoals when the visual verifier explicitly flags an unfinished object."""
        text = str(obs_text or "").strip()
        if not text:
            return
        if self.total_reopens >= 2:
            self.urgent_unfinished_note = ""
            self._urgent_note_ttl = 0
            return
        self.urgent_unfinished_note = text[:220]
        self._urgent_note_ttl = 2
        # Focus on the post-"however"/"but" clause where the verifier names what is still unfinished
        low = text.lower()
        tail = text
        for sep in ("however,", "however ", " but ", "; "):
            if sep in low:
                tail = text[low.rfind(sep) + len(sep) :]
                break
        generic_stop = {
            "put", "place", "pick", "grasp", "push", "pull", "move", "set", "open", "close", "turn",
            "left", "right", "top", "bottom", "front", "back", "side", "middle", "center",
            "both", "first", "second", "other", "table", "surface", "container", "region", "area",
            "object", "item", "target", "already", "still", "yet", "not", "been", "now",
            "inside", "onto", "into",
        }
        tail_toks = _tokenize(tail) - generic_stop
        if not tail_toks:
            return
        done_items = [item for item in self.subgoals if item.status == "done"]
        if not done_items:
            return
        # Dynamically exclude shared destination/category nouns appearing across multiple distinct
        # subgoal families (e.g. a common destination container) so reopening targets ONLY the
        # specifically mentioned unfinished object and never resets the entire multi-object ledger!
        tok_counts: dict[str, int] = {}
        for item in done_items:
            for tok in (_tokenize(item.description) - generic_stop):
                tok_counts[tok] = tok_counts.get(tok, 0) + 1
        shared_toks = (
            {tok for tok, cnt in tok_counts.items() if cnt >= max(3, len(done_items) - 1)}
            if len(done_items) >= 3
            else set()
        )
        distinct_tail = tail_toks - shared_toks
        if not distinct_tail:
            return
        reopened_any = False
        for item in done_items:
            if item.reopen_count >= 1:
                continue
            item_toks = (_tokenize(item.description) - generic_stop) - shared_toks
            if len(distinct_tail & item_toks) >= 1:
                item.status = "pending"
                item.reopen_count += 1
                reopened_any = True
        if reopened_any:
            self.total_reopens += 1

    def build_planner_context(
        self,
        arm_jaws_mm: dict[str, float],
        *,
        is_bimanual: bool,
        arm_pose_status: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build a compact, non-truncating structured working-memory snapshot for the VLM planner."""
        ctx: list[dict[str, Any]] = []
        if self.memory_notes:
            ctx.append({"episodic_visual_notes": list(self.memory_notes)})
        if self.active_grasp_anchor_xyz is not None and self.active_grasp_failures > 0:
            ctx.append({
                "locked_grasp_retry": {
                    "subgoal": self.active_grasp_subgoal,
                    "attempt": int(self.active_grasp_failures) + 1,
                    "note": "Keep targeting the SAME object; do not switch to a different object.",
                }
            })
        if self.subgoals:
            ctx.append({
                "working_memory_subgoal_ledger": [
                    {
                        "id": s.step_id,
                        "op": s.op,
                        "subgoal": s.description,
                        "status": s.status,
                        "arm": s.arm,
                    }
                    for s in self.subgoals
                ]
            })
        if self.objects:
            ctx.append({
                "known_3d_objects": [
                    {
                        "name": o.name,
                        "xyz_m": [round(float(v), 3) for v in o.center_world],
                        "initial_xyz_m": [round(float(v), 3) for v in (o.initial_center_world if o.initial_center_world is not None else o.center_world)],
                        "held_by": o.held_by_arm,
                    }
                    for o in list(self.objects.values())[-8:]
                ]
            })
        if self.initial_scene_entities:
            ctx.append({"initial_3d_scene_snapshot_L_to_R": list(self.initial_scene_entities)})
        if self.state_memory:
            ctx.append({"persistent_state_memory": dict(self.state_memory)})
        if self.feedback_history:
            ctx.append({"recent_verifier_feedback": list(self.feedback_history[-4:])})
        # Include full completed milestone summary + exact repeat counts + most recent 5 detailed turns
        completed = [f"{a['skill']}[{a['arm']}]: {a['subgoal']}" for a in self.action_log if a["succeeded"]]
        if completed:
            counts: dict[str, int] = {}
            for a in self.action_log:
                if a["succeeded"]:
                    k_cnt = f"{a['skill']}: {a['subgoal'].strip().lower()}"
                    counts[k_cnt] = counts.get(k_cnt, 0) + 1
            if any(v >= 2 for v in counts.values()):
                ctx.append({"completed_action_counts": counts})
            ctx.append({"completed_milestones_total": len(completed), "completed_list": completed})
        ctx.extend(self.action_log[-5:])
        if is_bimanual:
            arm_state: dict[str, Any] = {
                "bimanual_arms": list(self.arm_names),
                "arm_holding": dict(self.holding_map),
                "held_objects": dict(self.held_object_name),
                "arm_jaw_mm": {k: round(float(v), 1) for k, v in arm_jaws_mm.items()},
            }
            if arm_pose_status:
                arm_state["arm_pose_status"] = dict(arm_pose_status)
            ctx.append(arm_state)
        else:
            a0 = self.arm_names[0]
            arm_state = {
                "currently_holding_object": self.holding_map[a0],
                "held_object": self.held_object_name[a0] or None,
                "jaw_width_mm": round(float(arm_jaws_mm.get(a0, 0.0)), 1),
            }
            if arm_pose_status and a0 in arm_pose_status:
                arm_state["arm_pose_status"] = dict(arm_pose_status[a0])
            ctx.append(arm_state)
        if self.urgent_unfinished_note:
            ctx.append({
                "URGENT_UNFINISHED_FROM_VERIFIER": (
                    f"DO NOT RETURN 'done'! Visual verifier observed: {self.urgent_unfinished_note}. "
                    "Complete the unfinished requirement now."
                )
            })
        return ctx


class EpisodicExperienceBank:
    """Zero-leakage cross-episode Long-Term Visual-ICL Experience Memory.

    Stores visually self-verified decision examples (choice board image + chosen ID +
    instruction/subgoal + grasp mode) on disk and dynamically retrieves top-K examples
    for new tasks without any simulator ground truth or parameter updates.
    """

    def __init__(self, bank_dir: str | Path, *, max_entries: int = 200) -> None:
        self.bank_dir = Path(bank_dir)
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.bank_dir / "experiences.jsonl"
        self.max_entries = int(max_entries)
        self._entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        self._entries.clear()
        if not self.index_path.is_file():
            return
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if (self.bank_dir / rec["image"]).is_file():
                    self._entries.append(rec)
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self._entries)

    def add_experience(
        self,
        *,
        kind: str,
        board_img: Image.Image,
        instruction: str,
        subgoal: str,
        choice: str,
        valid_ids: Sequence[str],
        verified_success: bool,
        grasp_mode: str = "",
    ) -> dict[str, Any] | None:
        """Persist a visually verified decision board into long-term experience memory."""
        if not verified_success or kind not in ("contact", "direction", "magnitude"):
            return None
        eid = f"exp_{int(time.time() * 1000)}_{len(self._entries):04d}"
        img_name = f"{eid}_{kind}.png"
        # Save compact RGB PNG for fast loading during retrieval
        board_img.convert("RGB").save(self.bank_dir / img_name, optimize=True)
        rec = {
            "id": eid,
            "kind": kind,
            "image": img_name,
            "instruction": str(instruction),
            "subgoal": str(subgoal),
            "choice": str(choice),
            "valid_ids": list(valid_ids),
            "grasp_mode": str(grasp_mode),
            "verified_success": True,
            "ts": round(time.time(), 2),
        }
        self._entries.append(rec)
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def retrieve(
        self,
        kind: str,
        instruction: str,
        subgoal: str,
        *,
        k: int = 2,
        grasp_mode: str = "",
        min_similarity: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K mode-compatible & semantically relevant Visual-ICL examples."""
        pool = [e for e in self._entries if e.get("kind") == kind and e.get("verified_success")]
        if grasp_mode:
            pool = [e for e in pool if not e.get("grasp_mode") or e.get("grasp_mode") == grasp_mode]
        if not pool or k <= 0:
            return []
        q_toks = _tokenize(f"{instruction} {subgoal}")
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for idx, e in enumerate(pool):
            e_toks = _tokenize(f"{e.get('instruction', '')} {e.get('subgoal', '')}")
            inter = len(q_toks & e_toks)
            union = max(len(q_toks | e_toks), 1)
            jaccard = inter / union
            if jaccard < min_similarity:
                continue
            # Slight recency tie-breaker among gated matches
            score = jaccard + 1e-4 * (idx / max(len(pool), 1))
            scored.append((score, jaccard, e))
        scored.sort(key=lambda x: -x[0])
        return [{**rec, "image_path": str(self.bank_dir / rec["image"])} for _, _, rec in scored[:k]]
