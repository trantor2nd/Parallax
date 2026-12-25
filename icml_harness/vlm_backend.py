"""Frozen VLM Backend (Qwen3.8-VL-27B / Qwen3.5-4B), Split-Process Worker, and Baselines.

Supports:
  - `LocalQwenVLM`: Loads local HuggingFace Qwen3.8-VL-27B (BF16 with safe multi-GPU
    ExplicitGPUTransport or 8-bit single-GPU) or Qwen3.5-4B.
  - `WorkerVLMClient`: Subprocess JSON bridge so a LIBERO Python 3.10 process can
    query Qwen running inside `InContext-GripperDirection/.venv` (Python 3.12).
  - Unified API for:
      1. `plan_and_ground(instruction, primary_rgb, wrist_rgb, history)` -> subgoal + 2D bbox/point
      2. `choose_option(kind, board_img, instruction, subgoal, valid_ids)` -> chosen letter ID
      3. `verify_progress(instruction, subgoal, before_rgb, after_rgb, jaw_width_m)` -> visual check
      4. `predict_direct_6dof(instruction, subgoal, primary_rgb, wrist_rgb, tcp_pose)` -> FAIR direct baseline
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from .gpu_transport import ExplicitGPUTransport, anchored_device_map, copy_guard, verify_gpu_routes


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.S)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def _extract_choice(raw: str, valid_ids: Sequence[str]) -> str:
    valid = list(valid_ids)
    try:
        parsed = _extract_json(raw)
        if isinstance(parsed, dict) and str(parsed.get("choice", "")).strip() in valid:
            return str(parsed["choice"]).strip()
    except Exception:
        pass
    m_ch = re.search(r'"choice"\s*:\s*"([A-Za-z])"', raw)
    if m_ch and m_ch.group(1).upper() in valid:
        return m_ch.group(1).upper()
    # Case-sensitive fallback (never uppercase prose, so English article "a" never matches option "A"!)
    # Prefer the LAST standalone uppercase option letter (the conclusion, not an early distractor).
    tokens = re.findall(r"\b([A-Z])\b", raw)
    for tok in reversed(tokens):
        if tok in valid:
            return tok
    raise ValueError(f"Could not parse a valid choice in {valid} from reply: {raw!r}")


def _turn_user(prompt: str, images: Sequence[Image.Image]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": prompt})
    return {"role": "user", "content": content}


def _turn_assistant(reply_json: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": json.dumps(reply_json)}]}


class LocalQwenVLM:
    """Frozen local Qwen3.8-VL-27B / Qwen3.5-4B backend with optional Visual ICL examples."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        examples_dir: str | Path | None = None,
        trace_path: str | Path | None = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        gpu_memory_gib: str | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.load_in_8bit = bool(load_in_8bit)
        self.load_in_4bit = bool(load_in_4bit)
        self.gpu_memory_gib = gpu_memory_gib or os.environ.get("QWEN_GPU_MEMORY_GIB")
        self.trace_path = Path(trace_path) if trace_path else None
        self._model = None
        self._processor = None
        self._transport = None
        self._broken_pairs: set[tuple[int, int]] = set()
        self._icl_turns: dict[str, list[dict[str, Any]]] = {"direction": [], "magnitude": []}
        if examples_dir is not None and Path(examples_dir).is_dir():
            self._load_icl_examples(Path(examples_dir))

    def _load_icl_examples(self, directory: Path) -> None:
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for kind in ("direction", "magnitude"):
            turns: list[dict[str, Any]] = []
            for entry in manifest.get(kind, []):
                img_path = directory / entry["image"]
                if not img_path.is_file():
                    continue
                img = Image.open(img_path).convert("RGB")
                turns.append(_turn_user(entry["prompt"], [img]))
                turns.append(_turn_assistant({"choice": entry["choice"]}))
            self._icl_turns[kind] = turns

    def _log(self, event: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("LocalQwenVLM requires CUDA")
        self._processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=False)

        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual", "lm_head", "mtp"],
            )
            self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
                quantization_config=bnb,
                dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval().requires_grad_(False)
            self._log({"event": "model_loaded", "mode": "4bit_nf4_bf16", "model": self.model_path})
            return

        if self.load_in_8bit:
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(load_in_8bit=True)
            self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
                quantization_config=bnb,
                dtype=torch.float16,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval().requires_grad_(False)
            self._log({"event": "model_loaded", "mode": "8bit_fp16", "model": self.model_path})
            return

        if self.gpu_memory_gib:
            vals = [int(v.strip()) for v in self.gpu_memory_gib.split(",")]
            budgets = {i: v * (1024 ** 3) for i, v in enumerate(vals)}
            from accelerate import init_empty_weights
            from accelerate.utils import compute_module_sizes

            cfg = AutoConfig.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=False)
            with init_empty_weights(include_buffers=True):
                empty = Qwen3_5ForConditionalGeneration(cfg)
            empty.tie_weights()
            sizes = compute_module_sizes(empty, dtype=torch.bfloat16)
            mapping = anchored_device_map(empty, sizes, budgets)
            broken = verify_gpu_routes(torch, set(mapping.values()))
            self._broken_pairs = set(broken)
            with torch.no_grad(), copy_guard(torch, broken, Counter()):
                self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    self.model_path,
                    local_files_only=True,
                    trust_remote_code=False,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    device_map=mapping,
                    max_memory=budgets,
                ).eval().requires_grad_(False)
            if broken:
                self._transport = ExplicitGPUTransport(self._model, mapping, torch, broken)
            self._log({"event": "model_loaded", "mode": "bf16_sharded", "broken_pairs": [list(p) for p in sorted(broken)]})
            # Fast startup health check (catches any multi-GPU transport anomaly in ~2s)
            health = self._generate([_turn_user("Reply with exactly the single word OK.", [])], max_new_tokens=6)
            if "OK" not in health.upper():
                raise RuntimeError(f"Qwen3.8-27B startup health check failed: {health!r}")
        else:
            self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": "cuda:0"},
            ).eval().requires_grad_(False)
            self._log({"event": "model_loaded", "mode": "bf16_single", "model": self.model_path})

    def _generate(self, messages: list[dict[str, Any]], max_new_tokens: int = 96) -> str:
        import torch

        self._ensure_loaded()
        prompt_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        imgs = []
        for msg in messages:
            for item in msg.get("content", []):
                if item.get("type") == "image":
                    imgs.append(item["image"])
        batch = self._processor(text=[prompt_text], images=imgs if imgs else None, return_tensors="pt")
        in_dev = self._model.get_input_embeddings().weight.device
        batch = {k: v.to(in_dev) if hasattr(v, "to") else v for k, v in batch.items()}
        t0 = time.monotonic()
        with torch.inference_mode(), copy_guard(torch, self._broken_pairs, Counter()):
            out_ids = self._model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens)
        text = self._processor.decode(out_ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        self._log({"event": "generate", "latency_s": round(time.monotonic() - t0, 3), "reply": text[:300]})
        return text

    def _score_choice_logits(self, messages: list[dict[str, Any]], valid_ids: Sequence[str]) -> tuple[str, dict[str, float]]:
        """Exact single-forward-pass next-token logit scoring over valid option letters."""
        import torch

        self._ensure_loaded()
        prompt_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ) + '{"choice":"'
        tok = self._processor.tokenizer
        token_ids: dict[str, int] = {}
        for lab in valid_ids:
            encoded = tok.encode(lab, add_special_tokens=False)
            if len(encoded) != 1:
                # Fallback to free generation if any label is multi-token
                raw = self._generate(messages, max_new_tokens=24)
                best = _extract_choice(raw, valid_ids)
                return best, {lab: (1.0 if lab == best else 0.0) for lab in valid_ids}
            token_ids[lab] = encoded[0]

        imgs = []
        for msg in messages:
            for item in msg.get("content", []):
                if item.get("type") == "image":
                    imgs.append(item["image"])
        batch = self._processor(text=[prompt_text], images=imgs if imgs else None, return_tensors="pt")
        in_dev = self._model.get_input_embeddings().weight.device
        batch = {k: v.to(in_dev) if hasattr(v, "to") else v for k, v in batch.items()}
        t0 = time.monotonic()
        with torch.inference_mode(), copy_guard(torch, self._broken_pairs, Counter()):
            logits = self._model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = {lab: float(logits[tid].detach().float().cpu().item()) for lab, tid in token_ids.items()}
        best = max(valid_ids, key=lambda lab: scores[lab])
        self._log({
            "event": "choice_logits",
            "latency_s": round(time.monotonic() - t0, 3),
            "choice": best,
            "scores": {k: round(v, 3) for k, v in scores.items()},
        })
        return best, scores

    def plan_and_ground(
        self,
        instruction: str,
        primary_rgb: Image.Image,
        wrist_rgb: Image.Image | None,
        history: Sequence[dict[str, Any]],
        *,
        keyframe_turns: Sequence[dict[str, Any]] | None = None,
        allow_reset_tool: bool = True,
    ) -> dict[str, Any]:
        imgs = [primary_rgb] + ([wrist_rgb] if wrist_rgb is not None else [])
        hist_list = list(history)
        is_bimanual = any(isinstance(h, dict) and h.get("bimanual_arms") for h in hist_list)
        ledger_entry = next(
            (h.get("working_memory_subgoal_ledger") for h in hist_list if isinstance(h, dict) and h.get("working_memory_subgoal_ledger")),
            None,
        )
        has_pending_ledger = bool(
            ledger_entry and any(isinstance(it, dict) and it.get("status") not in ("done", "failed") for it in ledger_entry)
        )
        has_ledger = bool(ledger_entry)
        has_urgent = any(isinstance(h, dict) and h.get("URGENT_UNFINISHED_FROM_VERIFIER") for h in hist_list)
        hist_text = json.dumps(hist_list if (has_ledger or has_urgent) else hist_list[-12:], ensure_ascii=False)
        kf_list = list(keyframe_turns or [])
        # Strictly bound total images <= 4 (current 1-2 views + at most 2 episodic keyframes)
        max_kf = max(0, 4 - len(imgs))
        if len(kf_list) > max_kf:
            # Always keep Turn 0 initial visual anchor + most recent milestone(s)
            kf_list = ([kf_list[0]] + kf_list[-(max_kf - 1):]) if max_kf >= 2 else kf_list[:max_kf]
        kf_note = (
            "Earlier conversation turns show prior episodic keyframe views (starting with the INITIAL scene before any motion). "
            "Use those earlier views to remember obscured target appearances, initial positions, or already-completed placements, "
            "while grounding all coordinates in the CURRENT turn's image 1.\n"
            if kf_list
            else ""
        )
        arm_clause = (
            "This is a DUAL-ARM (bimanual) robot with 'left' and 'right' arms. "
            "Check `arm_holding` in Working Memory: if one arm is already holding an object and a second object "
            "must be picked up, use the other free arm! Include `\"arm\": \"left\"|\"right\"|\"both\"|\"auto\"` in your JSON. "
            "Use `'bimanual_grasp'` ONLY when a single heavy/wide two-handled object (like a pot) requires both hands simultaneously.\n"
            if is_bimanual
            else ""
        )
        plan_steps_clause = (
            ""
            if has_pending_ledger
            else 'Also include `"plan_steps": [{"op": "<op>", "subgoal": "<step>"}, ...]` listing the ordered subgoals needed to finish the remaining instruction.\n'
        )
        bimanual_op_note = ", 'bimanual_grasp' (lift wide two-handled object with both arms)" if is_bimanual else ""
        reset_op_note = (
            ", 'reset' (return an EMPTY arm — or 'both' in dual-arm — cleanly to its neutral home pose; "
            "check `arm_pose_status` in Working Memory: after completing a `place`/`rotate`/`pull` skill or whenever an empty arm has "
            "`dist_from_home_cm >= 18` and you are switching to a DIFFERENT target/sub-task or the arm occludes the camera/workspace, "
            "call `op='reset'` first to clear occlusion and unwind the wrist; skip `reset` when `at_home=true`, while holding an object, "
            "between consecutive presses on the same button, or when the task is already finished)"
            if allow_reset_tool
            else ""
        )
        arm_json_field = '"arm": "left"|"right"|"both"|"auto", ' if is_bimanual else ""
        prompt = (
            "You are a robotic manipulation planner observing calibrated multi-view camera images "
            "(image 1: primary overview" + (", image 2: auxiliary wrist/front camera strip" if wrist_rgb else "") + ").\n"
            f"Instruction: {instruction}\n"
            f"Working Memory & History: {hist_text}\n"
            f"{kf_note}"
            f"{arm_clause}"
            f"{plan_steps_clause}"
            "Consult Working Memory carefully (`initial_3d_scene_snapshot_L_to_R`, `persistent_state_memory`, `episodic_visual_notes`, `recent_verifier_feedback`, and `working_memory_subgoal_ledger`): "
            "do NOT repeat subgoals already marked 'done'; proceed to the next pending subgoal.\n"
            "CRITICAL: In `subgoal`, copy the EXACT object name from Instruction — NEVER invent colors, materials, or container types "
            "that are not explicitly stated in Instruction!\n"
            "MEMORY DISCIPLINE: Leave `\"memory_note\": \"\"` and `\"memory_update\": {}` empty for ordinary visible tasks. "
            "Use them ONLY to record facts that may become occluded or are needed across later phases (e.g., ordered left-to-right identities/colors before covering, "
            "initial occupied vs empty slots, exact counts, or previously tried configurations and observed indicator outcomes) — NEVER store speculative guesses of visible product labels.\n"
            "MULTI-STEP REASONING: (1) Whenever swapping or rearranging objects whose target positions are already occupied (in trays, on mats, or in a row), "
            "NEVER drop one object directly on top of another occupied object — ALWAYS move the first object to an open empty/buffer spot first "
            "(3 moves: A->empty buffer, B->A's vacated slot, A->B's vacated slot). (2) When moving multiple objects onto a SMALL intermediate mat/pad and then "
            "returning them to their original spots (e.g., left to right), move them ONE AT A TIME (item i -> center of intermediate mat -> back to item i's original spot) "
            "so every item lands cleanly at the center without crowding. (3) For iterative 'until ...' or orientation-testing instructions, check `recent_verifier_feedback` and `persistent_state_memory`: "
            "do NOT declare 'done' until the visual outcome is truly achieved; record each tried configuration and try a DIFFERENT arrangement/orientation next "
            "(on `op='place'`, include optional `\"yaw_deg\"` in degrees, e.g. `180`, `90`, `-90`, whenever rotating/flipping an object's planar orientation!).\n"
            "Inspect ALL camera views (overview + wrist/front close-ups) for object SHAPE, printed LABELS/TEXT, COLOR, and SPATIAL RELATIONS.\n"
            "Allowed `op`: 'grasp' (pick up an object), 'place' (put held object onto/into destination), "
            "'pull' (grasp handle and pull open — ALWAYS use 'pull', NEVER 'grasp', to open drawers/doors/lids; "
            "for instructions that say 'open <container> and put/place ... inside', you MUST execute 'pull' FIRST before grasping the object), "
            "'push' (press a button/switch downward with destination: null, push/slide an object to a DISTINCT destination region, or close a drawer/door; never copy `target` into `destination`), "
            f"'rotate' (turn a knob/switch; include `\"direction\": \"ccw\"` to turn ON or `\"cw\"` to turn OFF){bimanual_op_note}{reset_op_note}, 'done' (task already completed).\n"
            "Coordinates in image 1 are integers 0..1000 with (0,0) top-left, (1000,1000) bottom-right.\n"
            "When placing onto an empty target spot defined relative to mats/trays/landmarks (e.g., the center surrounded by mats, "
            "the empty space between two mats, or an empty tray/slot), set `destination` `point_2d`/`bbox_2d` precisely at the pixel center "
            "of that empty spot BETWEEN the visible landmarks (never blindly use image center [500,500] when the landmarks are off-center!).\n"
            "Return ONLY valid JSON:\n"
            f'{{"op": "<op>", {arm_json_field}"subgoal": "<short description>", '
            '"direction": "ccw"|"cw"|null, '
            '"yaw_deg": 0, '
            '"target": {"bbox_2d": [x0,y0,x1,y1], "point_2d": [x,y]} or null, '
            '"destination": {"bbox_2d": [x0,y0,x1,y1], "point_2d": [x,y]} or null, '
            '"memory_note": "<optional persistent visual fact to remember, or empty string>", '
            '"memory_update": {"<key>": "<value>"} or {}, '
            '"reason": "<brief visual justification>"}'
        )
        messages: list[dict[str, Any]] = []
        for kf in kf_list:
            kf_img = kf.get("image")
            kf_cap = str(kf.get("caption", "Prior episodic keyframe view."))
            kf_reply = kf.get("assistant_summary")
            if kf_img is not None:
                messages.append(_turn_user(f"[Episodic Keyframe] {kf_cap}", [kf_img]))
                messages.append(_turn_assistant(kf_reply if isinstance(kf_reply, dict) else {"noted": str(kf_reply or "ok")}))
        messages.append(_turn_user(prompt, imgs))
        valid_ops = (
            ("grasp", "place", "pull", "push", "rotate", "bimanual_grasp", "reset", "done")
            if allow_reset_tool
            else ("grasp", "place", "pull", "push", "rotate", "bimanual_grasp", "done")
        )
        for attempt in range(2):
            raw = self._generate(messages, max_new_tokens=384)
            try:
                parsed = _extract_json(raw)
                if parsed.get("op") not in valid_ops:
                    raise ValueError(f"Invalid planned op: {parsed}")
                return parsed
            except Exception as exc:
                if attempt == 1:
                    # Regex salvage fallback so a minor JSON syntax glitch never crashes an episode
                    m_op = re.search(r'"op"\s*:\s*"([a-z_]+)"', raw, re.I)
                    if m_op and m_op.group(1).lower() in valid_ops:
                        salvaged: dict[str, Any] = {"op": m_op.group(1).lower()}
                        m_sg = re.search(r'"subgoal"\s*:\s*"([^"]*)"', raw, re.I)
                        salvaged["subgoal"] = m_sg.group(1) if m_sg else salvaged["op"]
                        m_dir = re.search(r'"direction"\s*:\s*"(ccw|cw)"', raw, re.I)
                        salvaged["direction"] = m_dir.group(1).lower() if m_dir else None
                        m_arm = re.search(r'"arm"\s*:\s*"(left|right|both|auto)"', raw, re.I)
                        if m_arm:
                            salvaged["arm"] = m_arm.group(1).lower()
                        for fld in ("target", "destination"):
                            m_bb = re.search(
                                rf'"{fld}"\s*:\s*\{{[^}}]*?"bbox_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]',
                                raw,
                                re.S | re.I,
                            )
                            m_pt = re.search(
                                rf'"{fld}"\s*:\s*\{{[^}}]*?"point_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]',
                                raw,
                                re.S | re.I,
                            )
                            if m_bb or m_pt:
                                item: dict[str, Any] = {}
                                if m_bb:
                                    item["bbox_2d"] = [int(m_bb.group(i)) for i in range(1, 5)]
                                if m_pt:
                                    item["point_2d"] = [int(m_pt.group(1)), int(m_pt.group(2))]
                                salvaged[fld] = item
                            else:
                                salvaged[fld] = None
                        salvaged["memory_note"] = ""
                        salvaged["reason"] = raw[:180]
                        return salvaged
                    raise
                messages.append({"role": "assistant", "content": [{"type": "text", "text": raw}]})
                messages.append(_turn_user(f"Return ONLY compact valid JSON without extra commentary (error: {exc}).", []))
        raise RuntimeError("Unreachable")

    def choose_option_with_scores(
        self,
        kind: str,
        board_img: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: Sequence[str],
        *,
        use_icl: bool = True,
        retrieved_icl: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, float]]:
        ids = list(valid_ids)
        if kind == "grounding":
            task_note = (
                "Inspect the full scene on the left and EVERY enlarged object crop on the right, including its 3D metric badge "
                "(HxW cm height/width and +elev cm elevation above table/support). "
                "Carefully match any visible printed text, labels, numbers, icons, color, 3D geometry/form-factor "
                "(e.g., short cylindrical metal cans for canned soups/stews/canned sauces vs tall narrow bottles for bottled condiments/dressings vs tall cartons/bottles for beverages vs flat rectangular boxes vs bowls/plates/mugs/blocks), "
                "STRICTLY eliminating any item whose printed label names a DIFFERENT product, "
                "and spatial relation to landmarks (e.g., elevated on top of a fixture vs on table, left/right/between/next to), "
                "and pick the single option ID that matches the target "
                "(or 'N' ONLY if the target is clearly NOT among any of the boxed crops)."
            )
        elif kind == "direction":
            task_note = (
                "Compare the candidate 3D cyan gripper poses against the real object and observed 3D surface. "
                "Pick the single option ID that best aligns the gripper for the active subgoal, or 'S' if already aligned."
            )
        elif kind == "contact":
            task_note = (
                "Compare the candidate 6-DoF contact/grasp poses (cyan gripper). "
                "Pick the single option ID whose finger pads cleanly straddle or contact the target without collision."
            )
        else:
            task_note = (
                "All options move along the same chosen direction with different distances. "
                "Pick the single option ID whose final 3D gripper position best reaches the desired alignment without overshooting."
            )
        prompt = (
            f"Instruction: {instruction}\nActive subgoal: {subgoal}\n{task_note}\n"
            f"Valid IDs: {', '.join(ids)}.\n"
            'Reply ONLY with JSON: {"choice": "<ID>"}'
        )
        prefix: list[dict[str, Any]] = []
        if use_icl:
            if retrieved_icl:
                for ex in retrieved_icl[:2]:
                    ex_path = ex.get("image_path")
                    if ex_path and Path(ex_path).is_file():
                        ex_img = Image.open(ex_path).convert("RGB")
                        ex_prompt = (
                            f"Instruction: {ex.get('instruction', '')}\nActive subgoal: {ex.get('subgoal', '')}\n"
                            f"{task_note}\nValid IDs: {', '.join(ex.get('valid_ids', ids))}.\n"
                            'Reply ONLY with JSON: {"choice": "<ID>"}'
                        )
                        prefix.append(_turn_user(ex_prompt, [ex_img]))
                        prefix.append(_turn_assistant({"choice": str(ex["choice"])}))
            if not prefix:
                prefix = list(self._icl_turns.get(kind, []))
        messages = prefix + [_turn_user(prompt, [board_img])]
        return self._score_choice_logits(messages, ids)

    def choose_option(
        self,
        kind: str,
        board_img: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: Sequence[str],
        *,
        use_icl: bool = True,
        retrieved_icl: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        choice, _ = self.choose_option_with_scores(
            kind, board_img, instruction, subgoal, valid_ids, use_icl=use_icl, retrieved_icl=retrieved_icl
        )
        return choice

    def ground_and_reason(
        self,
        board_img: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: Sequence[str],
        *,
        is_place: bool = False,
        spatial_hint: str = "",
    ) -> dict[str, Any]:
        """Full-candidate structured Chain-of-Thought visual grounding over the choice board."""
        ids = list(valid_ids)
        if is_place:
            role_note = (
                "You are selecting ONLY the PLACEMENT DESTINATION container, fixture, or surface — "
                "NEVER pick the source object being moved.\n"
                "Verify both target geometry/type AND exact spatial landmarks in the full left scene and bottom-left Top-Down 3D Metric Map.\n"
                "Distinguish fixture structures carefully: an enclosed cabinet/chest with solid walls or drawers is NOT an open-frame slatted rack/stand; "
                "an open-top woven basket or divided caddy is NOT a closed box; a cooking burner appliance is NOT a dining plate/tray."
            )
        else:
            role_note = (
                "You are selecting the EXACT TARGET OBJECT to manipulate.\n"
                "Check ALL three cues carefully before deciding:\n"
                "  1. SPATIAL RELATION in the full left scene AND bottom-left Top-Down 3D Metric Map "
                "(e.g., elevated on top of a fixture/support, between X and Y, closest/next to X, front/back/left/right, inside an open compartment) — "
                "always trust true 3D metric distances & elevation over perspective illusion when multiple visually identical objects exist!\n"
                "  2. PRINTED TEXT, LABELS, NUMBERS, SYMBOLS & ILLUSTRATIONS on the enlarged right crops — read the actual markings instead of guessing by color stereotypes. "
                "STRICT ELIMINATION: if a crop's printed text/label explicitly names a DIFFERENT product or category than requested, NEVER select that crop!\n"
                "  3. PHYSICAL FORM-FACTOR & 3D metric badge (HxW cm height/width, +elev cm elevation above table): "
                "distinguish tall narrow bottles, short cylindrical metal cans/cups, tall gable cartons, flat rectangular boxes, bowls/plates, and blocks/tools by real shape and 3D dimensions. "
                "Match everyday container packaging carefully: canned foods (soups, stews, cooking tomato/pasta sauces in tins) come in short cylindrical metal cans (NOT tall narrow squeeze bottles or cartons/boxes), "
                "whereas bottled condiments/dressings come in tall narrow bottles with caps, liquid beverages in tall cartons/bottles, and packaged dairy/baked blocks in flat rectangular boxes. "
                "NEVER substitute one bottled condiment/sauce/beverage for a different one when its printed text names a different product! "
                "When asked for a small object ON TOP OF a larger fixture or box, check which support has the matching elevation (+elev cm) and sits directly underneath it — NEVER pick a giant base cluster itself!"
            )
        hint_block = f"Calibrated 3D RGB-D spatial layout:\n{spatial_hint}\n" if spatial_hint else ""
        prompt = (
            f"Instruction: {instruction}\n"
            f"Active subgoal: {subgoal}\n"
            f"Valid IDs: {', '.join(ids)}.\n"
            f"{hint_block}"
            f"{role_note}\n"
            "First write a concise `reason` (<= 35 words) locating landmarks and comparing the best 2 candidates by letter ID, "
            "then output `choice` (one valid ID, or 'N' ONLY if clearly absent), `confidence` ('high'|'medium'|'low'), "
            "and `runner_up` (second closest candidate ID or '').\n"
            'Return ONLY compact raw JSON (no markdown fences): {"reason": "<concise comparison <= 35 words>", '
            '"choice": "<ID>", "confidence": "high"|"medium"|"low", "runner_up": "<ID or empty>"}'
        )
        raw = self._generate([_turn_user(prompt, [board_img])], max_new_tokens=420)
        choice = ""
        confidence = "medium"
        runner_up = ""
        reason = ""
        parsed_ok = False
        try:
            parsed = _extract_json(raw)
            if isinstance(parsed, dict):
                choice = str(parsed.get("choice", "")).strip().upper()
                confidence = str(parsed.get("confidence", "medium")).strip().lower()
                runner_up = str(parsed.get("runner_up", "")).strip().upper()
                reason = str(parsed.get("reason", ""))[:240]
                if choice in ids:
                    parsed_ok = True
        except Exception:
            m_ch = re.search(r'"choice"\s*:\s*"([A-Za-z])"', raw)
            if m_ch:
                choice = m_ch.group(1).upper()
                if choice in ids:
                    parsed_ok = True
            m_cf = re.search(r'"confidence"\s*:\s*"(high|medium|low)"', raw, flags=re.IGNORECASE)
            if m_cf:
                confidence = m_cf.group(1).lower()
            m_ru = re.search(r'"runner_up"\s*:\s*"([A-Za-z])"', raw)
            if m_ru:
                runner_up = m_ru.group(1).upper()
            reason = raw[:240]
        if choice not in ids:
            try:
                choice = _extract_choice(raw, ids)
            except Exception:
                choice = ids[0]
        if confidence not in ("high", "medium", "low"):
            confidence = "medium"
        if runner_up not in ids or runner_up == choice or runner_up == "N":
            runner_up = ""
        return {
            "choice": choice,
            "confidence": confidence,
            "runner_up": runner_up,
            "reason": reason,
            "parsed_ok": parsed_ok,
        }

    def verify_place_alignment(
        self,
        wrist_rgb: Image.Image,
        primary_rgb: Image.Image,
        instruction: str,
        subgoal: str,
    ) -> dict[str, Any]:
        """Closed-loop overhead wrist-camera alignment check right before object release."""
        valid_shifts = (
            "aligned", "left", "right", "up", "down",
            "up_left", "up_right", "down_left", "down_right",
        )
        prompt = (
            f"Instruction: {instruction}\n"
            f"Active placement subgoal: {subgoal}\n"
            "Image 1 is the overhead WRIST-CAMERA view looking down past the gripper and held object onto the placement destination below. "
            "Image 2 is the overview camera.\n"
            "Check if the held object is ALREADY centered directly over the destination surface so releasing it will land cleanly on/in the destination.\n"
            "If YES (within ~1.5 cm), return `\"shift\": \"aligned\"` and `\"cm\": 0`.\n"
            "If NO, specify which direction IN IMAGE 1 (wrist image frame: left/right/up/down/up_left/up_right/down_left/down_right) "
            "to shift the gripper so the held object moves over the center of the destination, and the shift distance `cm` (1.0 to 4.5).\n"
            'Put "shift" and "cm" FIRST. Return ONLY valid JSON: '
            '{"shift": "aligned"|"left"|"right"|"up"|"down"|"up_left"|"up_right"|"down_left"|"down_right", "cm": 0.0, "reason": "<brief visual check>"}'
        )
        raw = self._generate([_turn_user(prompt, [wrist_rgb, primary_rgb])], max_new_tokens=96)
        shift = "aligned"
        cm = 0.0
        reason = ""
        try:
            parsed = _extract_json(raw)
            if isinstance(parsed, dict):
                shift = str(parsed.get("shift", "aligned")).strip().lower()
                try:
                    cm = float(parsed.get("cm", 0.0))
                except Exception:
                    cm = 0.0
                reason = str(parsed.get("reason", ""))[:160]
        except Exception:
            m_sh = re.search(r'"shift"\s*:\s*"([a-z_]+)"', raw, flags=re.IGNORECASE)
            if m_sh:
                shift = m_sh.group(1).lower()
            m_cm = re.search(r'"cm"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw)
            if m_cm:
                cm = float(m_cm.group(1))
            reason = raw[:160]
        if shift not in valid_shifts:
            shift = "aligned"
        if shift == "aligned":
            cm = 0.0
        else:
            cm = float(np.clip(cm if cm > 0.0 else 2.5, 0.5, 4.5))
        return {"shift": shift, "cm": cm, "reason": reason}

    def inspect_and_choose_grounding(
        self,
        board_img: Image.Image,
        instruction: str,
        subgoal: str,
        valid_ids: Sequence[str],
    ) -> dict[str, Any]:
        """Structured visual-reasoning disambiguation for uncertain Grounding-by-Choice decisions."""
        ids = list(valid_ids)
        prompt = (
            "You are performing fine-grained Active Close-Up Inspection to disambiguate competing candidates.\n"
            f"Instruction: {instruction}\n"
            f"Active subgoal: {subgoal}\n"
            f"Candidate IDs: {', '.join(ids)}.\n"
            "Step 1: For EACH candidate shown on the right (using its overview crop, oblique wrist close-up if shown, "
            "3D HxW cm / +elev cm badge, and exact left/right position in the left scene), concisely identify:\n"
            "  (a) ANY readable printed text, numbers, symbols, brand words, or illustrations on the object;\n"
            "  (b) physical 3D form-factor & metric size (tall bottle vs short cylinder/can vs tall carton vs flat rectangular box vs bowl/plate/mug/block);\n"
            "  (c) exact spatial landmarks (e.g., elevated on top of a fixture/support vs inside an open compartment vs left/right side of scene).\n"
            "Step 2: Pick the single best matching ID by strict visual evidence & elimination (or 'N' ONLY if none match):\n"
            "  - Prioritize readable printed text/symbols and true 3D container geometry over color stereotypes: "
            "canned foods (soups, stews, canned sauces) come in short cylindrical metal cans (NOT tall bottles or cartons), "
            "and NEVER pick an item whose printed label names a DIFFERENT product than requested!\n"
            "  - Verify left/right spatial references in the full left scene even if an edge object is partially cropped.\n"
            'Return ONLY compact raw JSON (no markdown fences): {"candidates": {"A": "<brief visual & spatial description>", ...}, '
            '"choice": "<ID>", "reason": "<one-sentence comparison>"}'
        )
        raw = self._generate([_turn_user(prompt, [board_img])], max_new_tokens=360)
        try:
            parsed = _extract_json(raw)
            ch = str(parsed.get("choice", "")).strip().upper()
            if ch not in ids:
                ch = _extract_choice(raw, ids)
            return {
                "choice": ch,
                "candidates": parsed.get("candidates", {}),
                "reason": str(parsed.get("reason", ""))[:200],
            }
        except Exception:
            return {"choice": _extract_choice(raw, ids), "candidates": {}, "reason": raw[:200]}

    def verify_progress(
        self,
        instruction: str,
        subgoal: str,
        before_rgb: Image.Image,
        after_rgb: Image.Image,
        jaw_width_m: float,
        *,
        aux_after_rgb: Image.Image | None = None,
        min_held_jaw_width_m: float = 0.0022,
        max_jaw_width_m: float = 0.080,
        rgbd_lifted: bool | None = None,
        init_rgb: Image.Image | None = None,
        memory_summary: str | None = None,
    ) -> dict[str, Any]:
        # Strictly <= 4 images total (compatible with vLLM --limit-mm-per-prompt '{"image":4}')
        imgs: list[Image.Image] = []
        img_desc_parts: list[str] = []
        if init_rgb is not None:
            imgs.append(init_rgb)
            img_desc_parts.append(f"Image {len(imgs)} is the INITIAL scene (step 0, before any motion)")
        imgs.append(before_rgb)
        img_desc_parts.append(f"Image {len(imgs)} is BEFORE this skill")
        imgs.append(after_rgb)
        img_desc_parts.append(f"Image {len(imgs)} is AFTER this skill")
        if aux_after_rgb is not None and len(imgs) < 4:
            imgs.append(aux_after_rgb)
            img_desc_parts.append(
                f"Image {len(imgs)} is the AFTER wrist/front close-up view — check carefully whether an object or thin bowl rim is held between the fingers"
            )
        view_desc = "; ".join(img_desc_parts) + "."
        if jaw_width_m is not None and float(jaw_width_m) >= 0.0:
            jaw_mm = float(jaw_width_m) * 1000.0
            min_mm = float(min_held_jaw_width_m) * 1000.0
            max_mm = float(max_jaw_width_m) * 1000.0
            if jaw_mm <= min_mm:
                jaw_state = "FULLY CLOSED & EMPTY"
            elif jaw_mm < 12.0:
                jaw_state = "CLOSED ON A THIN RIM/WALL (NOT open!)"
            elif jaw_mm < max_mm - 5.0:
                jaw_state = "CLOSED AROUND A SOLID OBJECT"
            else:
                jaw_state = "FULLY OPEN"
            jaw_line = (
                f"Measured gripper jaw width is {jaw_mm:.1f} mm — state: {jaw_state} "
                f"(hardware scale: <= {min_mm:.1f} mm = empty closed, {min_mm:.1f}-12 mm = pinching a thin bowl rim/handle, "
                f"12-{max_mm - 5.0:.0f} mm = holding a thick object, ~{max_mm:.0f} mm = fully open)."
            )
        else:
            jaw_line = "Physical gripper jaw-width sensor is unavailable on this robot; rely strictly on the multi-view camera images."
        rgbd_line = ""
        if rgbd_lifted is True:
            rgbd_line = " Calibrated RGB-D depth sensor confirms the target surface was physically lifted off its original resting location."
        elif rgbd_lifted is False:
            rgbd_line = " Calibrated RGB-D depth sensor indicates the resting surface is still occupied at its original height."
        mem_line = f"Episodic Memory Summary: {memory_summary}\n" if memory_summary else ""
        prompt = (
            f"Instruction: {instruction}\nExecuted subgoal: {subgoal}\n"
            f"{mem_line}"
            f"{view_desc}\n"
            f"{jaw_line}{rgbd_line}\n"
            "Verify carefully that the EXACT target state was achieved: for 'in/inside <container>' (basket, drawer, bowl, box, cavity), "
            "`succeeded` MUST be false if the object landed beside/near/outside the container on the table; for 'both X and Y' multi-object instructions, "
            "`task_complete` MUST be false unless BOTH X AND Y are visibly resting inside/on the requested destination in AFTER (not still on the table or fallen outside); "
            "for covering/enclosing subgoals ('cover <X> with <lid/cover>'), "
            "`succeeded` is TRUE when the cover/lid is cleanly placed over and hides `<X>` (the target `<X>` disappearing underneath the cover is the intended result!); "
            "for switches/knobs/buttons check that the indicator/glow/pressed state visibly changed as requested, for open/close check that the door/drawer/lid is clearly open/closed. "
            "Compare AFTER against the INITIAL scene (when provided) and Episodic Memory Summary: for multi-part, swap, return-to-origin, "
            "cover/uncover, or iterative 'until ...' instructions, `task_complete` is true ONLY when EVERY phase and visual goal outcome is truly satisfied "
            "(never merely because a single button was pressed or one intermediate step succeeded).\n"
            "Did the executed subgoal succeed? Put \"succeeded\" and \"task_complete\" FIRST in JSON, followed by a brief 1-sentence \"observation\". "
            "Start your reply immediately with `{` (no preamble text before JSON): "
            '{"succeeded": true/false, "task_complete": true/false, "observation": "<one short sentence>"}'
        )
        raw = self._generate([_turn_user(prompt, imgs)], max_new_tokens=220)
        succeeded = False
        task_complete = False
        observation = ""
        try:
            parsed = _extract_json(raw)
            if isinstance(parsed, dict):
                for k in ("succeeded", "success", "successed"):
                    if k in parsed:
                        succeeded = bool(parsed[k])
                        break
                for k in ("task_complete", "completed", "complete"):
                    if k in parsed:
                        task_complete = bool(parsed[k])
                        break
                observation = str(parsed.get("observation", parsed.get("reason", "")))
        except Exception:
            m_succ = re.search(r'"(?:succeeded|success|successed)"\s*:\s*(true|false)', raw, flags=re.IGNORECASE)
            if m_succ:
                succeeded = m_succ.group(1).lower() == "true"
            m_done = re.search(r'"(?:task_complete|completed|complete)"\s*:\s*(true|false)', raw, flags=re.IGNORECASE)
            if m_done:
                task_complete = m_done.group(1).lower() == "true"
            m_obs = re.search(r'"(?:observation|reason)"\s*:\s*"([^"]*)', raw, flags=re.IGNORECASE)
            observation = m_obs.group(1) if m_obs else raw[:200]
        return {
            "succeeded": succeeded,
            "task_complete": task_complete,
            "observation": observation,
        }

    def predict_direct_6dof(
        self,
        instruction: str,
        subgoal: str,
        primary_rgb: Image.Image,
        wrist_rgb: Image.Image | None,
        current_tcp: np.ndarray,
    ) -> np.ndarray:
        """FAIR Direct 6-DoF Regression Baseline: vision + current TCP ONLY (NO target matrix!)."""
        imgs = [primary_rgb] + ([wrist_rgb] if wrist_rgb is not None else [])
        pos = np.round(current_tcp[:3, 3], 4).tolist()
        prompt = (
            "You control a 6-DoF robot end-effector. "
            f"Instruction: {instruction}\nSubgoal: {subgoal}\n"
            f"Current measured TCP position (meters, world frame): {pos}.\n"
            "From the camera image(s), directly predict the next 6-DoF relative end-effector motion "
            "[dx_m, dy_m, dz_m, drx_rad, dry_rad, drz_rad] (translation in meters, rotation in radians, "
            "each translation magnitude <= 0.12 m, each rotation <= 0.5 rad).\n"
            'Return ONLY JSON: {"delta6": [dx, dy, dz, rx, ry, rz]}'
        )
        raw = self._generate([_turn_user(prompt, imgs)], max_new_tokens=96)
        parsed = _extract_json(raw)
        vec = np.asarray(parsed["delta6"], dtype=np.float64).reshape(6)
        if not np.isfinite(vec).all():
            raise ValueError("Non-finite direct delta6")
        vec[:3] = np.clip(vec[:3], -0.14, 0.14)
        vec[3:] = np.clip(vec[3:], -0.60, 0.60)
        return vec


class WorkerVLMClient:
    """Runs LocalQwenVLM in an isolated subprocess (e.g. Python 3.12 venv) over JSON stdin/stdout."""

    def __init__(
        self,
        python_bin: str | Path,
        model_path: str | Path,
        *,
        examples_dir: str | Path | None = None,
        trace_path: str | Path | None = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        gpu_memory_gib: str | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        self.root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        self.cmd = [
            str(python_bin), "-u", "-B", "-m", "icml_harness.vlm_backend",
            "--model", str(model_path),
        ]
        if examples_dir:
            self.cmd.extend(["--examples", str(Path(examples_dir).resolve())])
        if trace_path:
            self.cmd.extend(["--trace", str(Path(trace_path).resolve())])
        if load_in_4bit:
            self.cmd.append("--load-in-4bit")
        elif load_in_8bit:
            self.cmd.append("--load-in-8bit")
        if gpu_memory_gib:
            self.cmd.extend(["--gpu-memory-gib", str(gpu_memory_gib)])
        self._proc = None
        self._tmp = None

    def __enter__(self) -> "WorkerVLMClient":
        self._tmp = tempfile.TemporaryDirectory(prefix="icml_vlm_")
        env = {**os.environ, "PYTHONPATH": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"}
        if os.environ.get("VLM_CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = os.environ["VLM_CUDA_VISIBLE_DEVICES"]
        self._proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.root),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            bufsize=1,
        )
        return self

    def __exit__(self, *exc) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=20)
            except Exception:
                self._proc.terminate()
                self._proc.wait()
            finally:
                self._proc.stdout.close()
                self._proc = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def _save_img(self, img: Image.Image | np.ndarray | None, name: str) -> str | None:
        if img is None:
            return None
        path = Path(self._tmp.name) / name
        pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8))
        pil.save(path)
        return str(path)

    def _rpc(self, payload: dict[str, Any]) -> Any:
        self._proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"VLM worker exited unexpectedly (code={self._proc.poll()})")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def plan_and_ground(self, instruction, primary_rgb, wrist_rgb, history):
        return self._rpc({
            "op": "plan_and_ground",
            "instruction": instruction,
            "primary": self._save_img(primary_rgb, "primary.png"),
            "wrist": self._save_img(wrist_rgb, "wrist.png"),
            "history": list(history),
        })

    def choose_option(self, kind, board_img, instruction, subgoal, valid_ids, *, use_icl=True, retrieved_icl=None):
        return self._rpc({
            "op": "choose_option",
            "kind": kind,
            "board": self._save_img(board_img, "board.png"),
            "instruction": instruction,
            "subgoal": subgoal,
            "valid_ids": list(valid_ids),
            "use_icl": bool(use_icl),
            "retrieved_icl": list(retrieved_icl) if retrieved_icl else None,
        })

    def choose_option_with_scores(self, kind, board_img, instruction, subgoal, valid_ids, *, use_icl=True, retrieved_icl=None):
        res = self._rpc({
            "op": "choose_option_scores",
            "kind": kind,
            "board": self._save_img(board_img, "board.png"),
            "instruction": instruction,
            "subgoal": subgoal,
            "valid_ids": list(valid_ids),
            "use_icl": bool(use_icl),
            "retrieved_icl": list(retrieved_icl) if retrieved_icl else None,
        })
        return str(res["choice"]), {str(k): float(v) for k, v in res["scores"].items()}

    def ground_and_reason(self, board_img, instruction, subgoal, valid_ids, *, is_place=False, spatial_hint=""):
        return self._rpc({
            "op": "ground_and_reason",
            "board": self._save_img(board_img, "cot_ground_board.png"),
            "instruction": instruction,
            "subgoal": subgoal,
            "valid_ids": list(valid_ids),
            "is_place": bool(is_place),
            "spatial_hint": str(spatial_hint or ""),
        })

    def verify_place_alignment(self, wrist_rgb, primary_rgb, instruction, subgoal):
        return self._rpc({
            "op": "verify_place_alignment",
            "wrist": self._save_img(wrist_rgb, "align_wrist.png"),
            "primary": self._save_img(primary_rgb, "align_primary.png"),
            "instruction": instruction,
            "subgoal": subgoal,
        })

    def inspect_and_choose_grounding(self, board_img, instruction, subgoal, valid_ids):
        return self._rpc({
            "op": "inspect_grounding",
            "board": self._save_img(board_img, "inspect_board.png"),
            "instruction": instruction,
            "subgoal": subgoal,
            "valid_ids": list(valid_ids),
        })

    def verify_progress(
        self,
        instruction,
        subgoal,
        before_rgb,
        after_rgb,
        jaw_width_m,
        *,
        aux_after_rgb=None,
        min_held_jaw_width_m=0.0022,
        max_jaw_width_m=0.080,
        rgbd_lifted=None,
    ):
        return self._rpc({
            "op": "verify_progress",
            "instruction": instruction,
            "subgoal": subgoal,
            "before": self._save_img(before_rgb, "before.png"),
            "after": self._save_img(after_rgb, "after.png"),
            "aux_after": self._save_img(aux_after_rgb, "aux_after.png") if aux_after_rgb is not None else None,
            "jaw_width_m": float(jaw_width_m),
            "min_held_jaw_width_m": float(min_held_jaw_width_m),
            "max_jaw_width_m": float(max_jaw_width_m),
            "rgbd_lifted": rgbd_lifted,
        })

    def predict_direct_6dof(self, instruction, subgoal, primary_rgb, wrist_rgb, current_tcp):
        res = self._rpc({
            "op": "predict_direct_6dof",
            "instruction": instruction,
            "subgoal": subgoal,
            "primary": self._save_img(primary_rgb, "direct_p.png"),
            "wrist": self._save_img(wrist_rgb, "direct_w.png"),
            "current_tcp": np.asarray(current_tcp, dtype=np.float64).tolist(),
        })
        return np.asarray(res, dtype=np.float64)


class OpenAIVLMClient(LocalQwenVLM):
    """Lightweight HTTP client for a shared single-GPU vLLM / SGLang OpenAI-compatible server.

    Inherits 100% identical prompts, Visual-ICL loading, and JSON parsing from `LocalQwenVLM`,
    while delegating inference to a single shared server supporting Automatic Prefix Caching
    and Continuous Batching across 6-8 concurrent environment worker processes.
    """

    def __init__(
        self,
        base_url: str,
        served_model: str = "qwen38-27b",
        *,
        examples_dir: str | Path | None = None,
        trace_path: str | Path | None = None,
        api_key: str = "EMPTY",
        timeout_s: float = 180.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(model_path=served_model, examples_dir=examples_dir, trace_path=trace_path)
        self.base_url = str(base_url).rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        self.served_model = str(served_model)
        self.api_key = str(api_key)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        # Cache encoded PNG data URLs for persistent ICL demo images so prefix bytes are 100% identical
        self._icl_b64_cache: dict[int, str] = {}
        for turns in self._icl_turns.values():
            for msg in turns:
                for item in msg.get("content", []):
                    if item.get("type") == "image":
                        img = item["image"]
                        self._icl_b64_cache[id(img)] = self._pil_to_data_url(img)

    def __enter__(self) -> "OpenAIVLMClient":
        return self

    def __exit__(self, *exc) -> None:
        return None

    @staticmethod
    def _pil_to_data_url(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def _encode_messages(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg["role"])
            raw_content = msg.get("content", [])
            if isinstance(raw_content, str):
                out.append({"role": role, "content": raw_content})
                continue
            parts: list[dict[str, Any]] = []
            for item in raw_content:
                itype = item.get("type")
                if itype == "image":
                    img = item["image"]
                    url = self._icl_b64_cache.get(id(img))
                    if url is None:
                        url = self._pil_to_data_url(img)
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                elif itype == "text":
                    parts.append({"type": "text", "text": str(item.get("text", ""))})
            if len(parts) == 1 and parts[0]["type"] == "text" and role == "assistant":
                out.append({"role": role, "content": parts[0]["text"]})
            else:
                out.append({"role": role, "content": parts})
        return out

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"OpenAIVLMClient request to {url} failed after {self.max_retries} attempts: {last_err}")

    def _generate(self, messages: list[dict[str, Any]], max_new_tokens: int = 96) -> str:
        t0 = time.monotonic()
        payload = {
            "model": self.served_model,
            "messages": self._encode_messages(messages),
            "temperature": 0.0,
            "max_tokens": int(max_new_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self._post_json("chat/completions", payload)
        text = str(resp["choices"][0]["message"].get("content") or "").strip()
        self._log({"event": "generate", "latency_s": round(time.monotonic() - t0, 3), "reply": text[:300]})
        return text

    def _score_choice_logits(self, messages: list[dict[str, Any]], valid_ids: Sequence[str]) -> tuple[str, dict[str, float]]:
        """Exact single-token next-token logprob scoring over valid option letters via assistant prefill."""
        t0 = time.monotonic()
        ids = list(valid_ids)
        oai_msgs = self._encode_messages(messages)
        oai_msgs.append({"role": "assistant", "content": '{"choice":"'})
        payload = {
            "model": self.served_model,
            "messages": oai_msgs,
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "continue_final_message": True,
            "add_generation_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp = self._post_json("chat/completions", payload)
            ch0 = resp["choices"][0]
            lp_content = (ch0.get("logprobs") or {}).get("content") or []
            if lp_content:
                top_list = lp_content[0].get("top_logprobs") or []
                tok_map: dict[str, float] = {}
                for entry in top_list:
                    tok = str(entry.get("token", "")).strip()
                    lp = float(entry.get("logprob", -1e9))
                    if tok and (tok not in tok_map or lp > tok_map[tok]):
                        tok_map[tok] = lp
                found = [tok_map[lab] for lab in ids if lab in tok_map]
                if found:
                    floor_lp = min(tok_map.values()) - 10.0 if tok_map else -30.0
                    scores = {lab: float(tok_map.get(lab, floor_lp)) for lab in ids}
                    best = max(ids, key=lambda lab: scores[lab])
                    self._log({
                        "event": "choice_logits",
                        "latency_s": round(time.monotonic() - t0, 3),
                        "choice": best,
                        "scores": {k: round(v, 3) for k, v in scores.items()},
                    })
                    return best, scores
            # Fallback to single returned token if top_logprobs unavailable
            raw_tok = str(ch0.get("message", {}).get("content") or "").strip()
            if raw_tok in ids:
                scores = {lab: (1.0 if lab == raw_tok else 0.0) for lab in ids}
                self._log({"event": "choice_logits", "latency_s": round(time.monotonic() - t0, 3), "choice": raw_tok, "scores": scores})
                return raw_tok, scores
        except Exception:
            pass
        raw = self._generate(messages, max_new_tokens=24)
        best = _extract_choice(raw, ids)
        return best, {lab: (1.0 if lab == best else 0.0) for lab in ids}


def _serve_worker() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--examples", default=None)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gpu-memory-gib", default=None)
    args = ap.parse_args()

    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as reply_out:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        vlm = LocalQwenVLM(
            args.model,
            examples_dir=args.examples,
            trace_path=args.trace,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
            gpu_memory_gib=args.gpu_memory_gib,
        )
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req["op"]
                if op == "plan_and_ground":
                    p = Image.open(req["primary"]).convert("RGB")
                    w = Image.open(req["wrist"]).convert("RGB") if req.get("wrist") else None
                    res = vlm.plan_and_ground(req["instruction"], p, w, req.get("history", []))
                elif op == "choose_option":
                    b = Image.open(req["board"]).convert("RGB")
                    res = vlm.choose_option(
                        req["kind"], b, req["instruction"], req["subgoal"],
                        req["valid_ids"], use_icl=req.get("use_icl", True),
                        retrieved_icl=req.get("retrieved_icl"),
                    )
                elif op == "choose_option_scores":
                    b = Image.open(req["board"]).convert("RGB")
                    ch, sc = vlm.choose_option_with_scores(
                        req["kind"], b, req["instruction"], req["subgoal"],
                        req["valid_ids"], use_icl=req.get("use_icl", True),
                        retrieved_icl=req.get("retrieved_icl"),
                    )
                    res = {"choice": ch, "scores": sc}
                elif op == "ground_and_reason":
                    b = Image.open(req["board"]).convert("RGB")
                    res = vlm.ground_and_reason(
                        b, req["instruction"], req["subgoal"], req["valid_ids"],
                        is_place=bool(req.get("is_place", False)),
                        spatial_hint=str(req.get("spatial_hint", "")),
                    )
                elif op == "verify_place_alignment":
                    w = Image.open(req["wrist"]).convert("RGB")
                    p = Image.open(req["primary"]).convert("RGB")
                    res = vlm.verify_place_alignment(w, p, req["instruction"], req["subgoal"])
                elif op == "inspect_grounding":
                    b = Image.open(req["board"]).convert("RGB")
                    res = vlm.inspect_and_choose_grounding(b, req["instruction"], req["subgoal"], req["valid_ids"])
                elif op == "verify_progress":
                    bf = Image.open(req["before"]).convert("RGB")
                    af = Image.open(req["after"]).convert("RGB")
                    aux_af = Image.open(req["aux_after"]).convert("RGB") if req.get("aux_after") else None
                    res = vlm.verify_progress(
                        req["instruction"], req["subgoal"], bf, af, req["jaw_width_m"],
                        aux_after_rgb=aux_af,
                        min_held_jaw_width_m=float(req.get("min_held_jaw_width_m", 0.0022)),
                        max_jaw_width_m=float(req.get("max_jaw_width_m", 0.080)),
                        rgbd_lifted=req.get("rgbd_lifted"),
                    )
                elif op == "predict_direct_6dof":
                    p = Image.open(req["primary"]).convert("RGB")
                    w = Image.open(req["wrist"]).convert("RGB") if req.get("wrist") else None
                    res = vlm.predict_direct_6dof(
                        req["instruction"], req["subgoal"], p, w, np.asarray(req["current_tcp"])
                    ).tolist()
                else:
                    raise ValueError(f"Unknown RPC op '{op}'")
                reply_out.write(json.dumps({"result": res}, allow_nan=False) + "\n")
            except Exception as exc:
                reply_out.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
            reply_out.flush()


if __name__ == "__main__":
    _serve_worker()
