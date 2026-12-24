"""Zero-Leakage Multi-Suite LIBERO Evaluator with Official Replay Verification."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sys
import time
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
from icml_harness.libero_adapter import LiberoEvalShell
from icml_harness.memory import EpisodicExperienceBank
from icml_harness.replay_verify import verify_libero_replay
from icml_harness.vlm_backend import OpenAIVLMClient, WorkerVLMClient


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--libero-pro-root", default=None, help="Optional read-only path to LIBERO-PRO root (containing bddl_files/ and init_files/)")
    ap.add_argument("--tasks", default="2,8")
    ap.add_argument("--init-index", type=int, default=0)
    ap.add_argument("--init-indices", default=None, help="Optional multi-trial init indices (e.g. '0-49' or '0,1,2,3,4'); overrides --init-index")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--max-steps", type=int, default=480)
    ap.add_argument("--mode", default="real2sim_3d", choices=("real2sim_3d", "rgb_ghost_only", "pivot_2d", "direct_6dof"))
    ap.add_argument("--no-affordance", action="store_true")
    ap.add_argument("--no-imagination-side", action="store_true")
    ap.add_argument("--no-magnitude", action="store_true")
    ap.add_argument("--no-wrist", action="store_true")
    ap.add_argument("--no-icl", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--active-view", dest="active_view", action="store_true", default=True, help="Enable zero-redundancy two-tier active viewpoint selection (default: on)")
    ap.add_argument("--no-active-view", dest="active_view", action="store_false", help="Explicitly disable active viewpoint selection ablation")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--reset-tool", dest="reset_tool", action="store_true", default=True, help="Allow VLM planner to invoke flexible 'reset' tool when needed (default: on)")
    ap.add_argument("--no-reset-tool", dest="reset_tool", action="store_false", help="Disable VLM-callable reset tool")
    ap.add_argument("--inter-skill-reset", dest="inter_skill_reset", action="store_true", default=False, help="Force unconditional arm reset after every completed skill (default: off; replaced by --reset-tool)")
    ap.add_argument("--no-inter-skill-reset", dest="inter_skill_reset", action="store_false", help="Disable automatic inter-skill arm reset")
    ap.add_argument("--keyframe-multiturn", dest="keyframe_multiturn", action="store_true", default=True, help="Enable bounded episodic keyframe multi-turn history in planner (default: on)")
    ap.add_argument("--no-keyframe-multiturn", dest="keyframe_multiturn", action="store_false", help="Disable episodic keyframe multi-turn history")
    ap.add_argument("--memory-bank", default=None, help="Directory for persistent cross-episode Visual-ICL memory")
    ap.add_argument("--record-memory", action="store_true", help="Record visually verified decisions into --memory-bank")
    ap.add_argument("--no-save-boards", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--vlm-url", default=None, help="Shared OpenAI-compatible vLLM/SGLang server URL (e.g. http://127.0.0.1:8123/v1)")
    ap.add_argument("--served-model", default="qwen38-27b", help="Served model name for --vlm-url")
    ap.add_argument("--vlm-python", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--affordance", default=None)
    ap.add_argument("--examples", default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gpu-memory-gib", default=None)
    ap.add_argument("--verify-replay", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [int(t.strip()) for t in args.tasks.split(",") if t.strip()]
    init_indices: list[int] = []
    if args.init_indices:
        for tok in args.init_indices.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a, b = tok.split("-", 1)
                init_indices.extend(range(int(a), int(b) + 1))
            else:
                init_indices.append(int(tok))
    else:
        init_indices = [int(args.init_index)]

    cfg = HarnessConfig(
        mode=args.mode,
        use_affordance=not args.no_affordance,
        use_imagination_side=not args.no_imagination_side,
        use_magnitude_stage=not args.no_magnitude,
        use_wrist_camera=not args.no_wrist,
        use_visual_icl=not args.no_icl,
        use_working_memory=not args.no_memory,
        record_long_term_memory=bool(args.record_memory),
        use_active_viewpoint=bool(args.active_view),
        use_adaptive_early_stop=not args.no_early_stop,
        use_reset_tool=bool(args.reset_tool),
        use_inter_skill_reset=bool(args.inter_skill_reset),
        use_keyframe_multiturn=bool(args.keyframe_multiturn),
        save_boards=not args.no_save_boards,
    )
    affordance = MultiOrientationAffordance(None if args.no_affordance else args.affordance)
    exp_bank = EpisodicExperienceBank(args.memory_bank) if (args.memory_bank and not args.no_memory) else None
    all_results = []

    def _write_summary() -> dict:
        lock_path = out / ".summary.lock"
        lock_fh = lock_path.open("a+", encoding="utf-8")
        try:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            # Aggregate ALL completed result.json files in `out` so multiple concurrent shards
            # (different --tasks or --init-indices) safely merge into one authoritative summary.json!
            merged: dict[tuple[int, int], dict] = {}
            for r in all_results:
                off = r["official"]
                merged[(int(off["task_index"]), int(off.get("init_index", 0)))] = r
            pat = re.compile(rf"^{re.escape(args.suite)}_t(\d+)_i(\d+)$")
            for child in out.iterdir():
                if not child.is_dir():
                    continue
                m = pat.match(child.name)
                if not m:
                    continue
                key = (int(m.group(1)), int(m.group(2)))
                if key in merged:
                    continue
                rf = child / "result.json"
                if rf.is_file():
                    try:
                        merged[key] = json.loads(rf.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            ordered_results = [merged[k] for k in sorted(merged.keys())]
            n_ok = sum(1 for r in ordered_results if r["official"]["official_check_success"])
            per_task: dict[str, dict[str, int | float]] = {}
            seen_inits: set[int] = set()
            for r in ordered_results:
                tk = str(r["official"]["task_index"])
                seen_inits.add(int(r["official"].get("init_index", 0)))
                entry = per_task.setdefault(tk, {"success": 0, "trials": 0})
                entry["trials"] += 1
                if r["official"]["official_check_success"]:
                    entry["success"] += 1
            for entry in per_task.values():
                entry["rate"] = round(entry["success"] / max(entry["trials"], 1), 4)
            summary = {
                "suite": args.suite,
                "mode": args.mode,
                "config": asdict(cfg),
                "success_count": n_ok,
                "total_tasks": len(ordered_results),
                "num_init_indices": max(len(seen_inits), len(init_indices)),
                "success_rate": round(n_ok / max(len(ordered_results), 1), 4),
                "per_task": per_task,
                "results": ordered_results,
            }
            tmp_path = out / f"summary.json.tmp.{os.getpid()}"
            tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            os.replace(tmp_path, out / "summary.json")
            return summary
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            lock_fh.close()

    pending_pairs: list[tuple[int, int]] = []
    for task_idx in tasks:
        for init_idx in init_indices:
            res_file = out / f"{args.suite}_t{task_idx}_i{init_idx}" / "result.json"
            if args.resume and res_file.is_file():
                rec = json.loads(res_file.read_text(encoding="utf-8"))
                all_results.append(rec)
                print(f"[resume] {args.suite} task={task_idx} init={init_idx}: cached success={rec['official']['official_check_success']}", flush=True)
            else:
                pending_pairs.append((task_idx, init_idx))

    if pending_pairs:
        trace_file = out / f"vlm_trace_p{os.getpid()}.jsonl" if len(tasks) < 10 else out / "vlm_trace.jsonl"
        if args.vlm_url:
            vlm_ctx = OpenAIVLMClient(
                args.vlm_url,
                served_model=args.served_model,
                examples_dir=None if args.no_icl else args.examples,
                trace_path=trace_file,
            )
        else:
            if not args.vlm_python or not args.model:
                raise ValueError("--vlm-python and --model are required unless --vlm-url is provided")
            vlm_ctx = WorkerVLMClient(
                args.vlm_python,
                args.model,
                examples_dir=None if args.no_icl else args.examples,
                trace_path=trace_file,
                load_in_8bit=args.load_in_8bit,
                load_in_4bit=args.load_in_4bit,
                gpu_memory_gib=args.gpu_memory_gib,
                project_root=ROOT,
            )
        with vlm_ctx as vlm:
            for task_idx, init_idx in pending_pairs:
                task_dir = out / f"{args.suite}_t{task_idx}_i{init_idx}"
                task_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                with LiberoEvalShell(
                    args.suite,
                    task_idx,
                    pro_root=args.libero_pro_root,
                    init_index=init_idx,
                    seed=args.seed,
                    image_size=args.image_size,
                    max_steps=args.max_steps,
                    include_wrist=not args.no_wrist,
                    include_depth=True,
                ) as shell:
                    print(f"[eval] {args.suite} task={task_idx} init={init_idx}: {shell.instruction}", flush=True)
                    harness = VisualChoiceHarness(vlm, affordance, cfg, out_dir=task_dir / "boards", experience_bank=exp_bank)
                    # Policy receives ONLY sandboxed adapter + language instruction!
                    report = harness.run_episode(shell.adapter, shell.instruction)
                    official = shell.evaluate_official()
                    actions = shell.recorded_actions

                elapsed = round(time.monotonic() - t0, 1)
                (task_dir / "actions.json").write_text(json.dumps(actions), encoding="utf-8")
                replay = None
                if args.verify_replay:
                    replay = verify_libero_replay(
                        args.suite, task_idx, actions, pro_root=args.libero_pro_root,
                        init_index=init_idx, seed=args.seed,
                        expected_success=bool(official["official_check_success"]),
                    )
                    (task_dir / "replay_verification.json").write_text(json.dumps(replay, indent=2), encoding="utf-8")

                rec = {
                    "elapsed_s": elapsed,
                    "official": official,
                    "report": asdict(report),
                    "replay": replay,
                }
                (task_dir / "result.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                all_results.append(rec)
                _write_summary()
                print(
                    f"  -> success={official['official_check_success']} "
                    f"steps={official['total_osc_steps']} vlm_calls={report.vlm_calls} "
                    f"elapsed={elapsed}s replay={replay['verified'] if replay else 'skip'}",
                    flush=True,
                )

    summary = _write_summary()
    print(f"Summary: {summary['success_count']}/{summary['total_tasks']} ({summary['success_rate'] * 100:.1f}%) -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
