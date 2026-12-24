"""Zero-Leakage RoboTwin Dual-Arm (Bimanual) Evaluator with Synchronized Demo Export."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:  # Windows local edit/import safety
    fcntl = None

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
from icml_harness.memory import EpisodicExperienceBank
from icml_harness.robotwin_adapter import RoboTwinEvalShell
from icml_harness.vlm_backend import OpenAIVLMClient, WorkerVLMClient


def _save_storyboard_from_boards(boards_dir: Path, out_png: Path, title: str, success: bool) -> None:
    imgs = sorted(boards_dir.glob("board_*.png"))
    if not imgs:
        return
    picks = [imgs[0], imgs[len(imgs) // 3], imgs[(2 * len(imgs)) // 3], imgs[-1]] if len(imgs) >= 4 else imgs
    loaded = [Image.open(p).convert("RGB").resize((560, 400), Image.Resampling.BILINEAR) for p in picks]
    cols = min(2, len(loaded))
    rows = (len(loaded) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 560 + 24, rows * 400 + 54), (18, 24, 28))
    from PIL import ImageDraw
    pen = ImageDraw.Draw(canvas)
    badge = "OFFICIAL SUCCESS" if success else "INCOMPLETE"
    pen.text((12, 12), f"RoboTwin Bimanual | {title} | {badge}", fill=(120, 245, 160) if success else (245, 190, 90))
    for i, im in enumerate(loaded):
        r, c = divmod(i, cols)
        canvas.paste(im, (12 + c * 560, 44 + r * 400))
    canvas.save(out_png)


def load_task_seeds_map(seeds_file: str | Path) -> dict[str, list[int]]:
    """Load per-task official seed lists from a JSON manifest (`{task: [seeds...]}` or `{task: {'seeds': [...]}}`)."""
    raw = json.loads(Path(seeds_file).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("tasks"), dict):
        raw = raw["tasks"]
    out: dict[str, list[int]] = {}
    for tname, entry in dict(raw).items():
        if isinstance(entry, dict):
            seq = entry.get("seeds") or []
        elif isinstance(entry, list):
            seq = entry
        else:
            continue
        out[str(tname)] = [int(s) for s in seq]
    return out


def aggregate_robotwin_summary(
    ordered: list[dict],
    *,
    task_config: str,
    mode: str,
    cfg_dict: dict,
) -> dict:
    """Aggregate official RoboTwin/RMBench metrics (Success Rate + Average max_reward)."""
    n_ok = sum(1 for r in ordered if (r.get("official") or {}).get("official_check_success"))
    plat = ordered[0]["official"].get("platform", "robotwin_aloha_bimanual") if ordered else "robotwin_aloha_bimanual"
    total_reward = 0.0
    per_task: dict[str, dict] = {}
    for r in ordered:
        off_r = r.get("official") or {}
        tn = str(off_r.get("task_name", ""))
        ok_r = bool(off_r.get("official_check_success"))
        rew_r = float(off_r.get("max_reward", 1.0 if ok_r else 0.0))
        total_reward += rew_r
        entry = per_task.setdefault(
            tn,
            {"success_count": 0, "trials": 0, "success_rate": 0.0, "total_max_reward": 0.0, "avg_max_reward": 0.0},
        )
        entry["trials"] += 1
        entry["total_max_reward"] += rew_r
        if ok_r:
            entry["success_count"] += 1
    for entry in per_task.values():
        trials = max(entry["trials"], 1)
        entry["success_rate"] = round(entry["success_count"] / trials, 4)
        entry["avg_max_reward"] = round(entry["total_max_reward"] / trials, 4)
        entry.pop("total_max_reward", None)
    return {
        "platform": plat,
        "task_config": task_config,
        "mode": mode,
        "config": cfg_dict,
        "success_count": n_ok,
        "total_tasks": len(ordered),
        "success_rate": round(n_ok / max(len(ordered), 1), 4),
        "avg_max_reward": round(total_reward / max(len(ordered), 1), 4),
        "per_task": per_task,
        "results": ordered,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="pick_dual_bottles,place_empty_cup,place_container_plate,click_bell")
    ap.add_argument("--robotwin-root", required=True)
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="Optional comma/range list of seeds, e.g. '0,1,2' or '0-9'")
    ap.add_argument("--seeds-file", default=None, help="Optional JSON manifest mapping task_name -> official seed list (overrides --seeds)")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--max-skills", type=int, default=16)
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
    ap.add_argument("--memory-bank", default=None)
    ap.add_argument("--record-memory", action="store_true")
    ap.add_argument("--no-save-boards", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--isolate-episodes", dest="isolate_episodes", action="store_true", default=False, help="Run each episode in a fresh child process so OS reclaims 100% of SAPIEN Vulkan/CUDA memory between seeds")
    ap.add_argument("--no-isolate-episodes", dest="isolate_episodes", action="store_false", help="Run all episodes in the current process")
    ap.add_argument("--episode-retries", type=int, default=2, help="Retries per episode on transient simulator/Vulkan error when --isolate-episodes is enabled")
    ap.add_argument("--vlm-url", default=None, help="Shared OpenAI-compatible vLLM/SGLang server URL")
    ap.add_argument("--served-model", default="qwen38-27b", help="Served model name for --vlm-url")
    ap.add_argument("--vlm-python", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--affordance", default=None)
    ap.add_argument("--examples", default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gpu-memory-gib", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds_by_task: dict[str, list[int]] | None = None
    if args.seeds_file:
        seeds_by_task = load_task_seeds_map(args.seeds_file)
    if args.seeds:
        default_seeds: list[int] = []
        for tok in str(args.seeds).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                default_seeds.extend(range(int(lo_s), int(hi_s) + 1))
            else:
                default_seeds.append(int(tok))
    else:
        default_seeds = [int(args.seed)]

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
        max_skills=int(args.max_skills),
        max_refine_iters=2,
        save_boards=not args.no_save_boards,
    )
    affordance = MultiOrientationAffordance(None if args.no_affordance else args.affordance)
    exp_bank = EpisodicExperienceBank(args.memory_bank) if (args.memory_bank and not args.no_memory) else None
    all_results: list[dict] = []

    def _write_summary() -> dict:
        lock_path = out / ".summary.lock"
        lock_fh = lock_path.open("a+", encoding="utf-8")
        try:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            merged: dict[tuple[str, int], dict] = {}
            for rfile in sorted(out.glob("*_s*/result.json")):
                try:
                    rec_f = json.loads(rfile.read_text(encoding="utf-8"))
                    off_f = rec_f.get("official") or {}
                    merged[(str(off_f.get("task_name", "")), int(off_f.get("seed", 0)))] = rec_f
                except Exception:
                    pass
            for rec_mem in all_results:
                off_m = rec_mem.get("official") or {}
                merged[(str(off_m.get("task_name", "")), int(off_m.get("seed", 0)))] = rec_mem
            ordered = [merged[k] for k in sorted(merged.keys())]
            summary = aggregate_robotwin_summary(
                ordered,
                task_config=args.task_config,
                mode=args.mode,
                cfg_dict=asdict(cfg),
            )
            tmp_path = out / f".summary.{time.time_ns()}.tmp"
            tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            tmp_path.replace(out / "summary.json")
            return summary
        finally:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()

    pending: list[tuple[str, int]] = []
    for tname in tasks:
        if seeds_by_task is not None:
            if tname not in seeds_by_task or not seeds_by_task[tname]:
                raise KeyError(f"Task '{tname}' missing from --seeds-file {args.seeds_file}")
            task_seeds = seeds_by_task[tname]
        else:
            task_seeds = default_seeds
        for seed in task_seeds:
            rfile = out / f"{tname}_s{seed}" / "result.json"
            if args.resume and rfile.is_file():
                rec = json.loads(rfile.read_text(encoding="utf-8"))
                all_results.append(rec)
                print(f"[resume] robotwin {tname} s{seed}: cached success={rec['official']['official_check_success']}", flush=True)
            else:
                pending.append((tname, seed))

    if pending and args.isolate_episodes and args.vlm_url:
        # Strip multi-episode flags from argv so each child executes exactly one (task, seed)
        # and releases 100% of SAPIEN Vulkan / CuRobo GPU memory on process exit.
        skip_with_val = {"--tasks", "--seed", "--seeds", "--seeds-file", "--episode-retries"}
        skip_bare = {"--isolate-episodes", "--no-isolate-episodes"}
        base_child_args: list[str] = []
        raw_argv = sys.argv[1:]
        i = 0
        while i < len(raw_argv):
            tok = raw_argv[i]
            if tok in skip_with_val:
                i += 2
                continue
            if any(tok.startswith(f"{k}=") for k in skip_with_val) or tok in skip_bare:
                i += 1
                continue
            base_child_args.append(tok)
            i += 1
        script_path = str(Path(__file__).resolve())
        max_attempts = max(1, 1 + int(args.episode_retries))
        for tname, seed in pending:
            rfile = out / f"{tname}_s{seed}" / "result.json"
            if args.resume and rfile.is_file():
                continue
            cmd = [
                sys.executable,
                "-u",
                script_path,
                *base_child_args,
                "--tasks",
                tname,
                "--seed",
                str(seed),
                "--no-isolate-episodes",
            ]
            for attempt in range(1, max_attempts + 1):
                proc = subprocess.run(cmd)
                if proc.returncode == 0 and rfile.is_file():
                    break
                print(
                    f"[isolate] task={tname} s{seed} attempt {attempt}/{max_attempts} failed (rc={proc.returncode})",
                    flush=True,
                )
                if attempt < max_attempts:
                    time.sleep(5.0)
    elif pending:
        if args.vlm_url:
            vlm_ctx = OpenAIVLMClient(
                args.vlm_url,
                served_model=args.served_model,
                examples_dir=None if args.no_icl else args.examples,
                trace_path=out / "vlm_trace.jsonl",
            )
        else:
            if not args.vlm_python or not args.model:
                raise ValueError("--vlm-python and --model are required unless --vlm-url is provided")
            vlm_ctx = WorkerVLMClient(
                args.vlm_python,
                args.model,
                examples_dir=None if args.no_icl else args.examples,
                trace_path=out / "vlm_trace.jsonl",
                load_in_8bit=args.load_in_8bit,
                load_in_4bit=args.load_in_4bit,
                gpu_memory_gib=args.gpu_memory_gib,
                project_root=ROOT,
            )
        with vlm_ctx as vlm:
            for tname, seed in pending:
                task_dir = out / f"{tname}_s{seed}"
                task_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                eff_max_steps = min(int(args.max_steps), 250) if tname == "observe_and_pickup" else int(args.max_steps)
                with RoboTwinEvalShell(
                    tname,
                    robotwin_root=args.robotwin_root,
                    task_config=args.task_config,
                    seed=seed,
                    max_steps=eff_max_steps,
                    include_wrist=not args.no_wrist,
                ) as shell:
                    print(f"[robotwin] task={tname} seed={seed}: {shell.instruction}", flush=True)
                    # Save initial head_camera RGB for visual inspection
                    f0 = shell.adapter.observe()
                    Image.fromarray(f0.primary.rgb).save(task_dir / "init_head.png")
                    harness = VisualChoiceHarness(vlm, affordance, cfg, out_dir=task_dir / "boards", experience_bank=exp_bank)
                    report = harness.run_episode(shell.adapter, shell.instruction)
                    f_end = shell.adapter.observe()
                    Image.fromarray(f_end.primary.rgb).save(task_dir / "final_head.png")
                    official = shell.evaluate_official()
                    actions = shell.recorded_actions

                elapsed = round(time.monotonic() - t0, 1)
                (task_dir / "actions.json").write_text(json.dumps(actions), encoding="utf-8")
                _save_storyboard_from_boards(
                    task_dir / "boards",
                    task_dir / "storyboard.png",
                    tname,
                    bool(official["official_check_success"]),
                )
                rec = {
                    "elapsed_s": elapsed,
                    "official": official,
                    "report": asdict(report),
                }
                (task_dir / "result.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                all_results.append(rec)
                _write_summary()
                print(
                    f"  -> task={tname} s{seed} success={official['official_check_success']} "
                    f"max_reward={official.get('max_reward', 0.0):.3f} "
                    f"ee_steps={official['total_ee_steps']} vlm_calls={report.vlm_calls} "
                    f"skills={report.completed_skills} elapsed={elapsed}s",
                    flush=True,
                )

    summary = _write_summary()
    print(
        f"RoboTwin Summary: {summary['success_count']}/{summary['total_tasks']} "
        f"({summary['success_rate'] * 100:.1f}%, avg_max_reward={summary['avg_max_reward']:.4f}) -> {out / 'summary.json'}"
    )


if __name__ == "__main__":
    main()
