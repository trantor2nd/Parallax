"""Zero-Shot Parallax (v34b) Sim-to-Real Capability Evaluator for AgileX Piper+Pika & LimX TRON 2."""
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
except ImportError:  # Windows local tests
    fcntl = None  # type: ignore[assignment]

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
from icml_harness.real_robot_sim import RealRobotEvalShell, get_task_registry
from icml_harness.vlm_backend import OpenAIVLMClient


def _parse_int_list(spec: str | None) -> list[int]:
    if not spec:
        return []
    out: list[int] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(tok))
    return out


def _save_before_after_strip(
    init_cam: Image.Image,
    final_cam: Image.Image,
    init_ov: Image.Image,
    final_ov: Image.Image,
    out_png: Path,
    title: str,
    success: bool,
) -> None:
    sz = (360, 360)
    tiles = [
        ("Robot Cam (Init)", init_cam.resize(sz, Image.Resampling.BILINEAR)),
        ("Robot Cam (Final)", final_cam.resize(sz, Image.Resampling.BILINEAR)),
        ("3rd-Person (Init)", init_ov.resize(sz, Image.Resampling.BILINEAR)),
        ("3rd-Person (Final)", final_ov.resize(sz, Image.Resampling.BILINEAR)),
    ]
    canvas = Image.new("RGB", (sz[0] * 4 + 40, sz[1] + 68), (18, 24, 28))
    pen = ImageDraw.Draw(canvas)
    badge = "SUCCESS" if success else "INCOMPLETE"
    pen.text((12, 10), f"{title}  |  {badge}", fill=(120, 245, 160) if success else (245, 190, 95))
    for i, (lbl, im) in enumerate(tiles):
        x = 10 + i * (sz[0] + 6)
        pen.text((x, 34), lbl, fill=(220, 230, 238))
        canvas.paste(im, (x, 54))
    canvas.save(out_png)


def _write_locked_summary(out: Path, platform: str, cfg: HarnessConfig) -> dict:
    lock_path = out / ".summary.lock"
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        merged: dict[tuple[str, int], dict] = {}
        pat = re.compile(r"^(.+)_s(\d+)$")
        for child in out.iterdir():
            if not child.is_dir():
                continue
            m = pat.match(child.name)
            if not m:
                continue
            rf = child / "result.json"
            if not rf.is_file():
                continue
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                off = rec.get("official") or {}
                key = (str(off.get("task_name", m.group(1))), int(off.get("seed", int(m.group(2)))))
                merged[key] = rec
            except Exception:
                continue
        ordered = [merged[k] for k in sorted(merged.keys())]
        n_ok = sum(1 for r in ordered if (r.get("official") or {}).get("official_check_success"))
        per_task: dict[str, dict] = {}
        for r in ordered:
            off = r.get("official") or {}
            rep = r.get("report") or {}
            tn = str(off.get("task_name", ""))
            entry = per_task.setdefault(
                tn,
                {
                    "success_count": 0,
                    "trials": 0,
                    "arm_collision_free_count": 0,
                    "total_vlm_calls": 0,
                    "total_elapsed_s": 0.0,
                    "min_clearance_cm": None,
                },
            )
            entry["trials"] += 1
            if off.get("official_check_success"):
                entry["success_count"] += 1
            if off.get("arm_collision_free", True):
                entry["arm_collision_free_count"] += 1
            entry["total_vlm_calls"] += int(rep.get("vlm_calls", 0))
            entry["total_elapsed_s"] += float(r.get("elapsed_s", 0.0))
            if "min_arm_arm_clearance_m" in off:
                clr_cm = round(float(off["min_arm_arm_clearance_m"]) * 100.0, 2)
                if entry["min_clearance_cm"] is None or clr_cm < entry["min_clearance_cm"]:
                    entry["min_clearance_cm"] = clr_cm
        for entry in per_task.values():
            tr = max(int(entry["trials"]), 1)
            entry["success_rate"] = round(entry["success_count"] / tr, 4)
            entry["arm_collision_free_rate"] = round(entry["arm_collision_free_count"] / tr, 4)
            entry["mean_vlm_calls"] = round(entry["total_vlm_calls"] / tr, 2)
            entry["mean_elapsed_s"] = round(entry["total_elapsed_s"] / tr, 1)
            entry.pop("total_vlm_calls", None)
            entry.pop("total_elapsed_s", None)
        summary = {
            "platform": platform,
            "success_count": n_ok,
            "total_trials": len(ordered),
            "success_rate": round(n_ok / max(len(ordered), 1), 4),
            "per_task": per_task,
            "config": asdict(cfg),
            "results": ordered,
        }
        tmp = out / f"summary.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(out / "summary.json")
        return summary
    finally:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", required=True, choices=("piper_pika", "tron2_dach"))
    ap.add_argument("--assets-root", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0", help="Comma/range list of seeds, e.g. '0-19' or '0,1,2'")
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--max-skills", type=int, default=16)
    ap.add_argument("--vlm-url", required=True)
    ap.add_argument("--served-model", default="qwen38-27b")
    ap.add_argument("--affordance", default=None)
    ap.add_argument("--examples", default=None)
    ap.add_argument("--active-view", dest="active_view", action="store_true", default=True, help="Enable zero-redundancy two-tier active viewpoint selection (default: on)")
    ap.add_argument("--no-active-view", dest="active_view", action="store_false", help="Explicitly disable active viewpoint selection")
    ap.add_argument("--no-save-boards", action="store_true")
    ap.add_argument("--record-video", action="store_true", help="Record side-by-side MP4 video for each task rollout")
    ap.add_argument("--video-seeds", default=None, help="Optional comma/range subset of seeds to record MP4 videos for (e.g. '0')")
    ap.add_argument("--video-fps", type=int, default=15)
    ap.add_argument("--video-stride", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = get_task_registry(args.platform)
    tasks = list(reg.keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = _parse_int_list(args.seeds) or [0]
    video_seeds = set(_parse_int_list(args.video_seeds)) if args.video_seeds is not None else None

    cfg = HarnessConfig(
        mode="real2sim_3d",
        use_affordance=True,
        use_imagination_side=True,
        use_magnitude_stage=True,
        use_wrist_camera=True,
        use_visual_icl=bool(args.examples),
        use_working_memory=True,
        use_active_viewpoint=bool(args.active_view),
        use_adaptive_early_stop=True,
        use_reset_tool=True,
        use_inter_skill_reset=False,
        use_keyframe_multiturn=True,
        max_skills=int(args.max_skills),
        max_refine_iters=2,
        save_boards=not args.no_save_boards,
    )
    affordance = MultiOrientationAffordance(args.affordance)

    with OpenAIVLMClient(
        args.vlm_url,
        served_model=args.served_model,
        examples_dir=args.examples,
        trace_path=out / f"vlm_trace_p{os.getpid()}.jsonl",
    ) as vlm:
        for tname in tasks:
            for seed in seeds:
                tdir = out / f"{tname}_s{seed}"
                tdir.mkdir(parents=True, exist_ok=True)
                rfile = tdir / "result.json"
                if args.resume and rfile.is_file():
                    rec = json.loads(rfile.read_text(encoding="utf-8"))
                    print(f"[resume] {args.platform} {tname} s{seed}: success={rec['official']['official_check_success']}", flush=True)
                    continue

                do_vid = bool(args.record_video) and (video_seeds is None or seed in video_seeds)
                t0 = time.monotonic()
                with RealRobotEvalShell(
                    args.platform,
                    tname,
                    assets_root=args.assets_root,
                    seed=seed,
                    image_size=args.image_size,
                    max_steps=args.max_steps,
                    include_wrist=True,
                    record_video_frames=do_vid,
                    video_stride=int(args.video_stride),
                ) as shell:
                    print(f"[{args.platform}] task={tname} seed={seed}: {shell.instruction}", flush=True)
                    f0 = shell.adapter.observe()
                    im0 = Image.fromarray(f0.primary.rgb)
                    ov0 = Image.fromarray(shell.render_overview_rgb())
                    if do_vid or not args.no_save_boards or seed == 0:
                        im0.save(tdir / "init_robot_cam.png")
                        ov0.save(tdir / "init_overview.png")
                    if do_vid:
                        for _ in range(10):
                            shell.capture_video_frame(0, banner="INIT")

                    harness = VisualChoiceHarness(vlm, affordance, cfg, out_dir=tdir / "boards")
                    report = harness.run_episode(shell.adapter, shell.instruction)

                    f_end = shell.adapter.observe()
                    im1 = Image.fromarray(f_end.primary.rgb)
                    ov1 = Image.fromarray(shell.render_overview_rgb())
                    if do_vid or not args.no_save_boards or seed == 0:
                        im1.save(tdir / "final_robot_cam.png")
                        ov1.save(tdir / "final_overview.png")
                    official = shell.evaluate_official()
                    if do_vid:
                        tag = "OFFICIAL SUCCESS" if official["official_check_success"] else "INCOMPLETE"
                        for _ in range(18):
                            shell.capture_video_frame(banner=tag)
                        vpath = shell.save_video(tdir / f"{args.platform}_{tname}_s{seed}.mp4", fps=int(args.video_fps))
                        if vpath is not None:
                            print(f"  [video] saved {vpath} ({len(shell._video_frames)} frames)", flush=True)

                elapsed = round(time.monotonic() - t0, 1)
                if do_vid or not args.no_save_boards or seed == 0:
                    _save_before_after_strip(
                        im0, im1, ov0, ov1, tdir / "comparison.png",
                        f"{args.platform} | {tname} (s{seed})",
                        bool(official["official_check_success"]),
                    )
                rec = {"elapsed_s": elapsed, "official": official, "report": asdict(report)}
                rfile.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                _write_locked_summary(out, args.platform, cfg)
                safety_msg = ""
                if "arm_arm_collision_steps" in official:
                    safety_msg = (
                        f" arm_col={official['arm_arm_collision_steps']} "
                        f"min_clr={float(official['min_arm_arm_clearance_m']) * 100.0:.1f}cm"
                    )
                print(
                    f"  -> {args.platform} {tname} s{seed}: success={official['official_check_success']}{safety_msg} "
                    f"steps={official['total_steps']} vlm_calls={report.vlm_calls} "
                    f"skills={report.completed_skills} elapsed={elapsed}s",
                    flush=True,
                )

    summary = _write_locked_summary(out, args.platform, cfg)
    print(f"SUMMARY [{args.platform}]: {summary['success_count']}/{summary['total_trials']} ({summary['success_rate']*100:.1f}%) -> {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
