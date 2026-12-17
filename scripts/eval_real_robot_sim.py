"""Zero-Shot Parallax (v34b) Sim-to-Real Capability Evaluator for AgileX Piper+Pika & LimX TRON 2."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.affordance import MultiOrientationAffordance
from icml_harness.harness_policy import HarnessConfig, VisualChoiceHarness
from icml_harness.real_robot_sim import RealRobotEvalShell, get_task_registry
from icml_harness.vlm_backend import OpenAIVLMClient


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", required=True, choices=("piper_pika", "tron2_dach"))
    ap.add_argument("--assets-root", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--max-skills", type=int, default=16)
    ap.add_argument("--vlm-url", required=True)
    ap.add_argument("--served-model", default="qwen38-27b")
    ap.add_argument("--affordance", default=None)
    ap.add_argument("--examples", default=None)
    ap.add_argument("--no-save-boards", action="store_true")
    ap.add_argument("--record-video", action="store_true", help="Record side-by-side MP4 video for each task rollout")
    ap.add_argument("--video-fps", type=int, default=15)
    ap.add_argument("--video-stride", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = get_task_registry(args.platform)
    tasks = list(reg.keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]

    cfg = HarnessConfig(
        mode="real2sim_3d",
        use_affordance=True,
        use_imagination_side=True,
        use_magnitude_stage=True,
        use_wrist_camera=True,
        use_visual_icl=bool(args.examples),
        use_working_memory=True,
        use_active_viewpoint=False,
        use_adaptive_early_stop=True,
        use_reset_tool=True,
        use_inter_skill_reset=False,
        use_keyframe_multiturn=True,
        max_skills=int(args.max_skills),
        max_refine_iters=2,
        save_boards=not args.no_save_boards,
    )
    affordance = MultiOrientationAffordance(args.affordance)
    results: list[dict] = []

    with OpenAIVLMClient(
        args.vlm_url,
        served_model=args.served_model,
        examples_dir=args.examples,
        trace_path=out / "vlm_trace.jsonl",
    ) as vlm:
        for tname in tasks:
            for seed in seeds:
                tdir = out / f"{tname}_s{seed}"
                tdir.mkdir(parents=True, exist_ok=True)
                rfile = tdir / "result.json"
                if args.resume and rfile.is_file():
                    rec = json.loads(rfile.read_text(encoding="utf-8"))
                    results.append(rec)
                    print(f"[resume] {args.platform} {tname} s{seed}: success={rec['official']['official_check_success']}", flush=True)
                    continue

                t0 = time.monotonic()
                with RealRobotEvalShell(
                    args.platform,
                    tname,
                    assets_root=args.assets_root,
                    seed=seed,
                    image_size=args.image_size,
                    max_steps=args.max_steps,
                    include_wrist=True,
                    record_video_frames=bool(args.record_video),
                    video_stride=int(args.video_stride),
                ) as shell:
                    print(f"[{args.platform}] task={tname} seed={seed}: {shell.instruction}", flush=True)
                    f0 = shell.adapter.observe()
                    im0 = Image.fromarray(f0.primary.rgb)
                    ov0 = Image.fromarray(shell.render_overview_rgb())
                    im0.save(tdir / "init_robot_cam.png")
                    ov0.save(tdir / "init_overview.png")
                    if args.record_video:
                        for _ in range(10):
                            shell.capture_video_frame(0, banner="INIT")

                    harness = VisualChoiceHarness(vlm, affordance, cfg, out_dir=tdir / "boards")
                    report = harness.run_episode(shell.adapter, shell.instruction)

                    f_end = shell.adapter.observe()
                    im1 = Image.fromarray(f_end.primary.rgb)
                    ov1 = Image.fromarray(shell.render_overview_rgb())
                    im1.save(tdir / "final_robot_cam.png")
                    ov1.save(tdir / "final_overview.png")
                    official = shell.evaluate_official()
                    if args.record_video:
                        tag = "OFFICIAL SUCCESS" if official["official_check_success"] else "INCOMPLETE"
                        for _ in range(18):
                            shell.capture_video_frame(banner=tag)
                        vpath = shell.save_video(tdir / f"{args.platform}_{tname}_s{seed}.mp4", fps=int(args.video_fps))
                        if vpath is not None:
                            print(f"  [video] saved {vpath} ({len(shell._video_frames)} frames)", flush=True)

                elapsed = round(time.monotonic() - t0, 1)
                _save_before_after_strip(
                    im0, im1, ov0, ov1, tdir / "comparison.png",
                    f"{args.platform} | {tname} (s{seed})",
                    bool(official["official_check_success"]),
                )
                rec = {"elapsed_s": elapsed, "official": official, "report": asdict(report)}
                rfile.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                results.append(rec)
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

    n_ok = sum(1 for r in results if (r.get("official") or {}).get("official_check_success"))
    summary = {
        "platform": args.platform,
        "success_count": n_ok,
        "total_trials": len(results),
        "success_rate": round(n_ok / max(len(results), 1), 4),
        "config": asdict(cfg),
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SUMMARY [{args.platform}]: {n_ok}/{len(results)} ({summary['success_rate']*100:.1f}%) -> {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
