"""Deterministic Zero-VLM Execution Video Exporter (H.264 MP4) for LIBERO, LIBERO-PRO, RoboTwin 2.0, and RMBench.

Replays recorded `actions.json` action streams in the exact simulator environment and writes
browser-playable H.264 `.mp4` videos with multi-view camera tiling and a crisp status HUD.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _compose_hud_frame(
    views: list[tuple[str, np.ndarray]],
    *,
    header: str,
    step_text: str,
    success: bool,
    step_ok_now: bool,
    canvas_w: int = 640,
    tile_h: int = 256,
) -> np.ndarray:
    """Compose side-by-side multi-view RGB frame with an even-dimension H.264-safe HUD header."""
    header_h = 48
    n = len(views)
    tile_w = canvas_w // max(n, 1)
    # Ensure H.264 yuv420p even dimensions (multiples of 16 for universal player compatibility)
    w_out = ((tile_w * n + 15) // 16) * 16
    h_out = ((header_h + tile_h + 15) // 16) * 16
    canvas = Image.new("RGB", (w_out, h_out), (18, 22, 28))
    pen = ImageDraw.Draw(canvas)

    badge_color = (60, 210, 120) if (success or step_ok_now) else (240, 175, 70)
    badge_text = "SUCCESS" if success else ("SOLVED" if step_ok_now else "INCOMPLETE")
    pen.rectangle([0, 0, w_out, header_h], fill=(24, 30, 38))
    pen.text((10, 6), header[:84], fill=(235, 240, 248))
    pen.text((10, 26), step_text, fill=(175, 190, 210))
    bx0 = w_out - 108
    pen.rounded_rectangle([bx0, 10, w_out - 10, 36], radius=6, fill=badge_color)
    pen.text((bx0 + 14, 17), badge_text, fill=(15, 20, 24))

    for idx, (label, rgb) in enumerate(views):
        im = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        x0 = idx * tile_w
        canvas.paste(im, (x0, header_h))
        pen.rectangle([x0 + 4, header_h + 4, x0 + 4 + len(label) * 7 + 10, header_h + 22], fill=(15, 20, 26))
        pen.text((x0 + 9, header_h + 7), label, fill=(230, 240, 250))

    return np.asarray(canvas, dtype=np.uint8)


def _write_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=7,
        macro_block_size=16,
    ) as writer:
        for fr in frames:
            writer.append_data(fr)


def export_libero_run(
    run_dir: Path,
    out_dir: Path,
    *,
    pro_root: str | None = None,
    stride: int = 2,
    fps: int = 20,
    tag_prefix: str = "",
) -> list[dict]:
    from icml_harness.libero_adapter import LiberoEvalShell

    manifest: list[dict] = []
    task_dirs = sorted([p for p in run_dir.iterdir() if p.is_dir() and (p / "actions.json").is_file() and (p / "result.json").is_file()])
    for td in task_dirs:
        res = json.loads((td / "result.json").read_text(encoding="utf-8"))
        off = res["official"]
        suite = off["suite"]
        task_idx = int(off["task_index"])
        init_idx = int(off.get("init_index", 0))
        seed = int(off.get("seed", 0))
        ok_final = bool(off["official_check_success"])
        instr = str(off["instruction"])
        actions = json.loads((td / "actions.json").read_text(encoding="utf-8"))

        status_tag = "OK" if ok_final else "FAIL"
        fname = f"{tag_prefix}{suite}_t{task_idx}_{status_tag}.mp4"
        out_mp4 = out_dir / fname
        if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            print(f"[skip] {out_mp4.name}", flush=True)
            manifest.append({
                "file": str(out_mp4.relative_to(out_dir.parent)),
                "benchmark": "LIBERO-PRO" if pro_root else "LIBERO",
                "suite": suite,
                "task": f"t{task_idx}",
                "instruction": instr,
                "success": ok_final,
                "steps": len(actions),
                "skills": len(res.get("report", {}).get("completed_skills", [])),
            })
            continue

        t0 = time.monotonic()
        frames: list[np.ndarray] = []
        with LiberoEvalShell(
            suite,
            task_idx,
            pro_root=pro_root,
            init_index=init_idx,
            seed=seed,
            image_size=256,
            max_steps=max(len(actions) + 10, 480),
            include_wrist=True,
            include_depth=False,
        ) as shell:
            f0 = shell.adapter.observe()
            frames.append(
                _compose_hud_frame(
                    [("agentview", f0.views["agentview"].rgb), ("wrist", f0.views["eye_in_hand"].rgb)],
                    header=f"{suite} t{task_idx} | {instr}",
                    step_text=f"Step 0 / {len(actions)}",
                    success=ok_final,
                    step_ok_now=False,
                )
            )
            solved_now = False
            for idx, act in enumerate(actions, 1):
                shell._env.step(act)
                if not solved_now and shell._env.check_success():
                    solved_now = True
                if idx % stride == 0 or idx == len(actions):
                    fr = shell.adapter.observe()
                    frames.append(
                        _compose_hud_frame(
                            [("agentview", fr.views["agentview"].rgb), ("wrist", fr.views["eye_in_hand"].rgb)],
                            header=f"{suite} t{task_idx} | {instr}",
                            step_text=f"Step {idx} / {len(actions)}",
                            success=ok_final,
                            step_ok_now=solved_now,
                        )
                    )
            # Hold final frame briefly (~0.6s) so viewer clearly sees final state
            for _ in range(max(1, fps // 2)):
                frames.append(frames[-1])

        _write_mp4(frames, out_mp4, fps=fps)
        dt = time.monotonic() - t0
        print(f"[libero] {out_mp4.name} | {len(frames)} frames | {dt:.1f}s", flush=True)
        manifest.append({
            "file": str(out_mp4.relative_to(out_dir.parent)),
            "benchmark": "LIBERO-PRO" if pro_root else "LIBERO",
            "suite": suite,
            "task": f"t{task_idx}",
            "instruction": instr,
            "success": ok_final,
            "steps": len(actions),
            "skills": len(res.get("report", {}).get("completed_skills", [])),
        })
    return manifest


def export_robotwin_run(
    run_dir: Path,
    out_dir: Path,
    *,
    robotwin_root: str,
    benchmark_label: str,
    only_tasks: set[str] | None = None,
    fps: int = 8,
    tag_prefix: str = "",
) -> list[dict]:
    from icml_harness.robotwin_adapter import RoboTwinEvalShell

    manifest: list[dict] = []
    task_dirs = sorted([p for p in run_dir.iterdir() if p.is_dir() and (p / "actions.json").is_file() and (p / "result.json").is_file()])
    for td in task_dirs:
        res = json.loads((td / "result.json").read_text(encoding="utf-8"))
        off = res["official"]
        tname = str(off["task_name"])
        if only_tasks and tname not in only_tasks:
            continue
        seed = int(off.get("seed", 0))
        task_cfg = str(off.get("task_config", "demo_clean"))
        ok_final = bool(off["official_check_success"])
        instr = str(off["instruction"])
        actions = json.loads((td / "actions.json").read_text(encoding="utf-8"))

        status_tag = "OK" if ok_final else "FAIL"
        fname = f"{tag_prefix}{tname}_s{seed}_{status_tag}.mp4"
        out_mp4 = out_dir / fname
        if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            print(f"[skip] {out_mp4.name}", flush=True)
            manifest.append({
                "file": str(out_mp4.relative_to(out_dir.parent)),
                "benchmark": benchmark_label,
                "suite": task_cfg,
                "task": f"{tname} (s{seed})",
                "instruction": instr,
                "success": ok_final,
                "steps": len(actions),
                "skills": len(res.get("report", {}).get("completed_skills", [])),
            })
            continue

        t0 = time.monotonic()
        frames: list[np.ndarray] = []
        with RoboTwinEvalShell(
            tname,
            robotwin_root=robotwin_root,
            task_config=task_cfg,
            seed=seed,
            max_steps=max(len(actions) + 25, 200),
            instruction=instr,
            include_wrist=True,
        ) as shell:
            # Ensure simulator step_lim accommodates full replay stream (incl. initial hold steps)
            shell._env.step_lim = max(int(getattr(shell._env, "step_lim", 200)), len(actions) + 40)

            def _grab_views() -> list[tuple[str, np.ndarray]]:
                obs = shell._env.get_obs()["observation"]
                vs = [("head_camera", obs["head_camera"]["rgb"])]
                if "left_camera" in obs:
                    vs.append(("left_wrist", obs["left_camera"]["rgb"]))
                if "right_camera" in obs:
                    vs.append(("right_wrist", obs["right_camera"]["rgb"]))
                return vs

            frames.append(
                _compose_hud_frame(
                    _grab_views(),
                    header=f"{benchmark_label} | {tname} (s{seed})",
                    step_text=f"EE Step 0 / {len(actions)} | {instr[:52]}",
                    success=ok_final,
                    step_ok_now=False,
                    canvas_w=768,
                    tile_h=224,
                )
            )
            solved_now = False
            for idx, act in enumerate(actions, 1):
                shell._env.take_action(np.asarray(act, dtype=np.float64), action_type="ee")
                if not solved_now and bool(getattr(shell._env, "eval_success", False)):
                    solved_now = True
                # Capture every action (and subsample stationary hold steps slightly to keep video snappy)
                if idx <= 20 and idx % 4 != 0 and idx != 20:
                    continue
                frames.append(
                    _compose_hud_frame(
                        _grab_views(),
                        header=f"{benchmark_label} | {tname} (s{seed})",
                        step_text=f"EE Step {idx} / {len(actions)} | {instr[:52]}",
                        success=ok_final,
                        step_ok_now=solved_now,
                        canvas_w=768,
                        tile_h=224,
                    )
                )
            for _ in range(max(1, fps)):
                frames.append(frames[-1])

        _write_mp4(frames, out_mp4, fps=fps)
        dt = time.monotonic() - t0
        print(f"[{benchmark_label}] {out_mp4.name} | {len(frames)} frames | {dt:.1f}s", flush=True)
        manifest.append({
            "file": str(out_mp4.relative_to(out_dir.parent)),
            "benchmark": benchmark_label,
            "suite": task_cfg,
            "task": f"{tname} (s{seed})",
            "instruction": instr,
            "success": ok_final,
            "steps": len(actions),
            "skills": len(res.get("report", {}).get("completed_skills", [])),
        })
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", required=True, choices=("libero", "robotwin"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pro-root", default=None)
    ap.add_argument("--robotwin-root", default=None)
    ap.add_argument("--benchmark-label", default="RMBench")
    ap.add_argument("--only-tasks", default=None)
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--manifest-out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.kind == "libero":
        items = export_libero_run(
            Path(args.run_dir),
            out_dir,
            pro_root=args.pro_root,
            stride=args.stride,
            fps=args.fps,
            tag_prefix=args.tag_prefix,
        )
    else:
        only = {t.strip() for t in args.only_tasks.split(",") if t.strip()} if args.only_tasks else None
        items = export_robotwin_run(
            Path(args.run_dir),
            out_dir,
            robotwin_root=args.robotwin_root,
            benchmark_label=args.benchmark_label,
            only_tasks=only,
            fps=args.fps,
            tag_prefix=args.tag_prefix,
        )

    if args.manifest_out:
        mp = Path(args.manifest_out)
        prev = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else []
        prev.extend(items)
        mp.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
