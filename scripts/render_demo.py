"""Render publication-grade side-by-side MP4 / GIF / Storyboard demos from recorded LIBERO runs.

Replays the exact recorded official 7D OSC actions (`actions.json`) in a fresh LIBERO
environment (independent authenticity guarantee), composites synchronized:
  - Left top: Third-person `agentview` live rollout
  - Left bottom: Wrist `eye_in_hand` live rollout
  - Right: Synchronized 3D Real2Sim Visual-Choice Board (cyan 3D ghost + 3D point-cloud side view)
  - Header/footer telemetry: task instruction, step counter, zero-leakage & official replay badge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.imagination import _load_font


def _fit_panel(img: Image.Image, target_w: int, target_h: int, bg=(18, 24, 28)) -> Image.Image:
    out = Image.new("RGB", (target_w, target_h), bg)
    copy = img.copy()
    copy.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    x = (target_w - copy.width) // 2
    y = (target_h - copy.height) // 2
    out.paste(copy, (x, y))
    return out


def render_run_demo(
    run_task_dir: Path,
    out_prefix: Path,
    *,
    every: int = 2,
    fps: int = 12,
    settling_steps: int = 10,
) -> dict[str, str]:
    from libero.libero import benchmark as libero_benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    result = json.loads((run_task_dir / "result.json").read_text(encoding="utf-8"))
    actions = json.loads((run_task_dir / "actions.json").read_text(encoding="utf-8"))
    off = result["official"]
    rep = result["report"]
    replay_info = result.get("replay") or {}

    boards_dir = run_task_dir / "boards"
    board_paths = sorted(boards_dir.glob("board_*.png")) if boards_dir.is_dir() else []
    boards = [Image.open(p).convert("RGB") for p in board_paths]

    suite = off["suite"]
    task_idx = int(off["task_index"])
    init_idx = int(off["init_index"])
    seed = int(off["seed"])
    instr = off["instruction"]

    suite_cls = libero_benchmark.get_benchmark_dict()[suite]
    task_suite = suite_cls()
    task = task_suite.get_task(task_idx)
    bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=256,
        camera_widths=256,
        has_offscreen_renderer=True,
        camera_depths=False,
        camera_segmentations=None,
    )
    frames_out: list[np.ndarray] = []
    f_title = _load_font(18)
    f_sub = _load_font(14)
    f_badge = _load_font(15)

    try:
        env.seed(seed)
        env.reset()
        init_states = task_suite.get_task_init_states(task_idx)
        env.set_init_state(init_states[init_idx])
        for _ in range(settling_steps):
            env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        total_steps = len(actions)
        first_ok = None

        def _capture_composite(step_i: int, ok_now: bool) -> np.ndarray:
            sim = env.env.sim
            ag = np.ascontiguousarray(sim.render(width=256, height=256, camera_name="agentview")[::-1], dtype=np.uint8)
            wr = np.ascontiguousarray(sim.render(width=256, height=256, camera_name="robot0_eye_in_hand")[::-1], dtype=np.uint8)

            W, H = 960, 560
            header_h = 52
            canvas = Image.new("RGB", (W, H), (16, 22, 26))
            pen = ImageDraw.Draw(canvas)

            # Top banner
            pen.rectangle([0, 0, W, header_h], fill=(24, 34, 40))
            pen.text((14, 7), f"3D Real2Sim Visual-Choice Harness (Qwen3.8-VL-27B BF16, Zero-Leakage)", font=f_title, fill=(245, 248, 250))
            pen.text((14, 30), f"[{suite} t{task_idx}] {instr}", font=f_sub, fill=(145, 225, 228))

            # Status pill top-right
            if ok_now:
                pill_col, pill_txt = (34, 150, 84), "OFFICIAL SUCCESS"
            else:
                pill_col, pill_txt = (60, 95, 112), f"STEP {step_i:03d}/{total_steps:03d}"
            pen.rectangle([W - 180, 10, W - 12, 42], fill=pill_col)
            pen.text((W - 168, 17), pill_txt, font=f_badge, fill=(255, 255, 255))

            # Left column: AgentView (top) + WristCam (bottom)
            left_x, cam_sz = 12, 236
            ag_img = Image.fromarray(ag).resize((cam_sz, cam_sz), Image.Resampling.BILINEAR)
            wr_img = Image.fromarray(wr).resize((cam_sz, cam_sz), Image.Resampling.BILINEAR)
            canvas.paste(ag_img, (left_x, header_h + 10))
            pen.rectangle([left_x, header_h + 10, left_x + 124, header_h + 32], fill=(15, 20, 24))
            pen.text((left_x + 6, header_h + 13), "AgentView RGB", font=f_sub, fill=(240, 245, 245))

            canvas.paste(wr_img, (left_x, header_h + 10 + cam_sz + 10))
            pen.rectangle([left_x, header_h + 256, left_x + 114, header_h + 278], fill=(15, 20, 24))
            pen.text((left_x + 6, header_h + 259), "Wrist Camera", font=f_sub, fill=(240, 245, 245))

            # Right column: synchronized 3D Real2Sim choice board
            right_x = left_x + cam_sz + 14
            right_w = W - right_x - 12
            right_h = H - header_h - 36
            if boards:
                b_idx = min(len(boards) - 1, int(step_i * len(boards) / max(total_steps, 1)))
                board_panel = _fit_panel(boards[b_idx], right_w, right_h)
                canvas.paste(board_panel, (right_x, header_h + 10))
                pen.rectangle([right_x, header_h + 10, right_x + 280, header_h + 32], fill=(15, 20, 24))
                pen.text((right_x + 6, header_h + 13), f"3D Real2Sim Board ({b_idx + 1}/{len(boards)})", font=f_sub, fill=(245, 205, 80))

            # Bottom progress bar
            bar_y = H - 18
            pen.rectangle([12, bar_y, W - 12, H - 8], fill=(34, 46, 52))
            prog = step_i / max(total_steps, 1)
            fill_c = (46, 195, 110) if ok_now else (65, 215, 225)
            pen.rectangle([12, bar_y, 12 + int((W - 24) * prog), H - 8], fill=fill_c)
            return np.asarray(canvas, dtype=np.uint8)

        frames_out.append(_capture_composite(0, False))
        for idx, act in enumerate(actions, start=1):
            env.step([float(v) for v in act])
            ok_now = bool(env.check_success())
            if ok_now and first_ok is None:
                first_ok = idx
            if idx % every == 0 or idx == total_steps or (ok_now and idx == first_ok):
                frames_out.append(_capture_composite(idx, ok_now))
        # Hold final frame briefly so viewers can clearly see the finished state
        for _ in range(fps):
            frames_out.append(frames_out[-1])
    finally:
        env.close()

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    # Save GIF (universally playable everywhere)
    gif_path = out_prefix.with_suffix(".gif")
    pil_frames = [Image.fromarray(f).resize((768, 448), Image.Resampling.BILINEAR) for f in frames_out[::2]]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / max(fps // 2, 4)),
        loop=0,
        optimize=True,
    )
    outputs["gif"] = str(gif_path)

    # Save MP4 (try imageio / cv2)
    mp4_path = out_prefix.with_suffix(".mp4")
    saved_mp4 = False
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(mp4_path), fps=fps, codec="libx264", quality=8) as writer:
            for f in frames_out:
                writer.append_data(f)
        saved_mp4 = True
    except Exception:
        try:
            import cv2

            h, w = frames_out[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (w, h))
            for f in frames_out:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
            saved_mp4 = True
        except Exception:
            pass
    if saved_mp4:
        outputs["mp4"] = str(mp4_path)

    # Save 4-frame key milestone storyboard PNG
    sb_path = out_prefix.with_name(out_prefix.name + "_storyboard.png")
    pick_idx = np.linspace(0, len(frames_out) - fps - 1, 4, dtype=int)
    tiles = [Image.fromarray(frames_out[i]).resize((480, 280), Image.Resampling.LANCZOS) for i in pick_idx]
    sb = Image.new("RGB", (972, 572), (16, 22, 26))
    for k, t in enumerate(tiles):
        r, c = divmod(k, 2)
        sb.paste(t, (4 + c * 484, 4 + r * 284))
    sb.save(sb_path)
    outputs["storyboard"] = str(sb_path)
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="Task run directory containing result.json & actions.json")
    ap.add_argument("--out", required=True, help="Output file prefix (without extension)")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    outputs = render_run_demo(Path(args.run_dir), Path(args.out), every=args.every, fps=args.fps)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
