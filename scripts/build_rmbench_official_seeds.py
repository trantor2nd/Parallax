"""Build the exact official RMBench 10-task x 100-seed test manifest.

Replicates `third_party/RMBench/scripts/eval_policy.py` identically:
  - task_config: demo_clean (`env_cfg/task_config/demo_clean.yml`)
  - st_seed = 100000 * (1 + seed_offset)  [default seed_offset=0 -> 100000]
  - test_num = 100 valid expert-checked test seeds per task
  - For each candidate `now_seed`, runs `TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)`
    and `TASK_ENV.play_once()` with `render_freq=0`, accepting the seed iff `TASK_ENV.plan_success and TASK_ENV.check_success()`
    and skipping `UnStableError` / exceptions cleanly.
  - Saves atomically after each task completes (`--resume` safe) and cleanly terminates CuRobo worker procs.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
import yaml


OFFICIAL_RMBENCH_TASKS: list[str] = [
    "observe_and_pickup",
    "put_back_block",
    "rearrange_blocks",
    "press_button",
    "blocks_ranking_try",
    "battery_try",
    "swap_blocks",
    "swap_T",
    "cover_blocks",
    "place_block_mat",
]


def _terminate_env_workers(env) -> None:
    robot = getattr(env, "robot", None)
    if robot is not None:
        for attr in ("left_proc", "right_proc"):
            proc = getattr(robot, attr, None)
            if proc is not None and hasattr(proc, "is_alive") and proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=3.0)
                except Exception:
                    pass


def _build_official_args(rmbench_root: Path, task_name: str, task_config: str) -> dict:
    cfg_dir = rmbench_root / "env_cfg" / "task_config"
    with open(cfg_dir / f"{task_config}.yml", "r", encoding="utf-8") as fh:
        args = yaml.load(fh.read(), Loader=yaml.FullLoader)
    with open(cfg_dir / "_embodiment_config.yml", "r", encoding="utf-8") as fh:
        emb_cfg = yaml.load(fh.read(), Loader=yaml.FullLoader)
    with open(cfg_dir / "_camera_config.yml", "r", encoding="utf-8") as fh:
        cam_cfg = yaml.load(fh.read(), Loader=yaml.FullLoader)

    args["task_name"] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = "official_seed_manifest"

    head_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cam_cfg[head_type]["h"]
    args["head_camera_w"] = cam_cfg[head_type]["w"]

    emb_type = args.get("embodiment")
    if len(emb_type) == 1:
        robot_file = emb_cfg[emb_type[0]]["file_path"]
        args["left_robot_file"] = robot_file
        args["right_robot_file"] = robot_file
        args["dual_arm_embodied"] = True
    elif len(emb_type) == 3:
        args["left_robot_file"] = emb_cfg[emb_type[0]]["file_path"]
        args["right_robot_file"] = emb_cfg[emb_type[1]]["file_path"]
        args["embodiment_dis"] = emb_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"Unexpected embodiment config: {emb_type}")

    with open(Path(args["left_robot_file"]) / "config.yml", "r", encoding="utf-8") as fh:
        args["left_embodiment_config"] = yaml.load(fh.read(), Loader=yaml.FullLoader)
    with open(Path(args["right_robot_file"]) / "config.yml", "r", encoding="utf-8") as fh:
        args["right_embodiment_config"] = yaml.load(fh.read(), Loader=yaml.FullLoader)

    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0
    return args


def collect_official_seeds_for_task(
    rmbench_root: Path,
    task_name: str,
    *,
    task_config: str = "demo_clean",
    st_seed: int = 100000,
    test_num: int = 100,
) -> dict:
    """Run exact official `eval_policy.py` expert-check seed filtering for one RMBench task."""
    prev_cwd = os.getcwd()
    if str(rmbench_root) not in sys.path:
        sys.path.insert(0, str(rmbench_root))
    os.chdir(str(rmbench_root))
    t0 = time.monotonic()
    env = None
    try:
        from envs.utils.create_actor import UnStableError

        args = _build_official_args(rmbench_root, task_name, task_config)
        mod = importlib.import_module(f"envs.{task_name}")
        env = getattr(mod, task_name)()
        clear_cache_freq = max(1, int(args.get("clear_cache_freq", 10)))

        accepted: list[int] = []
        skipped_unstable = 0
        skipped_error = 0
        skipped_plan_fail = 0
        now_seed = int(st_seed)
        now_id = 0

        while len(accepted) < test_num:
            try:
                env.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                env.play_once()
                env.close_env()
            except UnStableError:
                try:
                    env.close_env()
                except Exception:
                    pass
                skipped_unstable += 1
                now_seed += 1
                continue
            except Exception as exc:
                try:
                    env.close_env()
                except Exception:
                    pass
                skipped_error += 1
                print(f"  [{task_name}] seed={now_seed} exception: {type(exc).__name__}: {exc}", flush=True)
                now_seed += 1
                continue

            ok = bool(getattr(env, "plan_success", False) and env.check_success())
            if ok:
                accepted.append(now_seed)
                now_id += 1
                if len(accepted) % clear_cache_freq == 0:
                    try:
                        env.close_env(clear_cache=True)
                    except Exception:
                        pass
                if len(accepted) % 10 == 0 or len(accepted) == test_num:
                    print(
                        f"  [{task_name}] {len(accepted)}/{test_num} valid seeds "
                        f"(last_seed={now_seed}, unstable={skipped_unstable}, plan_fail={skipped_plan_fail}, err={skipped_error}, "
                        f"elapsed={time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
            else:
                skipped_plan_fail += 1
            now_seed += 1

        return {
            "task_name": task_name,
            "task_config": task_config,
            "st_seed": int(st_seed),
            "test_num": int(test_num),
            "seeds": accepted,
            "last_checked_seed": now_seed - 1,
            "skipped_unstable": skipped_unstable,
            "skipped_plan_fail": skipped_plan_fail,
            "skipped_error": skipped_error,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
    finally:
        if env is not None:
            _terminate_env_workers(env)
            try:
                env.close_env(clear_cache=True)
            except Exception:
                pass
        gc.collect()
        os.chdir(prev_cwd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rmbench-root", required=True)
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--tasks", default=",".join(OFFICIAL_RMBENCH_TASKS))
    ap.add_argument("--st-seed", type=int, default=100000)
    ap.add_argument("--test-num", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rmbench_root = Path(args.rmbench_root).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    manifest: dict = {
        "protocol": "RMBench official eval_policy.py (is_test=True, expert_check=True)",
        "task_config": args.task_config,
        "st_seed": int(args.st_seed),
        "test_num": int(args.test_num),
        "tasks": {},
    }
    if args.resume and out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("tasks"), dict):
                manifest["tasks"].update(existing["tasks"])
        except Exception:
            pass

    for tname in tasks:
        prev = manifest["tasks"].get(tname)
        if args.resume and isinstance(prev, dict) and len(prev.get("seeds") or []) >= int(args.test_num):
            print(f"[resume] {tname}: already has {len(prev['seeds'])} official seeds", flush=True)
            continue
        print(f"[build] Collecting {args.test_num} official seeds for {tname} (st_seed={args.st_seed})...", flush=True)
        entry = collect_official_seeds_for_task(
            rmbench_root,
            tname,
            task_config=args.task_config,
            st_seed=int(args.st_seed),
            test_num=int(args.test_num),
        )
        manifest["tasks"][tname] = entry
        tmp = out_path.with_suffix(f".{time.time_ns()}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(out_path)
        print(f"[saved] {tname} -> {out_path} ({len(entry['seeds'])} seeds)", flush=True)

    print(f"DONE: {len(manifest['tasks'])} tasks saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
