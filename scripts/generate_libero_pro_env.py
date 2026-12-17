"""Generate mild, physics-verified LIBERO-PRO *_env suites (50 pruned init states each)
strictly inside our own project directory, and assemble a unified 5x4 root with read-only
symlinks to the existing 16 suites (object / swap / lan / task).

Zero files are written outside `--out-root`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch


# Mild standard-height tabletop environment replacements using official LIBERO-PRO EnvironmentReplacePerturbator:
# avoids dropping tabletop scenes onto low/dark floor or knee-high 0.41m coffee tables while genuinely changing
# table surface, room background, walls, and lighting (kitchen_table is 0.90m, matching main_table height).
MILD_TARGET_ENV = {
    "main_table": "kitchen_table",
    "kitchen_table": "main_table",
    "living_room_table": "kitchen_table",
    "study_table": "kitchen_table",
    "floor": "kitchen_table",
}


def generate_env_suites(
    *,
    libero_pro_src: Path,
    base_bddl_root: Path,
    existing_4x4_root: Path,
    out_root: Path,
    num_inits: int = 50,
    seed: int = 0,
    suites: tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10"),
) -> None:
    sys.path.insert(0, str(libero_pro_src))
    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from perturbation import BDDLParser, EnvironmentReplacePerturbator

    ood_env_yaml = libero_pro_src / "libero_ood" / "ood_environment.yaml"
    out_bddl = out_root / "bddl_files"
    out_init = out_root / "init_files"
    out_bddl.mkdir(parents=True, exist_ok=True)
    out_init.mkdir(parents=True, exist_ok=True)

    # 1. Symlink existing 16 suites (read-only) from existing_4x4_root
    for sub in ("bddl_files", "init_files"):
        src_parent = existing_4x4_root / sub
        dst_parent = out_root / sub
        for child in sorted(src_parent.iterdir()):
            if child.is_dir():
                link = dst_parent / child.name
                if not link.exists() and not link.is_symlink():
                    try:
                        link.symlink_to(child.resolve())
                    except FileExistsError:
                        pass

    # 2. Generate the 4 mild *_env suites + 50 settled, non-NaN pruned_init states each
    bdict = libero_benchmark.get_benchmark_dict()
    for base_suite in suites:
        env_suite = f"{base_suite}_env"
        suite_bddl_dir = out_bddl / env_suite
        suite_init_dir = out_init / env_suite
        suite_bddl_dir.mkdir(parents=True, exist_ok=True)
        suite_init_dir.mkdir(parents=True, exist_ok=True)

        bm = bdict[base_suite]()
        n_tasks = bm.n_tasks
        print(f"\n=== Generating {env_suite} ({n_tasks} tasks x {num_inits} init states) ===", flush=True)
        for tid in range(n_tasks):
            task = bm.get_task(tid)
            src_bddl = base_bddl_root / base_suite / task.bddl_file
            if not src_bddl.is_file():
                raise FileNotFoundError(f"Base BDDL not found: {src_bddl}")
            dst_bddl = suite_bddl_dir / task.bddl_file
            dst_init = suite_init_dir / f"{dst_bddl.stem}.pruned_init"

            raw_text = src_bddl.read_text(encoding="utf-8")
            parser = BDDLParser(raw_text)
            pert = EnvironmentReplacePerturbator(parser, str(ood_env_yaml))
            cur_env = pert._extract_current_env(base_suite, task.name)
            if not cur_env:
                raise RuntimeError(f"No env entry for {base_suite}/{task.name} in {ood_env_yaml}")
            new_env = MILD_TARGET_ENV[cur_env]
            new_text = raw_text.replace(cur_env, new_env)
            new_text = pert._rewrite_problem_env_token(new_text, new_env)
            new_fix_type = pert.ENV_FIXTYPE.get(new_env)
            if new_fix_type:
                new_text = pert._rewrite_fixtures_type(new_text, new_env, new_fix_type)
            dst_bddl.write_text(new_text, encoding="utf-8")

            if dst_init.is_file():
                existing = torch.load(str(dst_init), weights_only=False)
                if len(existing) >= num_inits:
                    print(f"  [skip] {env_suite} t{tid} ({cur_env}->{new_env}): already has {len(existing)} inits", flush=True)
                    continue

            env = OffScreenRenderEnv(
                bddl_file_name=str(dst_bddl),
                camera_heights=64,
                camera_widths=64,
                has_offscreen_renderer=True,
                camera_depths=False,
                camera_segmentations=None,
            )
            valid_states: list[np.ndarray] = []
            attempt = 0
            max_attempts = num_inits * 8
            try:
                while len(valid_states) < num_inits and attempt < max_attempts:
                    env.seed(seed + tid * 1000 + attempt)
                    env.reset()
                    attempt += 1
                    # Verify 10 noop settling steps produce finite, non-fallen, non-already-solved physics
                    state0 = env.get_sim_state().copy()
                    ok = True
                    for _ in range(10):
                        env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    qpos = env.env.sim.data.qpos
                    qvel = env.env.sim.data.qvel
                    xpos = env.env.sim.data.body_xpos
                    if (not np.isfinite(qpos).all()) or (not np.isfinite(qvel).all()) or (not np.isfinite(xpos).all()):
                        ok = False
                    if ok and bool(env.check_success()):
                        ok = False
                    # Ensure no movable object teleported underground (z < 0.05)
                    if ok:
                        for bid, bname in enumerate(env.env.sim.model.body_names):
                            if bname and bname.endswith("_main"):
                                if float(xpos[bid, 2]) < 0.05:
                                    ok = False
                                    break
                    if ok:
                        valid_states.append(state0)
            finally:
                env.close()

            if len(valid_states) < num_inits:
                raise RuntimeError(f"Only generated {len(valid_states)}/{num_inits} valid inits for {env_suite} t{tid}")
            arr = np.stack(valid_states, axis=0)
            torch.save(arr, str(dst_init))
            print(
                f"  [ok]   {env_suite} t{tid:d} ({cur_env} -> {new_env}): saved {len(valid_states)} inits "
                f"(attempts={attempt}) -> {dst_init.name}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--libero-pro-src", required=True)
    ap.add_argument("--base-bddl-root", required=True)
    ap.add_argument("--existing-4x4-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--num-inits", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    args = ap.parse_args()
    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
    generate_env_suites(
        libero_pro_src=Path(args.libero_pro_src),
        base_bddl_root=Path(args.base_bddl_root),
        existing_4x4_root=Path(args.existing_4x4_root),
        out_root=Path(args.out_root),
        num_inits=args.num_inits,
        seed=args.seed,
        suites=suites,
    )


if __name__ == "__main__":
    main()
