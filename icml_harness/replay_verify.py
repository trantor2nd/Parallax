"""Independent Official LIBERO 7D OSC Action Replay Verifier.

Takes a recorded episode's `actions.json` + `meta.json` and replays every 7D action
in a fresh `OffScreenRenderEnv` with official initial states and settling steps to
independently certify that `env.check_success()` reproduces identically.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def verify_libero_replay(
    suite: str,
    task_index: int,
    actions: list[list[float]],
    *,
    pro_root: str | Path | None = None,
    init_index: int = 0,
    seed: int = 0,
    expected_success: bool | None = None,
    settling_steps: int = 10,
) -> dict[str, object]:
    from libero.libero.envs import OffScreenRenderEnv
    from .libero_adapter import resolve_libero_task_spec

    bddl_path, init_states, _, _ = resolve_libero_task_spec(suite, task_index, pro_root=pro_root)
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=128,
        camera_widths=128,
        has_offscreen_renderer=True,
        camera_depths=False,
        camera_segmentations=None,
        horizon=max(1000, len(actions) + int(settling_steps) + 20),
    )
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(init_states[init_index])
        for _ in range(settling_steps):
            env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        first_success_step = None
        for idx, act in enumerate(actions, start=1):
            if len(act) != 7:
                raise ValueError(f"Action {idx} is not 7D: {act}")
            env.step([float(v) for v in act])
            if first_success_step is None and bool(env.check_success()):
                first_success_step = idx
        final_success = bool(env.check_success())
    finally:
        env.close()

    actions_hash = sha256(json.dumps(actions, separators=(",", ":")).encode("utf-8")).hexdigest()
    matches = True if expected_success is None else (final_success == bool(expected_success))
    return {
        "verified": matches,
        "replay_official_success": final_success,
        "expected_success": expected_success,
        "first_success_step": first_success_step,
        "action_count": len(actions),
        "actions_sha256": actions_hash,
        "suite": suite,
        "task_index": task_index,
        "init_index": init_index,
        "seed": seed,
    }
