"""Zero-Leakage LIBERO Adapter + Isolated External Evaluation Harness.

Design guarantee:
  - `LiberoSensorAdapter` implements `RobotAdapter` and exposes ONLY calibrated
    RGB-D camera streams (`agentview` + `robot0_eye_in_hand`), camera intrinsics/extrinsics,
    and robot proprioception (TCP pose, jaw width, arm joint angles).
  - It NEVER exposes `env`, `sim`, object poses, segmentation IDs, BDDL goals,
    `snapshot/restore`, or `check_success` to any policy.
  - `LiberoEvalShell` wraps `LiberoSensorAdapter` externally to record the exact
    7D OSC action stream and evaluate official `env.check_success()` strictly
    outside the policy loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable

import numpy as np

from .geometry import orthonormalize_rotation, rot_to_rotvec, validate_pose
from .sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


def _camera_intrinsics(height: int, width: int, fovy_deg: float) -> np.ndarray:
    focal = 0.5 * height / np.tan(np.deg2rad(fovy_deg) * 0.5)
    return np.array([
        [focal, 0.0, 0.5 * (width - 1)],
        [0.0, focal, 0.5 * (height - 1)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _mujoco_cam_to_optical(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo camera frame (X=right, Y=up, Z=-forward) to optical (X=right, Y=down, Z=+forward)."""
    T = np.eye(4, dtype=np.float64)
    # Optical axes in MuJoCo camera frame: [right, down, forward] = [x, -y, -z]
    R_mj_to_opt = np.diag([1.0, -1.0, -1.0])
    T[:3, :3] = orthonormalize_rotation(cam_xmat.reshape(3, 3) @ R_mj_to_opt)
    T[:3, 3] = cam_xpos
    return T


def _mujoco_depth_to_meters(raw_depth: np.ndarray, extent: float, znear_ratio: float, zfar_ratio: float) -> np.ndarray:
    near = znear_ratio * extent
    far = zfar_ratio * extent
    denom = np.maximum(1.0 - raw_depth * (1.0 - near / far), 1e-8)
    return near / denom


@dataclass
class EpisodeMeta:
    suite: str
    task_index: int
    init_index: int
    seed: int
    task_name: str
    instruction: str
    bddl_sha256: str


class LiberoSensorAdapter:
    """Sandboxed robot I/O exposing ONLY real-world-equivalent sensor streams."""

    def __init__(
        self,
        env,
        *,
        image_size: int = 256,
        max_steps: int = 360,
        include_wrist: bool = True,
        include_depth: bool = True,
        on_step: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self._env = env
        self._image_size = int(image_size)
        self._max_steps = int(max_steps)
        self._include_wrist = bool(include_wrist)
        self._include_depth = bool(include_depth)
        self._on_step = on_step
        self._actions: list[list[float]] = []
        self._step_count = 0
        self._last_gripper = -1.0  # open

        sim = self._env.env.sim
        self._robot = self._env.env.robots[0]
        self._controller = self._robot.controller
        self._site_id = sim.model.site_name2id(self._robot.gripper.important_sites["grip_site"])
        self._hand_body_id = sim.model.body_name2id("gripper0_eef") if "gripper0_eef" in sim.model.body_names else sim.model.site_bodyid[self._site_id]
        # Identify finger pad geoms strictly for calibrated jaw-width & TCP frame readout (proprioception equivalent)
        self._pad_ids = [
            i for i, name in enumerate(sim.model.geom_names)
            if name and "finger" in name and "collision" in name
        ]
        # Calibrate constant hand-body -> TCP frame rotation (X=closing axis, Z=approach toward tips)
        self._body_to_tcp = self._calibrate_tcp_frame()
        # Robot base position in world frame (fixed hardware calibration)
        base_id = sim.model.body_name2id("robot0_base")
        base_pos = tuple(float(v) for v in sim.data.body_xpos[base_id])
        table_z = float(base_pos[2]) - 0.04
        self._limits = WorkspaceLimits(
            xyz_min=(base_pos[0] + 0.10, base_pos[1] - 0.55, table_z - 0.10),
            xyz_max=(base_pos[0] + 0.90, base_pos[1] + 0.55, base_pos[2] + 0.65),
            max_jaw_width_m=0.080,
            min_held_jaw_width_m=0.0022,
            max_single_translation_m=0.14,
            max_single_rotation_rad=0.75,
            robot_base_xyz=base_pos,
            max_reach_radius_m=0.85,
        )

    def _calibrate_tcp_frame(self) -> np.ndarray:
        """Determine fixed rigid rotation from gripper body to standard TCP (X=jaw, Z=approach)."""
        sim = self._env.env.sim
        R_body = sim.data.body_xmat[self._hand_body_id].reshape(3, 3)
        R_site = sim.data.site_xmat[self._site_id].reshape(3, 3)
        # In robosuite Panda gripper, site +Z points forward out of palm toward fingertips
        z_world = R_site[:, 2]
        if len(self._pad_ids) >= 2:
            # Find the two opposing finger pad centers
            p0 = sim.data.geom_xpos[self._pad_ids[0]]
            p1 = sim.data.geom_xpos[self._pad_ids[-1]]
            raw_x = p1 - p0
            raw_x = raw_x - z_world * float(np.dot(raw_x, z_world))
            x_world = raw_x / max(float(np.linalg.norm(raw_x)), 1e-8)
        else:
            x_world = R_site[:, 0]
        y_world = np.cross(z_world, x_world)
        R_tcp = orthonormalize_rotation(np.column_stack((x_world, y_world, z_world)))
        return orthonormalize_rotation(R_body.T @ R_tcp)

    def _rebind_gl(self) -> None:
        """Prevent EGL context conflicts with independent MuJoCo imagination renderer."""
        ctx = getattr(self._env.env.sim, "_render_context_offscreen", None)
        gl = getattr(ctx, "gl_ctx", None) if ctx is not None else None
        if gl is not None and hasattr(gl, "make_current"):
            try:
                gl.make_current()
            except Exception:
                pass

    @property
    def limits(self) -> WorkspaceLimits:
        return self._limits

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def _read_tcp_pose(self) -> np.ndarray:
        sim = self._env.env.sim
        R_body = sim.data.body_xmat[self._hand_body_id].reshape(3, 3)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = orthonormalize_rotation(R_body @ self._body_to_tcp)
        T[:3, 3] = sim.data.site_xpos[self._site_id].copy()
        return T

    def _read_jaw_width(self) -> float:
        sim = self._env.env.sim
        qpos = sim.data.qpos[self._robot._ref_gripper_joint_pos_indexes]
        # Panda gripper finger joints sum to total opening width in meters
        return float(np.clip(np.abs(qpos).sum(), 0.0, self._limits.max_jaw_width_m))

    def _read_joint_q(self) -> np.ndarray:
        sim = self._env.env.sim
        return sim.data.qpos[self._robot._ref_joint_pos_indexes].copy()

    def _capture_camera(self, cam_name: str, alias: str) -> CameraView:
        self._rebind_gl()
        sim = self._env.env.sim
        size = self._image_size
        cid = sim.model.camera_name2id(cam_name)
        if self._include_depth:
            rgb, raw_depth = sim.render(width=size, height=size, camera_name=cam_name, depth=True)
            rgb = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
            depth_m = _mujoco_depth_to_meters(
                np.asarray(raw_depth[::-1], dtype=np.float64),
                float(sim.model.stat.extent),
                float(sim.model.vis.map.znear),
                float(sim.model.vis.map.zfar),
            )
        else:
            rgb = sim.render(width=size, height=size, camera_name=cam_name, depth=False)
            rgb = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
            depth_m = None
        K = _camera_intrinsics(size, size, float(sim.model.cam_fovy[cid]))
        T_world_cam = _mujoco_cam_to_optical(sim.data.cam_xpos[cid], sim.data.cam_xmat[cid])
        return CameraView(
            name=alias,
            rgb=rgb,
            depth_m=depth_m,
            camera=PinholeCamera(K=K, T_world_camera=T_world_cam, width=size, height=size),
        )

    def observe(self) -> SensorFrame:
        views = {"agentview": self._capture_camera("agentview", "agentview")}
        if self._include_wrist:
            views["eye_in_hand"] = self._capture_camera("robot0_eye_in_hand", "eye_in_hand")
        return SensorFrame(
            views=views,
            tcp_pose=self._read_tcp_pose(),
            jaw_width_m=self._read_jaw_width(),
            joint_q=self._read_joint_q(),
            step_count=self._step_count,
            primary_view="agentview",
            wrist_view="eye_in_hand" if self._include_wrist else None,
        )

    def _osc_step(self, action_7d: np.ndarray) -> None:
        if self._step_count >= self._max_steps or self._env.env.done:
            raise RuntimeError(f"Action budget exhausted ({self._step_count}/{self._max_steps})")
        self._rebind_gl()
        cmd = np.asarray(action_7d, dtype=np.float64).reshape(7)
        self._env.step(cmd.tolist())
        self._step_count += 1
        self._actions.append(cmd.tolist())
        if self._on_step is not None:
            self._on_step(self._step_count, cmd)

    def _servo_once(self, target_pose: np.ndarray, *, vel_scale: float = 1.0) -> None:
        current = self._read_tcp_pose()
        delta_R = target_pose[:3, :3] @ current[:3, :3].T
        rot_err_world = rot_to_rotvec(delta_R)
        pos_err_world = target_pose[:3, 3] - current[:3, 3]
        v_cap = float(np.clip(vel_scale, 0.25, 1.0))
        # OSC_POSE controller scales actions by 0.05 m translation and 0.5 rad rotation
        move_cmd = np.clip(pos_err_world / 0.05, -v_cap, v_cap)
        rot_cmd = np.clip(rot_err_world / 0.5, -v_cap, v_cap)
        self._osc_step(np.r_[move_cmd, rot_cmd, self._last_gripper])

    def move_tcp(
        self,
        target_pose: np.ndarray,
        *,
        max_steps: int = 20,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.05,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        target = validate_pose(target_pose)
        steps_left = max(1, min(int(max_steps), self._max_steps - self._step_count))
        for i in range(steps_left):
            self._servo_once(target, vel_scale=vel_scale)
            cur = self._read_tcp_pose()
            pos_err = float(np.linalg.norm(target[:3, 3] - cur[:3, 3]))
            rot_err = float(np.linalg.norm(rot_to_rotvec(target[:3, :3] @ cur[:3, :3].T)))
            if i >= 1 and pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                break
            if self._step_count >= self._max_steps:
                break
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame:
        self._last_gripper = 1.0 if close else -1.0
        hold = self._read_tcp_pose()
        steps_left = max(1, min(int(steps), self._max_steps - self._step_count))
        prev_jaw = self._read_jaw_width()
        stable = 0
        for i in range(steps_left):
            self._servo_once(hold, vel_scale=0.5)
            if self._step_count >= self._max_steps:
                break
            # Always run full steps when CLOSING to build full MuJoCo clamping friction force;
            # early-exit only when OPENING once jaws have cleanly stopped moving.
            if not close:
                cur_jaw = self._read_jaw_width()
                if abs(cur_jaw - prev_jaw) < 0.00025:
                    stable += 1
                else:
                    stable = 0
                prev_jaw = cur_jaw
                if (i + 1) >= 5 and stable >= 3:
                    break
        return self.observe()


def resolve_libero_task_spec(
    suite: str,
    task_index: int,
    *,
    pro_root: str | Path | None = None,
) -> tuple[Path, np.ndarray, str, str]:
    """Resolve (bddl_path, init_states, task_name, language) for standard LIBERO or LIBERO-PRO."""
    import re
    from libero.libero import benchmark as libero_benchmark, get_libero_path

    if pro_root is None:
        suite_cls = libero_benchmark.get_benchmark_dict()[suite]
        task_suite = suite_cls()
        task = task_suite.get_task(task_index)
        bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        init_states = task_suite.get_task_init_states(task_index)
        return bddl_path, init_states, str(task.name), str(task.language)

    import torch

    root = Path(pro_root)
    bddl_dir = root / "bddl_files" / suite
    init_dir = root / "init_files" / suite
    if not bddl_dir.is_dir():
        raise FileNotFoundError(f"LIBERO-PRO suite directory not found: {bddl_dir}")

    # Align task_index 1-to-1 with base LIBERO task ordering when suite ends with _env/_swap/_lan/_object/_task
    bddl_path: Path | None = None
    for suffix in ("_env", "_swap", "_lan", "_object", "_task"):
        if suite.endswith(suffix):
            base_suite = suite[: -len(suffix)]
            bdict = libero_benchmark.get_benchmark_dict()
            if base_suite in bdict:
                base_task = bdict[base_suite]().get_task(task_index)
                cand = bddl_dir / base_task.bddl_file
                if cand.is_file():
                    bddl_path = cand
            break
    if bddl_path is None:
        all_bddl = sorted(bddl_dir.glob("*.bddl"))
        if task_index < 0 or task_index >= len(all_bddl):
            raise IndexError(f"LIBERO-PRO task_index {task_index} out of range for {suite} ({len(all_bddl)} tasks)")
        bddl_path = all_bddl[task_index]

    init_path = init_dir / f"{bddl_path.stem}.pruned_init"
    if not init_path.is_file():
        init_path = init_dir / f"{bddl_path.stem}.init"
    if not init_path.is_file():
        raise FileNotFoundError(f"LIBERO-PRO init state file not found for {bddl_path.name} in {init_dir}")
    init_states = torch.load(str(init_path), weights_only=False)

    bddl_text = bddl_path.read_text(encoding="utf-8")
    m = re.search(r"\(:language\s+([^)]+)\)", bddl_text)
    language = m.group(1).strip() if m else bddl_path.stem.replace("_", " ")
    return bddl_path, init_states, bddl_path.stem, language


class LiberoEvalShell:
    """External benchmark wrapper: owns LIBERO / LIBERO-PRO env & official success check.

    The policy ONLY receives `shell.adapter` (a `LiberoSensorAdapter`) and `shell.instruction`.
    """

    def __init__(
        self,
        suite: str,
        task_index: int,
        *,
        pro_root: str | Path | None = None,
        init_index: int = 0,
        seed: int = 0,
        image_size: int = 256,
        max_steps: int = 360,
        include_wrist: bool = True,
        include_depth: bool = True,
        settling_steps: int = 10,
    ) -> None:
        from libero.libero.envs import OffScreenRenderEnv

        bddl_path, init_states, task_name, language = resolve_libero_task_spec(
            suite, task_index, pro_root=pro_root
        )
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=image_size,
            camera_widths=image_size,
            has_offscreen_renderer=True,
            camera_depths=include_depth,
            camera_segmentations=None,  # Physically disable simulator segmentation rendering!
            horizon=max(1000, int(max_steps) + int(settling_steps) + 20),
        )
        self._env.seed(seed)
        self._env.reset()
        self._env.set_init_state(init_states[init_index])
        # Official LIBERO settling steps (no-op open gripper)
        for _ in range(settling_steps):
            self._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        self.meta = EpisodeMeta(
            suite=suite,
            task_index=int(task_index),
            init_index=int(init_index),
            seed=int(seed),
            task_name=task_name,
            instruction=language,
            bddl_sha256=sha256(bddl_path.read_bytes()).hexdigest(),
        )
        self._first_success_step: int | None = None
        self.adapter = LiberoSensorAdapter(
            self._env,
            image_size=image_size,
            max_steps=max_steps,
            include_wrist=include_wrist,
            include_depth=include_depth,
            on_step=self._record_success_step,
        )

    def _record_success_step(self, step: int, _cmd: np.ndarray) -> None:
        if self._first_success_step is None and bool(self._env.check_success()):
            self._first_success_step = step

    @property
    def instruction(self) -> str:
        return self.meta.instruction

    @property
    def recorded_actions(self) -> list[list[float]]:
        return list(self.adapter._actions)

    def evaluate_official(self) -> dict[str, object]:
        """Official post-episode evaluation (never called by policy)."""
        final_ok = bool(self._env.check_success())
        return {
            "official_check_success": final_ok,
            "first_official_success_step": self._first_success_step,
            "total_osc_steps": self.adapter.step_count,
            "suite": self.meta.suite,
            "task_index": self.meta.task_index,
            "init_index": self.meta.init_index,
            "seed": self.meta.seed,
            "instruction": self.meta.instruction,
            "bddl_sha256": self.meta.bddl_sha256,
        }

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> "LiberoEvalShell":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
