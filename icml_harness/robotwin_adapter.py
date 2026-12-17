"""Zero-Leakage RoboTwin Dual-Arm (Bimanual ALOHA-Agilex) Adapter & External Eval Shell.

Design guarantee (identical to `libero_adapter.py`):
  - `RoboTwinDualArmAdapter` implements `BimanualRobotAdapter` and exposes ONLY
    calibrated real-world-equivalent sensor streams (`head_camera`, `left_camera`,
    `right_camera` RGB-D + intrinsics/extrinsics + dual-arm TCP & gripper proprioception).
  - It NEVER exposes Sapien actors, object poses, ground-truth segmentation,
    expert trajectories, or `check_success()` to any policy.
  - `RoboTwinEvalShell` wraps the adapter externally, records the exact 16D dual-arm
    end-effector action stream (`[left_xyz, left_quat, left_grip, right_xyz, right_quat, right_grip]`),
    and calls official `env.check_success()` strictly outside the policy loop.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
from typing import Callable

import numpy as np

from .geometry import (
    orthonormalize_rotation,
    pose_error,
    quat_wxyz_to_rot,
    rot_to_quat_wxyz,
    validate_pose,
)
from .sensor_contract import CameraView, PinholeCamera, SensorFrame, WorkspaceLimits


# Exact rigid calibration from RoboTwin ALOHA-Agilex `endpose` (X=forward, Y=left, Z=up)
# to standard TCP frame (X=jaw closing left->right, Y=Z x X, Z=approach toward fingertips).
_ALOHA_EE_TO_TCP = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Clean natural-language instructions for standard RoboTwin tasks (zero privileged state).
DEFAULT_ROBOTWIN_INSTRUCTIONS: dict[str, str] = {
    "pick_dual_bottles": "Pick up both bottles from the table using the left arm for the left bottle and the right arm for the right bottle.",
    "place_empty_cup": "Pick up the empty cup and place it onto the coaster.",
    "place_container_plate": "Pick up the bowl or cup and place it on the plate.",
    "place_can_basket": "Pick up the can and place it into the basket.",
    "click_bell": "Press down on the top of the bell on the table.",
    "lift_pot": "Use both arms to grasp the two handles of the pot and lift it up.",
    "place_dual_shoes": "Pick up both shoes and place them neatly into the shoebox.",
    "handover_block": "Pick up the block with one arm and hand it over to the other arm.",
    "place_bread_basket": "Pick up the bread and place it into the basket.",
    "place_object_scale": "Pick up the object and place it onto the scale.",
}


def _cam2world_gl_to_optical(cam2world_gl: np.ndarray) -> np.ndarray:
    """Convert OpenGL camera-to-world (X=right, Y=up, Z=-forward) to optical (X=right, Y=down, Z=+forward)."""
    M = np.asarray(cam2world_gl, dtype=np.float64).reshape(4, 4)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = orthonormalize_rotation(M[:3, :3] @ np.diag([1.0, -1.0, -1.0]))
    T[:3, 3] = M[:3, 3]
    return T


def _ee7_to_tcp_pose(ee7: np.ndarray, gripper_bias_m: float = 0.12) -> np.ndarray:
    """Convert RoboTwin 7D endpose [x, y, z, qw, qx, qy, qz] to standard 4x4 TCP pose at fingertips."""
    arr = np.asarray(ee7, dtype=np.float64).reshape(7)
    R_ee = quat_wxyz_to_rot(arr[3:7])
    R_tcp = orthonormalize_rotation(R_ee @ _ALOHA_EE_TO_TCP)
    p_tcp = arr[:3] + R_ee[:, 0] * float(gripper_bias_m)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_tcp
    T[:3, 3] = p_tcp
    return T


def _tcp_pose_to_ee7(tcp_pose: np.ndarray, gripper_bias_m: float = 0.12) -> np.ndarray:
    """Convert standard 4x4 TCP pose at fingertips back to RoboTwin 7D endpose [x, y, z, qw, qx, qy, qz]."""
    T = validate_pose(tcp_pose)
    R_ee = orthonormalize_rotation(T[:3, :3] @ _ALOHA_EE_TO_TCP.T)
    p_ee = T[:3, 3] - T[:3, 2] * float(gripper_bias_m)
    q = rot_to_quat_wxyz(R_ee)
    return np.r_[p_ee, q]


class RoboTwinDualArmAdapter:
    """Zero-leakage bimanual RobotAdapter for RoboTwin Sapien 3.0 environments."""

    def __init__(
        self,
        env,
        *,
        max_steps: int = 80,
        include_wrist: bool = True,
        include_depth: bool = True,
        gripper_bias_m: float = 0.12,
        max_jaw_width_m: float = 0.088,
        initial_hold_steps: int = 0,
        on_step: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self._env = env
        self._max_steps = int(max_steps)
        self._include_wrist = bool(include_wrist)
        self._include_depth = bool(include_depth)
        self._gripper_bias_m = float(gripper_bias_m)
        self._max_jaw_width_m = float(max_jaw_width_m)
        self._initial_hold_steps = max(0, int(initial_hold_steps))
        self._initial_hold_done = False
        self._on_step = on_step
        self._step_count = 0
        self._active_arm = "left"
        self._actions: list[list[float]] = []
        self._grip_cmd = {"left": 1.0, "right": 1.0}  # RoboTwin: 1.0=open, 0.0=closed

        # Calibrated ALOHA-Agilex dual-arm bases & workspace limits (known from robot URDF/datasheet)
        self._arm_limits = {
            "left": WorkspaceLimits(
                xyz_min=(-0.46, -0.36, 0.72),
                xyz_max=(0.20, 0.36, 1.26),
                max_jaw_width_m=self._max_jaw_width_m,
                min_held_jaw_width_m=0.004,
                max_single_translation_m=0.14,
                max_single_rotation_rad=0.75,
                robot_base_xyz=(-0.30, -0.42, 0.78),
                max_reach_radius_m=0.74,
                has_physical_jaw_feedback=False,
            ),
            "right": WorkspaceLimits(
                xyz_min=(-0.20, -0.36, 0.72),
                xyz_max=(0.46, 0.36, 1.26),
                max_jaw_width_m=self._max_jaw_width_m,
                min_held_jaw_width_m=0.004,
                max_single_translation_m=0.14,
                max_single_rotation_rad=0.75,
                robot_base_xyz=(0.30, -0.42, 0.78),
                max_reach_radius_m=0.74,
                has_physical_jaw_feedback=False,
            ),
        }

    @property
    def arm_names(self) -> tuple[str, ...]:
        return ("left", "right")

    @property
    def active_arm(self) -> str:
        return self._active_arm

    def select_arm(self, arm: str) -> None:
        if arm not in ("left", "right"):
            raise ValueError(f"Unknown arm '{arm}'; expected 'left' or 'right'")
        self._active_arm = arm

    def arm_limits(self, arm: str) -> WorkspaceLimits:
        if arm not in self._arm_limits:
            raise ValueError(f"Unknown arm '{arm}'")
        return self._arm_limits[arm]

    @property
    def limits(self) -> WorkspaceLimits:
        return self._arm_limits[self._active_arm]

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def _build_camera_view(self, name: str, cdict: dict) -> CameraView:
        rgb = np.ascontiguousarray(cdict["rgb"], dtype=np.uint8)
        h, w = rgb.shape[:2]
        depth_m = None
        if self._include_depth and "depth" in cdict and cdict["depth"] is not None:
            raw_d = np.asarray(cdict["depth"], dtype=np.float64)
            # RoboTwin D435 depth is reported in millimeters (~200-1500); convert to meters cleanly
            depth_m = raw_d / 1000.0 if float(np.nanmedian(raw_d[np.isfinite(raw_d)])) > 10.0 else raw_d
        K = np.asarray(cdict["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
        T_world_cam = _cam2world_gl_to_optical(cdict["cam2world_gl"])
        return CameraView(
            name=name,
            rgb=rgb,
            depth_m=depth_m,
            camera=PinholeCamera(K=K, T_world_camera=T_world_cam, width=w, height=h),
        )

    def _read_arm_states(self, obs: dict) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        ep = obs["endpose"]
        poses = {
            "left": _ee7_to_tcp_pose(ep["left_endpose"], self._gripper_bias_m),
            "right": _ee7_to_tcp_pose(ep["right_endpose"], self._gripper_bias_m),
        }
        # Map normalized gripper proprioception [0, 1] -> physical jaw width in meters
        jaws = {
            "left": float(np.clip(float(ep["left_gripper"]) * self._max_jaw_width_m, 0.0, self._max_jaw_width_m)),
            "right": float(np.clip(float(ep["right_gripper"]) * self._max_jaw_width_m, 0.0, self._max_jaw_width_m)),
        }
        return poses, jaws

    def observe(self) -> SensorFrame:
        obs = self._env.get_obs()
        obs_cams = obs["observation"]
        views: dict[str, CameraView] = {
            "head_camera": self._build_camera_view("head_camera", obs_cams["head_camera"])
        }
        arm_wrist_views: dict[str, str] = {}
        if self._include_wrist:
            if "left_camera" in obs_cams:
                views["left_camera"] = self._build_camera_view("left_camera", obs_cams["left_camera"])
                arm_wrist_views["left"] = "left_camera"
            if "right_camera" in obs_cams:
                views["right_camera"] = self._build_camera_view("right_camera", obs_cams["right_camera"])
                arm_wrist_views["right"] = "right_camera"
        if "front_camera" in obs_cams:
            views["front_camera"] = self._build_camera_view("front_camera", obs_cams["front_camera"])

        arm_poses, arm_jaws = self._read_arm_states(obs)
        active = self._active_arm
        return SensorFrame(
            views=views,
            tcp_pose=arm_poses[active],
            jaw_width_m=arm_jaws[active],
            joint_q=np.asarray(obs["joint_action"]["vector"], dtype=np.float64) if "joint_action" in obs and "vector" in obs["joint_action"] else None,
            step_count=self._step_count,
            primary_view="head_camera",
            wrist_view=arm_wrist_views.get(active),
            active_arm=active,
            arm_tcp_poses=arm_poses,
            arm_jaw_widths_m=arm_jaws,
            arm_wrist_views=arm_wrist_views,
            metadata={"platform": "robotwin_aloha_bimanual"},
        )

    def _ee_step(self, left_ee7: np.ndarray, right_ee7: np.ndarray) -> None:
        if self._step_count >= self._max_steps:
            raise RuntimeError(f"RoboTwin action budget exhausted ({self._step_count}/{self._max_steps})")
        cmd = np.r_[
            np.asarray(left_ee7, dtype=np.float64).reshape(7),
            float(self._grip_cmd["left"]),
            np.asarray(right_ee7, dtype=np.float64).reshape(7),
            float(self._grip_cmd["right"]),
        ]
        self._env.take_action(cmd, action_type="ee")
        self._step_count += 1
        self._actions.append(cmd.tolist())
        if self._on_step is not None:
            self._on_step(self._step_count, cmd)

    def _run_initial_settle_hold(self) -> None:
        """Hold rest pose briefly before first motion so initial observation windows complete cleanly."""
        if self._initial_hold_done or self._initial_hold_steps <= 0:
            self._initial_hold_done = True
            return
        self._initial_hold_done = True
        obs = self._env.get_obs()
        ep = obs["endpose"]
        ee_l = np.asarray(ep["left_endpose"], dtype=np.float64).reshape(7)
        ee_r = np.asarray(ep["right_endpose"], dtype=np.float64).reshape(7)
        cmd = np.r_[ee_l, float(self._grip_cmd["left"]), ee_r, float(self._grip_cmd["right"])]
        for _ in range(self._initial_hold_steps):
            self._env.take_action(cmd, action_type="ee")
            self._actions.append(cmd.tolist())

    def move_dual_tcp(
        self,
        left_pose: np.ndarray | None,
        right_pose: np.ndarray | None,
        *,
        max_steps: int = 3,
        pos_tol_m: float = 0.008,
        rot_tol_rad: float = 0.08,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        """Move one or both arms smoothly via RoboTwin's Toppra IK `ee` controller."""
        del vel_scale
        self._run_initial_settle_hold()
        obs = self._env.get_obs()
        cur_poses, _ = self._read_arm_states(obs)
        tgt_l = validate_pose(left_pose) if left_pose is not None else cur_poses["left"]
        tgt_r = validate_pose(right_pose) if right_pose is not None else cur_poses["right"]

        # Bound waypoint count for high-level IK controller (1-3 steps converges cleanly)
        n_iters = max(1, min(int(max_steps), 3, self._max_steps - self._step_count))
        ee_l = _tcp_pose_to_ee7(tgt_l, self._gripper_bias_m)
        ee_r = _tcp_pose_to_ee7(tgt_r, self._gripper_bias_m)
        for _ in range(n_iters):
            self._ee_step(ee_l, ee_r)
            obs_now = self._env.get_obs()
            poses_now, _ = self._read_arm_states(obs_now)
            el_p, el_r = pose_error(poses_now["left"], tgt_l) if left_pose is not None else (0.0, 0.0)
            er_p, er_r = pose_error(poses_now["right"], tgt_r) if right_pose is not None else (0.0, 0.0)
            if max(el_p, er_p) <= pos_tol_m and max(el_r, er_r) <= rot_tol_rad:
                break
            if self._step_count >= self._max_steps:
                break
        return self.observe()

    def move_tcp(
        self,
        target_pose: np.ndarray,
        *,
        max_steps: int = 20,
        pos_tol_m: float = 0.008,
        rot_tol_rad: float = 0.08,
        vel_scale: float = 1.0,
    ) -> SensorFrame:
        if self._active_arm == "left":
            return self.move_dual_tcp(target_pose, None, max_steps=min(max_steps, 3), pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, vel_scale=vel_scale)
        return self.move_dual_tcp(None, target_pose, max_steps=min(max_steps, 3), pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, vel_scale=vel_scale)

    def set_dual_gripper(
        self,
        left_close: bool | None,
        right_close: bool | None,
        *,
        steps: int = 2,
    ) -> SensorFrame:
        if left_close is not None:
            self._grip_cmd["left"] = 0.0 if left_close else 1.0
        if right_close is not None:
            self._grip_cmd["right"] = 0.0 if right_close else 1.0
        obs = self._env.get_obs()
        ep = obs["endpose"]
        ee_l = np.asarray(ep["left_endpose"], dtype=np.float64).reshape(7)
        ee_r = np.asarray(ep["right_endpose"], dtype=np.float64).reshape(7)
        n_steps = max(1, min(int(steps), 2, self._max_steps - self._step_count))
        for _ in range(n_steps):
            self._ee_step(ee_l, ee_r)
        return self.observe()

    def set_gripper(self, close: bool, *, steps: int = 24) -> SensorFrame:
        n_steps = 2 if close else 1
        if self._active_arm == "left":
            return self.set_dual_gripper(close, None, steps=min(steps, n_steps))
        return self.set_dual_gripper(None, close, steps=min(steps, n_steps))


class RoboTwinEvalShell:
    """External zero-leakage evaluation wrapper for RoboTwin dual-arm tasks."""

    def __init__(
        self,
        task_name: str,
        *,
        robotwin_root: str | Path,
        task_config: str = "demo_clean",
        seed: int = 0,
        max_steps: int = 80,
        instruction: str | None = None,
        include_wrist: bool = True,
    ) -> None:
        self.task_name = str(task_name)
        self.robotwin_root = Path(robotwin_root).resolve()
        self.task_config = str(task_config)
        self.seed = int(seed)
        self.max_steps = int(max_steps)

        # Auto-load official task instruction JSON (used by RMBench / RoboTwin 2.0) when available.
        default_instr = DEFAULT_ROBOTWIN_INSTRUCTIONS.get(self.task_name)
        if instruction is None and default_instr is None:
            inst_json = self.robotwin_root / "description" / "task_instruction" / f"{self.task_name}.json"
            if inst_json.is_file():
                try:
                    payload = json.loads(inst_json.read_text(encoding="utf-8"))
                    seen = payload.get("seen") or payload.get("unseen") or []
                    if isinstance(seen, list) and seen:
                        default_instr = str(seen[0]).strip()
                except Exception:
                    pass
        self.instruction = instruction or default_instr or (
            f"Complete the bimanual tabletop manipulation task: {self.task_name.replace('_', ' ')}."
        )

        # Support both RoboTwin 2.0 (`task_config/`) and RMBench (`env_cfg/task_config/`) layouts.
        cfg_dir = self.robotwin_root / "env_cfg" / "task_config"
        if not cfg_dir.is_dir():
            cfg_dir = self.robotwin_root / "task_config"
        self.platform_name = "rmbench_aloha_bimanual" if (self.robotwin_root / "env_cfg").is_dir() else "robotwin_aloha_bimanual"

        # Preserve caller CWD while loading RoboTwin/RMBench relative config paths safely.
        prev_cwd = os.getcwd()
        if str(self.robotwin_root) not in sys.path:
            sys.path.insert(0, str(self.robotwin_root))
        try:
            import yaml

            os.chdir(str(self.robotwin_root))
            with open(cfg_dir / f"{self.task_config}.yml", "r", encoding="utf-8") as fh:
                args = yaml.load(fh.read(), Loader=yaml.FullLoader)
            with open(cfg_dir / "_embodiment_config.yml", "r", encoding="utf-8") as fh:
                emb_cfg = yaml.load(fh.read(), Loader=yaml.FullLoader)
            with open(cfg_dir / "_camera_config.yml", "r", encoding="utf-8") as fh:
                cam_cfg = yaml.load(fh.read(), Loader=yaml.FullLoader)

            emb_name = args["embodiment"][0] if isinstance(args.get("embodiment"), list) else "aloha-agilex"
            robot_file = emb_cfg[emb_name]["file_path"]
            args["task_name"] = self.task_name
            args["left_robot_file"] = robot_file
            args["right_robot_file"] = robot_file
            args["dual_arm_embodied"] = True
            with open(Path(robot_file) / "config.yml", "r", encoding="utf-8") as fh:
                left_cfg = yaml.load(fh.read(), Loader=yaml.FullLoader)
            args["left_embodiment_config"] = left_cfg
            args["right_embodiment_config"] = dict(left_cfg)
            head_type = args["camera"]["head_camera_type"]
            args["head_camera_h"] = cam_cfg[head_type]["h"]
            args["head_camera_w"] = cam_cfg[head_type]["w"]
            args["data_type"]["depth"] = True
            args["data_type"]["rgb"] = True
            args["data_type"]["endpose"] = True
            args["data_type"]["qpos"] = True
            args["data_type"]["mesh_segmentation"] = False
            args["data_type"]["actor_segmentation"] = False
            args["collect_data"] = False
            args["eval_mode"] = True
            args["eval_video_log"] = False
            args["need_plan"] = False
            args["render_freq"] = 0

            mod = importlib.import_module(f"envs.{self.task_name}")
            self._env = getattr(mod, self.task_name)()
            self._env.setup_demo(now_ep_num=0, seed=self.seed, is_test=True, **args)
            self._env.step_lim = max(int(getattr(self._env, "step_lim", 200)), self.max_steps + 20)
            gripper_bias = float(left_cfg.get("gripper_bias", 0.12))
        finally:
            os.chdir(prev_cwd)

        self._first_success_step: int | None = None
        hold_steps = 20 if self.platform_name == "rmbench_aloha_bimanual" else 0
        if hold_steps > 0:
            self._env.step_lim = int(getattr(self._env, "step_lim", 200)) + hold_steps
        self.adapter = RoboTwinDualArmAdapter(
            self._env,
            max_steps=self.max_steps,
            include_wrist=include_wrist,
            include_depth=True,
            gripper_bias_m=gripper_bias,
            initial_hold_steps=hold_steps,
            on_step=self._on_step_callback,
        )

    def _on_step_callback(self, step_idx: int, _cmd: np.ndarray) -> None:
        if self._first_success_step is None:
            try:
                # take_action() already invokes env.check_success() on every physics substep and
                # sets env.eval_success=True; reading eval_success avoids double-incrementing
                # stateful counters in RMBench tasks (e.g., observe_and_pickup, press_button).
                if bool(getattr(self._env, "eval_success", False)):
                    self._first_success_step = int(step_idx)
                elif self.platform_name != "rmbench_aloha_bimanual" and bool(self._env.check_success()):
                    self._first_success_step = int(step_idx)
            except Exception:
                pass

    @property
    def recorded_actions(self) -> list[list[float]]:
        return list(self.adapter._actions)

    def evaluate_official(self) -> dict[str, object]:
        ok = bool(getattr(self._env, "eval_success", False))
        if not ok and (self.platform_name != "rmbench_aloha_bimanual" or self.adapter.step_count == 0):
            try:
                ok = bool(self._env.check_success())
            except Exception:
                ok = False
        max_reward = float(getattr(self._env, "max_reward", 1.0 if ok else 0.0))
        if ok and max_reward < 1.0:
            max_reward = 1.0
        return {
            "official_check_success": ok,
            "max_reward": round(max_reward, 4),
            "first_official_success_step": self._first_success_step,
            "total_ee_steps": self.adapter.step_count,
            "platform": self.platform_name,
            "task_name": self.task_name,
            "task_config": self.task_config,
            "seed": self.seed,
            "instruction": self.instruction,
        }

    def close(self) -> None:
        if self._env is not None:
            # Cleanly terminate any spawned CuRobo planner worker processes to prevent per-episode GPU VRAM leaks.
            robot = getattr(self._env, "robot", None)
            if robot is not None:
                for attr in ("left_proc", "right_proc"):
                    proc = getattr(robot, attr, None)
                    if proc is not None and hasattr(proc, "is_alive") and proc.is_alive():
                        try:
                            proc.terminate()
                            proc.join(timeout=3.0)
                        except Exception:
                            pass
            try:
                self._env.close_env(clear_cache=True)
            except TypeError:
                try:
                    self._env.close_env()
                except Exception:
                    pass
            except Exception:
                pass
            self._env = None

    def __enter__(self) -> "RoboTwinEvalShell":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
