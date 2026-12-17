# Parallax: Unified Zero-Leakage 3D Real2Sim Visual-Choice Manipulation Harness

**Parallax** (`v34b`) is a **single, unified, training-free, zero-leakage** 3D Real2Sim visual-choice manipulation harness that converts a frozen Vision-Language Model (e.g., `Qwen3.8-27B` BF16 served via OpenAI-compatible vLLM) into a closed-loop 6-DoF robotic manipulation policy across **single-arm** and **dual-arm humanoid** platforms—with **zero fine-tuning, zero simulator privilege, and zero benchmark-specific branches** in policy code.

---

## Core Architecture

1. **Strict Zero-Leakage Sensor Contract (`icml_harness/sensor_contract.py`)**
   - The policy consumes **only real-world-equivalent sensor streams**: calibrated multi-view RGB-D cameras (`PinholeCamera`), TCP poses, physical jaw widths, and natural-language instructions.
   - Zero access to simulator object poses, ground-truth segmentation masks, BDDL predicates, physics rollbacks, or `check_success()` inside the policy loop.
   - Verified by static AST & runtime sandbox unit tests (`tests/test_zero_leakage.py`) and independent official action replay verification (`icml_harness/replay_verify.py`).

2. **3D Real2Sim Visual-Choice Imagination & Coarse-to-Fine Control (`icml_harness/imagination.py`, `icml_harness/proposals.py`, `icml_harness/affordance.py`)**
   - Fuses all calibrated RGB-D cameras into a metric 3D scene cloud with kinematic robot masking and chroma-contrast flat-landmark snapping (`snap_flat_landmark_surface`).
   - Combines multi-orientation 6-DoF affordance proposals (`pinch`, `rim`, `side`, `pull`, `push`) with paired **Real RGB + 3D Ghost Gripper** and **Oblique 3D Side View** choice boards, turning ill-posed numeric 6-DoF regression into calibrated visual multiple-choice selection (`direction` → `magnitude` → contact execution).

3. **Hierarchical Memory & Flexible VLM-Callable `reset` Tool (`icml_harness/memory.py`, `icml_harness/vlm_backend.py`, `icml_harness/harness_policy.py`)**
   - **Episodic Keyframe Multi-Turn History & Turn-0 3D Scene Snapshot**: retains Turn-0 object layout (`initial_3d_scene_snapshot_L_to_R`), persistent key-value state scratchpad (`persistent_state_memory`), non-overlapping placement memory, and memory-augmented CoT grounding labels.
   - **Proprioceptive Flexible `reset` Tool**: exposes arm-home deviation (`at_home`, `dist_from_home_cm`, `rot_from_home_deg`) so the VLM planner decides when to clear/re-home an arm on demand (`op="reset"`) rather than wasting fixed inter-skill resets.

4. **One Policy Across 4 Robot Platforms via Thin Adapters**
   - **LIBERO / LIBERO-PRO** (Single-Arm Franka Panda): `icml_harness/libero_adapter.py`
   - **RMBench / RoboTwin 2.0** (Dual-Arm ALOHA-Agilex): `icml_harness/robotwin_adapter.py`
   - **AgileX Piper (6-DoF) + Pika Gripper** (Single-Arm Tabletop MuJoCo 3.x Testbed): `icml_harness/real_robot_sim.py`
   - **LimX Dynamics TRON 2 (`DACH_TRON2A`)** (Dual-Arm 7-DoF Humanoid MuJoCo 3.x Testbed with 4-layer dual-arm collision avoidance): `icml_harness/real_robot_sim.py`

---

## Verified Experimental Results (Frozen `Qwen3.8-27B` BF16, Zero Training)

### 1. LIBERO-PRO 5×4 Official 50-Trial Benchmark (`10,000` Rollouts, `v26` Baseline & `v34b` Upgrade)
- **Official 5×4 50-Trial (`v26`, `object / swap / lan / task / env` × 4 suites × 10 tasks × 50 inits = 10,000 rollouts)**:
  - Overall Success Rate: **`55.34% ± 0.97%`** (`5,534 / 10,000`, single-skill suites: **`65.19%`**, `4,889 / 7,500`), zero real runtime errors, `220/220` action replay verified.
- **`libero_10` Long-Horizon Progression (`5×1`, 50 tasks, `init=0`, 100% Replay Verified)**:

| Version | Key Addition | `libero_10` 5×1 SR |
| --- | --- | :---: |
| `v26` | Base Real2Sim-3D Visual-Choice Harness | `12 / 50 (24.0%)` |
| `v29` | Rigid inter-skill reset + keyframe multi-turn | `14 / 50 (28.0%)` |
| **`v34b` (Latest)** | **Enhanced memory + flexible VLM `reset` tool + flat-landmark snapping** | **`15 / 50 (30.0%)`** |

### 2. RMBench Dual-Arm Memory Benchmark (`demo_clean`, `is_test=True`)
- **10-Task × 3-Seed Progression (`30` rollouts, identical zero-leakage codebase)**:
  - `v28` baseline: `6 / 30 (20.0%)` → `v31`: `7 / 30 (23.3%)` → **`v34b`: `9 / 30 (30.0%)`** (`+10.0 pp`).
- Reproducible official `10×100` expert-checked test seed manifest (`st_seed=100000`, replicating `RMBench/scripts/eval_policy.py`) is included at [`data/rmbench_official_100seeds.json`](data/rmbench_official_100seeds.json).

### 3. Real-Robot Sim-to-Real Capability Transfer (`v34b`, Zero-Shot, Official Vendor CAD/STL)
Built directly from official **AgileX Piper + Pika Gripper** and **LimX TRON 2 (`DACH_TRON2A`)** URDF/MJCF/STL assets in MuJoCo 3.3.2 (with exact real-world initial poses and 4-layer dual-arm capsule collision avoidance on TRON 2):

| Platform | Real-World Init Pose & Safety | Tasks Passed | Highlights |
| --- | --- | :---: | --- |
| **AgileX Piper + Pika Gripper** (6-DoF + 96 mm jaw) | Compact folded-level standby + Pika wrist RGB-D + 3rd-person D435 | **`6 / 6 (100.0%)`** | Banana→bin, cube→plate, glasses case→plate, block stacking, button press, 2-item tidy |
| **LimX TRON 2 `DACH_TRON2A`** (Dual 7-DoF + D455 head + dual wrist) | Exact real-world `DEFAULT_INIT_JOINTS` horse-stance standby + **0 arm-arm collisions** (`arm_col=0` hard gate) | **`5 / 6 (83.3%)`** | Single-arm pick/place, cross-arm `push[R] → pick&place[L]`, dual-arm `bimanual_tidy_to_bin` (`col=0`, `min_clr=3.7 cm`), vertical stacking |

#### AgileX Piper + Pika Gripper (`6/6 = 100.0%` Zero-Shot)
![AgileX Piper + Pika Gripper Showcase](assets/piper_pika_6tasks_gallery.jpg)

#### LimX TRON 2 `DACH_TRON2A` (`5/6 = 83.3%` Zero-Shot, Dual-Arm Zero-Collision Guard)
![LimX TRON 2 DACH Showcase](assets/tron2_dach_6tasks_gallery.jpg)

---

## Repository Structure

```text
icml_harness/
  sensor_contract.py    # Zero-leakage SensorFrame, PinholeCamera, RobotAdapter/BimanualRobotAdapter contracts
  harness_policy.py     # Unified Parallax (v34b) visual-choice manipulation policy
  perception.py         # Multi-view 3D fusion, tabletop segmentation, chroma-contrast flat-landmark snapping
  affordance.py         # Multi-orientation 6-DoF grasp/contact proposals + optional AO-Grasp scoring
  imagination.py        # Real2Sim 3D ghost-gripper & oblique side-view choice-board rendering
  proposals.py          # Coarse-to-fine SE(3) direction & magnitude candidate generation
  memory.py             # Hierarchical WorkingMemory (Turn-0 3D snapshot, KV state, occupancy) & EpisodicExperienceBank
  vlm_backend.py        # OpenAI-compatible vLLM client (prefill logprob choice) & local HF backend
  libero_adapter.py     # Zero-leakage LIBERO / LIBERO-PRO adapter & eval shell
  robotwin_adapter.py   # Zero-leakage RMBench / RoboTwin 2.0 dual-arm adapter & eval shell
  real_robot_sim.py     # MuJoCo 3.x AgileX Piper+Pika & LimX TRON 2 sim-to-real platforms + 4-layer collision guard
  replay_verify.py      # Independent official action-replay verifier
scripts/
  eval_libero.py                    # LIBERO / LIBERO-PRO evaluator (multi-init, --resume, --verify-replay)
  eval_robotwin.py                  # RMBench / RoboTwin evaluator (--seeds-file, --isolate-episodes, max_reward)
  eval_real_robot_sim.py            # Piper+Pika & LimX TRON 2 sim-to-real evaluator + HD MP4 recorder
  build_rmbench_official_seeds.py   # Official RMBench st_seed=100000 expert-check seed manifest builder
  run_libero_pro_vllm_queue.sh      # Parameterized single-GPU vLLM + multi-worker LIBERO-PRO queue template
  run_rmbench_vllm_queue.sh         # Parameterized single-GPU vLLM + multi-worker RMBench queue template
data/
  rmbench_official_100seeds.json    # Reproducible 10x100 official RMBench expert-checked test seed manifest
tests/                              # 45 unit & zero-leakage static AST / runtime sandbox tests
```

---

## Quick Start

### 1. Install Dependencies & Run Zero-Leakage Unit Tests (`45/45`)

```bash
pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Launch an OpenAI-Compatible Frozen VLM Server (vLLM)

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
vllm serve "$MODEL_PATH" \
  --served-model-name qwen38-27b \
  --host 127.0.0.1 --port 8196 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 12288 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --enable-prefix-caching
```

### 3. Evaluate on LIBERO / LIBERO-PRO

```bash
export LIBERO_PRO_DATA=/path/to/libero_pro_data
export AOGRASP_NPZ=/path/to/pointscore.npz   # optional

python scripts/eval_libero.py \
  --suite libero_10_env \
  --libero-pro-root "$LIBERO_PRO_DATA" \
  --tasks 0,1,2,3,4,5,6,7,8,9 --init-indices 0 \
  --max-steps 1150 --mode real2sim_3d --no-active-view \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --affordance "$AOGRASP_NPZ" --verify-replay --resume \
  --out runs/libero_10_env
```

### 4. Evaluate on RMBench (Official 10×100 Protocol)

```bash
export RMBENCH_ROOT=/path/to/RMBench

python scripts/eval_robotwin.py \
  --robotwin-root "$RMBENCH_ROOT" \
  --task-config demo_clean \
  --tasks observe_and_pickup,put_back_block,press_button \
  --seeds-file data/rmbench_official_100seeds.json \
  --max-steps 260 --max-skills 24 --isolate-episodes \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --resume --out runs/rmbench_official100
```

### 5. Run Real-Robot Sim-to-Real Evaluation (AgileX Piper+Pika & LimX TRON 2)

Download the upstream official robot meshes (`STLs` + `robot_grasper.xml`) into `third_party/real_robot_assets/` from:
- **LimX TRON 2 (`tron2_dach/xml/robot_grasper.xml` & `tron2_dach/meshes/*.STL`)**: [limxdynamics/tron2-robot-description](https://github.com/limxdynamics/tron2-robot-description) (`tron2a/DACH_TRON2A`, Apache-2.0)
- **AgileX Piper (`piper/meshes/*.stl`)**: [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf) (`piper/meshes`)
- **AgileX Pika Gripper (`pika_gripper/meshes/*.STL`)**: [agilexrobotics/pika_ros](https://github.com/agilexrobotics/pika_ros) (`src/pika_gripper_description/meshes`)

Then run with `mujoco>=3.2.0` (optionally adding `--record-video` for side-by-side H.264 MP4s):

```bash
MUJOCO_GL=egl python scripts/eval_real_robot_sim.py \
  --platform piper_pika \
  --assets-root third_party/real_robot_assets \
  --tasks all --seeds 0 --max-steps 600 \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --record-video --out runs/real_robot_piper_pika

MUJOCO_GL=egl python scripts/eval_real_robot_sim.py \
  --platform tron2_dach \
  --assets-root third_party/real_robot_assets \
  --tasks all --seeds 0 --max-steps 650 \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --record-video --out runs/real_robot_tron2_dach
```

---

## License

Released under the [MIT License](LICENSE). Upstream simulator and robot description assets (LIBERO, LIBERO-PRO, RMBench, RoboTwin, LimX TRON 2, AgileX Piper/Pika) remain under their respective original licenses and are not redistributed in this repository.
