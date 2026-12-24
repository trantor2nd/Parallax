# Parallax: Unified Zero-Leakage 3D Real2Sim Visual-Choice Manipulation Harness

**Parallax** is a **single, unified, training-free, zero-leakage** 3D Real2Sim visual-choice manipulation harness that converts a frozen Vision-Language Model (e.g., `Qwen3.8-27B` BF16 served via OpenAI-compatible vLLM) into a closed-loop 6-DoF robotic manipulation policy across **single-arm** and **dual-arm humanoid** platforms—with **zero fine-tuning, zero simulator privilege, and zero benchmark-specific branches** in policy code.

---

## Core Architecture

1. **Strict Zero-Leakage Sensor Contract (`icml_harness/sensor_contract.py`)**
   - The policy consumes **only real-world-equivalent sensor streams**: calibrated multi-view RGB-D cameras (`PinholeCamera`), TCP poses, physical jaw widths, and natural-language instructions.
   - Zero access to simulator object poses, ground-truth segmentation masks, BDDL predicates, physics rollbacks, or `check_success()` inside the policy loop.
   - Verified by static AST & runtime sandbox unit tests (`tests/test_zero_leakage.py`) and independent official action replay verification (`icml_harness/replay_verify.py`).

2. **3D Real2Sim Visual-Choice Imagination, Active Viewpoint Selection & Adaptive Refinement (`icml_harness/imagination.py`, `icml_harness/proposals.py`, `icml_harness/affordance.py`)**
   - Fuses all calibrated RGB-D cameras into a metric 3D scene cloud with kinematic robot masking and chroma-contrast flat-landmark snapping (`snap_flat_landmark_surface`).
   - Combines multi-orientation 6-DoF affordance proposals (`pinch`, `rim`, `side`, `pull`, `push`) with paired **Real RGB + 3D Ghost Gripper** and **Oblique 3D Side View** choice boards, turning ill-posed numeric 6-DoF regression into calibrated visual multiple-choice selection (`direction` → `magnitude` → contact execution).
   - **Zero-Redundancy Two-Tier Active Counterfactual Viewpoint Selection**: proactively selects front-hemisphere oblique azimuths maximizing occlusion-weighted 2D keypoint separation $V_{\mathrm{occ}}(v; P_t) \cdot d_{\mathrm{sep}}(v)$, and triggers cached Top-2 disambiguation only on low-margin ties (`use_active_viewpoint=True` by default, with zero duplicate 3D scene or overlay modeling).
   - **Calibrated Adaptive Early Stopping**: runs up to `max_refine_iters=2` closed-loop visual refinement steps while early-stopping converged high-confidence skills after iteration 1.

3. **Hierarchical Memory & Flexible VLM-Callable `reset` Tool (`icml_harness/memory.py`, `icml_harness/vlm_backend.py`, `icml_harness/harness_policy.py`)**
   - **Episodic Keyframe Multi-Turn History & Turn-0 3D Scene Snapshot**: retains Turn-0 object layout (`initial_3d_scene_snapshot_L_to_R`), persistent key-value state scratchpad (`persistent_state_memory`), non-overlapping placement memory, and memory-augmented CoT grounding labels.
   - **Proprioceptive Flexible `reset` Tool**: exposes arm-home deviation (`at_home`, `dist_from_home_cm`, `rot_from_home_deg`) so the VLM planner decides when to clear/re-home an arm on demand (`op="reset"`) rather than wasting fixed inter-skill resets.

4. **One Policy Across 4 Robot Platforms via Thin Adapters**
   - **LIBERO-PRO** (Single-Arm Franka Panda): `icml_harness/libero_adapter.py`
   - **RMBench** (Dual-Arm ALOHA-Agilex): `icml_harness/robotwin_adapter.py`
   - **AgileX Piper (6-DoF) + Pika Gripper** (Single-Arm Tabletop MuJoCo 3.x Testbed): `icml_harness/real_robot_sim.py`
   - **LimX Dynamics TRON 2 (`DACH_TRON2A`)** (Dual-Arm 7-DoF Humanoid MuJoCo 3.x Testbed with 4-layer dual-arm collision avoidance): `icml_harness/real_robot_sim.py`

---

## Verified Experimental Results (Frozen `Qwen3.8-27B` BF16, Zero Training)

### 1. LIBERO-PRO 5×4 Official 50-Trial Benchmark (`10,000` Rollouts)
Evaluated across all **20 suites** (`object / swap / lan / task / env` × 4 suites × 10 tasks × 50 initial states = **`10,000` rollouts**), with **`0` real runtime errors** and **`220/220 (100%)`** independent official action-replay verification:

| Suite (`2,500` trials each) | Object | Swap | Lan | Task | Env | Suite Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`libero_spatial`** | `73.2%` | `69.2%` | `70.8%` | `72.0%` | `77.6%` | **`72.56%`** |
| **`libero_object`** | `57.2%` | `56.8%` | `69.8%` | `73.2%` | `73.8%` | **`66.16%`** |
| **`libero_goal`** | `61.8%` | `49.2%` | `64.6%` | `49.8%` | `58.8%` | **`56.84%`** |
| **`libero_10`** | `23.6%` | `23.0%` | `29.0%` | `18.2%` | `35.2%` | **`25.80%`** |
| **Axis Mean (`2,000` each)** | **`53.95%`** | **`49.55%`** | **`58.55%`** | **`53.30%`** | **`61.35%`** | **`55.34% ± 0.97%`** |

- **Overall (`10,000` rollouts)**: **`55.34% ± 0.97%`** (`5,534 / 10,000`).
- **Single-skill 3-suite mean** (`libero_spatial` / `libero_object` / `libero_goal`, `7,500` rollouts): **`65.19%`** (`4,889 / 7,500`).

### 2. RMBench Official 10×100 Dual-Arm Memory Benchmark (`1,000` Rollouts, `demo_clean`, `is_test=True`)
Evaluated using the exact official `RMBench/scripts/eval_policy.py` protocol (`st_seed=100000`, 100 expert-checked valid seeds per task from [`data/rmbench_official_100seeds.json`](data/rmbench_official_100seeds.json), `--isolate-episodes`, **`0` real runtime errors**):
- **Overall Success Rate**: **`26.50% ± 2.74%`** (`265 / 1,000`) | **Official `avg_max_reward`**: **`0.2700`** | **Non-Zero Tasks**: **`8 / 10`**

| Task (`100` official seeds each) | `put_back_block` | `press_button` | `observe_and_pickup` | `rearrange_blocks` | `battery_try` | `blocks_ranking_try` | `place_block_mat` | `swap_blocks` | `cover_blocks` | `swap_T` | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Success Rate** | **`83.0%`** | **`77.0%`** | **`66.0%`** | **`19.0%`** | **`10.0%`** | **`4.0%`** | **`3.0%`** | **`3.0%`** | `0.0%` | `0.0%` | **`26.50%`** |
| **`avg_max_reward`** | `0.8300` | `0.7700` | `0.6600` | `0.1900` | `0.1000` | `0.0400` | `0.0300` | `0.0300` | `0.0500` | `0.0000` | **`0.2700`** |

### 3. Real-Robot Sim-to-Real Capability Transfer (Zero-Shot, Official Vendor CAD/STL)
Built directly from official **AgileX Piper + Pika Gripper** and **LimX TRON 2 (`DACH_TRON2A`)** URDF/MJCF/STL assets in MuJoCo 3.3.2 (with exact real-world initial poses—folded-level on Piper+Pika and `DEFAULT_INIT_JOINTS` horse-stance on TRON 2—plus 4-layer dual-arm capsule collision avoidance on TRON 2):

- **Real-World Tabletop Asset Suite (`6` tasks × `20` randomized trials = `120` rollouts per robot, `seeds 0–19`)**:

| Task (`20` randomized trials each) | Real-World Props | AgileX Piper+Pika (Single-Arm) | LimX TRON 2 (Dual-Arm) | TRON 2 Zero-Collision Rate |
| :--- | :--- | :---: | :---: | :---: |
| `block_on_coaster` | Wooden block + blue coaster | **`19 / 20 (95.0%)`** | **`13 / 20 (65.0%)`** | `90.0%` (`18/20`) |
| `drawer_put_block_close` | Desktop drawer (open-start) + wooden block | **`17 / 20 (85.0%)`** *(in drawer: 20/20)* | **`8 / 20 (40.0%)`** *(in drawer: 14/20)* | **`95.0%`** (`19/20`) |
| `pen_into_holder` | Pen + desktop pen holder | **`11 / 20 (55.0%)`** | **`13 / 20 (65.0%)`** | **`100.0%`** (`20/20`) |
| `tidy_trash_to_bin` | Banana + paper ball + trash bin | **`10 / 20 (50.0%)`** *(≥1 item: 19/20)* | **`1 / 20 (5.0%)`** *(≥1 item: 17/20)* | **`100.0%`** (`20/20`) |
| `serve_bottle_cup_tray` | Water bottle + metal cup + metal tray | **`7 / 20 (35.0%)`** *(≥1 item: 18/20)* | **`4 / 20 (20.0%)`** *(≥1 item: 14/20)* | `95.0%` (`19/20`) |
| `drawer_open_put_block_close` | 3-tier desktop drawer (closed-start) + block | **`2 / 20 (10.0%)`** *(opened: 20/20 = 100%)* | **`2 / 20 (10.0%)`** *(opened: 6/20)* | **`100.0%`** (`20/20`) |
| **5-Task Core (`100` trials)** | **11 real desktop props** | **`64 / 100 (64.0% ± 9.4%)`** | **`39 / 100 (39.0% ± 9.6%)`** | **`96.0%` (`96/100`)** |
| **All 6 Tasks (`120` trials)** | **11 real desktop props + 3-tier drawer** | **`66 / 120 (55.0% ± 8.9%)`** | **`41 / 120 (34.2% ± 8.5%)`** | **`96.7%` (`116/120`)** |

#### AgileX Piper + Pika Gripper (`120`-Trial Real-Asset Suite)
![AgileX Piper + Pika Gripper Real-Asset Showcase](assets/piper_pika_real_assets_gallery.jpg)

#### LimX TRON 2 `DACH_TRON2A` (`120`-Trial Real-Asset Suite, `96.7%` Dual-Arm Zero-Collision)
![LimX TRON 2 DACH Real-Asset Showcase](assets/tron2_dach_real_assets_gallery.jpg)

---

## Repository Structure

```text
icml_harness/
  sensor_contract.py    # Zero-leakage SensorFrame, PinholeCamera, RobotAdapter/BimanualRobotAdapter contracts
  harness_policy.py     # Unified Parallax visual-choice manipulation policy
  perception.py         # Multi-view 3D fusion, tabletop segmentation, chroma-contrast flat-landmark snapping
  affordance.py         # Multi-orientation 6-DoF grasp/contact proposals + optional AO-Grasp scoring
  imagination.py        # Real2Sim 3D ghost-gripper & oblique side-view choice-board rendering
  proposals.py          # Coarse-to-fine SE(3) direction & magnitude candidate generation
  memory.py             # Hierarchical WorkingMemory (Turn-0 3D snapshot, KV state, occupancy) & EpisodicExperienceBank
  vlm_backend.py        # OpenAI-compatible vLLM client (prefill logprob choice) & local HF backend
  libero_adapter.py     # Zero-leakage LIBERO-PRO adapter & eval shell
  robotwin_adapter.py   # Zero-leakage RMBench dual-arm adapter & eval shell
  real_robot_sim.py     # MuJoCo 3.x AgileX Piper+Pika & LimX TRON 2 sim-to-real platforms + 4-layer collision guard
  replay_verify.py      # Independent official action-replay verifier
scripts/
  eval_libero.py                    # LIBERO-PRO evaluator (multi-init, --resume, --verify-replay)
  eval_robotwin.py                  # RMBench evaluator (--seeds-file, --isolate-episodes, max_reward)
  eval_real_robot_sim.py            # Piper+Pika & LimX TRON 2 sim-to-real evaluator + HD MP4 recorder
  build_rmbench_official_seeds.py   # Official RMBench st_seed=100000 expert-check seed manifest builder
  run_libero_pro_vllm_queue.sh      # Parameterized single-GPU vLLM + multi-worker LIBERO-PRO queue template
  run_rmbench_vllm_queue.sh         # Parameterized single-GPU vLLM + multi-worker RMBench queue template
data/
  rmbench_official_100seeds.json    # Reproducible 10x100 official RMBench expert-checked test seed manifest
tests/                              # 49 unit & zero-leakage static AST / runtime sandbox tests
```

---

## Quick Start

### 1. Install Dependencies & Run Zero-Leakage Unit Tests (`49/49`)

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

### 3. Evaluate on LIBERO-PRO

```bash
export LIBERO_PRO_DATA=/path/to/libero_pro_data
export AOGRASP_NPZ=/path/to/pointscore.npz   # optional

python scripts/eval_libero.py \
  --suite libero_10_env \
  --libero-pro-root "$LIBERO_PRO_DATA" \
  --tasks 0,1,2,3,4,5,6,7,8,9 --init-indices 0 \
  --max-steps 1150 --mode real2sim_3d \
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
  --tasks block_on_coaster,pen_into_holder,tidy_trash_to_bin,serve_bottle_cup_tray,drawer_put_block_close,drawer_open_put_block_close \
  --seeds 0-19 --max-steps 520 \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --record-video --video-seeds 0 --resume --out runs/real_robot_piper_pika

MUJOCO_GL=egl python scripts/eval_real_robot_sim.py \
  --platform tron2_dach \
  --assets-root third_party/real_robot_assets \
  --tasks block_on_coaster,pen_into_holder,tidy_trash_to_bin,serve_bottle_cup_tray,drawer_put_block_close,drawer_open_put_block_close \
  --seeds 0-19 --max-steps 520 \
  --vlm-url http://127.0.0.1:8196/v1 --served-model qwen38-27b \
  --record-video --video-seeds 0 --resume --out runs/real_robot_tron2_dach
```

---

## License

Released under the [MIT License](LICENSE). Upstream simulator and robot description assets (LIBERO-PRO, RMBench, LimX TRON 2, AgileX Piper/Pika) remain under their respective original licenses and are not redistributed in this repository.
