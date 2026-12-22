# DexLink on DexRetargetBench: analysis record

This fork was created to test DexLink on [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) (h2r-bench), Set 1 version `v0.4`. This page keeps the analysis so that the work can be picked up again.

**Status (2026-12-22): shelved, nothing implemented.** DexLink trains one policy per task and the authors report 1-20 GPU-hours per task, so the 50 tasks of Set 1 are beyond the Bench Team's compute. The method is listed in [h2r-bench issue #29](https://github.com/DexRetargetBench/h2r-bench/issues/29) for that reason. The fork's code is the upstream code.

Everything below comes from reading the code at commit `2b54b10` (the same commit as `meenalparakh/dexlink` `master`) and the paper ([arXiv 2611.34936](https://arxiv.org/abs/2611.34936) v1). No environment was installed and nothing was run. Line numbers refer to that commit. [§8](#8-verified-and-inferred) lists what is inferred.

## 1. The target

| Item | Value |
| --- | --- |
| Tasks | Set 1 `v0.4`: 50 human demonstrations at 30 Hz, 709 s in total, from ARCTIC, OakInk2, HOT3D, TACO and DexterHand |
| Robot | `vw_free_sharpa_wave`: two Sharpa Wave hands, 22 position-controlled finger joints each; each wrist is a free joint driven by an SE(3) spring-damper (kp 300 N/m and 20 N·m/rad, critically damped, 2 kg carriage) and commanded by its world pose |
| Task package | Read with `h2r_io`: MANO joints `(T,21,3)` and vertices, part poses, object joint angles, meshes, the MuJoCo scene `scene.xml`, the robot MJCF and a URDF with six virtual wrist joints |
| Evaluation | The bench owns the physics (MuJoCo, 300 Hz). A controller process receives states over a socket and returns joint targets; its control period is a whole number of physics steps. Objects start at frame 0 with zero velocity, no warm-up; the task runs at 1x speed |
| Leaderboard | All 50 cases, mode `sim`, seeds 0-9, build time recorded with `time-stage` |

The bench requires a method that cannot read the common MJCF to move its training to mjlab + MJWarp, keeping its own algorithm, and to keep its native control rhythm.

Structure of the 50 tasks:

| Tasks | Hands | Objects |
| --- | --- | --- |
| ARCTIC × 10 (21-30 s each) | Both | One object with two parts on a hinge |
| HOT3D × 10 (3.5-14 s) | Both | One rigid object |
| DexterHand × 10 (20 s) | Left only | One rigid object |
| TACO × 10 (3-7 s) | Both | Tool and target, both moving |
| OakInk2 × 10 (5-27 s) | Both, one task right only | Two objects moving; in two tasks one is hinged; some static fixtures |

## 2. Why per-task training

- `dexlink/src/reference/arctic/train.py` takes one reference file per call (`env.task_cfg.oakink_exported_path`).
- The policy's output layer has `T × A_res` units, a residual per reference frame (`dexlink/src/rl/agent/agent_utils.py:488-499, 645-648`), so its size is tied to one clip.
- The only task input is the scalar frame index (`dexlink/src/rl/world/obs_manager.py:388-396`).

The multi-task code in `dexlink/multitask_cup/` is a separate path for 30 cup variants with changed policy inputs and outputs.

## 3. Retargeting and reference (dense ARCTIC path)

Files: `dexlink/src/reference/arctic/` (`A/`), `dexlink/src/retargeting/data/process_arctic.py` (`PA`), `dexlink/src/retargeting/optimization/optimizer_final.py` (`OPT`), `dexlink/scripts/retargeting/run_trajopt_arctic.py` (`RTA`), `dexlink/src/retargeting/data/hand_cfgs/xhand.py` (`XH`).

### 3.1 Input

A pickled dictionary (`PA:860`); every array is sliced `[start:end:skip]` (`PA:813-822`).

| Field | Shape | Units | Read at |
| --- | --- | --- | --- |
| `world_coord['joints.<side>']` | `(T,21,3)` | m, world | `PA:805, 890-897` |
| `world_coord['verts.<side>']` | `(T,V,3)` | m, world | `PA:883-888` |
| `params['obj_trans']` | `(T,3)` | mm | `PA:945-946` |
| `params['obj_rot']` | `(T,3)` | axis-angle | `PA:939-941` |
| `params['obj_arti']` | `(T,)` | rad | `PA:948-950` |

- Joint order is MANO's (wrist; index, middle, little, ring, thumb; then tips thumb to little), the same as the bench's `joints_m`.
- There is no frame-rate field; frames are used one to one (`skip=1`).
- MANO parameters are not used. `MANO_{LEFT,RIGHT}.pkl` is needed for the face topology of 23 surface keypoints (`dexlink/src/retargeting/data/human_hand_kpts.py`).
- The object comes from a DexMachina URDF (`A/prepare.py:99-120`). Per frame its visual meshes are merged into one mesh at that frame's hinge angle (`PA:974-1012`), sampled at 512 surface points, and loaded into Drake as one body (`OPT:537-553`).
- `A/prepare.py` also requires the raw ARCTIC files and a DexMachina checkout; `A/config.py` holds a fixed list of nine clip ids.

### 3.2 Per-frame optimization

- Variables: the hand's joint positions including six virtual wrist joints. Cost: `exp(hand configuration cost) × relational cost` (`OPT:1184-1188`), over 39 hand keypoints matched to the object samples. The penetration term is computed but not used (`OPT:970`).
- The same initial guess for every frame, `U(-0.1, 0.1)` with seed 42 (`OPT:1379, 1402-1405`). No warm start, no temporal term.
- `Solve(prog)` is called with SNOPT options set; `is_success` is printed, not checked (`OPT:1393-1431`). Fewer than 100 cost evaluations triggers a retry with the next seed, without a bound (`OPT:1435-1447`).
- Then a per-joint-group line search (wrist, thumb, index, mid, ring, pinky; 31 samples, ±0.1, two passes) for 1 mm clearance and for contact where human keypoints are within 1 cm of the object (`OPT:1593-1861`). A remaining violation is only printed.
- `generate_non_colliding_trajectory_drake.py` is not part of this path.
- Jobs are one subprocess per frame and hand (`A/retarget_clip.py`), `--max-workers` at a time; existing outputs are skipped. The paper gives about 10 CPU-minutes per template.

### 3.3 What a new hand must provide

- A Drake-loadable URDF with a link `root`, six one-DoF wrist joints named `{L|R}_forearm_{tx,ty,tz,roll,pitch,yaw}_link_joint`, collision geometry on the palm and every finger link, and fixed links for the five tips and the 23 surface keypoints (the `_6dof_kpts_abs_obj` variant for XHand).
- Configuration keys actually read: `urdf_path`, `wrist_link_name`, `human_robot_link_map` (16 entries), `human_robot_kpt_map` (39), `finger_joint_maps` (keys exactly wrist, thumb, index, mid, ring, pinky), `open_qpos`, and for RL `all_tactile_links` and `actuators`.
- The human keypoints are defined by rule (`human_hand_kpts.py:16-40`): MCP and PIP joints, tips, and points at 1/3 and 2/3 along the finger segments and 1/2 along palm segments, placed on the surface. The robot keypoints for an anthropomorphic hand can be generated by the same rule.
- `assets/robots/xhand/retarget_config.yaml` is not read by any Python code.

Hard-coded outside the hand configuration:

- literal `"xhand"`: about 50 occurrences in `dexlink/src` and `dexlink/scripts`, on this path `A/retarget_frame.py:35`, `RTA:31-62`, `A/assemble_dense_motion.py:271-272, 353, 372`;
- wrist joint names: `A/assemble_dense_motion.py:110-125`, `dexlink/src/retargeting/optimization/motion_sequence_optimizer.py:50-90, 288-308`, `OPT:1038-1047`, `dexlink/src/retargeting/data/oakink_processor_sequence.py:72-108, 184-187`, `dexlink/src/rl/world/robot.py:71-80`;
- one DoF per joint and URDF limits: `dexlink/src/rl/world/robot.py:446, 489-496`;
- five tactile links: `dexlink/src/rl/world/obs_manager.py:492-503`.

The number of finger joints is not hard-coded.

### 3.4 Output

Per-frame results are stacked; the three wrist angles are unwrapped (`A/assemble_dense_motion.py:110-125`). There is no smoothing, resampling or frame dropping.

The RL-readable file `arctic_sequence_exported.npy` is a dictionary (`A/assemble_dense_motion.py:368-437`):

| Keys | Content |
| --- | --- |
| `<side>_jnames`, `<side>_jvals` | Joint names and `(T,nq)` values; wrist translations are world metres |
| `reference_obj_pos/quat/rot/arti`, `retargeted_obj_*` | Object state per frame (the two sets are identical) |
| `<side>_mano_joints`, `<side>_mano_verts` | Human hand per frame |
| `reference_keypoint_names`, `<side>_reference_keypoint_pos`, `<side>_human_reference_keypoint_pos/_valid` | 16 keypoints of the robot (FK) and the human |
| `scene_object_ids/names/urdf_paths`, `scene_object_pos/quat/rot` `(T,N,·)`, `scene_object_arti_vals` `(T,N,A)` with `_valid_mask` and `_names`, `scene_object_active_mask` `(T,N)`, `scene_object_static`, `scene_object_friction` | The scene: the object and a static support block |
| `active_sides`, `is_active_left/right`, `side`, `phase_names`, `phase_lengths`, `target_articulation_link_names` | Structure |

The format is the one all native multi-object tasks use.

### 3.5 Limits of this path

- Both hands are required (`PA:883-897`, `A/assemble_dense_motion.py:133-139`).
- Exactly one object joint is assumed (`PA:948-950`); a rigid object fails the width checks (`RTA:137-141`).
- The scene is fixed to the object plus one support block (`A/runtime.py:103-109`).
- The mesh-repair fallback points at `dexlink/src/scripts/trajopt/make_connected_watertight_mesh.py`, which does not exist (`OPT:206-213`); the script is in `dexlink/scripts/retargeting/`.

The RL environment is wider than this path: a single active hand works (`dexlink/src/rl/multi_object/obs_manager.py:428-430`), several objects with per-object joints are in the payload format, and `dexlink/src/rl/dual_active/` handles two objects active at once (native task `v3_08_lid_on_container`, selected by name or by `env.env_class = "dual_active_object"`).

## 4. RL environment

`create_env` returns `MultiObjectEnv` (`dexlink/src/rl/multi_object/env_factory.py`). `dexlink/src/rl/sim/` is a legacy tree and is not used. Paths below: `W/` = `dexlink/src/rl/world/`, `M/` = `dexlink/src/rl/multi_object/`, `C/` = `dexlink/src/rl/config/`.

### 4.1 Preset layers and resolved values

Layers, later wins: dataclass defaults (`C/base.py`) → `oakink_default` (`C/oakink_presets.py:12-404`) → `oakink_default_v7_0` → `ppo_base_preset` → `ppo_preset_xhand` → `SEQ_DEFAULT_PRESET_SIM` (`C/seq_oakink_presets.py:473-550`) → `…WEIGHTED_POLICY_V3` (`:552-567`) → `SEQ_BIMANUAL_REQUIRED_SETTINGS` (`:11-30`) → `NO_TEMPLATE_REWARD_OVERRIDES` (only that variant) → `arctic/train.py:90-112`.

| Item | Value |
| --- | --- |
| Physics | dt 1/120 s, 4 substeps hard-coded (`W/physics_sim.py:1125`), gravity -9.81, Newton solver, self-collision off |
| Control | Decimation 8: one policy step is 1/15 s |
| Environments | 1,024 (32 with `--local`) |
| Residual scales | Wrist 0.025 m and 0.45 rad, fingers 0.45 rad (`C/seq_oakink_presets.py:493-495`) |
| Target blend | α from 0.5 to 1.0 over the 8 steps, `α_i = 0.5 · 2^(i/7)` |
| Termination | Object 0.15 m / 0.57 rad / 0.57 rad hinge from its reference |
| Reset | Random start frame weighted by visitation density, hand noise 0.001, no object noise |
| DR, curriculum, assistance | None |

`no_template_reward` differs from `our_method` only by `hand_cfg_weight = hand_obj_rel_weight = 0`, which also removes the hand-object termination.

### 4.2 Genesis boundary

`import genesis` appears only in `W/physics_sim.py` (1,248 lines) and `M/physics_sim.py` (482), plus private collider access in `W/contact_info_sim.py:286-329`. The managers call about 30 wrapper methods. What a second backend must provide:

- scene and solver setup, URDF entities with material friction and gravity compensation (`W/robot.py:134-146`, `W/art_object.py:160-172`);
- gains and force ranges, `control_dofs_position`;
- `inverse_kinematics` for the wrist (`W/physics_sim.py:782-863`);
- state write per environment, state read (base, DoF, link poses and velocities);
- net contact force per link pair;
- cameras: a reference video at start (`env.task_cfg.save_reference_video`) and periodic frames.

Genesis semantics that reach beyond those calls:

1. The wrist is six one-DoF joints everywhere: joint observation, reset values, IK targets, smoothness reward, height shift.
2. `urdfpy` FK and meshes give the reference wrist poses, link positions and surface samples.
3. Targets are rewritten at every physics step inside the method's own decimation loop.
4. A partial reset calls `physics.step()` once for all environments, unless the action manager's own reset ran, as it does in evaluation (`W/env.py:329-332`).

### 4.3 Action

- The policy emits `T × 36` residual means for two XHands (per hand 3 wrist translation, 3 wrist rotation vector, 12 fingers) and blends them with Gaussian weights over frames around the current one (σ = 5 frames, same active object; `agent_utils.py:522-555`). Learned state-independent log-std, initial -1; no clipping.
- Decoding (`agent_utils.py:711-748`): wrist position = blended reference + 0.025 · r; wrist quaternion = reference ⊗ exp(0.45 · r); fingers = blended reference + 0.45 · r.
- The environment receives absolute targets, turns the wrist pose into six joint targets by IK, and clips to 0.95 of the joint range (`W/target_action_manager.py:28-111`, `W/robot.py:479-512`).
- Over the 8 physics steps the target is `previous + α_i · (new - previous)` (`W/action_manager_v2.py:215-233`). After a reset `previous` is the measured joint position.
- All joints are position-controlled; `VELOCITY_CONTROLLED_JOINTS` is used only by the legacy tree. Gains (`XH:198-217`): fingers 20 / 1.5, wrist rotation 60 / 3, wrist translation 350 / 15, force ±100.

### 4.4 Observation

Actor and critic use the same 242 values (two XHands, one hinged object); no noise, no history.

| Term | Size | Content |
| --- | --- | --- |
| `left`, `right` | 75 each | Joint positions (the six wrist entries zeroed), wrist position and 6D rotation, 16 link positions relative to the frame hand's wrist |
| `ref_left`, `ref_right` | 21 each | Reference at the current frame: wrist relative to the object, 6D rotation, finger joints |
| `object` | 10 + 9 | Per scene object: pose in the wrist frame and hinge angle |
| `command` | 1 | Frame index + 0.01 |
| `contact` | 15 + 15 | Per tactile link, per world axis: contact force component above 1e-4, over all scene objects |

The frame hand is the right one if active, otherwise the first active hand.

### 4.5 Reward and termination

| Term | `our_method` | `no_template_reward` | Compares |
| --- | --- | --- | --- |
| `object_tracking` | 0.625 | 0.75 | Active objects against the reference: position, rotation, hinge |
| `hand_cfg` | 0.083 | - | Keypoint pair vectors and palm normal against the robot reference |
| `hand_obj_rel` | 0.083 | - | Hand keypoints to the object point cloud against the reference; only the side named by `side` |
| `retargeted_joint_mse` | 0.167 | 0.20 | Finger joints and wrist pose against the reference |
| `joint_smoothness` | 0.042 | 0.05 | Joint position change per step |
| `task_completion` | +10 | +10 | At the end, every object within 3 cm / 30° / 10° of the last frame |

An episode ends when an object is too far from its reference, and is truncated 40 steps after the last frame. Truncation is treated as termination in GAE (`dexlink/src/rl/agent/ppo.py:679-684`).

### 4.6 Time

- One reference frame per policy step (`W/env.py:252-278, 506-507`), and a policy step simulates 8 × 1/120 s. A 30 Hz clip therefore runs at half speed in simulation. `docs/data-generation.md` treats a row as 1/30 s when rendering.
- The action at frame c is scored against frame c+1.
- All reference heights are shifted so that the object's lowest point at frame 0 is at 0.752 m (`oakink_processor_sequence.py:110-164, 762-848`).
- Native evaluation starts at frame 0 by driving the hands there with IK and 10 hold steps (`M/reset_manager.py:488-541`).

### 4.7 Scene

Two URDF entities: the object (free base, friction 1.0, mass from the URDF) and a static support block (0.20 × 0.20 × 0.10 m, friction 0.1). No table; the ground plane does not collide. Each hand is its own fixed-base entity with friction 1.2 and gravity compensation 1.

## 5. PPO, checkpoints, evaluation

- The entry `dexlink/scripts/rl/train_rl.py` uses `dexlink/src/rl/agent/ppo.py`; `core_agent/ppo.py` is not imported.
- `agent.timesteps` counts policy steps per environment: 50,000 → 6,250 iterations of 8 steps → 51.2M transitions; 250,000 → 31,250 iterations → 256M.
- AdamW 1e-4 for policy and value, γ = λ = 0.95, 4 epochs, minibatch 1,024, clip 0.2, entropy 1e-3, advantages normalized over the buffer; no schedule, no gradient clipping, no observation normalization. The policy loss is summed over the minibatch (`ppo.py:1647`).
- Networks: one `Linear(dim → 64)` per observation term, summed and layer-normalized; policy MLP 64 → 96 → 96 → 96 → `T × A_res`; value 64 → 96 → 96 → 1.
- Checkpoints: `models/<timestep>/{policy,value,policy_obs_processor,value_obs_processor,optimizer}.pt`, 50 per run plus the last. The reference, action scales and reset density are not saved. The ARCTIC presets set no metric, so no `best` is written and the timestep is chosen by hand (`dexlink/src/reference/arctic/evaluate_checkpoint.py:37`).
- `logger.disable=True` also disables checkpoint saving (`dexlink/src/rl/core_agent/wandb_logger.py:165-166`). The direct entry does not check that W&B is online; only `python -m dexlink train` does.
- The seed reaches the run name and `env.reset`; torch and NumPy are not seeded.
- There is no loader without an environment: `PolicyModel` reads dimensions, the reference manager and the hand specs from the environment (`agent_utils.py:465-471, 987-1065`).
- A controller outside the simulator needs: the frame index, the reference arrays, the previous targets, and the current joint positions. There is no recurrent state.
- Native ARCTIC evaluation: 50 episodes from frame 0, mean action, no noise, `early_terminate` off, ADD-AUC over thresholds 1-9 cm averaged over the two parts (`dexlink/src/reference/arctic/add_auc.py`).
- Imported at module level on the training path although not needed by it: `pytorch3d` (`dexlink/utils/rl/eval_utils.py:33`), `dtw`.

Paper and code on the dense-tracking recipe:

| Item | Paper §4.1 | Code default |
| --- | --- | --- |
| Reward | No template rewards | `our_method` |
| Budget | Up to 250k policy steps | 50k |
| Checkpoint | A selection that is not described; best of three seeds also reported | Chosen by hand |

Cost figures from the authors: about 10 CPU-minutes per retargeted template, 1-20 GPU-hours of RL per task (§4.2); `cluster/train_invert_cup.sbatch` allows 4 hours for 50k steps.

## 6. Adaptation that was planned

None of this was implemented, and the choices marked "proposed" were never confirmed.

| Gap | Planned adaptation |
| --- | --- |
| Only XHand | A Sharpa Wave hand configuration; a URDF generated from the bench's robot package with the names of [§3.3](#33-what-a-new-hand-must-provide); keypoints generated by the method's own geometric rule (proposed); tactile links = the five distal segments; gains, limits and friction from the common model |
| Genesis only | A second physics backend on mjlab + MJWarp that loads the task's `scene.xml` whole and reads the model back against the task; managers and PPO unchanged; mjlab's manager environment not used |
| Six virtual wrist joints with IK | The policy's wrist pose goes to the pose servo directly and the IK step disappears; blend linearly in position and spherically in rotation; the smoothness reward uses the wrist's translation and rotation-vector step |
| Wrist servo in training | The spring-damper written to `qfrc_applied` of the free joint at every physics step (world force at the body origin, body-frame torque from the shortest-arc rotation error, body angular velocity damping), compared numerically with the bench's servo before use |
| One structure only | A reference builder for any hands, objects and joints, producing the native payload; `dual_active_object` with all objects active for two-object tasks; table and fixtures as static scene objects; the unused hand held at a fixed pose; height shift off |
| Object for a hand when there are two | Per frame and hand, the object nearest to the human hand surface (proposed) |
| Half-speed clock | Keep the 15 Hz policy and 120 Hz × 8, build the reference every 1/15 s (proposed). Alternative: 30 Hz policy with decimation 4 |
| Evaluation at 300 Hz | 20 ticks per policy step; the client sends at each tick the value the 120 Hz staircase has at that time |
| Recipe | Paper's dense recipe: `no_template_reward`, 250k steps, last checkpoint, seed 42 (proposed) |
| Not reproducible under the bench's clock | The extra global step on partial resets; the 1/480 s integration; the IK settle before evaluation |

Estimated cost for Set 1, unmeasured: about 18,300 hand-frames at 15 Hz, roughly 3,000 CPU-hours of retargeting at the paper's per-template time; 2 × 10⁹ physics steps of training per task at 250k steps, on the order of 14 GPU-hours per task and 700 for the set.

Risks noted: the common wrist is much softer than the native one (about 6 cm of lag at 0.3 m/s) while the wrist residual is scaled by 0.025 m; tasks run at twice the native speed and last up to 445 policy steps, against at most 300 in the paper; per-frame retargeting has no temporal term; the common scene collides the two hands, the native one does not.

## 7. Patterns from other integrations

- **Wrist servo.** The public ConTrack integration ([DexRetargetBench/ConTrack](https://github.com/DexRetargetBench/ConTrack) at `cdb7cf9`, `contrack_h2r/envs/backend.py`) implements the law above in torch, recomputed at every physics substep, with gains from `semantics["pose_servos"]`. It was not compared numerically with the bench.
- **Whole-scene loading in mjlab**: `SceneCfg(spec_fn=...)` attaching the task's scene unprefixed, the task's solver options copied, and about 50 model fields read back.
- **Contacts** belong to the last solve, one substep before the current positions.
- **MJWarp overflow flags** also carry iteration bits; mask to the capacity bits.
- **Task MuJoCo version**: a task compiled by another MuJoCo version loads with stale parameters; require the same version (4.0.1 for `v0.4`).
- **Initial pose**: clip it into the joint ranges; IK can sit slightly past a limit and the bench rejects that.
- **Unused hand**: a palm resting near the floor produced non-finite contact forces in MJWarp 3.12 in the ConTrack integration.

## 8. Verified and inferred

- **Read in the code**: §2 to §5, except the items below.
- **Inferred**: Drake treats the object mesh as its convex hull in distance queries; W&B offline mode is enough for checkpoints to be saved; with 1,024 environments the extra global step on partial resets happens in most policy steps; training runs are not reproducible from the seed; the right-wrist position is not zeroed in the flattened observation although the code intends it (`M/obs_manager.py:436, 500`).
- **Not inspected**: the native ARCTIC inputs and DexMachina object URDFs (`external_data/` is empty), so object mass, inertia and hinge parameters; Genesis defaults.
- **Unmeasured**: retargeting time per dense frame, MJWarp throughput and memory for this scene, stability at 120 Hz.
