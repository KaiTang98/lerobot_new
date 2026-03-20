# AI coding agent guide for this repo

Use this as your fast-start map for working productively in this codebase.

## Big picture architecture
- Library: PyTorch-based robotics stack with datasets, policies, environments, processors, and robot I/O.
- **This fork** extends LeRobot for **fabric/cloth manipulation** with Denso industrial arms, Quest 3 VR teleoperation, and real-time fabric mesh sensing (SAM2 + MeshGAT).
- Key packages (under `src/lerobot/`):
  - `datasets/`: `LeRobotDataset` format, HF Hub integration, sampling utils.
  - `policies/`: policy families (ACT, Diffusion, TDMPC, VQ-BeT), `factory.py` to construct policies and their processors.
  - `processor/`: processing primitives and pipelines. Core abstraction:
    - `EnvTransition` (typed dict carrying observation/action/reward/etc.)
    - `ProcessorStep` units chained into `PolicyProcessorPipeline` (batched tensors) and `RobotProcessorPipeline` (unbatched robot dicts). See `docs/source/introduction_processors.mdx`.
    - Converters in `lerobot.processor.converters` bridge robot dicts ⇄ transitions ⇄ batch tensors.
  - `envs/`: gymnasium environments and utilities for evaluation/simulation.
  - `robots/`, `motors/`, `cameras/`, `teleoperators/`: hardware integration layers.
  - `scripts/`: CLI entrypoints for training/eval/record/replay, etc.
  - `configs/`: Draccus-backed config dataclasses and parser (`lerobot.configs.parser`).
- Central training flow (`scripts/lerobot_train.py`):
  1) Parse `TrainPipelineConfig` via Draccus
  2) `make_dataset(cfg)` loads dataset and exposes `dataset.meta.stats`
  3) `make_policy(cfg.policy, ds_meta, rename_map)` constructs model
  4) `make_pre_post_processors(...)` builds pre/post pipelines (normalization uses `dataset.meta.stats`)
  5) Data loop uses `accelerate.Accelerator`, logs, checkpoints, optional eval via `envs`

## Custom modules in this fork

### Denso Robots (`src/lerobot/robots/denso_*`)
- **denso_deltapose_force**: Primary robot. Dual-arm Denso with DeltaPose control + force/torque feedback. TCP client connecting to Windows controller.
  - `get_observation()`: 51 state scalars (joint pos/vel, cartesian pose, F/T per arm) + camera frames (RGB/Depth)
  - `send_action()`: 12 DeltaPose values + start/end flags + buttons. Serialized as JSON over TCP.
  - Observation includes internal `_last_remote_action` dict (48 intime des* values) consumed by processors.
- **denso_deltapose**: Same as above without force/torque.
- **denso_windows**: Direct Windows TCP mode.

### Quest 3 VR Teleoperator (`src/lerobot/teleoperators/quest_haptics/`)
- `BiQuestHapticsTeleop`: Meta Quest 3 with haptic feedback.
- `get_action()`: Left/right hand pose (position + quaternion) + button states.
- `send_feedback()`: Haptic feedback to controllers.
- type: `bi_quest_haptics`

### Fabric Sensing Processors (`src/lerobot/processor/`)
- **`FabricPointCloudProcessorStep`** (`fabric_pointcloud_processor.py`): SAM2 segmentation → depth projection → centered point cloud (1024, 3).
- **`MeshGATObservationProcessorStep`** (`mesh_gat_processor.py`): Point cloud → MeshGAT inference → mesh vertices (V, 3).
- **`DensoDeltaPoseStripRemoteActionStep`**: Strips `_last_remote_action` from observations before dataset storage.
- **`DensoDeltaPoseTeleopFusionStep`**: Fuses teleop action with observation-derived intime fields.
- **`QuestHapticsDensoDeltaPoseForceRobotActionStep`**: Maps Quest VR poses → DeltaPose robot actions.
- Factory: `make_teleop_robot_processors(robotConfig, teleopConfig)` auto-selects correct pipeline combo. If `enable_meshgat=True`, adds SAM2 + FabricPCL + MeshGAT steps.

### Custom Feature Types (`src/lerobot/configs/types.py`)
- `FeatureType.PCL`: Point cloud data (N, 3) float32
- `FeatureType.MESH`: Mesh vertex data (N, 3) float32

### Standalone Mesh Detection (`mesh_detection/`)
- Independent system for developing/testing fabric mesh detection pipeline.
- **Not part of LeRobot framework** — can run standalone with `python main.py --config config.yaml`.
- Contains: camera manager, SAM2 tracking, fabric detection, point cloud processing, 2D/3D visualization.
- Do NOT import from `src/lerobot/` into `mesh_detection/` or vice versa.

### External Submodules (`external/`)
- `external/sam2/`: Meta Segment Anything 2. API wrapper: `external/sam2_api.py` → `SAM2CameraRunner`.
- `external/mesh_gat/`: Custom MeshGAT model. API: `external/mesh_gat/api.py` → `load_meshgat_model()`.
- **Never modify submodule internals directly.** Use API wrapper files.

### YAML Configs (`configs/`)
- `denso_deltapose_force_meshgat.yaml`: Recording with MeshGAT fabric sensing enabled.
- `denso_deltapose_force_standard.yaml`: Standard recording without MeshGAT.

## Project conventions and patterns
- Keep registry/availability lists in `src/lerobot/__init__.py` in sync when adding:
  - environments (`available_tasks_per_env`), datasets (`available_datasets_per_env`), policies (`available_policies`, `available_policies_per_env`)
  - tests reference these (see `tests/test_available.py`).
- Policies must expose a stable `name` class attribute consistent with `available_policies`.
- Processor contracts: steps can modify feature shapes/types; declare via `transform_features()` to keep dataset schemas correct. Feature specs live in `lerobot.configs.types` (`PolicyFeature`, `FeatureType`, `PipelineFeatureType`).
- Pre/Post processors are created from policy config and optionally a pretrained path; normalization stats come from the dataset and `policy.config.normalization_mapping`.
- CLIs are defined in `pyproject.toml` `[project.scripts]` (e.g., `lerobot-train`, `lerobot-eval`, `lerobot-dataset-viz`, `lerobot-record`, `lerobot-replay`, etc.).

## Development guidelines for this fork

### Key documents to read first
- **`copilot/dev-plan.md`**: Current development progress and TODO list. Read this before starting any task.
- **`copilot/architecture.md`**: Detailed architecture doc with module relationships, data flows, and code patterns.
- **`copilot/copilot-requirements.md`**: Original project requirements.
- **`README_new.md`**: Command-line usage guide for all features.

### Workflow rules
1. Before any task, read `copilot/dev-plan.md` to understand current progress.
2. After completing a step, update `dev-plan.md`: move completed content before "TODO", add `[已完成 - yyyy.mm.dd]` tag.
3. New CLI commands → update `README_new.md`.
4. Code and comments in English; documentation in Chinese.
5. Minimal implementation — add features only when needed.
6. One module at a time — don't make cross-cutting changes without planning.

### Three pipeline model (record/eval flow)
```
robot.get_observation() → robot_observation_processor → processed_obs
teleop.get_action() → teleop_action_processor(action, obs) → processed_action
                    → robot_action_processor(action, obs) → robot.send_action()
```

### Denso-specific notes
- Robot communicates via TCP JSON with Windows server (r_state_A/B, r_action_A/B).
- `_last_remote_action` is an internal observation field — must be stripped by `DensoDeltaPoseStripRemoteActionStep` before dataset storage.
- `send_action(action, is_infer=True/False)` differentiates between policy inference and teleop modes (different clipping and payload format).
- Connection timeout: 30s max with retry logic.

### MeshGAT integration notes
- `enable_meshgat=True` in robot config activates the full pipeline.
- Camera intrinsics are populated after `robot.connect()` — processors may need runtime updates (see `lerobot_record.py` post-connect code).
- SAM2 runner needs an initial prompt (point or box) to start tracking.
- MeshGAT model is lazy-loaded on first inference call.
- `expected_num_vertices` ensures consistent dataset dimensions across episodes.

## Developer workflows
- Runtime requirements: Python 3.10+, PyTorch 2.2+, ffmpeg presence for video. Optional extras for specific envs/hardware (see `pyproject.toml` optional-dependencies).
- Install for development:
  - Editable install: `pip install -e .` and optionally extras like `pip install -e ".[aloha,pusht]"`.
  - SAM2: `cd external/sam2 && pip install -e .`
  - Submodules: `git submodule update --init --recursive`
- Lint/Type:
  - Ruff configured via `pyproject.toml` (`line-length=110`, selected rules E/W/F/I/B/C4/UP/SIM; ignores include E501). Mypy is enabled gradually; many modules are ignored except selected subpackages.
- Tests:
  - Unit tests use pytest (see `tests/`); minimal smoke tests live in `tests/test_available.py`.
  - End-to-end smoke training/eval flows are scripted in the `Makefile` as small runs (CPU/GPU selectable via `DEVICE`), e.g. `test-act-ete-train`, `test-diffusion-ete-eval`, `test-smolvla-ete-*`.
- Training/Eval examples (from `README.md` and `scripts/lerobot_train.py`):
  - Reproduce SOTA example: `lerobot-train --config_path=lerobot/diffusion_pusht`
  - Direct flags (short E2E used in Makefile):
    - Train ACT on ALOHA sim: `lerobot-train --policy.type=act --env.type=aloha --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human ...`
    - Evaluate a checkpoint: `lerobot-eval --policy.path=tests/outputs/act/checkpoints/000004/pretrained_model --env.type=aloha ...`
- Dataset tooling:
  - Visualize: `lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0`
  - Dataset format and temporal slicing are described in `README.md`.
- Docker: user/internal Dockerfiles under `docker/` for building images.

## Integration points and external deps
- HF Hub: models and datasets are hosted under `https://huggingface.co/lerobot`; `huggingface-hub` is a core dep. Policies can push to hub via `PreTrainedPolicy.push_model_to_hub` and the training script pushes processors if configured.
- Accelerate: distributed/mixed precision handled via `accelerate.Accelerator` in training; evaluation supports vectorized envs.
- Gymnasium-based envs: optional extras (`aloha`, `pusht`, etc.) provide environment packages like `gym-aloha`, `gym-pusht`.
- Visualization: `rerun-sdk` used for dataset viz.
- Experiment tracking: optional Weights & Biases via `lerobot.rl.wandb_utils.WandBLogger` and `cfg.wandb.*`.

## Common code patterns and examples
- Building processors for a pretrained policy:
  ```python
  from lerobot.policies.factory import make_policy, make_pre_post_processors
  ds = make_dataset(cfg)  # exposes ds.meta.stats
  policy = make_policy(cfg.policy, ds_meta=ds.meta, rename_map=cfg.rename_map)
  pre, post = make_pre_post_processors(
      policy_cfg=cfg.policy,
      pretrained_path=cfg.policy.pretrained_path,
      preprocessor_overrides={
          "device_processor": {"device": "cuda"},
          "normalizer_processor": {
              "stats": ds.meta.stats,
              "features": {**policy.config.input_features, **policy.config.output_features},
              "norm_map": policy.config.normalization_mapping,
          },
          "rename_observations_processor": {"rename_map": cfg.rename_map},
      },
      postprocessor_overrides={
          "unnormalizer_processor": {
              "stats": ds.meta.stats,
              "features": policy.config.output_features,
              "norm_map": policy.config.normalization_mapping,
          },
      },
  )
  ```
- Building robot processors with MeshGAT:
  ```python
  from lerobot.processor.factory import make_teleop_robot_processors
  # Automatically selects correct pipeline based on robot/teleop type
  # If robotConfig.enable_meshgat=True, includes SAM2+FabricPCL+MeshGAT steps
  teleop_proc, robot_proc, obs_proc = make_teleop_robot_processors(robotConfig, teleopConfig)
  ```
- Keep availability maps updated when you add new envs/policies/datasets and mirror changes in `tests/test_available.py`.

## Where to look first
- **Development progress and TODO**: `copilot/dev-plan.md`
- **Detailed architecture**: `copilot/architecture.md`
- **CLI usage guide**: `README_new.md`
- High-level usage and install: `README.md`, `docs/source/*.mdx`
- CLI training flow: `src/lerobot/scripts/lerobot_train.py`
- CLI recording flow: `src/lerobot/scripts/lerobot_record.py`
- Policy creation and processors: `src/lerobot/policies/factory.py`, `src/lerobot/processor/*`
- Processor factory (robot pipelines): `src/lerobot/processor/factory.py`
- Denso robot implementation: `src/lerobot/robots/denso_deltapose_force/`
- Quest teleoperator: `src/lerobot/teleoperators/quest_haptics/`
- Fabric sensing processors: `src/lerobot/processor/fabric_pointcloud_processor.py`, `src/lerobot/processor/mesh_gat_processor.py`
- Availability registries: `src/lerobot/__init__.py`
- YAML configs: `configs/denso_deltapose_force_*.yaml`
- Standalone mesh detection: `mesh_detection/`
- Test patterns and fixtures: `tests/`

If any of the above feels ambiguous for your task (e.g., missing commands for a new policy or unclear processor contracts), leave a short note in your PR and request clarification; we'll update this guide promptly.
