# Contributions

This repository is a fork of [ASE](https://github.com/nv-tlabs/ASE) (Peng et al., 2022). This file lists which files are **new**, which ASE files were **modified**, and which were only **moved**. All other files under `ase/` are original ASE code by NVIDIA, unchanged.

The git history shows the same split: the original ASE commits come first, followed by our commits.

## Modified ASE files

| File | Change |
|---|---|
| `ase/run.py` | Adds the repository root to the Python path so that `construction_abs/` can be imported. |
| `ase/utils/parse_task.py` | Registers the eight rebar-tying tasks listed below. |
| `requirements.txt` | Pins the package versions used in this project and adds `tensorboardX`, `gym`, `PyYAML`, `scipy` and `matplotlib`. |

## Moved ASE files (content unchanged)

| From | To |
|---|---|
| `README.md` | `ase/README.md` |
| `docs/` | `ase/docs/` |
| `images/` | `ase/images/` |

## New files

### Environments: `construction_abs/envs/`

Each environment is a new class built on ASE's `HumanoidAMPTask`.

| File | Task name (`--task`) | Purpose |
|---|---|---|
| `rebar_tying_wall_step1.py` | `rebar_tying_wall_step1` | Wall, Step 1: approach and tie a single node |
| `rebar_tying_wall_step2.py` | `rebar_tying_wall_step2` | Wall, Step 2: tie a sequence of nodes |
| `rebar_tying_wall_step2_1022_validation.py` | `rebar_tying_wall_step_validation` | Wall validation, with episode, task-duration and posture logs |
| `rebar_tying_wall_step2_0903_demo_health_safety.py` | `rebar_tying_wall_demo` | Wall health-and-safety demonstration |
| `rebar_tying_slab_step1.py` | `rebar_tying_slab_step1` | Slab, Step 1: approach and tie a single node |
| `rebar_tying_slab_step2.py` | `rebar_tying_slab_step2` | Slab, Step 2: tie a sequence of nodes |
| `rebar_tying_slab_case_study_1022_validation.py` | `rebar_tying_slab_casestudy_validation` | Slab validation, with episode, task-duration and posture logs |
| `rebar_tying_slab_casestudy_multi_abs.py` | `rebar_tying_slab_casestudy_multi_abs` | Slab agent-based simulation case study |

### Configs: `construction_abs/cfg/`

Adapted from ASE's config files.

| File | Used for |
|---|---|
| `env_cfg/[20260204]humanoid_ase_getup.yaml` | Low-level controller training |
| `env_cfg/humanoid_reach_two_hands0618.yaml` | Step 1 training and testing (wall and slab) |
| `env_cfg/humanoid_reach_two_hands0618_casestudy.yaml` | Step 2 training (wall and slab) |
| `env_cfg/humanoid_reach_two_hands0811_long.yaml` | Wall Step 2 testing |
| `env_cfg/humanoid_reach_two_hands_hns_demo_1016.yaml` | Wall validation and demo |
| `env_cfg/humanoid_reach_two_hands0923_casestudy.yaml` | Slab validation and ABS case study |
| `training_cfg/ase_humanoid2.yaml` | Low-level controller, part 1a |
| `training_cfg/ase_humanoid0513.yaml` | Low-level controller, part 1b |
| `training_cfg/hrl_humanoid_0618.yaml` | All high-level (task) training |
| `training_cfg/ase_humanoid_hrl_0618.yaml` | Low-level controller network settings loaded by `hrl_humanoid_0618.yaml` |

### Site assets: `construction_abs/env_assets/`

| Folder | Content |
|---|---|
| `Rebar_cage/`, `rebar_cage_2/`, `rebar_cage_demo/` | Wall rebar cages of different heights, widths and bar spacings |
| `Slab_rebar_grid/`, `rebar_grid_casestudy/` | Slab rebar grids used in training and in the case study |
| `construction site models/` | Ground, slab, columns and beams, guardrails and tower crane |
| `task_marker.urdf` | Marker shown at a tied node (a copy is also in `ase/data/assets/mjcf/`) |

### Motion data: `construction_abs/motions/retarget_npy_30fps_clips/`

Locomotion and rebar-tying clips recorded in our lab, retargeted to the ASE humanoid at 30 fps, plus the dataset lists (`.yaml`) used for training. See the *Motion data* section of the README.
<!-- TODO: credit the source of 69_17_* and 69_19_* if they are not lab recordings -->

### Trained models: `construction_abs/training_output/`

The eight checkpoints (`.pth`) used in the README commands: the low-level controller and the wall and slab task policies. Other training outputs are not included.

### Output folders: `construction_abs/ABS_output/`

Empty folders (kept with `.gitkeep` files) where the validation and ABS environments write their logs.

### Project files

`README.md`, `CONTRIBUTIONS.md`, `CITATION.cff`, `construction_abs/**/README.md`.
