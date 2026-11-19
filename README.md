# Humanoid Rebar-Tying Agents for Construction Agent-Based Simulation

This repository trains a simulated humanoid worker to **walk around a construction site and tie rebar intersections** on walls and slabs. The trained worker is then used in **agent-based simulation (ABS)** case studies, for example to monitor the worker's posture during sequential tying or to estimate the time needed to tie all the intersections of a slab.

The worker learns its movements from **motion data recorded in our lab** (walking, turning, side-stepping and rebar tying). The training method is **ASE (Adversarial Skill Embeddings)** by Peng et al. (2022), running in NVIDIA Isaac Gym.

> **Built on ASE.** This repository is a fork of [nv-tlabs/ASE](https://github.com/nv-tlabs/ASE). The ASE code is NVIDIA's work and is kept here under its original license. ASE's original README is at [`ase/README.md`](ase/README.md). The git history shows the original ASE commits first, followed by our additions.

---

## What this repository adds to ASE

| Contribution | Where |
|---|---|
| Lab-collected motion dataset (locomotion and rebar tying), retargeted to the ASE humanoid at 30 fps | `construction_abs/motions/` |
| Two-step task training environments for **wall** and **slab** rebar tying: Step 1 = tie a single node, Step 2 = tie a sequence of nodes | `construction_abs/envs/` |
| Validation and ABS case-study environments that log task durations, posture and actions | `construction_abs/envs/` |
| Construction site assets: rebar cages, slab rebar grids, columns/beams, guardrails, tower crane | `construction_abs/env_assets/` |
| Environment and training configs for every step | `construction_abs/cfg/` |

A file-by-file list of new, modified and original files is in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## Repository structure

```
ase/                          Original ASE code (NVIDIA). Only run.py and utils/parse_task.py are modified.
construction_abs/
  envs/                       Rebar-tying training, validation and ABS environments
  cfg/env_cfg/                Environment configs
  cfg/training_cfg/           Training configs
  env_assets/                 Rebar cages, slab grids and site models (URDF)
  motions/                    Lab motion clips (.npy) and dataset lists (.yaml)
  training_output/            Trained models used in the paper (only the checkpoints used below)
  ABS_output/                 Logs written by validation and ABS runs (folders kept, log files not tracked)
LICENSE.txt  CONTRIBUTIONS.md  CITATION.cff  requirements.txt
```

---


## Trained models

The trained models used in the paper are included in `construction_abs/training_output/`, one folder per training run. Only the checkpoints used in the commands below are included.

| Run folder | File (in `nn/`) | Training stage | Used as starting point for |
|---|---|---|---|
| `Turning_getup_training_0420_20-14-56-59` | `Turning_getup_training_0420_30000.pth` | Low-level controller, part 1a | Low-level controller, part 1b |
| `0513_Getup_training_from_0420_13-12-26-26` | `0513_Getup_training_from_0420_100000.pth` | Low-level controller (motion skills) | Every task step (`--llc_checkpoint`) |
| `_0824_rebar_tying_wall_25-14-38-50` | `_0824_rebar_tying_wall.pth` | Wall, Step 1 (final) | — |
| `_0824_rebar_tying_wall_25-14-38-50` | `_0824_rebar_tying_wall_13000.pth` | Wall, Step 1 (iteration 13,000) | Wall Step 2 |
| `_0824_rebar_tying_wall_25-14-38-50` | `_0824_rebar_tying_wall_3000.pth` | Wall, Step 1 (iteration 3,000) | Slab Step 1 |
| `_0902_continuous_rebar_tying_wall_02-14-12-06` | `_0902_continuous_rebar_tying_wall.pth` | Wall, Step 2 (final) | Wall validation and demo |
| `step1_rebar_tying_slab_0913_14-13-41-24` | `step1_rebar_tying_slab_0913_10000.pth` | Slab, Step 1 (iteration 10,000) | Slab Step 2 |
| `_1021_continuous_rebar_tying_slab_21-17-13-48` | `_1021_continuous_rebar_tying_slab.pth` | Slab, Step 2 (final) | Slab validation and ABS case study |

## Training workflow

```
Low-level controller (motion skills from lab data)
   ├─► Wall Step 1 (single node) ─► Wall Step 2 (sequential nodes) ─► Wall validation / demo
   └─► (from Wall Step 1) Slab Step 1 (single node) ─► Slab Step 2 (sequential nodes) ─► Slab validation / ABS
```

To keep the commands short, set these variables once in your terminal:

```bash
OUT=construction_abs/training_output
MOTIONS=construction_abs/motions/retarget_npy_30fps_clips
ENV_CFG=construction_abs/cfg/env_cfg
TRAIN_CFG=construction_abs/cfg/training_cfg
LLC=$OUT/0513_Getup_training_from_0420_13-12-26-26/nn/0513_Getup_training_from_0420_100000.pth
```

> Some file names contain brackets, such as `[20260204]humanoid_ase_getup.yaml` and `1_1_1_R(10~150).npy`. Keep the quotes shown below, otherwise the terminal will report a syntax error.

Training runs save checkpoints to `construction_abs/training_output/<experiment>_<timestamp>/nn/`. A new run gets a new timestamp, so to continue from your own run instead of the included model, replace the `--checkpoint` path with your file.

### 1. Low-level controller (motion skills)

The low-level controller learns the movements in the lab dataset. It is trained in two parts.

**1a. Turning and side-stepping only** (30,000 iterations):
```bash
python ase/run.py --task HumanoidAMPGetup \
  --cfg_env "$ENV_CFG/[20260204]humanoid_ase_getup.yaml" \
  --cfg_train $TRAIN_CFG/ase_humanoid2.yaml \
  --motion_file $MOTIONS/turning.yaml \
  --output_path $OUT --headless \
  --experiment Turning_getup_training_0420
```

**1b. Continue with the full dataset** (from iteration 30,000 to 100,000):
```bash
python ase/run.py --task HumanoidAMPGetup \
  --cfg_env "$ENV_CFG/[20260204]humanoid_ase_getup.yaml" \
  --cfg_train $TRAIN_CFG/ase_humanoid0513.yaml \
  --motion_file $MOTIONS/_dataset_0513.yaml \
  --output_path $OUT --headless \
  --experiment 0513_Getup_training_from_0420 \
  --checkpoint $OUT/Turning_getup_training_0420_20-14-56-59/nn/Turning_getup_training_0420_30000.pth \
  --resume 30000
```

**Test:**
```bash
python ase/run.py --test --task HumanoidAMPGetup --num_envs 4 \
  --cfg_env "$ENV_CFG/[20260204]humanoid_ase_getup.yaml" \
  --cfg_train $TRAIN_CFG/ase_humanoid0513.yaml \
  --motion_file $MOTIONS/_dataset_0513.yaml \
  --checkpoint $LLC
```

### 2. Wall rebar tying

**Step 1: tie a single node**
```bash
python ase/run.py --task rebar_tying_wall_step1 \
  --experiment _0824_rebar_tying_wall \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0618.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --output_path $OUT --headless
```
Test:
```bash
python ase/run.py --test --task rebar_tying_wall_step1 --num_envs 1 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0618.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0824_rebar_tying_wall_25-14-38-50/nn/_0824_rebar_tying_wall.pth
```

**Step 2: tie a sequence of nodes** (starts from Wall Step 1, iteration 13,000)
```bash
python ase/run.py --task rebar_tying_wall_step2 \
  --experiment _0902_continuous_rebar_tying_wall \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0618_casestudy.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file "$MOTIONS/1_1_1_R(10~150).npy" \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0824_rebar_tying_wall_25-14-38-50/nn/_0824_rebar_tying_wall_13000.pth --resume 1 \
  --output_path $OUT --headless
```
Test:
```bash
python ase/run.py --test --task rebar_tying_wall_step2 --num_envs 2 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0811_long.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0902_continuous_rebar_tying_wall_02-14-12-06/nn/_0902_continuous_rebar_tying_wall.pth
```

### 3. Slab rebar tying

**Step 1: tie a single node** (starts from Wall Step 1, iteration 3,000; 7,000 iterations; episode length 300)
```bash
python ase/run.py --task rebar_tying_slab_step1 \
  --experiment step1_rebar_tying_slab_0913 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0618.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0824_rebar_tying_wall_25-14-38-50/nn/_0824_rebar_tying_wall_3000.pth --resume 1 \
  --output_path $OUT --headless
```

**Step 2: tie a sequence of nodes** (starts from Slab Step 1, iteration 10,000; 10,000 iterations; episode length 900)
```bash
python ase/run.py --task rebar_tying_slab_step2 \
  --experiment _1021_continuous_rebar_tying_slab \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0618_casestudy.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file "$MOTIONS/1_1_1_R(10~150).npy" \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/step1_rebar_tying_slab_0913_14-13-41-24/nn/step1_rebar_tying_slab_0913_10000.pth --resume 1 \
  --output_path $OUT --headless
```

---

## Validation and agent-based simulation (ABS)

These runs use the final trained models and write their logs to `construction_abs/ABS_output/` (episode logs, task durations and per-step action logs, as CSV files).

**Wall validation:**
```bash
python ase/run.py --test --task rebar_tying_wall_step_validation --num_envs 1 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands_hns_demo_1016.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0902_continuous_rebar_tying_wall_02-14-12-06/nn/_0902_continuous_rebar_tying_wall.pth
```

**Wall demo (health and safety scenario):**
```bash
python ase/run.py --test --task rebar_tying_wall_demo --num_envs 1 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands_hns_demo_1016.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_0902_continuous_rebar_tying_wall_02-14-12-06/nn/_0902_continuous_rebar_tying_wall.pth --headless
```

**Slab validation:**
```bash
python ase/run.py --test --task rebar_tying_slab_casestudy_validation --num_envs 1 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0923_casestudy.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_1021_continuous_rebar_tying_slab_21-17-13-48/nn/_1021_continuous_rebar_tying_slab.pth
```

**Slab ABS case study:**
```bash
python ase/run.py --test --task rebar_tying_slab_casestudy_multi_abs --num_envs 3 \
  --cfg_env $ENV_CFG/humanoid_reach_two_hands0923_casestudy.yaml \
  --cfg_train $TRAIN_CFG/hrl_humanoid_0618.yaml \
  --motion_file $MOTIONS/_dataset_0619_for_task.yaml \
  --llc_checkpoint $LLC \
  --checkpoint $OUT/_1021_continuous_rebar_tying_slab_21-17-13-48/nn/_1021_continuous_rebar_tying_slab.pth
```

---

## Motion data

- The clips in `construction_abs/motions/retarget_npy_30fps_clips/` were recorded in our lab by one of the authors, who consented to their public release. They were retargeted to the ASE humanoid at 30 fps.
  <!-- TODO: explain the clip naming, e.g. what the three numbers and the range in "1_1_1_R(10~150)" mean -->
  <!-- TODO: if the turning clips 69_17_* and 69_19_* come from the CMU Graphics Lab Motion Capture Database, credit it here -->
- Dataset lists (`.yaml`):
  - `turning.yaml`: turning and side-step clips, used in step 1a
  - `_dataset_0513.yaml`: full locomotion and rebar-tying dataset, used in step 1b
  - `_dataset_0619_for_task.yaml`: dataset used for task training and testing
  - `_dataset(llc_validation).yaml`: dataset used to check that the low-level controller reproduces the recorded skills
- ASE's original sword-and-shield clips (Reallusion) are kept unchanged in `ase/data/motions/`. They are not used in this project.

## License

This repository is built on [ASE](https://github.com/nv-tlabs/ASE) by NVIDIA and is distributed under the **NVIDIA License** (see [`LICENSE.txt`](LICENSE.txt)). **Use is limited to non-commercial research and evaluation purposes.**

- Original ASE files: © NVIDIA Corporation.
- New and modified files (listed in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md)): © 2026 <!-- TODO: authors -->, Concordia University, distributed under the same NVIDIA License.
- Motion data and site assets in `construction_abs/motions/` and `construction_abs/env_assets/`: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Isaac Gym is not included and must be obtained separately from NVIDIA. This project is not affiliated with or endorsed by NVIDIA.

## Citation

If you use this repository, please cite our paper:

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

Please also cite ASE, which this work is built on:

```bibtex
@article{2022-TOG-ASE,
  author  = {Peng, Xue Bin and Guo, Yunrong and Halper, Lina and Levine, Sergey and Fidler, Sanja},
  title   = {ASE: Large-scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters},
  journal = {ACM Trans. Graph.},
  volume  = {41},
  number  = {4},
  articleno = {94},
  year    = {2022},
  publisher = {ACM}
}
```

## Acknowledgements

This work builds on [ASE](https://github.com/nv-tlabs/ASE) (Peng et al., 2022), [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym) and [rl_games](https://github.com/Denys88/rl_games).
