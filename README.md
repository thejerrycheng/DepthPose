<div align="center">

# DepthPose

**Robot manipulation learned from a person wearing a Magic Leap 2.**

<img src="media/overview.gif" width="880">

</div>

<br>

## How it works

<table>
<tr>
<td width="50%" align="center"><img src="media/data_curation.gif"><br><b>1 · Record and convert.</b> A person shows the task with a tracked gripper. The human is removed and a Franka is drawn in their place.</td>
<td width="50%" align="center"><img src="media/twin_recovery.gif"><br><b>2 · Train and test in the real-to-sim twin.</b> The policy runs closed loop in a MuJoCo copy of the workcell, and recovers when the cube is pulled away.</td>
</tr>
<tr>
<td align="center"><img src="media/real_robot_stacking.gif"><br><b>3 · Deploy.</b> The same policy stacks the cubes on the real Franka (8× speed).</td>
<td align="center"><img src="media/twin_nut.gif"><br><b>Nut assembly</b>, the high-precision task, seen by the policy camera.</td>
</tr>
</table>

## Results

<div align="center"><img src="media/results.png" width="620"></div>

Twin, 100 random start layouts per task. The baselines are end-to-end: image and gripper state, no object poses.

## Quick start

```bash
pip install -r requirements.txt

# Evaluate a checkpoint in the twin (100 random layouts)
ML2_STACK_BATCH=stack python -m real2sim.rollout_random --checkpoint checkpoints/stacking/humanego.pt --n 100 --out runs/stack
ML2_STACK_BATCH=nut   python -m real2sim.rollout_nut    --checkpoint checkpoints/nut_assembly/humanego.pt --random-starts 100 --out runs/nut
```

Watch a rollout in the MuJoCo viewer: `mjpython -m real2sim.replay_viewer media/rollouts/stack_recovery.json` (macOS; `python` on Linux).

`ML2_STACK_BATCH` picks the task: `stack`, `pp` (pick and place) or `nut`. Curated episodes go in `data/processed/`.

## Code

| Folder | What it does | Run |
|---|---|---|
| `data_collection/` | Stream and record the Magic Leap 2 and RealSense | `python -m data_collection.record_demo` |
| `data_curation/` | Track the gripper and objects, inpaint the human, render the robot | `python -m data_curation.stack.pipeline` |
| `policy/` | Train DepthPose (flow matching) and the ACT / Diffusion Policy baselines | `python -m policy.train` |
| `real2sim/` | The MuJoCo twin of the workcell: closed-loop evaluation and a replay viewer | `python -m real2sim.rollout_random` |
| `deployment/` | Run a policy on the real Franka, with camera calibration and a safety layer | `python -m deployment.gui_runner` |
| `simulation/` | Robosuite tasks, Magic Leap teleoperation, the pose-estimation study (run from inside the folder) | `bash scripts/train_lift_paper.sh` |
| `checkpoints/` | Final policies for all three tasks | |

<details>
<summary><b>Training</b></summary>

```bash
# DepthPose
python -m policy.train --processed data/processed --batches stack stackb --mode ict_image --steps 30000 --output-dir runs/stacking

# end-to-end baselines: image + gripper state only
python -m policy.train_baseline --policy act --state proprio --processed data/processed --batches pp --output-dir runs/pp_act
python -m policy.train_baseline --policy dp  --state proprio --processed data/processed --batches pp --output-dir runs/pp_dp
```
</details>

<details>
<summary><b>Real-to-sim curation</b></summary>

```bash
ML2_STACK_BATCH=stack python -m data_curation.stack.pipeline --jobs 4      # cubes: stack, stackb, pp
ML2_STACK_BATCH=nut   python -m data_curation.nut.track                    # nut: track, physics, composite
ML2_STACK_BATCH=nut   python -m data_curation.nut.physics
ML2_STACK_BATCH=nut   python -m data_curation.nut.composite
```
Raw recordings go in `data/raw/<task>_NNN/`.
</details>

<details>
<summary><b>Simulation study</b></summary>

```bash
cd simulation
export PYTHONPATH=.:external/conrft/serl_robot_infra:external/hil-serl/serl_launcher
python -m sim.precompute_depth_object_poses --task lift --demo-glob "demo_data/lift_200_demos/*.pkl"   # poses first
bash scripts/train_lift_paper.sh                                                            # True Pose
bash scripts/train_lift_paper.sh --object-pose-source depth --depth-object-tracking latch   # Depth Pose Static
bash scripts/train_lift_paper.sh --object-pose-source depth --depth-object-tracking depth   # Depth Pose Re-Estimated
bash scripts/train_lift_paper.sh --object-pose-source triangulation                        # HumanEgo
python -m sim.rollout_humanego_lift --checkpoint <run>/checkpoint_latest.pt --episodes 100  # evaluate
```
Other tasks: `sim.train_humanego_{stack,pick_place,nut_assembly}`, `sim.rollout_humanego_*`. Demos: `python -m sim_env.collect_data.record_demos_octo` with the Magic Leap 2.
</details>

<details>
<summary><b>Real robot</b></summary>

Needs the `franka_ctl` robot server (`FRANKA_CTL=~/franka_ctl`).

```bash
python -m data_collection.d435_hub serve &                                          # camera
python -m deployment.register_camera --camera d435 --save                           # calibrate against the arm
ML2_STACK_BATCH=nut python -m deployment.gui_runner --live --robot ada --camera d435 --source humanego \
    --checkpoint checkpoints/nut_assembly/humanego.pt --execute --autonomous --operator-at-estop
```
Stop at any time: the E-stop, holding Esc, or `touch ~/STOP_POLICY`.
</details>

## Checkpoints

| | Stacking | Pick and place | Nut assembly |
|---|---|---|---|
| DepthPose | `stacking/humanego.pt` | `pick_place/humanego.pt` | `nut_assembly/humanego.pt` |
| ACT, end-to-end | `stacking/act.pt` | `pick_place/act.pt` | `nut_assembly/act.pt` |
| Diffusion Policy, end-to-end | `stacking/diffusion_policy.pt` | `pick_place/diffusion_policy.pt` | `nut_assembly/diffusion_policy.pt` |
| ACT, with object tokens | | `pick_place/act_ict.pt` | `nut_assembly/act_ict.pt` |
| Diffusion Policy, with object tokens | `stacking/diffusion_policy_ict.pt` | `pick_place/diffusion_policy_ict.pt` | `nut_assembly/diffusion_policy_ict.pt` |
| Camera study (D435, moved camera) | `stacking/humanego_camera_study.pt` | | |

Run any of them in the twin with `--policy-type flow | act | dp`. After cloning, run `bash checkpoints/join.sh` once (the larger files are stored in parts).

<sub>Builds on HumanEgo. Includes the Franka Panda model from MuJoCo Menagerie and wrappers from hil-serl and ConRFT (Apache-2.0), and an ml2ss client adapted from hl2ss (MIT).</sub>
