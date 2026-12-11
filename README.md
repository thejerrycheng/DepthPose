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

**Simulation.** Success rate (%) over 100 episodes per task. Error bars: 95% intervals; asterisks: significant difference from HumanEgo.

<div align="center"><img src="media/sim_results.png" width="820"></div>

**Real2Sim and real robot.** DepthPose trained only on human demonstrations.

| Task | Real2Sim | Real robot |
|---|---|---|
| Stacking | 57% (57/100) | 19% (3/16) |
| Pick and place | 80% (80/100) | 17% (3/18) |
| Nut assembly | 74% (74/100) | 24% (5/21) |

## Setup

```bash
pip install -r requirements.txt       # real robot, curation, training, real2sim
pip install -r requirements-sim.txt   # simulation/ (separate environment: robosuite needs MuJoCo 3.3)
bash checkpoints/join.sh              # once: joins the larger checkpoint files
```
`ML2_STACK_BATCH` picks the real task: `stack`, `pp` (pick and place) or `nut`.

## Train

**Simulation** (Robosuite, run from `simulation/`)
```bash
cd simulation && export PYTHONPATH=.:external/conrft/serl_robot_infra:external/hil-serl/serl_launcher
python -m sim_env.collect_data.record_demos_octo --exp_name lift --env_seed 500 --lift_cube_placement_mode random   # demos with the Magic Leap 2
G="demo_data/lift_200_demos/*.pkl"
python -m sim.precompute_depth_object_poses --task lift --demo-glob "$G"                           # Depth Pose Static
python -m sim.precompute_depth_object_poses --task lift --demo-glob "$G" --nut-tracking depth      # Depth Pose Re-Estimated
python -m sim.precompute_depth_object_poses --task lift --demo-glob "$G" --estimator triangulation # HumanEgo
C=checkpoints/humanego_lift
OUTPUT_DIR=$C/true_pose       bash scripts/train_lift_paper.sh                                                            # True Pose
OUTPUT_DIR=$C/depth_static    bash scripts/train_lift_paper.sh --object-pose-source depth --depth-object-tracking latch   # Depth Pose Static
OUTPUT_DIR=$C/depth_reest     bash scripts/train_lift_paper.sh --object-pose-source depth --depth-object-tracking depth   # Depth Pose Re-Estimated
OUTPUT_DIR=$C/humanego        bash scripts/train_lift_paper.sh --object-pose-source triangulation                        # HumanEgo
OUTPUT_DIR=$C/humanego_vision bash scripts/train_lift_paper.sh --object-pose-source triangulation --mode ict_image       # HumanEgo + Vision
```
The recorder saves `demo_data/lift_<N>_demos_<id>.pkl`; move the files into one folder (here `demo_data/lift_200_demos/`) before precomputing.
Other tasks: `python -m sim.train_humanego_{stack,pick_place,nut_assembly}`.

**Real** (human demonstrations converted to robot episodes)
```bash
python -m data_collection.record_demo                                        # record with the Magic Leap 2
ML2_STACK_BATCH=stack python -m data_curation.stack.pipeline --jobs 4        # cubes: stack, stackb, pp
export ML2_STACK_BATCH=nut; python -m data_curation.nut.track; python -m data_curation.nut.physics; python -m data_curation.nut.composite
python -m policy.train --processed data/processed --batches stack stackb --mode ict_image --steps 30000 --output-dir runs/stacking
python -m policy.train_baseline --policy act --state proprio --processed data/processed --batches pp --output-dir runs/pp_act   # baseline
```

## Deploy

**Simulation**
```bash
cd simulation && export PYTHONPATH=.:external/conrft/serl_robot_infra:external/hil-serl/serl_launcher
python -m sim.rollout_humanego_lift --checkpoint <run>/checkpoint_latest.pt --episodes 100 \
    --exec-horizon 16 --resample-noise --ignore-policy-done --no-realtime
# HumanEgo checkpoints: add --object-pose-source keypoint_depth
```

**Real2Sim** (the MuJoCo twin of the workcell, 100 random layouts)
```bash
ML2_STACK_BATCH=stack python -m real2sim.rollout_random --checkpoint checkpoints/stacking/humanego.pt --n 100 --out runs/stack
ML2_STACK_BATCH=pp    python -m real2sim.rollout_random --checkpoint checkpoints/pick_place/act.pt --policy-type act --samples 1 --n 100 --out runs/pp_act
ML2_STACK_BATCH=nut   python -m real2sim.rollout_nut    --checkpoint checkpoints/nut_assembly/humanego.pt --random-starts 100 --out runs/nut
mjpython -m real2sim.replay_viewer media/rollouts/stack_recovery.json      # watch a rollout (python on Linux)
```

**Real robot** (needs the `franka_ctl` robot server, `FRANKA_CTL=~/franka_ctl`)
```bash
python -m data_collection.d435_hub serve &
python -m deployment.register_camera --camera d435 --save
ML2_STACK_BATCH=nut python -m deployment.gui_runner --live --robot ada --camera d435 --source humanego \
    --checkpoint checkpoints/nut_assembly/humanego.pt --execute --autonomous --operator-at-estop
```
Stop at any time: the E-stop, holding Esc, or `touch ~/STOP_POLICY`.

## Code

| Folder | |
|---|---|
| `data_collection/` | Magic Leap 2 and RealSense streaming and recording |
| `data_curation/` | Human video to robot episodes: tracking, inpainting, robot rendering |
| `policy/` | DepthPose (flow matching) and the ACT / Diffusion Policy baselines |
| `real2sim/` | The MuJoCo twin: closed-loop evaluation, replay viewer |
| `deployment/` | The real Franka: policy runner, camera calibration, safety layer |
| `simulation/` | Robosuite tasks, Magic Leap teleoperation, the pose-estimation study |
| `checkpoints/` | All trained policies |

## Checkpoints

| | Stacking | Pick and place | Nut assembly |
|---|---|---|---|
| DepthPose | `stacking/humanego.pt` | `pick_place/humanego.pt` | `nut_assembly/humanego.pt` |
| ACT, end-to-end | `stacking/act.pt` | `pick_place/act.pt` | `nut_assembly/act.pt` |
| Diffusion Policy, end-to-end | `stacking/diffusion_policy.pt` | `pick_place/diffusion_policy.pt` | `nut_assembly/diffusion_policy.pt` |
| ACT, with object tokens | | `pick_place/act_ict.pt` | `nut_assembly/act_ict.pt` |
| Diffusion Policy, with object tokens | `stacking/diffusion_policy_ict.pt` | `pick_place/diffusion_policy_ict.pt` | `nut_assembly/diffusion_policy_ict.pt` |
| Camera study (D435, moved camera) | `stacking/humanego_camera_study.pt` | | |

Run any of them in the twin with `--policy-type flow | act | dp`.

<sub>Builds on HumanEgo. Includes the Franka Panda model from MuJoCo Menagerie and wrappers from hil-serl and ConRFT (Apache-2.0), and an ml2ss client adapted from hl2ss (MIT).</sub>
