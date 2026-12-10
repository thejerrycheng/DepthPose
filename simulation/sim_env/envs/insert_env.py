from pathlib import Path
from typing import Any, Literal, Tuple, Dict
from abc import abstractmethod

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import time

try:
    import mujoco_py
except ImportError as e:
    MUJOCO_PY_IMPORT_ERROR = e
else:
    MUJOCO_PY_IMPORT_ERROR = None

from scipy.spatial.transform import Rotation as R
# from franka_sim.mujoco_gym_env import GymRenderingSpec, MujocoGymEnv
from franka_sim.mujoco_gym_env import MujocoGymEnv

from sim_env.configs.default_env_cfg import DefaultEnvConfig
from sim_env.controllers.opspace import  opspace
from sim_env.controllers.opspace_impedance import CartesianImpedanceController
from sim_env.utils.inverse_kinematics import converge_ik
from sim_env.utils.quat_scalar_transformations import (scalar_first_to_scalar_last,
                                               scalar_last_to_scalar_first)

import mink
import cv2
import os
from datetime import datetime

_HERE = Path(__file__).parent
_XML_PATH = _HERE / "sim_assets" / "insertion" / "xmls" / "insertion_arena.xml"

# SCALAR_FIRST = True
LOG_CONTROLLER = False # for impedance controller debug and finetune only
if LOG_CONTROLLER:
    from dm_robotics.transformations import transformations as tr


# @dataclass(frozen=True)
class GymRenderingSpec:
    height: int = 480
    width: int = 640
    camera_id: str | int = -1
    mode: Literal["rgb_array", "human"] = "rgb_array"

#TODO: make if like two classes with the abstract class step
class PandaInsertPegGymEnv(MujocoGymEnv):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        config: DefaultEnvConfig = None,
        fake_env: bool = False,
        render_spec: GymRenderingSpec = GymRenderingSpec(),
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path = "./videos"
    ):
        super().__init__(
            xml_path=_XML_PATH,
            seed=config.SEED,
            control_dt=config.CONTROLS_DT,
            physics_dt=config.PHYSICS_DT,
            render_spec=render_spec,
        )
        self.config = config
        # convert last 3 elements from euler to quat, from size (6,) to (7,)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], R.from_euler('xyz', config.RESET_POSE[3:]).as_quat()]
        )
        self.rng = np.random.default_rng(config.SEED) #TODO: NEW
        self.gripper_binary_state = 0  # 0 for open, 1 for closed
        print("ENVIRONMENT SEED IS:", config.SEED)
        # boundary box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )

        # 6D twist action + gripper; gripper is always closed -> use GripperCloseEnv wrapper
        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -1,
            np.ones((7,), dtype=np.float32),
        )

        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
            ],
            "render_fps": int(np.round(1.0 / self.control_dt)),
        }

        self.render_mode = render_mode
        self.camera_id = (1, 0) # 1 is wrist, 0 is side
        #(1, 2) #(1, 2) #1, 2 for wrist cameras; 0 for front camera

        self.save_video = save_video
        if self.save_video:
            print("Saving videos!")
            self.recording_frames = []
        self.video_path = video_path

        # Caching.
        self._panda_dof_ids = np.asarray(
            [self._model.joint(f"joint{i}").id for i in range(1, 8)]
        )
        self._panda_ctrl_ids = np.asarray(
            [self._model.actuator(f"actuator{i}").id for i in range(1, 8)]
        )
        self._gripper_ctrl_id = self._model.actuator("fingers_actuator").id
        self._pinch_site_id = self._model.site("pinch").id\

        if self.config.IMAGE_OBS:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Dict(
                        {
                            "tcp_pose": spaces.Box(
                                -np.inf, np.inf, shape=(7,), dtype=np.float32
                            ), #xyz + quat
                            "tcp_vel": spaces.Box(
                                -np.inf, np.inf, shape=(6,), dtype=np.float32
                            ),
                            "gripper_pose": spaces.Box(
                                -1, 1, shape=(1,), dtype=np.float32
                            ),
                            "wrist_force": spaces.Box(
                                -np.inf, np.inf, shape=(3,), dtype=np.float32
                            ),
                            "wrist_torque": spaces.Box(
                                -np.inf, np.inf, shape=(3,), dtype=np.float32
                            ),
                        }
                    ),

                    "images": gym.spaces.Dict(
                        {key: gym.spaces.Box(low=0, high=255, shape=(256, 256, 3), dtype=np.uint8) if '256' in key
                        else gym.spaces.Box(low=0, high=255, shape=(128, 128, 3), dtype=np.uint8)
                         for key in config.REALSENSE_CAMERAS}
                    ),
                    #
                    # "images": gym.spaces.Dict(
                    #     {
                    #         # "front": gym.spaces.Box(
                    #         #     low=0,
                    #         #     high=255,
                    #         #     shape=(render_spec.height, render_spec.width, 3),
                    #         #     dtype=np.uint8,
                    #         # ),
                    #         "wrist1": gym.spaces.Box(
                    #             low=0,
                    #             high=255,
                    #             shape=(render_spec.height, render_spec.width, 3),
                    #             dtype=np.uint8,
                    #         ),
                    #         "wrist2": gym.spaces.Box(
                    #             low=0,
                    #             high=255,
                    #             shape=(render_spec.height, render_spec.width, 3),
                    #             dtype=np.uint8,
                    #         ),
                    #     }
                    # ),
                }
            )
        else:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Dict(
                        {
                            "tcp_pose": spaces.Box(
                                -np.inf, np.inf, shape=(7,), dtype=np.float32
                            ),  # xyz + quat
                            "tcp_vel": spaces.Box(
                                -np.inf, np.inf, shape=(6,), dtype=np.float32
                            ),
                            "gripper_pose": spaces.Box(
                                -1, 1, shape=(1,), dtype=np.float32
                            ),
                            "wrist_force": spaces.Box(
                                -np.inf, np.inf, shape=(3,), dtype=np.float32
                            ),
                            "wrist_torque": spaces.Box(
                                -np.inf, np.inf, shape=(3,), dtype=np.float32
                            ),
                            "peg_pose": spaces.Box(
                                -np.inf, np.inf, shape=(7,), dtype=np.float32
                            ),
                            "peg_vel": spaces.Box(
                                -np.inf, np.inf, shape=(6,), dtype=np.float32
                            ),
                            "peg_pos_rel_to_socket": spaces.Box(
                                -np.inf, np.inf, shape=(3,), dtype=np.float32
                            ),
                        }
                    ),
                }
            )

        if fake_env:
            return

        # NOTE: gymnasium is used here since MujocoRenderer is not available in gym. It
        # is possible to add a similar viewer feature with gym, but that can be a future TODO
        from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

        self._viewer = MujocoRenderer(
            self.model,
            self.data,
        )
        self._viewer.render(self.render_mode)

        # Create a Mink configuration
        self.ik_configuration = mink.Configuration(self._model)
        # Define tasks
        self.posture_task = mink.PostureTask(model=self._model,
                                             cost=1e-3) #1e-2
        self.end_effector_task = mink.FrameTask(
            frame_name="pinch",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        mink.move_mocap_to_frame(self._model,
                                 self._data,
                                 "target",
                                 "pinch",
                                 "site")

        self._expert_acts = False
        self.last_reset_pose = None

    def set_expert_acts(self, value: bool):
        self._expert_acts = value

    def reset(
        self, seed=None, **kwargs
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment."""
        if self.save_video:
            self.save_video_recording()

        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[self._panda_dof_ids] = self.config.PANDA_HOME
        mujoco.mj_forward(self._model, self._data)

        # Reset mocap body to home position.
        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        self._data.mocap_pos[0] = tcp_pos
        tcp_quat = self._data.sensor("2f85/pinch_quat").data
        self._data.mocap_quat[0] = tcp_quat
        print("TCP QUAT:", tcp_quat)

        # print("KWARGS", kwargs)
        if kwargs["options"] is not None:
            reset_pose = kwargs["options"]["reset_pose"]
            self._go_to_reset_pose(reset_pose)
        else:
            self._go_to_reset_pose()

        # move the peg to the position between the gripper fingers
        # self._data.jnt("peg").qpos[:3] = self._data.mocap_pos[0] - [0, 0, 0.025]
        self._data.jnt("peg").qpos[:3] = self._data.mocap_pos[0] - [0, 0, 0.015] #TODO
        self._data.jnt("peg").qpos[3:] = self._data.mocap_quat[0].copy()

        # close the gripper -- values will be different for different peg size
        # can print them to see what are the needed values
        # self._data.jnt("right_driver_joint").qpos = [0.5388]
        # self._data.jnt("left_driver_joint").qpos = [0.5388]
        self._data.jnt("right_driver_joint").qpos = [0.4675] #TODO
        self._data.jnt("left_driver_joint").qpos = [0.4675]
        mujoco.mj_forward(self._model, self._data)
        self._data.ctrl[self._gripper_ctrl_id] = 255

        self._reset_controller()

        obs = self._compute_observation()
        self._step_count = 0
        self.curr_path_length = 0
        # self._start_time = time.perf_counter_ns()

        return obs, {}

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists(self.video_path):
                    os.makedirs(self.video_path)

                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

                for camera_key in self.recording_frames[0].keys():
                    # if self.url == "http://127.0.0.1:5000/":
                    #     video_path = f'./videos/left_{camera_key}_{timestamp}.mp4'
                    # else:
                    #     video_path = f'./videos/right_{camera_key}_{timestamp}.mp4'
                    video_path = f"{self.video_path}/{camera_key}_{timestamp}.mp4"

                    # Get the shape of the first frame for this camera
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]

                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )

                    for frame_dict in self.recording_frames:
                        video_writer.write(frame_dict[camera_key])

                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")

            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        take a step in the environment.
        Params:
            action: np.ndarray

        Returns:
            observation: dict[str, np.ndarray],
            reward: float,
            done: bool,
            truncated: bool,
            info: dict[str, Any]
        """
        start_time = time.time()
        # print("START STEP")
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # control gripper
        gripper_action = action[6] * self.config.ACTION_SCALE[2]
        gripper_action_effective = self._run_gripper_command(gripper_action)
        print("ACTION:", action)
        # get next pose and control it
        xyz_delta = action[:3]
        next_pos = self._data.mocap_pos[0].copy() + xyz_delta * self.config.ACTION_SCALE[0]
        next_quat = (
            R.from_euler("xyz", action[3:6] * self.config.ACTION_SCALE[1])
            * R.from_quat(scalar_first_to_scalar_last(self._data.mocap_quat[0].copy()))
        ).as_quat()
        next_pose = np.concatenate([next_pos, next_quat])
        print("NEXT EULER BEFORE CLIPPING:", R.from_quat(next_pose[3:]).as_euler("xyz"))
        print("NEXT EULER AFTER CLIPPING:", R.from_quat(self._clip_safety_box(next_pose)[3:]).as_euler("xyz"))
        self._set_pose_command(self._clip_safety_box(next_pose))
        self._run_pose_command()
        self.curr_path_length += 1

        if self.config.SLEEP:
            dt = time.time() - start_time
            time.sleep(max(0.0, self._control_dt - dt))
            #print("sleeping", max(0.0, self._control_dt - dt), self._control_dt)

        obs = self._compute_observation()
        # print("OBS COMPUTED")
        reward = self._compute_reward()
        # print("REWARD COMPUTED")
        # done = self.curr_path_length >= self.config.MAX_EPISODE_LENGTH or reward == 1
        done = self.curr_path_length >= self.config.MAX_EPISODE_LENGTH or reward == self.config.reward_pos
        # print("END STEP")
        # if reward:
        #     print("reward")
        # else:
        #     print("no reward")

        # return obs, reward, done, False, {"succeed": reward}
        #print("TEST REWARD", self.config.reward_pos, int(reward == self.config.reward_pos))
        return obs, reward, done, False, {"succeed": int(reward == self.config.reward_pos)}


    def render(self):
        rendered_frames = []
        for cam_id in self.camera_id:
            rendered_frames.append(
                self._viewer.render(render_mode="rgb_array", camera_id=cam_id)
            )
            # print("CAMERA ID:", cam_id, ";  SHAPE:", rendered_frames[-1].shape)
        return rendered_frames

    #TODO: NEW
    def _go_to_reset_pose(self, reset_pose=None):
        if reset_pose is None:
            if self.config.RANDOM_RESET:  # randomize reset position in xy plane
                reset_pose = self.resetpos.copy()
                reset_pose[:2] += self.rng.uniform(
                    -self.config.RANDOM_XY_RANGE, self.config.RANDOM_XY_RANGE, (2,)
                )
                euler_random = self.config.TARGET_POSE[3:].copy()
                euler_random[-1] += self.rng.uniform(
                    -self.config.RANDOM_RZ_RANGE, self.config.RANDOM_RZ_RANGE
                )

                reset_pose[3:] = R.from_euler('xyz', euler_random).as_quat()
                # print("reset pose", reset_pose)
            else:
                reset_pose = self.resetpos.copy()

        self.last_reset_pose = reset_pose.copy()

        self.ik_configuration.update(self._data.qpos)
        self.posture_task.set_target_from_configuration(self.ik_configuration)
        self._set_pose_command(reset_pose)
        T_wt = mink.SE3.from_mocap_name(self._model, self._data, "target")
        self.end_effector_task.set_target(T_wt)
        converged = converge_ik(
                self.ik_configuration,
                [self.end_effector_task, self.posture_task],
                1e-2, #try 0.02
                self.config.SOLVER,
                self.config.POS_THRESHOLD,
                self.config.ORI_THRESHOLD,
                self.config.MAX_ITERS,
        )
        assert converged
        self._data.qpos[self._panda_dof_ids] = self.ik_configuration.q[self._panda_dof_ids]
        mujoco.mj_forward(self._model, self._data)

    @abstractmethod
    def _reset_controller(self):
        raise NotImplementedError

    def _clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        euler = R.from_quat(pose[3:]).as_euler("xyz")

        # Clip first euler angle separately due to discontinuity from pi to -pi
        # print("before", euler[0])
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )

        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = R.from_euler("xyz", euler).as_quat()
        return pose

    def _run_gripper_command(self, pos: float, mode="binary"):
        if mode == "binary": # based on franka_env: _send_gripper_command
            if (
                pos <= -self.config.BINARY_GRIPPER_THREASHOLD
                and self.gripper_binary_state == 0
            ):  # close gripper
                self._data.ctrl[self._gripper_ctrl_id] = 255
                self.gripper_binary_state = 1
                return True
            elif (
                pos >= self.config.BINARY_GRIPPER_THREASHOLD
                and self.gripper_binary_state == 1
            ):  # open gripper
                self._data.ctrl[self._gripper_ctrl_id] = 0
                self.gripper_binary_state = 0
                return True
            else:  # do nothing to the gripper
                return False
        elif mode == "continuous": # based on panda_pick_gym_env: step
            raise NotImplementedError("Continuous gripper control is optional")

    def _set_pose_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        self._data.mocap_pos[0] = pos[:3]
        self._data.mocap_quat[0] = scalar_last_to_scalar_first(pos[3:])

    @abstractmethod
    def _run_pose_command(self):
        raise NotImplementedError

    def _compute_observation(self) -> dict:
        obs = {}
        obs["state"] = {}

        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        tcp_quat = self._data.sensor("2f85/pinch_quat").data
        tcp_quat = scalar_first_to_scalar_last(tcp_quat)
        obs["state"]["tcp_pose"] = np.concatenate([tcp_pos, tcp_quat]).astype(np.float32)

        tcp_linvel = self._data.sensor("2f85/pinch_linvel").data
        tcp_angvel = self._data.sensor("2f85/pinch_angvel").data
        obs["state"]["tcp_vel"] = np.concatenate([tcp_linvel, tcp_angvel]).astype(np.float32)

        gripper_pose = np.array(
            self._data.ctrl[self._gripper_ctrl_id] / 255, dtype=np.float32
        )
        obs["state"]["gripper_pose"] = gripper_pose

        wrist_force = self._data.sensor("panda/wrist_force").data.astype(np.float32)
        obs["state"]["wrist_force"] = wrist_force.astype(np.float32)

        wrist_torque = self._data.sensor("panda/wrist_torque").data.astype(np.float32)
        obs["state"]["wrist_torque"] = wrist_torque.astype(np.float32)

        if self.config.IMAGE_OBS:
            obs["images"] = {}
            # obs["images"]["front"], obs["images"]["wrist1"], obs["images"]["wrist2"] = self.render() #TODO
            # obs["images"]["wrist1"], obs["images"]["wrist2"] = self.render()
            obs["images"]["wrist_1"], obs["images"]["side_policy_256"] = self.render()

            # crop images and resize
            # cameras = ["wrist1", "wrist2", "front"]
            # cameras = ["wrist1", "wrist2"]
            cameras = ["wrist_1", "side_policy_256"]
            for cam in cameras:
                if cam in self.config.IMAGE_CROP:
                    obs["images"][cam] = self.config.IMAGE_CROP[cam](obs["images"][cam])
                    obs["images"][cam] = (
                        cv2.resize(obs["images"][cam], self.observation_space["images"][cam].shape[:2][::-1]))

            #TODO: test
            if self.save_video:
                obs_for_video = {}
                for cam in cameras:
                    bgr_img = cv2.cvtColor(obs["images"][cam], cv2.COLOR_RGB2BGR)
                    obs_for_video[cam] = bgr_img
                self.recording_frames.append(obs_for_video)
                # self.recording_frames.append(obs["images"])
        else:
            peg_pos = self._data.sensor("peg_pos").data.astype(np.float32)
            peg_quat = self._data.sensor("peg_quat").data.astype(np.float32)
            obs["state"]["peg_pose"] = np.concatenate([peg_pos, peg_quat]).astype(np.float32)

            peg_linvel = self._data.sensor("peg_linvel").data.astype(np.float32)
            peg_angvel = self._data.sensor("peg_angvel").data.astype(np.float32)
            obs["state"]["peg_vel"] = np.concatenate([peg_linvel, peg_angvel]).astype(np.float32)

            socket_pos = self._data.sensor("socket_pos").data.astype(np.float32)
            obs["state"]["peg_pos_rel_to_socket"] = (peg_pos - socket_pos).astype(np.float32)

        if self.render_mode == "human":
            self._viewer.render(self.render_mode)

        return obs

    # here we use peg pose
    def _compute_reward(self) -> bool:
        """We are using a sparse reward function."""
        peg_pos = self._data.sensor("peg_pos").data.astype(np.float32)
        peg_quat = self._data.sensor("peg_quat").data.astype(np.float32)
        # print("PEG pos:", peg_pos)

        current_rot = R.from_quat(scalar_first_to_scalar_last(peg_quat)).as_matrix()
        target_rot = R.from_euler("xyz", self.config.TARGET_POSE_PEG[3:]).as_matrix()
        diff_rot = current_rot.T @ target_rot
        diff_euler = R.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([peg_pos - self.config.TARGET_POSE_PEG[:3], diff_euler]))

        if np.all(delta < self.config.REWARD_THRESHOLD):
            #reward = 1
            reward = self.config.reward_pos
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {_REWARD_THRESHOLD}')
            #reward = 0
            reward = self.config.reward_neg
        return reward

    def close(self):
        self._viewer.close()


class PandaInsertPegGymImpedanceEnv(PandaInsertPegGymEnv):
    def __init__(
            self,
            config: DefaultEnvConfig = None,
            fake_env: bool = False,
            render_spec: GymRenderingSpec = GymRenderingSpec(),
            render_mode: Literal["rgb_array", "human"] = "rgb_array",
            save_video: bool = False,
            video_path = "./videos"
    ):
        super().__init__(config, fake_env, render_spec, render_mode, save_video, video_path)
        if fake_env:
            return
        self.controller = CartesianImpedanceController(config=self.config,
                                                       data=self._data,
                                                       site_id=self._pinch_site_id)

    def _run_pose_command(self):
        self.controller.set_target(self._data.mocap_pos[0], self._data.mocap_quat[0])
        for _ in range(self._n_substeps):
            tau = self.controller.update(model=self._model,
                                         data=self._data,
                                         site_id=self._pinch_site_id,
                                         dof_ids=self._panda_dof_ids,
                                         panda_ctrl_ids=self._panda_ctrl_ids,
                                         saturated=True,
                                         log=LOG_CONTROLLER,
                                         )

            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)

            if LOG_CONTROLLER:
                self.controller.ee_true_position.append(self._data.site_xpos[self._pinch_site_id].copy())
                quat = tr.mat_to_quat(self._data.site_xmat[self._pinch_site_id].reshape((3, 3)))
                #TODO
                self.controller.ee_true_orientation.append(R.from_quat(scalar_first_to_scalar_last(quat)).as_euler("xyz"))

    def _reset_controller(self):
        # TODO: is there another way to reset controller?
        self.controller.reset(data=self._data,
                              site_id=self._pinch_site_id)
        self.controller.set_target(self._data.mocap_pos[0], self._data.mocap_quat[0])
        for _ in range(self._n_substeps):
            tau = self.controller.update(model=self._model,
                                         data=self._data,
                                         site_id=self._pinch_site_id,
                                         dof_ids=self._panda_dof_ids,
                                         panda_ctrl_ids=self._panda_ctrl_ids,
                                         saturated=False,
                                         )
            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)


class PandaInsertPegGymInvDynEnv(PandaInsertPegGymEnv):
    def _run_pose_command(self):
        for _ in range(self._n_substeps):
            tau = opspace(model=self._model,
                          data=self._data,
                          site_id=self._pinch_site_id,
                          dof_ids=self._panda_dof_ids,
                          pos=self._data.mocap_pos[0],
                          ori=self._data.mocap_quat[0],
                          joint=self.config.PANDA_HOME,
                          gravity_comp=True,
                          )
            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)

    def _reset_controller(self):
        return


# if __name__ == "__main__":
#     from sim_env.envs.modified_wrappers import RelativeFrame, Quat2EulerWrapper, SERLObsWrapper
#     from serl_launcher.wrappers.chunking import ChunkingWrapper
#     from franka_env.envs.wrappers import GripperCloseEnv
#     from franka_env.envs.wrappers import SpacemouseIntervention
#
#     from sim_env.configs.insert_env_cfg import InsertPegEnvConfig
#
#     env = PandaInsertPegGymImpedanceEnv(render_mode="human",
#                                config=InsertPegEnvConfig,
#                                render_spec=GymRenderingSpec())
#     # env = PandaInsertPegGymInvDynEnv(render_mode="human",
#     #                            config=InsertPegEnvConfig,
#     #                            render_spec=GymRenderingSpec())
#
#     env = GripperCloseEnv(env)
#     env = SpacemouseIntervention(env)
#     env = RelativeFrame(env)
#     env = Quat2EulerWrapper(env)
#     env = SERLObsWrapper(env, proprio_keys=["tcp_pose", "tcp_vel", "gripper_pose", "wrist_force", "wrist_torque"])
#     env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
#
#     env.reset()
#
#     if LOG_CONTROLLER:
#         action = np.zeros(6)
#         env.step(action)
#         env.render()
#         for _ in range(14):
#             action = np.zeros(6)
#             action[0] = 1
#             env.step(env.transform_action_inv(action))  # to control in base frame
#             env.render()
#         plot_logged_data(env.controller)
#         time.sleep(10)
#     else:
#         for _ in range(10000):
#             # action = np.random.uniform(-1, 1, 6)
#             action = np.zeros(6)
#             env.step(env.transform_action_inv(action))  # to control in base frame
#             env.render()
#
#     env.close()

class PandaInsertPegGymImpedanceEnvRG(PandaInsertPegGymImpedanceEnv):
    def step(self, action_dict: dict):
        return super().step(action_dict["action"])

class PandaInsertPegGymInvDynEnvRG(PandaInsertPegGymInvDynEnv):
    def step(self, action_dict: dict):
        return super().step(action_dict["action"])

if __name__ == "__main__":
    from franka_env.envs.wrappers import Quat2EulerWrapper
    from serl_launcher.wrappers.chunking import ChunkingWrapper
    from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
    from sim_env.envs.modified_wrappers import GripperCloseEnvRG, SpacemouseInterventionRG, RelativeFrameRG
    from sim_env.configs.insert_env_cfg import InsertPegEnvConfig

    env = PandaInsertPegGymImpedanceEnvRG(render_mode="human",
                               config=InsertPegEnvConfig,
                               render_spec=GymRenderingSpec())
    # env = PandaInsertPegGymInvDynEnvRG(render_mode="human",
    #                            config=InsertPegEnvConfig,
    #                            render_spec=GymRenderingSpec())

    env = GripperCloseEnvRG(env)
    env = SpacemouseInterventionRG(env)
    env = RelativeFrameRG(env)
    env = Quat2EulerWrapper(env)
    env = SERLObsWrapper(env, proprio_keys=["tcp_pose", "tcp_vel", "gripper_pose", "wrist_force", "wrist_torque"])
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

    env.reset()

    if LOG_CONTROLLER:
        # action = np.zeros(6)
        # env.step(action)
        # env.render()
        # for _ in range(14):
        #     action = np.zeros(6)
        #     action[0] = 1
        #     env.step(env.transform_action_inv(action))  # to control in base frame
        #     env.render()
        # plot_logged_data(env.controller)
        # time.sleep(10)
        pass
    else:
        for _ in range(10000):
            action = np.random.uniform(-1, 1, 6)
            # action = np.zeros(6)
            action_dict = {"action": env.transform_action_inv(action),
                           "expert_acts": True}
            env.step(action_dict)  # to control in base frame
            env.render()

    env.close()
