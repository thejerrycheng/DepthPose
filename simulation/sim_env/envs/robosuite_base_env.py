from __future__ import annotations

import copy
import os
import time
from datetime import datetime
from typing import Any, Literal

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R
from sim_env.configs.default_robosuite_cfg import DefaultRobosuiteConfig
from sim_env.gripper_action import (
    PANDA_GRIPPER_MAX_FINGER_Q_M,
    normalized_action_to_panda_q,
)
from sim_env.utils.quat_scalar_transformations import scalar_first_to_scalar_last

try:
    import mujoco
except ImportError:
    mujoco = None

try:  # TODO
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    try:
        from robosuite.controllers import (
            load_controller_config as legacy_load_controller_config,
        )
    except ImportError:
        legacy_load_controller_config = None
except ImportError as exc:
    ROBOSUITE_IMPORT_ERROR = exc
else:
    ROBOSUITE_IMPORT_ERROR = None

from robosuite import macros

macros.IMAGE_CONVENTION = "opencv"  # to get images in opencv format (not flipped in contrast to opengl convention)

ADAPTER_BODY_NAMES = (
    "gripper0_right_right_gripper",
    "gripper0_right_robotiq_85_adapter_link",
)
PANDA_GRIPPER_FINGER_JOINT1_ACTUATOR = "gripper0_right_gripper_finger_joint1"
PANDA_GRIPPER_FINGER_JOINT2_ACTUATOR = "gripper0_right_gripper_finger_joint2"
PANDA_GRIPPER_FINGER_JOINT1 = "gripper0_right_finger_joint1"
PANDA_GRIPPER_FINGER_JOINT2 = "gripper0_right_finger_joint2"
PANDA_GRIPPER_MAX_FINGER_Q = PANDA_GRIPPER_MAX_FINGER_Q_M
DEBUG_ADAPTER_MARKER_RGBA = np.array([0.0, 0.2, 1.0, 1.0], dtype=np.float32)
DEBUG_STYLUS_MARKER_RGBA = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)


class RobosuiteBaseEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        config: DefaultRobosuiteConfig,
        fake_env: bool = False,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        save_video: bool = False,
        video_path: str = "./videos",
        **env_kwargs,
    ):
        # print("ENV_KWARGS:", env_kwargs)
        super().__init__()
        if ROBOSUITE_IMPORT_ERROR is not None:
            raise ImportError(
                "robosuite is required for PandaStackGymEnv. Install robosuite in this environment."
            ) from ROBOSUITE_IMPORT_ERROR

        self.config = config
        self.render_mode = render_mode
        self.image_obs = bool(config.IMAGE_OBS)

        self.save_video = save_video
        if self.save_video:
            print("Saving videos!")
            self.recording_frames = []
        self.video_path = video_path
        self.defer_camera_acquisition = bool(
            config.IMAGE_OBS and getattr(config, "DEFER_CAMERA_ACQUISITION", False)
        )
        self.reduced_policy_camera_rendering = bool(
            getattr(config, "REDUCED_POLICY_CAMERA_RENDERING", False)
        )
        self.post_physics_callback = None

        self.curr_path_length = 0

        self._allow_retry_from_same_state = False
        self._saved_sim_state = (
            None  # MuJoCo state for retrying from same initial state
        )
        self._saved_rng_state = None  # Inner env RNG state; restored before next fresh reset so next cube config does not depend on retry count
        self.locked_robot_initial_qpos = None
        self.locked_robot_initial_qpos_epsilon = None

        try:
            controller_config = load_composite_controller_config(
                controller=config.CONTROLLER
            )
        except Exception:
            if legacy_load_controller_config is None:
                raise
            controller_config = legacy_load_controller_config(
                default_controller="OSC_POSE"
            )

        controller_config["body_parts"]["right"]["input_type"] = "absolute"
        controller_config["body_parts"]["right"]["input_ref_frame"] = "base"
        print("CONTROLLER CONFIG:", controller_config)

        policy_camera_render_sizes = [
            self._policy_camera_render_size(key)
            for key in config.REALSENSE_CAMERAS
            if self.image_obs
        ]

        self._env = suite.make(
            config.ENV_NAME,
            robots=config.ROBOT,
            gripper_types=config.GRIPPER,
            controller_configs=controller_config,
            has_renderer=(render_mode == "human" and not fake_env),
            has_offscreen_renderer=config.IMAGE_OBS,
            render_camera=(
                config.DESKTOP_RENDER_CAMERA
                if render_mode == "human"
                else config.RENDER_CAMERA
            ),
            control_freq=config.CONTROL_FREQ,
            horizon=config.MAX_EPISODE_LENGTH,
            use_object_obs=True,  # TODO
            use_camera_obs=(config.IMAGE_OBS and not self.defer_camera_acquisition),
            camera_names=[
                config.CAMERA_NAME_MAP[k]
                for k in config.REALSENSE_CAMERAS
                if self.image_obs
            ],
            camera_widths=[size[0] for size in policy_camera_render_sizes],
            camera_heights=[size[1] for size in policy_camera_render_sizes],
            reward_shaping=config.REWARD_SHAPING,
            initialization_noise=config.ROBOT_INITIALIZATION_NOISE,
            ignore_done=False,
            hard_reset=False,
            renderer=config.RENDERER,
            seed=config.SEED,
            **env_kwargs,
        )
        configured_center = getattr(config, "ROBOT_INITIAL_QPOS_CENTER", None)

        if configured_center is not None:
            if getattr(config, "ROBOT_INITIAL_QPOS", None) is not None:
                raise ValueError(
                    "Cannot specify both a random center and an exact start"
                )

            if len(self._env.robots) != 1:
                raise ValueError("Custom joint center currently supports one robot")

            robot = self._env.robots[0]
            center = np.asarray(configured_center, dtype=np.float64)

            if (
                center.shape != np.asarray(robot.init_qpos).shape
                or not np.isfinite(center).all()
            ):
                raise ValueError("Invalid robot joint center")

            robot.init_qpos = center.copy()

        configured_initial_qpos = getattr(config, "ROBOT_INITIAL_QPOS", None)
        if configured_initial_qpos is not None:
            if not getattr(config, "LOCK_FIRST_RESET_ROBOT_JOINTS", False):
                raise ValueError(
                    "ROBOT_INITIAL_QPOS requires LOCK_FIRST_RESET_ROBOT_JOINTS"
                )

            if len(self._env.robots) != 1:
                raise ValueError(
                    "An exact robot initial qpos currently supports one robot"
                )

            robot = self._env.robots[0]
            initial_qpos = np.asarray(configured_initial_qpos, dtype=np.float64)

            if (
                initial_qpos.shape != np.asarray(robot.init_qpos).shape
                or not np.isfinite(initial_qpos).all()
            ):
                raise ValueError(
                    "ROBOT_INITIAL_QPOS must match the robot's finite joint vector"
                )

            robot.init_qpos = initial_qpos.copy()
            robot.initialization_noise["magnitude"] = 0.0

        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -1,
            np.ones((7,), dtype=np.float32),
        )

        state_space = {
            "tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
            "tcp_vel": spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
            "wrist_force": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            "wrist_torque": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
        }
        if self.config.GRIPPER_IS_ACTIVE:
            state_space["gripper_pose"] = spaces.Box(
                -1.0, 1.0, shape=(1,), dtype=np.float32
            )

        image_space = {
            key: spaces.Box(
                low=0,
                high=255,
                shape=(
                    config.CAMERA_SIZE_MAP[key][0],
                    config.CAMERA_SIZE_MAP[key][1],
                    3,
                ),
                dtype=np.uint8,
            )
            for key in config.REALSENSE_CAMERAS
            if self.image_obs
        }

        self.observation_space = spaces.Dict(  # TODO
            {
                "state": spaces.Dict(state_space),
                "images": spaces.Dict(image_space),
            }
        )

        if self.render_mode == "human":
            desktop_width, desktop_height = config.DESKTOP_RENDER_SIZE
            self._env.viewer.width = desktop_width
            self._env.viewer.height = desktop_height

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

        self.world_to_base = self.get_world_to_base_transformation_matrix()
        self.base_to_world = self.get_base_to_world_transformation_matrix()
        print("WORLD TO BASE:", self.world_to_base)
        print("BASE TO WORLD:", self.base_to_world)

        self.curr_ee_pose = None
        self.gripper_position_normalized = 1.0
        if self.config.GRIPPER_IS_ACTIVE:
            if self.config.INITIAL_GRIPPER_OPEN:
                print("RESET GRIPPER TO OPEN")
                self._reset_gripper_to_open()
            else:
                print("RESET GRIPPER TO CLOSE")
                self._reset_gripper_to_close()
        self.last_reset_pose = None
        self._change_camera_pose()
        self.highest = 0
        self.debug_adapter_origin_mujoco = None
        self.debug_stylus_target_mujoco = None
        self.debug_alignment_markers_enabled = False
        self.debug_alignment_marker_radius = 0.018
        self._debug_alignment_marker_warning_printed = False
        self._debug_alignment_overlay_supported = None
        self.debug_alignment_opencv_window_name = "Stylus MuJoCo Debug"
        self.debug_alignment_opencv_marker_radius_px = 7

    def _change_camera_pose(self):
        pass

    def get_env(self):
        return self._env

    def set_post_physics_callback(self, callback) -> None:
        """Register work that must run after physics but before camera rendering."""
        if callback is not None and not callable(callback):
            raise TypeError("Post-physics callback must be callable or None")
        self.post_physics_callback = callback

    def _policy_camera_render_size(self, key: str) -> tuple[int, int]:
        if not self.reduced_policy_camera_rendering:
            return tuple(self.config.RENDER_CAMERA_SIZE)

        render_size_map = getattr(
            self.config,
            "POLICY_CAMERA_RENDER_SIZE_MAP",
            {},
        )
        return tuple(render_size_map.get(key, self.config.RENDER_CAMERA_SIZE))

    def allow_retry_from_same_state(self):
        self._allow_retry_from_same_state = True

    def _reset_gripper_to_open(self):
        self.gripper_binary_state = 1
        self.gripper_position_normalized = 1.0
        self.curr_ee_pose = self._get_tcp_pose(frame="base")
        self._run_gripper_command(1, mode="binary")

    def _reset_gripper_to_close(self):
        self.gripper_binary_state = 0
        self.gripper_position_normalized = 0.0
        self.curr_ee_pose = self._get_tcp_pose(frame="base")
        self._run_gripper_command(-1, mode="binary")

    def _run_gripper_command(self, pos: float, mode="binary"):
        def command_gripper_n_steps(n_steps: int):
            if self.config.SLEEP:
                for i in range(n_steps):
                    self._env.timestep -= 1
                    self._env.step(gripper_action)
                    time.sleep(max(0, 0.04 * (i + 1) - (time.time() - start_time)))
            else:
                for _ in range(n_steps):
                    self._env.timestep -= 1
                    self._env.step(gripper_action)

        if mode == "binary":  # based on franka_env: _send_gripper_command
            start_time = time.time()
            if (
                pos <= -self.config.BINARY_GRIPPER_THREASHOLD
                and self.gripper_binary_state == 0
            ):  # close gripper
                print("Closing gripper")
                # 1 is close, -1 is open #flipped sign because of the way gripper is controlled in robosuite
                gripper_action = np.concatenate(
                    [
                        self.curr_ee_pose[:3],
                        R.from_quat(self.curr_ee_pose[3:]).as_rotvec(),
                        [1],
                    ]
                )
                command_gripper_n_steps(15)
                self.gripper_binary_state = 1
                self.gripper_position_normalized = 0.0
            elif (
                pos >= self.config.BINARY_GRIPPER_THREASHOLD
                and self.gripper_binary_state == 1
            ):  # open gripper
                print("Opening gripper")
                # 1 is close, -1 is open #flipped sign because of the way gripper is controlled in robosuite
                gripper_action = np.concatenate(
                    [
                        self.curr_ee_pose[:3],
                        R.from_quat(self.curr_ee_pose[3:]).as_rotvec(),
                        [-1],
                    ]
                )
                command_gripper_n_steps(15)
                self.gripper_binary_state = 0
                self.gripper_position_normalized = 1.0
            # print("TIME TAKEN:", time.time() - start_time)
            return
        elif mode == "continuous":  # based on panda_pick_gym_env: step
            raise NotImplementedError("Continuous gripper control is optional")

    def _check_success(self, info: dict[str, Any]) -> bool:
        if "success" in info:
            return bool(info["success"])
        if hasattr(self._env, "_check_success"):
            return bool(self._env._check_success())
        return False

    def _get_tcp_pose(self, frame: str = "base") -> np.ndarray:
        ref_id = self._env.sim.model.site_name2id("gripper0_right_grip_site")
        ee_pos_world = np.array(self._env.sim.data.site_xpos[ref_id])
        ee_matrix_world = np.array(self._env.sim.data.site_xmat[ref_id].reshape([3, 3]))
        if frame == "base":
            ee_pos_base = (
                self.world_to_base[:3, :3] @ ee_pos_world + self.world_to_base[:3, 3]
            )
            ee_quat_base = R.from_matrix(
                self.world_to_base[:3, :3] @ ee_matrix_world
            ).as_quat()
            return np.concatenate([ee_pos_base, ee_quat_base])
        # in world frame
        return np.concatenate([ee_pos_world, ee_matrix_world])

    def get_adapter_body_origin_mujoco(self) -> np.ndarray | None:
        for body_name in ADAPTER_BODY_NAMES:
            try:
                return np.array(
                    self._env.sim.data.get_body_xpos(body_name),
                    dtype=np.float64,
                )
            except Exception:
                try:
                    body_id = self._env.sim.model.body_name2id(body_name)
                    return np.array(
                        self._env.sim.data.body_xpos[body_id], dtype=np.float64
                    )
                except Exception:
                    continue
        return None

    def get_adapter_body_pose_mujoco(self) -> np.ndarray | None:
        for body_name in ADAPTER_BODY_NAMES:
            try:
                body_id = self._env.sim.model.body_name2id(body_name)
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = np.array(
                    self._env.sim.data.body_xmat[body_id],
                    dtype=np.float64,
                ).reshape(3, 3)
                pose[:3, 3] = np.array(
                    self._env.sim.data.body_xpos[body_id],
                    dtype=np.float64,
                )
                return pose
            except Exception:
                continue
        return None

    def set_panda_gripper_symmetric_q_target(self, q: float) -> bool:
        q = float(np.clip(q, 0.0, PANDA_GRIPPER_MAX_FINGER_Q))
        norm = (2.0 * q / PANDA_GRIPPER_MAX_FINGER_Q) - 1.0
        normalized_targets = np.array([norm, -norm], dtype=np.float64)

        try:
            gripper = self._env.robots[0].gripper["right"]
            gripper.current_action = normalized_targets.copy()
        except Exception:
            pass

        applied = False
        actuator_targets = (
            (PANDA_GRIPPER_FINGER_JOINT1_ACTUATOR, q),
            (PANDA_GRIPPER_FINGER_JOINT2_ACTUATOR, -q),
        )
        for actuator_name, target in actuator_targets:
            try:
                actuator_id = self._env.sim.model.actuator_name2id(actuator_name)
                self._env.sim.data.ctrl[actuator_id] = target
                applied = True
            except Exception:
                continue

        if applied:
            self.gripper_position_normalized = q / PANDA_GRIPPER_MAX_FINGER_Q
            if getattr(self.config, "CONTINUOUS_GRIPPER_ACTION", False):
                self.gripper_binary_state = (
                    0 if self.gripper_position_normalized >= 0.5 else 1
                )
            else:
                # Preserve the pre-existing pseudo-gripper observation behavior
                # for non-Lift environments that set a direct finger target.
                self.gripper_binary_state = self.gripper_position_normalized
        return applied

    def get_panda_gripper_symmetric_q(self) -> float | None:
        try:
            qpos_addr = self._env.sim.model.get_joint_qpos_addr(
                PANDA_GRIPPER_FINGER_JOINT1
            )
            return float(np.asarray(self._env.sim.data.qpos[qpos_addr]).reshape(-1)[0])
        except Exception:
            return None

    def set_stylus_alignment_debug_points(
        self,
        adapter_origin_mujoco=None,
        stylus_target_mujoco=None,
    ):
        self.debug_adapter_origin_mujoco = self._clean_debug_point(
            adapter_origin_mujoco
        )
        self.debug_stylus_target_mujoco = self._clean_debug_point(stylus_target_mujoco)

    def _clean_debug_point(self, point):
        if point is None:
            return None
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.isfinite(point).all():
            return None
        return point

    def _sync_stylus_alignment_markers(self):
        if not self.debug_alignment_markers_enabled:
            return

        viewer_wrapper = getattr(self._env, "viewer", None)
        if viewer_wrapper is None:
            self._warn_debug_markers_once("robosuite viewer is not available")
            return

        points = (
            (self.debug_adapter_origin_mujoco, DEBUG_ADAPTER_MARKER_RGBA),
            (self.debug_stylus_target_mujoco, DEBUG_STYLUS_MARKER_RGBA),
        )
        if not any(point is not None for point, _rgba in points):
            return

        if self._sync_markers_with_add_marker(viewer_wrapper, points):
            self._debug_alignment_overlay_supported = True
            return

        viewer_handle = getattr(viewer_wrapper, "viewer", None)
        scene = self._get_viewer_overlay_scene(viewer_wrapper, viewer_handle)
        if scene is None or mujoco is None:
            self._debug_alignment_overlay_supported = False
            self._warn_debug_markers_once(
                f"viewer backend does not expose overlay markers "
                f"(wrapper={type(viewer_wrapper).__name__}, "
                f"handle={type(viewer_handle).__name__ if viewer_handle is not None else 'None'})"
            )
            return

        try:
            lock_fn = getattr(viewer_handle, "lock", None)
            if callable(lock_fn):
                with lock_fn():
                    self._add_viewer_spheres(scene, points)
            else:
                self._add_viewer_spheres(scene, points)

            self._debug_alignment_overlay_supported = True

        except Exception as exc:
            self._debug_alignment_overlay_supported = False
            self._warn_debug_markers_once(
                f"failed to add viewer overlay markers: {exc}"
            )

    def _sync_markers_with_add_marker(self, viewer_wrapper, points) -> bool:
        add_marker = getattr(viewer_wrapper, "add_marker", None)
        if not callable(add_marker):
            return False

        try:
            for point, rgba in points:
                if point is None:
                    continue
                add_marker(
                    type=2,
                    pos=np.asarray(point, dtype=np.float64),
                    size=np.ones(3, dtype=np.float64)
                    * self.debug_alignment_marker_radius,
                    rgba=np.asarray(rgba, dtype=np.float32),
                    label="",
                )
            return True
        except TypeError:
            return False
        except Exception as exc:
            self._warn_debug_markers_once(f"viewer.add_marker failed: {exc}")
            return False

    @staticmethod
    def _get_viewer_overlay_scene(viewer_wrapper, viewer_handle):
        for owner in (viewer_handle, viewer_wrapper):
            if owner is None:
                continue
            for attr_name in ("user_scn", "scn"):
                scene = getattr(owner, attr_name, None)
                if (
                    scene is not None
                    and hasattr(scene, "geoms")
                    and hasattr(scene, "ngeom")
                ):
                    return scene
        return None

    def _add_viewer_spheres(self, scene, points):
        for point, rgba in points:
            if point is None:
                continue
            self._add_viewer_sphere(
                scene,
                point,
                self.debug_alignment_marker_radius,
                rgba,
            )

    def _warn_debug_markers_once(self, message):
        if self._debug_alignment_marker_warning_printed:
            return
        print(
            f"[StylusDebugMarkers] MuJoCo overlay markers are not visible: {message}."
        )
        self._debug_alignment_marker_warning_printed = True

    def _render_human_with_debug_markers(self):
        self._sync_stylus_alignment_markers()
        self._env.render()
        self._sync_stylus_alignment_markers()
        if self._debug_alignment_overlay_supported is False:
            self._render_opencv_debug_markers()

    def _render_opencv_debug_markers(self):
        points = (
            (self.debug_adapter_origin_mujoco, (255, 60, 0), "adapter"),
            (self.debug_stylus_target_mujoco, (0, 0, 255), "stylus"),
        )
        if not any(point is not None for point, _color, _label in points):
            return

        camera_name = self._get_debug_marker_camera_name()
        image = self._render_debug_camera_image(camera_name)
        if image is None:
            return

        frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        for point, color, label in points:
            if point is None:
                continue

            pixel = self._project_world_point_to_camera(
                point,
                camera_name,
                frame.shape[1],
                frame.shape[0],
            )
            if pixel is None:
                continue

            cv2.circle(
                frame,
                pixel,
                self.debug_alignment_opencv_marker_radius_px,
                color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(
                frame,
                pixel,
                self.debug_alignment_opencv_marker_radius_px + 2,
                (255, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (pixel[0] + 9, pixel[1] - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.imshow(self.debug_alignment_opencv_window_name, frame)
        cv2.waitKey(1)

    def _get_debug_marker_camera_name(self):
        desktop_camera = getattr(self.config, "DESKTOP_RENDER_CAMERA", None)
        if self.render_mode == "human" and desktop_camera:
            return desktop_camera

        render_cameras = getattr(self.config, "RENDER_CAMERA", None)
        if render_cameras:
            return render_cameras[0]

        camera_map = getattr(self.config, "CAMERA_NAME_MAP", None)
        real_sense_cameras = getattr(self.config, "REALSENSE_CAMERAS", None)
        if camera_map and real_sense_cameras:
            return camera_map[real_sense_cameras[0]]

        return "robot0_robotview"

    def _render_debug_camera_image(self, camera_name):
        width, height = self.config.RENDER_CAMERA_SIZE
        render = getattr(self._env.sim, "render", None)
        if not callable(render):
            return None

        try:
            image = render(
                camera_name=camera_name,
                width=width,
                height=height,
                depth=False,
            )
        except TypeError:
            try:
                camera_id = self._camera_name_to_id(camera_name)
                image = render(
                    width=width,
                    height=height,
                    camera_id=camera_id,
                    depth=False,
                )
            except Exception:
                return None
        except Exception:
            return None

        if isinstance(image, tuple):
            image = image[0]
        if image is None:
            return None
        return np.asarray(image, dtype=np.uint8)

    def _project_world_point_to_camera(self, point_world, camera_name, width, height):
        camera_id = self._camera_name_to_id(camera_name)
        if camera_id is None:
            return None

        data = self._env.sim.data
        model = self._env.sim.model
        cam_pos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
        cam_xmat = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
        point_camera = cam_xmat.T @ (
            np.asarray(point_world, dtype=np.float64) - cam_pos
        )

        # MuJoCo cameras look down their negative z-axis.
        depth = -point_camera[2]
        if depth <= 1e-6:
            return None

        fovy = float(model.cam_fovy[camera_id])
        focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
        x = (width / 2.0) + focal * (point_camera[0] / depth)
        y = (height / 2.0) - focal * (point_camera[1] / depth)
        if not np.isfinite([x, y]).all():
            return None

        return int(round(x)), int(round(y))

    def _camera_name_to_id(self, camera_name):
        model = self._env.sim.model
        try:
            return model.camera_name2id(camera_name)
        except Exception:
            try:
                return model.cam(camera_name).id
            except Exception:
                return None

    def _add_viewer_sphere(self, scene, position, radius, rgba):
        if scene.ngeom >= len(scene.geoms):
            return

        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, radius, radius], dtype=np.float64),
            np.asarray(position, dtype=np.float64),
            np.eye(3, dtype=np.float64).reshape(-1),
            np.asarray(rgba, dtype=np.float32),
        )
        scene.ngeom += 1

    def _process_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"state": {}, "images": {}}

        out["state"]["tcp_pose"] = self._get_tcp_pose(frame="base")
        adapter_origin = self.get_adapter_body_origin_mujoco()
        self.debug_adapter_origin_mujoco = adapter_origin

        # tcp velocity in world frame; is the same for base frame because of no rotation between world and base frames
        lin_vel = self._env.sim.data.get_site_xvelp("gripper0_right_grip_site")
        ang_vel = self._env.sim.data.get_site_xvelr("gripper0_right_grip_site")
        out["state"]["tcp_vel"] = np.concatenate([lin_vel, ang_vel]).astype(np.float32)

        if self.config.GRIPPER_IS_ACTIVE:
            if getattr(self.config, "CONTINUOUS_GRIPPER_ACTION", False):
                measured_q = self.get_panda_gripper_symmetric_q()
                if measured_q is not None and np.isfinite(measured_q):
                    self.gripper_position_normalized = float(
                        np.clip(
                            measured_q / PANDA_GRIPPER_MAX_FINGER_Q,
                            0.0,
                            1.0,
                        )
                    )
                gripper_observation = self.gripper_position_normalized
            else:
                gripper_observation = self.gripper_binary_state
            out["state"]["gripper_pose"] = np.array(
                [gripper_observation], dtype=np.float32
            )

        wrist_force = self._env.robots[0].ee_force["right"]
        out["state"]["wrist_force"] = wrist_force.astype(np.float32)
        wrist_torque = self._env.robots[0].ee_torque["right"]
        out["state"]["wrist_torque"] = wrist_torque.astype(np.float32)

        for key in self.config.REALSENSE_CAMERAS if self.image_obs else ():
            camera_name = self.config.CAMERA_NAME_MAP[key]
            img_key = f"{camera_name}_image"
            img = obs.get(img_key)
            if img is None:
                raise ValueError(f"Was not able to get image {img_key}")

            if key in self.config.IMAGE_CROP:
                # print("CROPPING IMAGE:", img.shape)
                img = self.config.IMAGE_CROP[key](img)
                # print("SHAPE AFTER CROP:", img.shape)
                target_hw = self.observation_space["images"][key].shape[:2][::-1]
                img = cv2.resize(img, target_hw)

            out["images"][key] = img.astype(np.uint8)

        if self.save_video:
            obs_for_video = {}
            for key in self.config.REALSENSE_CAMERAS if self.image_obs else ():
                bgr_img = cv2.cvtColor(out["images"][key], cv2.COLOR_RGB2BGR)
                obs_for_video[key] = bgr_img
            self.recording_frames.append(obs_for_video)

        self.curr_ee_pose = out["state"]["tcp_pose"].copy()
        return out

    def _acquire_deferred_camera_observations(
        self, obs: dict[str, Any]
    ) -> dict[str, Any]:
        """Acquire policy images after physics and time-critical state publication."""
        if not self.defer_camera_acquisition:
            return obs

        deferred_obs = obs.copy()
        convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]

        for key in self.config.REALSENSE_CAMERAS:
            camera_name = self.config.CAMERA_NAME_MAP[key]
            image_key = f"{camera_name}_image"
            if image_key in deferred_obs:
                continue

            width, height = self._policy_camera_render_size(key)

            image = self._env.sim.render(
                camera_name=camera_name,
                width=width,
                height=height,
                depth=False,
            )
            if isinstance(image, tuple):
                image = image[0]
            deferred_obs[image_key] = np.array(
                image[::convention],
                dtype=np.uint8,
                copy=True,
            )

        return deferred_obs

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists(self.video_path):
                    os.makedirs(self.video_path)

                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

                for camera_key in self.recording_frames[0].keys():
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

    def _reset_env(self):
        self._env.reset()

    def _lock_first_reset_robot_joints_if_needed(self):
        if not getattr(self.config, "LOCK_FIRST_RESET_ROBOT_JOINTS", False):
            return
        if self.locked_robot_initial_qpos is not None:
            return

        locked_qpos = []
        sampled_epsilon = []
        for robot in self._env.robots:
            nominal_qpos = np.asarray(robot.init_qpos, dtype=np.float64).copy()
            initial_qpos = np.asarray(
                self._env.sim.data.qpos[robot._ref_joint_pos_indexes],
                dtype=np.float64,
            ).copy()
            if initial_qpos.shape != nominal_qpos.shape:
                raise RuntimeError(
                    "Cannot lock robot reset joints: sampled and nominal joint "
                    "vectors have different shapes"
                )
            configured = getattr(self.config, "ROBOT_INITIAL_QPOS", None)
            if configured is not None and not np.allclose(
                initial_qpos, configured, atol=1e-5, rtol=0.0
            ):
                raise RuntimeError(
                    "Robot reset did not reproduce the checkpoint's initial joint configuration"
                )

            locked_qpos.append(initial_qpos)
            sampled_epsilon.append(initial_qpos - nominal_qpos)
            robot.init_qpos = initial_qpos.copy()
            robot.initialization_noise["magnitude"] = 0.0

        self.locked_robot_initial_qpos = locked_qpos
        self.locked_robot_initial_qpos_epsilon = sampled_epsilon
        print(
            "LOCKED ROBOT INITIAL QPOS:",
            [qpos.tolist() for qpos in locked_qpos],
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:

        if self.save_video:
            self.save_video_recording()

        if self._allow_retry_from_same_state:
            retry_from_same_state = options is not None and options.get(
                "retry_from_same_state", False
            )
            if retry_from_same_state:
                # print("RETRY RESET")
                self._env.rng.bit_generator.state = copy.deepcopy(self._saved_rng_state)
            else:  # fresh reset
                # print("FRESH RESET")
                self._saved_rng_state = copy.deepcopy(self._env.rng.bit_generator.state)

        self._reset_env()
        self._lock_first_reset_robot_joints_if_needed()

        if self.config.GRIPPER_IS_ACTIVE:
            if self.config.INITIAL_GRIPPER_OPEN:
                print("RESET GRIPPER TO OPEN")
                self._reset_gripper_to_open()
            else:
                print("RESET GRIPPER TO CLOSE")
                self._reset_gripper_to_close()
        reset_out = self._env._get_observations()

        raw_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        raw_obs = self._acquire_deferred_camera_observations(raw_obs)
        obs = self._process_obs(raw_obs)
        self.curr_path_length = 0

        if self.render_mode == "human":
            self._render_human_with_debug_markers()

        return obs, {"succeed": False}

    def get_base_to_world_transformation_matrix(self) -> np.ndarray:
        # Get robot base position in world frame
        base_body_name = self._env.robots[0].robot_model.root_body
        base_pos_world = self._env.sim.data.get_body_xpos(base_body_name).copy()
        base_quat_world = self._env.sim.data.get_body_xquat(base_body_name).copy()
        # print("BASE POS WORLD:", base_pos_world)

        # MuJoCo uses scalar-first quaternion (w, x, y, z), convert to scalar-last (x, y, z, w)
        base_quat_world = scalar_first_to_scalar_last(base_quat_world)

        # Construct transformation matrix T_world_base (base pose in world frame)
        T_world_base = np.eye(4)
        T_world_base[:3, :3] = R.from_quat(base_quat_world).as_matrix()
        T_world_base[:3, 3] = base_pos_world

        return T_world_base

    def get_world_to_base_transformation_matrix(self) -> np.ndarray:
        return np.linalg.inv(self.get_base_to_world_transformation_matrix())

    def _clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        euler = R.from_quat(pose[3:]).as_euler("xyz")
        # print("BEFORE CLIPPING:", euler)

        # Clip first euler angle separately due to discontinuity from pi to -pi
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
        # print("AFTER CLIPPING:", euler)
        pose[3:] = R.from_euler("xyz", euler).as_quat()
        return pose

    # Robosuite controller:
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/controllers/parts/controller.py
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/controllers/parts/arm/osc.py
    def step(self, action: np.ndarray):
        # for cube_name in ["cubeA_main", "cubeB_main"]:
        # for cube_name in ["cube_main"]:
        #     cube_body_id = self._env.sim.model.body_name2id(cube_name)
        #     global_pos = self._env.sim.data.body_xpos[cube_body_id]
        #     print(f"Cube {cube_name} global position: {global_pos}")
        # print("TCP POSE:", self._get_tcp_pose(frame="base"))
        start_time = time.time()
        panda_gripper_target_q = None
        if isinstance(action, dict):
            panda_gripper_target_q = action.get("panda_gripper_target_q")
            action = action["action"]

        action = np.asarray(
            action, dtype=np.float32
        )  # delta action (euler angles in base frame)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # control gripper
        if self.config.GRIPPER_IS_ACTIVE:
            if panda_gripper_target_q is not None:
                self.set_panda_gripper_symmetric_q_target(panda_gripper_target_q)
            elif getattr(self.config, "CONTINUOUS_GRIPPER_ACTION", False):
                target_q = normalized_action_to_panda_q(
                    action[6], PANDA_GRIPPER_MAX_FINGER_Q
                )
                self.set_panda_gripper_symmetric_q_target(target_q)
            else:
                gripper_action = action[6] * self.config.ACTION_SCALE[2]
                self._run_gripper_command(gripper_action)

        # get next absolute pose (base frame)
        xyz_delta = action[:3]
        next_pos = self.curr_ee_pose[:3] + xyz_delta * self.config.ACTION_SCALE[0]
        next_quat = (  # delta applied in the base frame (Relative Frame wrapper transforms action from ee frame to base frame before using delta here)
            R.from_euler("xyz", action[3:6] * self.config.ACTION_SCALE[1])
            * R.from_quat(self.curr_ee_pose[3:])
        ).as_quat()
        next_pose = np.concatenate([next_pos, next_quat])  # in base frame
        next_pose = self._clip_safety_box(next_pose)  # in base frame

        action = np.concatenate(
            [
                next_pose[:3],
                R.from_quat(next_pose[3:]).as_rotvec(),
            ]
        )
        if self.config.GRIPPER_IS_ACTIVE:
            action = np.concatenate(
                [action, [0]]
            )  # gripper action is controlled separately
        step_out = self._env.step(action)  # in base frame

        callback = self.post_physics_callback
        if callback is not None:
            callback(self._env)

        if len(step_out) == 4:
            raw_obs, _raw_reward, done, info = step_out
        else:
            raw_obs, _raw_reward, done, _truncated, info = step_out
        self.curr_path_length += 1

        raw_obs = self._acquire_deferred_camera_observations(raw_obs)

        if self.config.SLEEP:
            dt = time.time() - start_time
            time.sleep(max(0.0, self._env.control_timestep - dt))

        obs = self._process_obs(raw_obs)
        success = self._check_success(info)
        reward = self.config.reward_pos if success else self.config.reward_neg
        done = bool(
            done or self.curr_path_length >= self.config.MAX_EPISODE_LENGTH or success
        )

        if self.render_mode == "human":
            self._render_human_with_debug_markers()

        step_info = dict(info)
        step_info["succeed"] = int(success)
        if self.debug_adapter_origin_mujoco is not None:
            step_info["adapter_body_origin_mujoco"] = (
                self.debug_adapter_origin_mujoco.copy()
            )
        if self.debug_stylus_target_mujoco is not None:
            step_info["stylus_target_mujoco"] = self.debug_stylus_target_mujoco.copy()
        if (
            self.debug_stylus_target_mujoco is not None
            and self.debug_adapter_origin_mujoco is not None
        ):
            step_info["stylus_alignment_error_mujoco"] = (
                self.debug_stylus_target_mujoco - self.debug_adapter_origin_mujoco
            )

        return obs, float(reward), done, False, step_info

    def close(self):
        self._env.close()
