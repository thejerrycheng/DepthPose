import gymnasium as gym
from gymnasium.spaces import flatten_space, flatten
from gymnasium import Env, spaces
from scipy.spatial.transform import Rotation as R
import numpy as np
import copy
import time

import cv2

from gymnasium.spaces import Box
from franka_env.utils.transformations import construct_adjoint_matrix, construct_homogeneous_matrix
from sim_env.gripper_action import panda_q_to_normalized_action


def _find_env_with_method(env, method_name: str):
    cur = env
    for _ in range(32):
        if hasattr(cur, method_name):
            return cur
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    return None


def _get_adapter_body_origin_mujoco(env):
    owner = _find_env_with_method(env, "get_adapter_body_origin_mujoco")
    if owner is None:
        return None
    return owner.get_adapter_body_origin_mujoco()


def _get_adapter_body_pose_mujoco(env):
    owner = _find_env_with_method(env, "get_adapter_body_pose_mujoco")
    if owner is None:
        return None
    return owner.get_adapter_body_pose_mujoco()


def _update_expert_control_context(expert, env):
    transform_owner = _find_env_with_method(env, "get_world_to_base_transformation_matrix")
    if transform_owner is not None and hasattr(expert, "update_mujoco_world_to_action_frame_transform"):
        expert.update_mujoco_world_to_action_frame_transform(
            transform_owner.get_world_to_base_transformation_matrix()
        )

    if not hasattr(expert, "update_action_position_scale"):
        return

    cur = env
    for _ in range(32):
        config = getattr(cur, "config", None)
        action_scale = getattr(config, "ACTION_SCALE", None)
        if action_scale is not None:
            if hasattr(expert, "update_action_scale"):
                expert.update_action_scale(action_scale)
            else:
                expert.update_action_position_scale(np.asarray(action_scale).reshape(-1)[0])
            return
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break


def _update_expert_debug_points(expert, env):
    _update_expert_control_context(expert, env)

    adapter_origin = _get_adapter_body_origin_mujoco(env)
    adapter_pose = _get_adapter_body_pose_mujoco(env)
    if adapter_pose is not None and hasattr(expert, "update_adapter_body_pose_mujoco"):
        expert.update_adapter_body_pose_mujoco(adapter_pose)
    if adapter_origin is not None and hasattr(expert, "update_adapter_body_origin_mujoco"):
        expert.update_adapter_body_origin_mujoco(adapter_origin)

    debug_points = {}
    if hasattr(expert, "get_debug_points_mujoco"):
        debug_points = expert.get_debug_points_mujoco()

    debug_owner = _find_env_with_method(env, "set_stylus_alignment_debug_points")
    if debug_owner is not None:
        debug_adapter_origin = debug_points.get("adapter_origin_mujoco", adapter_origin)
        debug_owner.set_stylus_alignment_debug_points(
            adapter_origin_mujoco=debug_adapter_origin,
            stylus_target_mujoco=debug_points.get("stylus_target_mujoco"),
        )


def _expert_should_intervene(expert, action, allow_zero_action=False):
    return bool(
        np.linalg.norm(action) > 0.001
        or (allow_zero_action and getattr(expert, "always_intervene", False))
    )


def _get_expert_panda_gripper_target_q(expert):
    if not hasattr(expert, "get_panda_gripper_target_q"):
        return None
    target_q = expert.get_panda_gripper_target_q()
    if target_q is None:
        return None
    target_q = float(target_q)
    if not np.isfinite(target_q):
        return None
    return target_q


def _get_expert_action_and_gripper_target(expert):
    """Read a coherent arm/finger command when the expert supports it."""
    if hasattr(expert, "get_action_and_gripper_target"):
        action, buttons, target_q = expert.get_action_and_gripper_target()
        return action, buttons, target_q
    action, buttons = expert.get_action()
    return action, buttons, _get_expert_panda_gripper_target_q(expert)


def _panda_q_to_normalized_gripper_action(target_q):
    """Convert an absolute Panda finger target to the policy action contract."""
    return np.array(
        [panda_q_to_normalized_action(target_q)], dtype=np.float32
    )


# use action dict instead of just action??? -- for RG
#------------------------------------------------------------------------------------------------
# based on "external/hil-serl/serl_robot_infra/franka_env/envs/wrappers.py"
class GripperCloseEnvRG(gym.ActionWrapper):
    """
    Use this wrapper to task that requires the gripper to be closed
    """

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action_dict):
        new_action_dict = action_dict.copy() #TODO: deep?
        new_action_dict["action"] = self.action(new_action_dict["action"])
        obs, rew, done, truncated, info = self.env.step(new_action_dict)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

class KeyboardExpert:
    """
    Keyboard teleop source based on robosuite viewer callbacks (OpenCV waitKey path).
    """

    def __init__(self, env, linear_scale=1.0, angular_scale=1.0):
        self.linear_scale = linear_scale
        self.angular_scale = angular_scale
        self._rs_env = self._find_robosuite_env(env)
        self._rs_viewer_id = None
        self._last_key_event = {}
        self._gripper_closed = False
        self._last_gripper_toggle_ts = 0.0
        self._register_viewer_callbacks_if_needed()
        print("Keyboard teleop active (viewer callback).")
        print("  Move: arrows + '.' / ';'  OR  W/S, A/D, Q/E")
        print("  Rotate: o/p, y/h, e/r      OR  I/K, J/L, U/O")
        print("  Gripper: space (toggle) OR Z(close)/X(open)")

    @staticmethod
    def _find_robosuite_env(env):
        cur = env
        for _ in range(32):
            if hasattr(cur, "_env"):
                return getattr(cur, "_env")
            if hasattr(cur, "env"):
                cur = cur.env
            else:
                break
        return None

    def _register_viewer_callbacks_if_needed(self):
        if self._rs_env is None:
            return
        viewer = getattr(self._rs_env, "viewer", None)
        if viewer is None:
            return
        if id(viewer) != self._rs_viewer_id:
            viewer.add_keypress_callback(self._on_keypress)
            self._rs_viewer_id = id(viewer)

    def _on_keypress(self, key):
        self._last_key_event[int(key)] = time.time()

    def pump_events(self):
        """Service the OpenCV window while blocked waiting for a key.

        Keys only arrive through cv2.waitKey, which robosuite calls during render;
        without this the wait loop never sees input and the window never repaints.
        """
        key = cv2.waitKey(1)
        if key != -1:
            self._on_keypress(key)

    def _active(self, keycodes, now, hold_s=0.25):
        for code in keycodes:
            ts = self._last_key_event.get(int(code), -1e9)
            if (now - ts) <= hold_s:
                return True
        return False

    def get_action(self):
        self._register_viewer_callbacks_if_needed()
        now = time.time()
        action = np.zeros(6, dtype=np.float32)

        # Translation x/y/z
        if self._active([82, 2490368], now) or self._active([ord("w"), ord("W")], now):   # up / w
            action[0] -= self.linear_scale
        if self._active([84, 2621440], now) or self._active([ord("s"), ord("S")], now):   # down / s
            action[0] += self.linear_scale
        if self._active([81, 2424832], now) or self._active([ord("a"), ord("A")], now):   # left / a
            action[1] -= self.linear_scale
        if self._active([83, 2555904], now) or self._active([ord("d"), ord("D")], now):   # right / d
            action[1] += self.linear_scale
        if self._active([ord("."), ord(";")], now):
            # In robosuite keyboard, '.' is z-, ';' is z+
            if self._active([ord(".")], now):
                action[2] -= self.linear_scale
            if self._active([ord(";")], now):
                action[2] += self.linear_scale
        if self._active([ord("q"), ord("Q")], now):
            action[2] += self.linear_scale
        if self._active([ord("e"), ord("E")], now):
            action[2] -= self.linear_scale

        # Rotation rx/ry/rz (support both robosuite and fallback scheme)
        if self._active([ord("i"), ord("I")], now):
            action[3] += self.angular_scale
        if self._active([ord("k"), ord("K")], now):
            action[3] -= self.angular_scale
        if self._active([ord("j"), ord("J")], now):
            action[4] += self.angular_scale
        if self._active([ord("l"), ord("L")], now):
            action[4] -= self.angular_scale
        if self._active([ord("u"), ord("U")], now):
            action[5] += self.angular_scale
        if self._active([ord("o"), ord("O")], now):
            action[5] -= self.angular_scale

        if self._active([ord("e"), ord("E")], now):
            action[3] += self.angular_scale
        if self._active([ord("r"), ord("R")], now):
            action[3] -= self.angular_scale
        if self._active([ord("y"), ord("Y")], now):
            action[4] += self.angular_scale
        if self._active([ord("h"), ord("H")], now):
            action[4] -= self.angular_scale
        if self._active([ord("p"), ord("P")], now):
            action[5] += self.angular_scale

        # Gripper control
        left_close = self._active([ord("z"), ord("Z")], now)
        right_open = self._active([ord("x"), ord("X")], now)
        if self._active([32], now, hold_s=0.08):  # space
            if now - self._last_gripper_toggle_ts > 0.25:
                self._gripper_closed = not self._gripper_closed
                self._last_gripper_toggle_ts = now
        if self._gripper_closed:
            left_close = True
            right_open = False
        action = np.clip(action, -1.0, 1.0)
        buttons = np.array([left_close, right_open], dtype=bool)
        return action, buttons


#TODO: refactor to use with spacemouse class
class KeyboardInterventionRG(gym.ActionWrapper):
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

        self.expert = KeyboardExpert(env)
        self.left, self.right = False, False
        self.action_indices = action_indices

    def action(self, action_dict: dict) -> np.ndarray:
        if not action_dict["expert_acts"]:
            return action_dict, False

        while True:
            expert_a, buttons, panda_gripper_target_q = (
                _get_expert_action_and_gripper_target(self.expert)
            )
            self.left, self.right = tuple(buttons[:2])
            intervened = False

            if np.linalg.norm(expert_a) > 0.001:
                intervened = True

            if self.gripper_enabled:
                if self.left:
                    gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                    intervened = True
                elif self.right:
                    gripper_action = np.random.uniform(0.9, 1, size=(1,))
                    intervened = True
                else:
                    gripper_action = np.zeros((1,))
                expert_a = np.concatenate((expert_a, gripper_action), axis=0)

            if self.action_indices is not None:
                filtered_expert_a = np.zeros_like(expert_a)
                filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
                expert_a = filtered_expert_a

            if intervened:
                action_dict["action"] = expert_a
                return action_dict, True
            self.expert.pump_events()
            # return action_dict, False

    def step(self, action_dict):
        new_action_dict = action_dict.copy()
        new_action_dict, replaced = self.action(new_action_dict)

        obs, rew, done, truncated, info = self.env.step(new_action_dict)
        if replaced:
            info["intervene_action"] = new_action_dict["action"]
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info


class KeyboardInterventionHGFinishAfterStart(KeyboardInterventionRG):
    def action(self, action_dict: dict) -> np.ndarray:
        while True:
            expert_a, buttons = self.expert.get_action()
            self.left, self.right = tuple(buttons[:2])
            intervened = False

            if np.linalg.norm(expert_a) > 0.001:
                intervened = True

            if self.gripper_enabled:
                if self.left:
                    gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                    intervened = True
                elif self.right:
                    gripper_action = np.random.uniform(0.9, 1, size=(1,))
                    intervened = True
                else:
                    gripper_action = np.zeros((1,))
                expert_a = np.concatenate((expert_a, gripper_action), axis=0)

            if self.action_indices is not None:
                filtered_expert_a = np.zeros_like(expert_a)
                filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
                expert_a = filtered_expert_a

            if not action_dict["expert_acts"] and not intervened:
                return action_dict, False

            if intervened:
                action_dict["action"] = expert_a
                return action_dict, True

            time.sleep(0.001)


# based on "external/hil-serl/serl_robot_infra/franka_env/envs/wrappers.py"
class SpacemouseInterventionRG(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, expert_cls=None, expert_kwargs=None):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

        if expert_cls is None:
            from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert

            expert_cls = SpaceMouseExpert
        self.expert = expert_cls(**(expert_kwargs or {}))
        self.left, self.right = False, False
        self.action_indices = action_indices

    def action(self, action_dict: dict) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        _update_expert_debug_points(self.expert, self.env)
        if not action_dict["expert_acts"]:
            return action_dict, False


        while True:
            _update_expert_debug_points(self.expert, self.env)
            expert_a, buttons = self.expert.get_action()
            self.left, self.right = tuple(buttons[:2])
            intervened = _expert_should_intervene(self.expert, expert_a, allow_zero_action=True)

            if self.gripper_enabled:
                if panda_gripper_target_q is not None:
                    gripper_action = _panda_q_to_normalized_gripper_action(
                        panda_gripper_target_q
                    )
                    action_dict["panda_gripper_target_q"] = panda_gripper_target_q
                    intervened = True
                elif self.left:  # close gripper
                    gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                    intervened = True
                elif self.right:  # open gripper
                    gripper_action = np.random.uniform(0.9, 1, size=(1,))
                    intervened = True
                else:
                    gripper_action = np.zeros((1,))
                expert_a = np.concatenate((expert_a, gripper_action), axis=0)

            if self.action_indices is not None:
                filtered_expert_a = np.zeros_like(expert_a)
                filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
                expert_a = filtered_expert_a

            if intervened:
                action_dict["action"] = expert_a
                return action_dict, True
            #time.sleep(0.01) #TODO
            time.sleep(0.001)
            # print("wait for an expert action")

    def step(self, action_dict):
        new_action_dict = action_dict.copy()
        new_action_dict, replaced = self.action(new_action_dict)

        obs, rew, done, truncated, info = self.env.step(new_action_dict)
        if replaced:
            info["intervene_action"] = new_action_dict["action"]
        if "panda_gripper_target_q" in new_action_dict:
            info["panda_gripper_target_q"] = float(
                new_action_dict["panda_gripper_target_q"]
            )
            info["normalized_gripper_target"] = float(new_action_dict["action"][-1])
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if hasattr(self.expert, "reset_gripper_alignment_reference"):
            self.expert.reset_gripper_alignment_reference()
        _update_expert_debug_points(self.expert, self.env)
        return obs, info

class SpacemouseInterventionHGFinishAfterStart(SpacemouseInterventionRG):
  def action(self, action_dict: dict) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        while True:
            _update_expert_debug_points(self.expert, self.env)
            expert_a, buttons, panda_gripper_target_q = (
                _get_expert_action_and_gripper_target(self.expert)
            )
            self.left, self.right = tuple(buttons[:2])
            intervened = _expert_should_intervene(
                self.expert,
                expert_a,
                allow_zero_action=action_dict["expert_acts"],
            )

            if self.gripper_enabled:
                if panda_gripper_target_q is not None:
                    gripper_action = _panda_q_to_normalized_gripper_action(
                        panda_gripper_target_q
                    )
                    action_dict["panda_gripper_target_q"] = panda_gripper_target_q
                    intervened = True
                elif self.left:  # close gripper
                    gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                    intervened = True
                elif self.right:  # open gripper
                    gripper_action = np.random.uniform(0.9, 1, size=(1,))
                    intervened = True
                else:
                    gripper_action = np.zeros((1,))
                expert_a = np.concatenate((expert_a, gripper_action), axis=0)

            if self.action_indices is not None:
                filtered_expert_a = np.zeros_like(expert_a)
                filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
                expert_a = filtered_expert_a
            
            # if expert haven't acted yet and expert didn't intervene this time
            # we execute robot policy action
            if not action_dict["expert_acts"] and not intervened:
                return action_dict, False

            if intervened:
                action_dict["action"] = expert_a
                return action_dict, True
            #time.sleep(0.01) #TODO
            time.sleep(0.001)
            # print("wait for an expert action")


class StylusSpacemouseInterventionRG(SpacemouseInterventionRG):
    def __init__(self, env, action_indices=None, expert_kwargs=None):
        from franka_env.spacemouse.spacemouse_expert import StylusSpaceMouseExpert

        super().__init__(
            env,
            action_indices=action_indices,
            expert_cls=StylusSpaceMouseExpert,
            expert_kwargs=expert_kwargs,
        )


class StylusSpacemouseInterventionHGFinishAfterStart(SpacemouseInterventionHGFinishAfterStart):
    def __init__(self, env, action_indices=None, expert_kwargs=None):
        from franka_env.spacemouse.spacemouse_expert import StylusSpaceMouseExpert

        super().__init__(
            env,
            action_indices=action_indices,
            expert_cls=StylusSpaceMouseExpert,
            expert_kwargs=expert_kwargs,
        )


class PseudoGripperSpacemouseInterventionRG(SpacemouseInterventionRG):
    def __init__(self, env, action_indices=None, expert_kwargs=None):
        from franka_env.spacemouse.spacemouse_expert import PseudoGripperSpaceMouseExpert

        super().__init__(
            env,
            action_indices=action_indices,
            expert_cls=PseudoGripperSpaceMouseExpert,
            expert_kwargs=expert_kwargs,
        )


class PseudoGripperSpacemouseInterventionHGFinishAfterStart(SpacemouseInterventionHGFinishAfterStart):
    def __init__(self, env, action_indices=None, expert_kwargs=None):
        from franka_env.spacemouse.spacemouse_expert import PseudoGripperSpaceMouseExpert

        super().__init__(
            env,
            action_indices=action_indices,
            expert_cls=PseudoGripperSpaceMouseExpert,
            expert_kwargs=expert_kwargs,
        )


class RLExpertInterventionRG(gym.ActionWrapper): #TODO: test it
    def __init__(self, env):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

    def action(self, action_dict: dict):
        if action_dict["expert_acts"]:
            return action_dict, True
        return action_dict, False

    def step(self, action_dict):
        action_dict, replaced = self.action(action_dict)

        obs, rew, done, truncated, info = self.env.step(action_dict)
        if replaced:
            info["intervene_action"] = action_dict["action"]
        return obs, rew, done, truncated, info

# based on "external/hil-serl/serl_robot_infra/franka_env/envs/relative_env.py"
class RelativeFrameRG(gym.Wrapper):
    """
    This wrapper transforms the observation and action to be expressed in the end-effector frame.
    Optionally, it can transform the tcp_pose into a relative frame defined as the reset pose.

    This wrapper is expected to be used on top of the base Franka environment, which has the following
    observation space:
    {
        "state": spaces.Dict(
            {
                "tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,)), # xyz + quat
                ......
            }
        ),
        ......
    }, and at least 6 DoF action space with (x, y, z, rx, ry, rz, ...)
    """

    def __init__(self, env: Env, include_relative_pose=True):
        super().__init__(env)
        self.adjoint_matrix = np.zeros((6, 6))

        self.include_relative_pose = include_relative_pose
        if self.include_relative_pose:
            # Homogeneous transformation matrix from reset pose's relative frame to base frame
            self.T_r_o_inv = np.zeros((4, 4))

    def step(self, action_dict: dict):
        # action is assumed to be (x, y, z, rx, ry, rz, gripper)
        # Transform action from end-effector frame to base frame
        transformed_action_dict = action_dict.copy()
        print(transformed_action_dict)
        transformed_action_dict["action"] = self.transform_action(transformed_action_dict["action"])
        obs, reward, done, truncated, info = self.env.step(transformed_action_dict)
        info['original_state_obs'] = copy.deepcopy(obs['state'])
        print(info)

        # this is to convert the spacemouse intervention action
        if "intervene_action" in info:
            info["intervene_action"] = self.transform_action_inv(info["intervene_action"])

        # Update adjoint matrix
        self.adjoint_matrix = construct_adjoint_matrix(obs["state"]["tcp_pose"])

        # Transform observation to spatial frame
        transformed_obs = self.transform_observation(obs)
        return transformed_obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['original_state_obs'] = copy.deepcopy(obs['state'])

        # Update adjoint matrix
        self.adjoint_matrix = construct_adjoint_matrix(obs["state"]["tcp_pose"])
        if self.include_relative_pose:
            # Update transformation matrix from the reset pose's relative frame to base frame
            self.T_r_o_inv = np.linalg.inv(
                construct_homogeneous_matrix(obs["state"]["tcp_pose"])
            )

        # Transform observation to spatial frame
        return self.transform_observation(obs), info

    def transform_observation(self, obs):
        """
        Transform observations from spatial(base) frame into body(end-effector) frame
        using the adjoint matrix
        """
        adjoint_inv = np.linalg.inv(self.adjoint_matrix)
        obs["state"]["tcp_vel"] = adjoint_inv @ obs["state"]["tcp_vel"]

        if self.include_relative_pose:
            T_b_o = construct_homogeneous_matrix(obs["state"]["tcp_pose"])
            T_b_r = self.T_r_o_inv @ T_b_o

            # Reconstruct transformed tcp_pose vector
            p_b_r = T_b_r[:3, 3]
            theta_b_r = R.from_matrix(T_b_r[:3, :3]).as_quat()
            obs["state"]["tcp_pose"] = np.concatenate((p_b_r, theta_b_r))

        return obs

    def transform_action(self, action: np.ndarray):
        """
        Transform action from body(end-effector) frame into into spatial(base) frame
        using the adjoint matrix.
        """
        action = np.array(action)  # in case action is a jax read-only array
        action[:6] = self.adjoint_matrix @ action[:6]
        return action

    def transform_action_inv(self, action: np.ndarray):
        """
        Transform action from spatial(base) frame into body(end-effector) frame
        using the adjoint matrix.
        """
        action = np.array(action)
        action[:6] = np.linalg.inv(self.adjoint_matrix) @ action[:6]
        return action

# based on "external/conrft/examples/experiments/task1_pick_banana/wrapper.py"
# obs["state"][0,0] because keys are sorted in lexicographical order (gripper_pose comes first)
class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        action = copy.deepcopy(action)
        grasp_action = action[..., -1]
        
        grasp_action = np.where(grasp_action > 0.5, 1, np.where(grasp_action < -0.5, -1, 0) )
        action[..., -1] = grasp_action
        
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]

        if (action[-1] < -0.5 and self.last_gripper_pos > 0.7) or (
            action[-1] > 0.5 and self.last_gripper_pos < 0.7
        ):
            info["grasp_penalty"] = self.penalty
        else:
            info["grasp_penalty"] = 0.0

        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info
    
class GripperPenaltyWrapperRG(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def step(self, action_dict):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        action_dict = copy.deepcopy(action_dict)
        grasp_action = action_dict["action"][..., -1]
        
        grasp_action = np.where(grasp_action > 0.5, 1, np.where(grasp_action < -0.5, -1, 0) )
        action_dict["action"][..., -1] = grasp_action
        
        observation, reward, terminated, truncated, info = self.env.step(action_dict)
        if "intervene_action" in info:
            action_dict["action"] = info["intervene_action"]

        if (action_dict["action"][-1] < -0.5 and self.last_gripper_pos > 0.7) or (
            action_dict["action"][-1] > 0.5 and self.last_gripper_pos < 0.7
        ):
            info["grasp_penalty"] = self.penalty
        else:
            info["grasp_penalty"] = 0.0

        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info
