"""Stream selected MuJoCo body poses to the Unity scene over UMQ.

The payload uses the existing ``0x00000001`` scene JSON contract:

    {"body_name": {"pos": [x, y, z], "quat_wxyz": [w, x, y, z]}}

The default selection is the active Unity lift scene's ordered 12-body set:
eight Panda links, three visual gripper bodies, and the lift cube. Static
MuJoCo world bodies are excluded. No tracked-gripper pose is generated or
sent here.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


DEFAULT_ML2_HOST = "192.168.42.129"
DEFAULT_ML2_UMQ_PORT = 50_002
DEFAULT_SCENE_JSON_COMMAND_ID = 0x00000001

# Match the active Unity MujocoParallelGripper manifest and the frozen Section
# V Condition C body contract. Preserve this order in the serialized packet.
DEFAULT_BODY_NAMES = (
    "robot0_link0",
    "robot0_link1",
    "robot0_link2",
    "robot0_link3",
    "robot0_link4",
    "robot0_link5",
    "robot0_link6",
    "robot0_link7",
    "gripper0_right_right_gripper",
    "gripper0_right_leftfinger",
    "gripper0_right_rightfinger",
    "cube_main",
)
DEFAULT_BODY_NAME_PREFIXES: tuple[str, ...] = ()


def _mujoco_env(env: Any) -> Any:
    """Resolve a Robosuite environment from this repo's wrapper stack."""
    current = env
    seen = set()
    for _ in range(64):
        if id(current) in seen:
            break
        seen.add(id(current))
        if hasattr(current, "sim") and hasattr(current.sim, "model") and hasattr(current.sim, "data"):
            return current
        if hasattr(current, "_env"):
            current = current._env
        elif hasattr(current, "env"):
            current = current.env
        else:
            break
    raise TypeError("Could not find a Robosuite environment with sim.model and sim.data.")


def _robosuite_base_env(env: Any) -> Any:
    """Resolve this repository's RobosuiteBaseEnv through outer wrappers."""
    current = env
    seen = set()
    for _ in range(64):
        if id(current) in seen:
            break
        seen.add(id(current))
        if callable(getattr(current, "set_post_physics_callback", None)):
            return current
        if hasattr(current, "_env"):
            current = current._env
        elif hasattr(current, "env"):
            current = current.env
        else:
            break
    raise TypeError("Could not find RobosuiteBaseEnv.set_post_physics_callback in wrapper stack.")


def _body_names(model: Any) -> list[str | None]:
    names = getattr(model, "body_names", None)
    if names is not None:
        result = list(names)
    else:
        count = int(getattr(model, "nbody"))
        id2name = getattr(model, "body_id2name", None)
        if id2name is None:
            raise TypeError("MuJoCo model exposes neither body_names nor body_id2name.")
        result = [id2name(body_id) for body_id in range(count)]

    return [name.decode("utf-8") if isinstance(name, bytes) else name for name in result]


def mujoco_body_pose_snapshot(
    env: Any,
    *,
    body_names: Iterable[str] = DEFAULT_BODY_NAMES,
    body_name_prefixes: Iterable[str] = DEFAULT_BODY_NAME_PREFIXES,
    require_robot: bool = True,
    require_cube: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Return selected MuJoCo world poses in the established Unity JSON format.

    Poses are copied from ``data.body_xpos`` / ``data.body_xquat`` after physics
    has completed. MuJoCo quaternions are scalar-first (w, x, y, z), matching
    the existing scene JSON receiver.
    """
    robosuite_env = _mujoco_env(env)
    model = robosuite_env.sim.model
    data = robosuite_env.sim.data
    ordered_names = tuple(body_names)
    exact_names = set(ordered_names)
    prefixes = tuple(body_name_prefixes)
    names = _body_names(model)
    name_to_id = {name: body_id for body_id, name in enumerate(names) if name}
    missing_names = [name for name in ordered_names if name not in name_to_id]
    if missing_names:
        raise ValueError(
            "MuJoCo model is missing Unity scene bodies: " + ", ".join(missing_names)
        )
    selected_names = list(ordered_names)
    if prefixes:
        selected_names.extend(
            name
            for name in names
            if name and any(name.startswith(prefix) for prefix in prefixes)
            and name not in exact_names
        )
    snapshot: dict[str, dict[str, list[float]]] = {}
    robot_matches = 0
    cube_matches = 0
    for name in selected_names:
        body_id = name_to_id[name]
        is_robot = name.startswith(("robot0_", "gripper0_"))
        is_cube = name in exact_names and "cube" in name.lower()

        pos = np.asarray(data.body_xpos[body_id], dtype=np.float64)
        quat_wxyz = np.asarray(data.body_xquat[body_id], dtype=np.float64)
        if pos.shape != (3,) or quat_wxyz.shape != (4,):
            raise ValueError(f"Unexpected MuJoCo pose shape for body {name!r}.")
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(quat_wxyz)):
            raise ValueError(f"Non-finite MuJoCo pose for body {name!r}.")

        snapshot[name] = {
            "pos": pos.tolist(),
            "quat_wxyz": quat_wxyz.tolist(),
        }
        robot_matches += int(is_robot)
        cube_matches += int(is_cube)

    if require_robot and robot_matches == 0:
        raise ValueError(f"No MuJoCo bodies matched robot prefixes {prefixes!r}.")
    if require_cube and cube_matches == 0:
        raise ValueError(f"No MuJoCo bodies matched lift cube names {sorted(exact_names)!r}.")
    if not snapshot:
        raise ValueError("The MuJoCo body pose selection is empty.")
    return snapshot


class MujocoSceneStreamer:
    """Publish robot/cube body poses with the existing Unity UMQ JSON command.

    ``attach(env)`` registers the publisher on the repository's post-physics
    callback, so each packet reflects the completed MuJoCo step and is sent
    before deferred policy-camera acquisition. ``send(env)`` can also be used
    directly after reset or by a rollout loop that owns its publication timing.

    Pass ``transmitter`` to inject a compatible ``send(dict)`` object, useful
    for local testing. If omitted, the existing ``SceneJsonTransmitter`` is
    created lazily when ``open()`` is called.
    """

    def __init__(
        self,
        host: str = DEFAULT_ML2_HOST,
        port: int = DEFAULT_ML2_UMQ_PORT,
        *,
        wait_for_response: bool = False,
        every_n_steps: int = 1,
        body_names: Iterable[str] = DEFAULT_BODY_NAMES,
        body_name_prefixes: Iterable[str] = DEFAULT_BODY_NAME_PREFIXES,
        require_robot: bool = True,
        require_cube: bool = True,
        command_id: int = DEFAULT_SCENE_JSON_COMMAND_ID,
        transmitter: Any = None,
    ):
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be at least 1.")
        self.host = host
        self.port = int(port)
        self.wait_for_response = bool(wait_for_response)
        self.every_n_steps = int(every_n_steps)
        self.body_names = tuple(body_names)
        self.body_name_prefixes = tuple(body_name_prefixes)
        self.require_robot = bool(require_robot)
        self.require_cube = bool(require_cube)
        self.command_id = int(command_id)
        self.transmitter = transmitter
        self.step_count = 0
        self._base_env = None

    def open(self) -> "MujocoSceneStreamer":
        if self.transmitter is None:
            # Reuse the repository's UMQ connection and scene JSON contract.
            from test_scene_transmission import SceneJsonTransmitter

            self.transmitter = SceneJsonTransmitter(
                host=self.host,
                port=self.port,
                command_id=self.command_id,
                wait_for_response=self.wait_for_response,
            )
        open_method = getattr(self.transmitter, "open", None)
        if callable(open_method):
            open_method()
        return self

    def snapshot(self, env: Any) -> dict[str, dict[str, list[float]]]:
        return mujoco_body_pose_snapshot(
            env,
            body_names=self.body_names,
            body_name_prefixes=self.body_name_prefixes,
            require_robot=self.require_robot,
            require_cube=self.require_cube,
        )

    def send(self, env: Any) -> Any:
        if self.transmitter is None:
            self.open()
        return self.transmitter.send(self.snapshot(env))

    def attach(self, env: Any) -> "MujocoSceneStreamer":
        """Send selected poses automatically after each configured physics step."""
        if self._base_env is not None:
            raise RuntimeError("This scene streamer is already attached to an environment.")
        base_env = _robosuite_base_env(env)
        if getattr(base_env, "post_physics_callback", None) is not None:
            raise RuntimeError(
                "RobosuiteBaseEnv already has a post-physics callback; refusing to replace it."
            )
        self.open()
        self._base_env = base_env
        self._base_env.set_post_physics_callback(self._post_physics_callback)
        return self

    def _post_physics_callback(self, robosuite_env: Any) -> None:
        self.step_count += 1
        if self.step_count % self.every_n_steps:
            return
        self.transmitter.send(self.snapshot(robosuite_env))

    def detach(self) -> None:
        if self._base_env is not None:
            self._base_env.set_post_physics_callback(None)
            self._base_env = None

    def close(self) -> None:
        self.detach()
        close_method = getattr(self.transmitter, "close", None)
        if callable(close_method):
            close_method()

    def __enter__(self) -> "MujocoSceneStreamer":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
