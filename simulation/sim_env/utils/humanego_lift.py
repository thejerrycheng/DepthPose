"""Privileged Lift-task observations shared by demo collection and policy rollouts.

The human-ego policy uses world-frame MuJoCo state as a stand-in for the
off-the-shelf hand/object perception models used by HumanEgo. Quaternions in
this serialized interface are scalar-last (x, y, z, w); Unity's scene JSON
stream remains scalar-first and is handled by its own utility.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from sim_env.gripper_action import PANDA_GRIPPER_MAX_FINGER_Q_M


STATIC_CAMERA_KEY = "humanego_static"
STATIC_CAMERA_NAME = "agentview"
TCP_SITE_NAME = "gripper0_right_grip_site"


def _robosuite_base_env(env: Any) -> Any:
    """Find this repository's RobosuiteBaseEnv through its Gym wrappers."""
    current = env
    seen: set[int] = set()
    for _ in range(64):
        if id(current) in seen:
            break
        seen.add(id(current))
        if hasattr(current, "_env") and hasattr(current._env, "sim"):
            return current
        if hasattr(current, "env"):
            current = current.env
        elif hasattr(current, "_env"):
            current = current._env
        else:
            break
    raise TypeError("Could not locate RobosuiteBaseEnv and its MuJoCo simulation.")


def _lift_cube_body_id(robosuite_env: Any) -> int:
    cube_id = getattr(robosuite_env, "cube_body_id", None)
    if cube_id is not None:
        return int(cube_id)

    task_env = getattr(robosuite_env, "_env", None)
    cube_id = getattr(task_env, "cube_body_id", None)
    if cube_id is not None:
        return int(cube_id)

    cube = getattr(task_env, "cube", None)
    root_body = getattr(cube, "root_body", None)
    if root_body:
        return int(task_env.sim.model.body_name2id(root_body))

    for body_name in ("cube_main", "cubeA_main"):
        try:
            return int(task_env.sim.model.body_name2id(body_name))
        except Exception:
            pass
    raise RuntimeError("Could not find the Lift cube body in the MuJoCo model.")


def _camera_parameters(base_env: Any) -> dict[str, Any]:
    config = base_env.config
    camera_name = config.CAMERA_NAME_MAP.get(STATIC_CAMERA_KEY, STATIC_CAMERA_NAME)
    try:
        camera_id = base_env._env.sim.model.camera_name2id(camera_name)
    except Exception as exc:
        raise RuntimeError(
            f"Static HumanEgo camera {camera_name!r} is missing from the MuJoCo model."
        ) from exc

    model = base_env._env.sim.model
    data = base_env._env.sim.data
    if int(model.cam_bodyid[camera_id]) != 0:
        raise RuntimeError(
            f"HumanEgo image camera {camera_name!r} is attached to a moving body; "
            "the HumanEgo RGB camera must be static in the world."
        )

    image_height, image_width = config.CAMERA_SIZE_MAP[STATIC_CAMERA_KEY]
    fovy_deg = float(model.cam_fovy[camera_id])
    cam_xpos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    cam_xmat = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    fy = 0.5 * image_height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    fx = fy
    cx = (image_width - 1.0) / 2.0
    cy = (image_height - 1.0) / 2.0
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = cam_xmat
    camera_to_world[:3, 3] = cam_xpos

    return {
        "camera_key": STATIC_CAMERA_KEY,
        "camera_name": camera_name,
        "frame": "mujoco_world",
        "image_width": int(image_width),
        "image_height": int(image_height),
        "fovy_deg": fovy_deg,
        "intrinsics": {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)},
        "camera_to_world": camera_to_world.tolist(),
        "camera_axes": "MuJoCo camera local +X right, +Y up, -Z forward",
        "rgb_color_space": "RGB",
    }


def _project_point(point_world: np.ndarray, camera: dict[str, Any]) -> tuple[list[float], bool]:
    intrinsics = camera["intrinsics"]
    camera_to_world = np.asarray(camera["camera_to_world"], dtype=np.float64)
    p_camera = camera_to_world[:3, :3].T @ (
        np.asarray(point_world, dtype=np.float64) - camera_to_world[:3, 3]
    )
    depth = -float(p_camera[2])
    if depth <= 1e-8:
        return [0.0, 0.0], False
    u = intrinsics["fx"] * float(p_camera[0]) / depth + intrinsics["cx"]
    v = intrinsics["cy"] - intrinsics["fy"] * float(p_camera[1]) / depth
    width = camera["image_width"]
    height = camera["image_height"]
    valid = 0.0 <= u < width and 0.0 <= v < height
    return [float(u / max(width - 1, 1)), float(v / max(height - 1, 1))], bool(valid)


def get_static_camera_metadata(env: Any) -> dict[str, Any]:
    """Return the fixed agentview camera calibration for demo metadata."""
    return _camera_parameters(_robosuite_base_env(env))


def get_privileged_state(env: Any) -> dict[str, Any]:
    """Capture the lift hand/cube state and its static-camera projections.

    Args:
        env: a RobosuiteBaseEnv or any wrapper around one.

    Returns:
        A pickle/JSON-friendly dictionary. TCP and cube poses are world-frame
        ``[x, y, z, qx, qy, qz, qw]``. ``gripper_open_fraction`` is 0 closed to
        1 fully open, while ``grasp`` follows HumanEgo's convention (0 open,
        1 closed). Camera UVs are normalized to [0, 1] and validity indicates
        whether the projected point lies in the image.
    """
    base_env = _robosuite_base_env(env)
    sim = base_env._env.sim
    model, data = sim.model, sim.data

    tcp_site_id = model.site_name2id(TCP_SITE_NAME)
    tcp_position = np.asarray(data.site_xpos[tcp_site_id], dtype=np.float64).copy()
    tcp_rotation = np.asarray(data.site_xmat[tcp_site_id], dtype=np.float64).reshape(3, 3).copy()
    tcp_quaternion = Rotation.from_matrix(tcp_rotation).as_quat()
    tcp_pose = np.concatenate([tcp_position, tcp_quaternion])

    cube_body_id = _lift_cube_body_id(base_env)
    cube_position = np.asarray(data.body_xpos[cube_body_id], dtype=np.float64).copy()
    cube_quaternion_wxyz = np.asarray(data.body_xquat[cube_body_id], dtype=np.float64).copy()
    cube_quaternion_xyzw = cube_quaternion_wxyz[[1, 2, 3, 0]]
    cube_pose = np.concatenate([cube_position, cube_quaternion_xyzw])

    finger_q = base_env.get_panda_gripper_symmetric_q()
    if finger_q is None or not np.isfinite(finger_q):
        gripper_open_fraction = float(np.clip(base_env.gripper_position_normalized, 0.0, 1.0))
    else:
        max_q = float(PANDA_GRIPPER_MAX_FINGER_Q_M)
        gripper_open_fraction = float(np.clip(finger_q / max_q, 0.0, 1.0))

    camera = _camera_parameters(base_env)
    hand_uv, hand_valid = _project_point(tcp_position, camera)
    cube_uv, cube_valid = _project_point(cube_position, camera)
    return {
        "tcp_pose_world": tcp_pose.astype(np.float32).tolist(),
        "cube_pose_world": cube_pose.astype(np.float32).tolist(),
        "gripper_open_fraction": gripper_open_fraction,
        "grasp": float(1.0 - gripper_open_fraction),
        "camera_uv": {"hand": hand_uv, "cube": cube_uv},
        "camera_uv_valid": {"hand": hand_valid, "cube": cube_valid},
    }
