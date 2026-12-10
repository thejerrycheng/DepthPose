"""simulator-independent reconstruction of recorded controller targets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "humanego_commanded_tcp_v1"
ACTION_SCHEMA = "cartesian_delta_xyz_rotvec_plus_absolute_gripper_v1"


def validate_contract(contract):
    if not isinstance(contract, dict) or contract.get("schema") != SCHEMA:
        raise ValueError(f"Command reconstruction requires schema {SCHEMA}")
    for name, size in (("action_scale", 3), ("action_low", 7), ("action_high", 7),
                       ("pose_low", 6), ("pose_high", 6)):
        value = np.asarray(contract.get(name), dtype=float)
        if value.shape != (size,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid command contract {name}")

    for prefix in ("action", "pose"):
        if np.any(np.asarray(contract[prefix + "_low"]) >= contract[prefix + "_high"]):
            raise ValueError(f"Invalid command contract {prefix} bounds")

    if np.any(np.asarray(contract["action_scale"]) <= 0):
        raise ValueError("Command action scales must be positive")
    matrix = np.asarray(contract.get("world_to_base"), dtype=float)

    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3))
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("world_to_base must be a finite rigid transform")
    hz = contract.get("control_frequency_hz")

    if isinstance(hz, bool) or not isinstance(hz, int) or hz < 1:
        raise ValueError("Contract control_frequency_hz must be a positive integer")
    kp = contract.get("collection_controller_kp")
    
    if kp is None or not np.isfinite(kp) or kp <= 0:
        raise ValueError("Contract requires a positive collection_controller_kp")


def load_contract(path):
    contract = json.loads(Path(path).read_text())
    validate_contract(contract)
    return contract


def contract_sha256(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def recorded_base_action(transition, world_to_base):
    """Undo collection's inverse adjoint using recorded pre-step TCP, not live TCP."""
    from sim.humanego_lift.dataset import pose_to_matrix

    pre = np.asarray(world_to_base) @ pose_to_matrix(transition["humanego_observation"]["tcp_pose_world"])
    rotation, p = pre[:3, :3], pre[:3, 3]
    skew = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
    adjoint = np.zeros((6, 6))
    adjoint[:3, :3] = rotation
    adjoint[3:, 3:] = rotation
    adjoint[3:, :3] = skew @ rotation
    action = np.asarray(transition["actions"], dtype=np.float64).copy()
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite 7D recorded action")
    action[:6] = adjoint @ action[:6]
    return action


def reconstruct_pose(transition, world_to_base, action_scale, action_low, action_high, clip_pose):
    """Shared numerical kernel used by training and the live replay diagnostic."""
    from sim.humanego_lift.dataset import pose_to_matrix

    action = np.clip(recorded_base_action(transition, world_to_base).astype(np.float32),
                     np.asarray(action_low, dtype=np.float32), np.asarray(action_high, dtype=np.float32))
    pre = np.asarray(world_to_base) @ pose_to_matrix(transition["humanego_observation"]["tcp_pose_world"])
    position = pre[:3, 3] + action[:3] * action_scale[0]
    rotation = Rotation.from_euler("xyz", action[3:6] * action_scale[1]) * Rotation.from_matrix(pre[:3, :3])
    target_base = clip_pose(np.r_[position, rotation.as_quat()])
    target_world = np.linalg.inv(world_to_base) @ pose_to_matrix(target_base)
    return np.r_[target_world[:3, 3], Rotation.from_matrix(target_world[:3, :3]).as_quat()]


def commanded_pose(transition, contract):
    """Contract must have been validated once before converting an episode."""
    if transition.get("action_schema") != ACTION_SCHEMA:
        raise ValueError("Unexpected action schema for commanded TCP reconstruction")
    low, high = np.asarray(contract["pose_low"]), np.asarray(contract["pose_high"])

    def clip_pose(pose):
        pose[:3] = np.clip(pose[:3], low[:3], high[:3])
        angles = Rotation.from_quat(pose[3:]).as_euler("xyz")
        angles[0] = np.sign(angles[0]) * np.clip(abs(angles[0]), low[3], high[3])
        angles[1:] = np.clip(angles[1:], low[4:], high[4:])
        pose[3:] = Rotation.from_euler("xyz", angles).as_quat()
        return pose

    return reconstruct_pose(transition, np.asarray(contract["world_to_base"]),
                            np.asarray(contract["action_scale"]), contract["action_low"],
                            contract["action_high"], clip_pose)


def check_demo_contract(paths, contract):
    """Reject recorded metadata contradictions; legacy missing fields use explicit contract."""
    validate_contract(contract)
    for path in paths:
        sidecar = Path(path).with_suffix(".metadata.json")
        if not sidecar.exists():
            raise ValueError(f"Commanded training requires demo sidecar: {sidecar}")
        metadata = json.loads(sidecar.read_text())

        if metadata.get("action_schema") != ACTION_SCHEMA:
            raise ValueError(f"Action schema mismatch in {sidecar}")

        if metadata.get("control_frequency_hz") != contract["control_frequency_hz"]:
            raise ValueError(f"Control frequency mismatch in {sidecar}")

        setup = next((value for key, value in metadata.items() if key.endswith("_umi_setup")), {})
        scale = setup.get("action_scale", metadata.get("action_scale"))

        if scale is None and contract.get("action_scale_unrecorded_in_demos") is True:
            pass  # older recordings (Lift): the contract states the scale, verified by replay

        elif scale is None or np.asarray(scale).shape != (3,) or not np.allclose(scale, contract["action_scale"]):
            raise ValueError(f"Action scale missing or mismatched in {sidecar}")
        base = setup.get("registration", {}).get("task_reset_robot_base_pose_mujoco")
        
        if base is not None and not np.allclose(np.asarray(base), np.linalg.inv(contract["world_to_base"]), atol=1e-6):
            raise ValueError(f"Robot base transform mismatch in {sidecar}")


def check_rollout_matches_contract(env, config) -> None:
    """A commanded-target policy only makes sense in an env that turns targets into motion the
    way the collection env did: same base pose, action limits, safety box, rate and gains."""
    contract = config.command_contract
    for key, actual in (
        ("world_to_base", env.get_world_to_base_transformation_matrix()),
        ("action_scale", env.config.ACTION_SCALE),
        ("action_low", env.action_space.low), ("action_high", env.action_space.high),
        ("pose_low", env.config.ABS_POSE_LIMIT_LOW), ("pose_high", env.config.ABS_POSE_LIMIT_HIGH),
    ):
        if not np.allclose(actual, contract[key], atol=1e-6, rtol=0):
            raise ValueError(f"Rollout environment differs from command contract: {key}")

    if config.control_frequency_hz != contract["control_frequency_hz"]:
        raise ValueError("Rollout control frequency differs from command contract")

    if not np.allclose(env._env.robots[0].part_controllers["right"].kp, contract["collection_controller_kp"]):
        raise ValueError("Controller kp differs from commanded-target collection contract")

    print(f"Commanded TCP targets; controller kp={contract['collection_controller_kp']}.")
