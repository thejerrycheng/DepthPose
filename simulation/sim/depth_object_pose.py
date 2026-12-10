"""Depth-camera object poses for NutAssembly, replacing the simulator's privileged poses."""

from __future__ import annotations

import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation
from sim_env.gripper_action import PANDA_GRIPPER_MAX_FINGER_Q_M
from sim_env.envs.robosuite_base_env import PANDA_GRIPPER_FINGER_JOINT1, PANDA_GRIPPER_FINGER_JOINT2
from sim_env.utils.humanego_lift import TCP_SITE_NAME

ESTIMATOR_VERSION = "depth_centroid_pca_once_latch_v3"
NUT_TRACKING_MODES = ("latch", "depth")
NUT_HANDLE_AXIS_LOCAL = np.array([1.0, 0.0, 0.0])
ANCHOR_SHAPES = ("square_nut", "elongated", "box")
LATCH_SIGNALS = ("command", "opening")


def _subtree(model, root: int) -> set[int]:
    bodies = {root}
    for body in range(model.nbody):  # parents always precede children in MuJoCo
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


def _pose(position, rotation_matrix) -> np.ndarray:
    return np.concatenate([position, Rotation.from_matrix(rotation_matrix).as_quat()])


def _matrix(pose) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    out[:3, 3] = pose[:3]
    return out

def normalize_settings(settings: dict | None) -> dict | None:
    """Fill fields added after settings were first recorded with their (NutAssembly) defaults:
    the latch rule, the square-nut orientation rule and a segmented second object."""
    if settings is None:
        return None
    return {**settings, "nut_tracking": settings.get("nut_tracking", "latch"),
            "anchor_shape": settings.get("anchor_shape", "square_nut"),
            "other_object": settings.get("other_object", "segmented"),
            "min_component_px": settings.get("min_component_px", 0),
            "latch_signal": settings.get("latch_signal", "opening")}


def rotation_from_points(points: np.ndarray, shape: str) -> np.ndarray:
    """Anchor-object frame from its point cloud.
    square_nut - PCA: x along the handle (the longer side); see nut_rotation_from_points.
    box        - objects resting upright (Lift cube, PickPlace bread: near-square footprints):
                 z = world up, x = the side of the minimum-area rectangle around the top-down
                 footprint that is closest to world +x (yaw defined up to the 90-deg symmetry).
    elongated  - z = world up, x = the long side of that rectangle, signed toward world +x."""
    if shape == "square_nut":
        return nut_rotation_from_points(points)

    if shape not in ANCHOR_SHAPES:
        raise ValueError(f"anchor shape must be one of {ANCHOR_SHAPES}")

    xy = points[:, :2] - points[:, :2].mean(axis=0)
    (_, _), (width, height), angle = cv2.minAreaRect((xy * 1000.0).astype(np.float32))  # mm: float32 precision
    side = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])  # direction of the "width" side
    other_side = np.array([-side[1], side[0]])

    if shape == "box":
        candidates = [side, -side, other_side, -other_side]

    else:
        long_side = side if width >= height else other_side
        candidates = [long_side, -long_side]

    x2 = max(candidates, key=lambda axis: axis[0])
    x_axis = np.array([x2[0], x2[1], 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])

    return np.stack([x_axis, np.cross(z_axis, x_axis), z_axis], axis=1)


def nut_rotation_from_points(points: np.ndarray) -> np.ndarray:
    """Nut frame from PCA: x = handle direction (long axis, signed toward the longer
    extent), z = plane normal pointing up, y = z cross x."""
    centered = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centered.T))
    normal, major = vectors[:, 0], vectors[:, 2]

    if normal[2] < 0:
        normal = -normal
    major = major - normal * (major @ normal)
    major /= np.linalg.norm(major)
    along = centered @ major

    if np.percentile(along, 98) < -np.percentile(along, 2):
        major = -major
    y_axis = np.cross(normal, major)
    rotation = np.stack([major, y_axis, normal], axis=1)

    return rotation @ np.linalg.inv(_handle_frame())


def _handle_frame() -> np.ndarray:
    x = NUT_HANDLE_AXIS_LOCAL / np.linalg.norm(NUT_HANDLE_AXIS_LOCAL)
    z = np.array([0.0, 0.0, 1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


class DepthObjectPoseEstimator:
    """``nut_body`` is the anchor object (the one grasped and carried: nut, bread, cube) and
    ``peg_body`` the optional second object (``None``: not estimated, e.g. Lift has none and
    PickPlace's target is a fixed bin location). Names are kept from the NutAssembly origin."""

    def __init__(self, model, data, *, nut_body: int, peg_body: int | None, camera: str = "agentview",
                 width: int = 640, height: int = 480, min_pixels: int = 50,
                 latch_grasp_threshold: float = 0.5, latch_max_distance_m: float = 0.10,
                 nut_tracking: str = "latch", anchor_shape: str = "square_nut", min_component_px: int = 0,
                 latch_signal: str = "opening"):

        self._mujoco = mujoco
        self.model, self.data = model, data
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if self.camera_id < 0:
            raise ValueError(f"Unknown camera {camera!r}")
        self.camera, self.width, self.height = camera, width, height
        self.min_pixels = min_pixels
        self.latch_grasp_threshold = latch_grasp_threshold
        self.latch_max_distance_m = latch_max_distance_m
        if nut_tracking not in NUT_TRACKING_MODES:
            raise ValueError(f"nut_tracking must be one of {NUT_TRACKING_MODES}")
        self.nut_tracking = nut_tracking
        if anchor_shape not in ANCHOR_SHAPES:
            raise ValueError(f"anchor_shape must be one of {ANCHOR_SHAPES}")
        self.anchor_shape = anchor_shape
        self.min_component_px = int(min_component_px)
        if latch_signal not in LATCH_SIGNALS:
            raise ValueError(f"latch_signal must be one of {LATCH_SIGNALS}")
        self.latch_signal = latch_signal
        self.renderer = mujoco.Renderer(model, height, width)
        self._nut_bodies = np.asarray(sorted(_subtree(model, nut_body)))
        self._peg_bodies = None if peg_body is None else np.asarray(sorted(_subtree(model, peg_body)))
        self.reset_state()

    def settings(self) -> dict:
        return {"estimator": ESTIMATOR_VERSION, "camera": self.camera, "width": self.width,
                "height": self.height, "min_pixels": self.min_pixels,
                "latch_grasp_threshold": self.latch_grasp_threshold,
                "latch_max_distance_m": self.latch_max_distance_m, "nut_tracking": self.nut_tracking,
                "anchor_shape": self.anchor_shape,
                "other_object": "none" if self._peg_bodies is None else "segmented",
                "min_component_px": self.min_component_px, "latch_signal": self.latch_signal}

    def _mask(self, body, bodies) -> np.ndarray:
        mask = np.isin(body, bodies)
        if self.min_component_px <= 0:
            return mask

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros(count, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= self.min_component_px
        return keep[labels]

    def _objects(self):
        """(name, body ids) of the objects to estimate: the second object (if any) first."""
        return ([] if self._peg_bodies is None else [("peg", self._peg_bodies)]) + [("nut", self._nut_bodies)]

    def _rotation(self, name: str, points: np.ndarray) -> np.ndarray:
        return np.eye(3) if name == "peg" else rotation_from_points(points, self.anchor_shape)

    def reset_state(self) -> None:
        self.nut_pose = None
        self.peg_pose = None
        self._latch_offset = None  # TCP-to-nut transform while grasped
        self.nut_visible = False  # depth mode: whether this step's nut pose came from depth
        self._closing = False  # command latching: the gripper is currently commanded closed
        self._has_released = False  # command latching: opened at least once (demos may start closed)

    def close(self) -> None:
        self.renderer.close()

    # ---------------- Rendering ----------------
    def _render(self):
        mujoco = self._mujoco
        self.renderer.update_scene(self.data, camera=self.camera_id)
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        body = np.full(ids.shape, -1)
        is_geom = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
        body[is_geom] = self.model.geom_bodyid[ids[is_geom]]
        return depth, body

    def _points(self, depth, body, bodies) -> np.ndarray:
        rows, cols = np.nonzero(self._mask(body, bodies))
        return self._backproject(rows, cols, depth[rows, cols])

    def _backproject(self, rows, cols, d) -> np.ndarray:
        """Pixels (row, col) with depth d (m) from this estimator's camera -> world points."""
        focal = 0.5 * self.height / np.tan(np.deg2rad(self.model.cam_fovy[self.camera_id]) / 2)
        camera_points = np.stack([
            (cols + 0.5 - self.width / 2) * d / focal,
            -(rows + 0.5 - self.height / 2) * d / focal,
            -d,
        ], axis=1)
        rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        return self.data.cam_xpos[self.camera_id] + camera_points @ rotation.T

    # ---------------- Estimation ----------------
    def _initial_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """(nut_pose, peg_pose) at episode start from one depth frame."""
        depth, body = self._render()
        poses = {}
        for name, bodies in self._objects():
            points = self._points(depth, body, bodies)

            if len(points) < self.min_pixels:
                raise RuntimeError(f"{name} not visible from camera {self.camera!r} at episode start")
            poses[name] = _pose(points.mean(axis=0), self._rotation(name, points))

        return poses["nut"], poses.get("peg")

    def update(self, tcp_pose_world, grasp: float, gripper_command: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (nut_pose, peg_pose) world [x, y, z, qx, qy, qz, qw] for the current scene.
        ``grasp`` is the measured finger closure; ``gripper_command`` the latest gripper command
        (negative = close; None = none sent yet), used when ``latch_signal`` is "command"."""
        tcp = _matrix(np.asarray(tcp_pose_world, dtype=np.float64))
        first = self.nut_pose is None
        tracking = self.nut_tracking == "depth"
        self.nut_visible = False

        if first:  # the peg is estimated once; the nut once unless tracked
            self.nut_pose, self.peg_pose = self._initial_poses()
            self.nut_visible = True

        elif tracking:
            depth, body = self._render()
            points = self._points(depth, body, self._nut_bodies)

            if len(points) >= self.min_pixels:  # new position, orientation kept
                self.nut_visible = True
                self.nut_pose[:3] = points.mean(axis=0)
        tracked = tracking and self.nut_visible

        if self.latch_signal == "command":
            closing = gripper_command is not None and float(gripper_command) < 0.0

            if not closing:
                self._has_released = True
                self._closing = False
                self._latch_offset = None  # released (or never grasped): hold the last pose

            elif not self._closing:
                self._closing = True
                near = np.linalg.norm(self.nut_pose[:3] - tcp[:3, 3]) <= self.latch_max_distance_m
                if self._has_released and near:
                    self._latch_offset = np.linalg.inv(tcp) @ _matrix(self.nut_pose)

        else:
            grasped = float(grasp) > self.latch_grasp_threshold

            if not grasped:
                self._latch_offset = None  # released (or never grasped): hold the last pose

            elif self._latch_offset is None and \
                    np.linalg.norm(self.nut_pose[:3] - tcp[:3, 3]) <= self.latch_max_distance_m:
                self._latch_offset = np.linalg.inv(tcp) @ _matrix(self.nut_pose)

        if self._latch_offset is not None:
            latched = tcp @ self._latch_offset
            position = self.nut_pose[:3] if tracked else latched[:3, 3]
            self.nut_pose = _pose(position, latched[:3, :3])

            if tracked:  
                self._latch_offset = np.linalg.inv(tcp) @ _matrix(self.nut_pose)

        return self.nut_pose.copy(), None if self.peg_pose is None else self.peg_pose.copy()


# ---------------- Rebuilding recorded scenes (demo preprocessing) ----------------
def anchor_joint_and_key(robosuite_env) -> tuple[str, str]:
    """(free joint of the grasped object, its pose key in a recorded state) for the task."""
    if hasattr(robosuite_env, "nuts"):  # NutAssembly
        return robosuite_env.nuts[robosuite_env.nut_id].joints[0], "anchor_pose_world"
    if hasattr(robosuite_env, "cube"):  # Lift
        return robosuite_env.cube.joints[0], "cube_pose_world"
    if hasattr(robosuite_env, "cubeA") and hasattr(robosuite_env, "cubeB"):  # Stack: cube A is moved
        return robosuite_env.cubeA.joints[0], "anchor_pose_world"
    if hasattr(robosuite_env, "objects") and hasattr(robosuite_env, "object_id"):  # PickPlace (single object)
        return robosuite_env.objects[robosuite_env.object_id].joints[0], "anchor_pose_world"
    raise ValueError(f"No grasped-object convention for {type(robosuite_env).__name__}")


def other_joint_and_key(robosuite_env) -> tuple[str, str] | None:
    if hasattr(robosuite_env, "cubeA") and hasattr(robosuite_env, "cubeB"):  # Stack: cube B is loose
        return robosuite_env.cubeB.joints[0], "other_pose_world"
    return None


def set_scene_from_state(env, state: dict) -> float:
    """Pose the arm, fingers, grasped object (and a loose second object) from a recorded ``humanego_observation``
    and run forward kinematics. Returns the TCP position error (m) vs the recorded TCP pose,
    a check that the scene was rebuilt correctly."""
    robosuite_env = env._env
    model, data = robosuite_env.sim.model._model, robosuite_env.sim.data._data
    robot = robosuite_env.robots[0]
    data.qpos[robot._ref_joint_pos_indexes] = np.asarray(state["robot_joint_qpos"], dtype=np.float64)
    finger_q = float(state["gripper_open_fraction"]) * PANDA_GRIPPER_MAX_FINGER_Q_M

    for name, sign in ((PANDA_GRIPPER_FINGER_JOINT1, 1.0), (PANDA_GRIPPER_FINGER_JOINT2, -1.0)):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = sign * finger_q
    loose_objects = [anchor_joint_and_key(robosuite_env), other_joint_and_key(robosuite_env)]

    for joint_name, pose_key in [item for item in loose_objects if item is not None]:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        pose = np.asarray(state[pose_key], dtype=np.float64)
        address = model.jnt_qposadr[joint]
        data.qpos[address:address + 7] = np.concatenate([pose[:3], pose[[6, 3, 4, 5]]])  # wxyz

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE_NAME)
    return float(np.linalg.norm(data.site_xpos[site] - np.asarray(state["tcp_pose_world"][:3])))
