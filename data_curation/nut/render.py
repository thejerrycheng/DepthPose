"""Camera-matched rendering for the nut batch: the Franka, the nut, and the peg as an occluder.

NutFranka is data_curation.stack.robot.Franka (IK, clearance, camera, robot mask) with the two cube bodies replaced by the nut
(mocap, five boxes) and the peg (mocap, two boxes). Class map: 0 none, 1 robot, 2 nut, 3 peg.

compose() is THE image function of this task, shared by the curation (data_curation.nut.composite) and the simulated twin
(real2sim.rollout_nut), so that the policy sees the same kind of image in both:
  - start from the clean background of the fixed camera (the real peg is part of it);
  - nut pixels: the MuJoCo shading of a white nut mapped to the real nut's colours by a per-channel affine map fitted
    to the nut at rest in the recordings (NutAppearance);
  - peg pixels stay background (the real peg), so the peg correctly hides the nut and the robot behind it;
  - robot pixels: alpha-composited render (2 x 2 coverage).
"""
from __future__ import annotations

import json

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from data_curation import config as C
from data_curation.nut import geometry as G
from data_curation.stack import common as S
from data_curation.stack import robot as R

W, H = C.RGB_SIZE


class NutFranka(R.Franka):
    def __init__(self, render=True, _py_sign=None, K=None, **_):
        self.geo, self.peg, self.oj = G.load()
        sc = S.load_scene()
        self.T_world_base = R.load_base()
        self.T_base_world = np.linalg.inv(self.T_world_base)
        T_base_cam = self.T_base_world @ sc["T_world_rgb"]
        spec = mujoco.MjSpec.from_file(str(R.PANDA_XML))
        Rmj = T_base_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        K = C.K_RGB if K is None else np.asarray(K, float)
        self.K = K
        spec.worldbody.add_camera(name="ml2", pos=T_base_cam[:3, 3], quat=Rot.from_matrix(Rmj).as_quat()[[3, 0, 1, 2]],
                                  resolution=[W, H], focal_pixel=[K[0, 0], K[1, 1]],
                                  principal_pixel=[W / 2 - K[0, 2], (_py_sign or 1) * (H / 2 - K[1, 2])], sensor_size=[1e-3 * W, 1e-3 * H])
        nb = spec.worldbody.add_body(name="nut", mocap=True, pos=[0, 0, -5])
        for c, h in self.geo.boxes():
            nb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h.tolist(), pos=c.tolist(), rgba=[0.92, 0.92, 0.92, 1], contype=0, conaffinity=0)
        pb = spec.worldbody.add_body(name="peg", mocap=True, pos=[0, 0, -5])
        for c, h in self.peg.boxes():
            pb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h.tolist(), pos=c.tolist(), rgba=[0.95, 0.5, 0.1, 1], contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[0.4, 0.0, 1.5], dir=[0, 0, -1], diffuse=[0.55, 0.55, 0.55], specular=[0.1, 0.1, 0.1])
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.hand = m.body("hand").id
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.dadr = np.array([m.jnt_dofadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.fadr = np.array([m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)])
        self.lim = np.array([m.jnt_range[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.mocap = {nm: m.body_mocapid[m.body(nm).id] for nm in ("nut", "peg")}
        self.cube_mocap = {"yellow": self.mocap["nut"], "blue": self.mocap["peg"]}       # names used by the parent's methods
        robot_bodies = {m.body(n).id for n in ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"]}
        self.geom_class = np.zeros(m.ngeom + 1, np.uint8)
        for gi in range(m.ngeom):
            b = m.geom_bodyid[gi]
            self.geom_class[gi] = 1 if b in robot_bodies else 2 if b == m.body("nut").id else 3 if b == m.body("peg").id else 0
        self.renderer = mujoco.Renderer(m, H, W) if render else None
        self.T_world_peg = np.array(self.oj["T_world_peg"])
        if render and _py_sign is None:            # principal-point sign check (see data_curation.stack.robot.Franka)
            p_cam = np.array([0.05, 0.04, 0.55])
            Tw = np.eye(4); Tw[:3, 3] = sc["T_world_rgb"][:3, 3] + sc["T_world_rgb"][:3, :3] @ p_cam
            _, cls = self.render(np.zeros(7), 0.08, Tw, None, robot=False)
            ys = np.where(cls == 2)[0]
            v_true = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
            if len(ys) and abs(ys.mean() - v_true) > 3.0:
                self.renderer.close()
                self.__init__(render, _py_sign=-1, K=K)


class NutAppearance:
    """Per-channel affine map rendered -> real colour of the nut (fitted on the nut at rest, data_curation.nut.composite --fit)."""

    def __init__(self, path=None):
        p = path or (S.SCENE_DIR / "nut_appearance.json")
        self.M = np.array(json.loads(p.read_text())["M"]) if p.exists() else np.c_[np.eye(3), np.zeros(3)]

    def __call__(self, rgb):
        x = rgb.reshape(-1, 3).astype(np.float32)
        y = x @ self.M[:, :3].T + self.M[:, 3]
        return np.clip(y, 0, 255).reshape(rgb.shape).astype(np.uint8)


def render_classes(ren, q, width, T_world_nut):
    rgb, cls = ren.render(q, width, T_world_nut, ren.T_world_peg)
    small = cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)
    cov = {c: cv2.resize((cls == c).astype(np.float32), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)[..., None] for c in (1, 2)}
    return small, cov


def compose(ren, bg, q, width, T_world_nut, app: NutAppearance, base=None):
    """Policy-view frame (640 x 360 RGB) of the robot at (q, width) and the nut at T_world_nut over the clean background."""
    small, cov = render_classes(ren, q, width, T_world_nut)
    out = (bg if base is None else base).astype(np.float32)
    nut = app(small).astype(np.float32)
    out = nut * cov[2] + out * (1 - cov[2])
    out = small.astype(np.float32) * cov[1] + out * (1 - cov[1])
    return out.astype(np.uint8)


def to_policy(img):
    out = np.zeros((192, 320, 3), np.uint8)
    out[6:186] = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    return out
