"""Virtual Franka for the stack_* recordings: base registration, retargeting (IK) and camera-matched rendering.

  base      The real Franka's base (link0) is in view. Its MuJoCo-Menagerie mesh is registered to the
            confident depth points on it (point-to-plane ICP, 18 yaw starts), giving T_world_base. The
            virtual robot is rendered at exactly that pose, i.e. where the real robot stands at deployment.
  retarget  The tracked handheld gripper (CAD frame: +x jaw axis, +y along the fingers, +z plate normal)
            is mapped to the Franka hand frame (x normal, y jaw axis, z along the fingers) with the hand
            TCP (0, 0, TCP_Z) placed on the empirical grasp point of the handheld gripper (where the cube
            centre sits while held; data_curation.stack.calibrate). The hand is symmetric about its approach axis,
            so both 180-degree variants are solved and the one with the larger joint-limit margin is kept.
            Damped least-squares IK on the 7 arm joints, warm-started frame to frame.
  render    MuJoCo offscreen at 1280 x 720 through a camera with the ML2 RGB intrinsics and pose; returns
            colour and a class map (0 none, 1 robot, 2 yellow cube, 3 blue cube).

    python -m data_curation.stack.robot --register        # -> stack_scene/robot_base.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from data_curation import config as C
from data_curation.dataset import RAYS, Trial, range_to_z, transform, valid_depth_mask
from data_curation.stack import common as S

import os
PANDA_XML = Path(os.environ.get("HUMANEGO_PANDA_XML", Path(__file__).resolve().parents[2] / "assets" / "franka_emika_panda" / "panda.xml"))   # the arm model (MuJoCo Menagerie); override on machines that keep it elsewhere
TCP_Z = 0.1034                      # m, hand frame origin -> point between the fingertip pads (Franka Hand)
R_CAD_HAND = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])   # columns: hand x, y, z in the CAD frame
FLIP = np.diag([-1.0, -1.0, 1.0])   # 180 deg about the approach axis (hand z)
HOME = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, -0.7853])
W, H = C.RGB_SIZE
CUBE_RGBA = {"yellow": (0.93, 0.82, 0.45, 1.0), "blue": (0.10, 0.25, 0.75, 1.0)}


# ----------------------------------------------------------------------------- base registration
def _body_cloud(model, data, names, n=20000):
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh()
    for gi in range(model.ngeom):
        if model.body(model.geom_bodyid[gi]).name in names and model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH \
                and model.geom_contype[gi] == 0:
            mid = model.geom_dataid[gi]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            f = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
            R = data.geom_xmat[gi].reshape(3, 3)
            mesh += o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v @ R.T + data.geom_xpos[gi]), o3d.utility.Vector3iVector(f))
    mesh.compute_vertex_normals()
    pc = mesh.sample_points_uniformly(n)
    pc.estimate_normals()
    return pc


def register_base(table_y, trial_names=None, verbose=True):
    """T_world_base from ICP of link0 to depth; returns dict with the pose and fit quality."""
    import open3d as o3d
    o3d.utility.random.seed(0)
    sc = S.load_scene()
    T = sc["T_world_depth"]
    model = mujoco.MjModel.from_xml_path(str(PANDA_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = _body_cloud(model, data, ["link0"])
    zs, abs_ = [], []
    for n in (trial_names or S.stack_trials()[:6]):
        tr = Trial.open(n)
        for i in range(0, min(tr.n, 40), 8):       # opening frames: nothing moves near the base
            rng = tr.depth(i)
            zs.append(np.where(valid_depth_mask(rng), range_to_z(rng), np.nan))
            abs_.append(tr.ab(i))
    with np.errstate(all="ignore"):
        z = np.nanmedian(zs, 0)
    ok = np.isfinite(z) & (np.median(abs_, 0) > 70)
    P = transform(T, RAYS[ok] * z[ok][:, None])
    u = np.argwhere(ok)[:, 1]
    Q = P[(u < 230) & (P[:, 1] > table_y + 0.004) & (P[:, 1] < table_y + 0.16)]
    lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).cluster_dbscan(0.02, 20))
    Q = Q[lab == np.bincount(lab[lab >= 0]).argmax()]
    dpc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).voxel_down_sample(0.004)
    A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # base (z up) -> world (+y up) at yaw 0
    c0 = np.array([Q[:, 0].mean(), table_y + 0.01, Q[:, 2].mean()])
    runs = []
    for yaw in np.radians(np.arange(0, 360, 20)):
        cy, sy = np.cos(yaw), np.sin(yaw)
        Ti = np.eye(4)
        Ti[:3, :3] = A @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ti[:3, 3] = c0
        tf = np.linalg.inv(Ti)
        for d in (0.04, 0.02, 0.01):
            res = o3d.pipelines.registration.registration_icp(
                dpc, base, d, tf, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
            tf = res.transformation
        runs.append((res.fitness - 50 * res.inlier_rmse, res.fitness, res.inlier_rmse, np.linalg.inv(tf)))
    runs.sort(key=lambda r: -r[0])
    _, fit, rmse, Tb = runs[0]
    same = [r for r in runs if np.linalg.norm(r[3][:3, 3] - Tb[:3, 3]) < 0.002]
    out = {"T_world_base": Tb.tolist(), "icp_fitness": float(fit), "icp_rmse_mm": float(1e3 * rmse), "points": int(len(dpc.points)),
           "starts_converging_to_best": len(same), "starts": len(runs),
           "base_z_vs_world_up_deg": float(np.degrees(np.arccos(np.clip(Tb[1, 2], -1, 1)))),
           "origin_above_table_mm": float(1e3 * (Tb[1, 3] - table_y)), "table_y_used_m": float(table_y)}
    (S.SCENE_DIR / "robot_base.json").write_text(json.dumps(out, indent=1))
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k != "T_world_base"}, indent=1))
    return out


def load_base():
    return np.array(json.loads((S.SCENE_DIR / "robot_base.json").read_text())["T_world_base"])


# ----------------------------------------------------------------------------- model + IK + render
class Franka:
    def __init__(self, render=True, cube_edge=0.04, _py_sign=None, K=None):
        sc = S.load_scene()
        self.T_world_base = load_base()
        self.T_base_world = np.linalg.inv(self.T_world_base)
        T_base_cam = self.T_base_world @ sc["T_world_rgb"]                    # OpenCV camera in the robot base frame
        spec = mujoco.MjSpec.from_file(str(PANDA_XML))
        Rmj = T_base_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])                 # MuJoCo cameras look along -z, +y up
        K = C.K_RGB if K is None else np.asarray(K, float)     # K: another 1280 x 720 colour camera at the same pose (real2sim.cameras)
        self.K = K
        spec.worldbody.add_camera(name="ml2", pos=T_base_cam[:3, 3], quat=Rot.from_matrix(Rmj).as_quat()[[3, 0, 1, 2]],
                                  resolution=[W, H], focal_pixel=[K[0, 0], K[1, 1]],
                                  principal_pixel=[W / 2 - K[0, 2], (_py_sign or 1) * (H / 2 - K[1, 2])], sensor_size=[1e-3 * W, 1e-3 * H])
        for nm in ("yellow", "blue"):
            b = spec.worldbody.add_body(name=f"cube_{nm}", mocap=True, pos=[0, 0, -5])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[cube_edge / 2] * 3, rgba=CUBE_RGBA[nm], contype=0, conaffinity=0)
        # light roughly from above the table, plus the default headlight for fill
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
        self.cube_mocap = {nm: m.body_mocapid[m.body(f"cube_{nm}").id] for nm in ("yellow", "blue")}
        robot_bodies = {m.body(n).id for n in ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"]}
        self.geom_class = np.zeros(m.ngeom + 1, np.uint8)
        for gi in range(m.ngeom):
            b = m.geom_bodyid[gi]
            self.geom_class[gi] = 1 if b in robot_bodies else 2 if b == m.body("cube_yellow").id else 3 if b == m.body("cube_blue").id else 0
        self.renderer = mujoco.Renderer(m, H, W) if render else None
        # The sign of principal_pixel's vertical component differs between MuJoCo versions (3.16: as written
        # above; 3.5: opposite, measured 2026-11-25 - the robot and the depth image came out 9 px too high in
        # every rollout and in the live scene). Check it once against the calibrated intrinsics and rebuild
        # with the other sign if this MuJoCo disagrees.
        if render and _py_sign is None:
            p_cam = np.array([0.05, 0.04, 0.55])
            Tw = np.eye(4); Tw[:3, 3] = sc["T_world_rgb"][:3, 3] + sc["T_world_rgb"][:3, :3] @ p_cam
            _, cls = self.render(np.zeros(7), 0.08, Tw, None, robot=False)
            ys = np.where(cls == 2)[0]
            v_true = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
            if len(ys) and abs(ys.mean() - v_true) > 3.0:
                self.renderer.close()
                self.__init__(render, cube_edge, _py_sign=-1, K=K)
                _, cls = self.render(np.zeros(7), 0.08, Tw, None, robot=False)
                ys = np.where(cls == 2)[0]
                assert len(ys) and abs(ys.mean() - v_true) < 3.0, "camera principal point does not match the calibration with either sign"

    # --- kinematics
    def fk(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.hand].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.hand]
        return T

    def ik(self, T_target, q0, iters=200, damp=0.05, tol=(2e-4, 2e-3), null=0.02, q_rest=HOME, settle=25):
        """Damped least squares to the hand pose T_target (base frame). Returns q, pos error (m), rot error (rad)."""
        q = np.array(q0, float)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for it in range(iters):
            T = self.fk(q)
            ep = T_target[:3, 3] - T[:3, 3]
            er = Rot.from_matrix(T_target[:3, :3] @ T[:3, :3].T).as_rotvec()
            if np.linalg.norm(ep) < tol[0] and np.linalg.norm(er) < tol[1] and (not null or it >= settle):
                break
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacBody(self.model, self.data, jp, jr, self.hand)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            e = np.r_[ep, er]
            JJ = J @ J.T + damp ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            if null:
                # posture term through the EXACT null-space projector (undamped pseudo-inverse): it cannot
                # move the hand, so it does not trade task accuracy for posture
                dq += (np.eye(7) - np.linalg.pinv(J) @ J) @ (null * (q_rest - q))
            step = np.abs(dq).max()
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lim[:, 0], self.lim[:, 1])
        T = self.fk(q)
        return q, float(np.linalg.norm(T_target[:3, 3] - T[:3, 3])), float(np.linalg.norm(Rot.from_matrix(T_target[:3, :3] @ T[:3, :3].T).as_rotvec()))

    def hand_targets(self, T_world_cad, grasp_point, flip=False):
        """(K,4,4) Franka hand-frame targets in the robot base frame for tracked gripper poses."""
        Tc = np.eye(4)
        Tc[:3, :3] = R_CAD_HAND @ (FLIP if flip else np.eye(3))
        Tc[:3, 3] = np.asarray(grasp_point) - TCP_Z * R_CAD_HAND[:, 2]
        return np.einsum("ij,kjl,lm->kim", self.T_base_world, T_world_cad, Tc)

    def solve(self, targets, null=0.05):
        """Sequential IK over a trajectory. Returns q (K,7), pos err (K), rot err (K).

        The arm is redundant (7 joints, 6-D target), so the posture has to be chosen. Every frame is
        pulled towards the SAME rest posture (HOME, elbow up) in the null space of the task: the posture
        is then a repeatable function of the hand pose, identical across episodes, and it is what a
        Cartesian controller with a null-space posture term does on the real arm. (Picking the first
        frame by joint-limit margin from random seeds, as v1 did, gave a different elbow branch per
        episode; some swung the forearm between the camera and the workspace.) Random restarts are used
        only if the HOME-seeded solve of the first frame does not converge."""
        K = len(targets)
        Q, ep, er = np.zeros((K, 7)), np.zeros(K), np.zeros(K)
        q, a, b = self.ik(targets[0], HOME, iters=600, null=null)
        if a > 1e-3 or b > 1e-2:
            rng = np.random.default_rng(0)
            for _ in range(12):
                q2, a2, b2 = self.ik(targets[0], np.clip(HOME + rng.normal(0, 0.4, 7), self.lim[:, 0], self.lim[:, 1]), iters=600, null=null)
                if (a2, b2) < (a, b):
                    q, a, b = q2, a2, b2
        for k in range(K):
            # after the first frame the posture term is rate-limited (small gain, no settling iterations):
            # the elbow relaxes towards HOME over many frames instead of sliding along the null space
            # within one frame (measured: 0.5 rad joint steps for a 13 mm hand step otherwise)
            q, ep[k], er[k] = self.ik(targets[k], q, null=null / 5 if k else null, settle=0 if k else 300, iters=600 if not k else 200)
            Q[k] = q
        return Q, ep, er

    # --- clearance above the table
    def _collision_points(self):
        """Per collision geom of the hand, fingers and wrist links: body-frame points whose convex hull bounds it."""
        if hasattr(self, "_cpts"):
            return self._cpts
        m, out = self.model, []
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 or m.body(m.geom_bodyid[g]).name not in ("hand", "left_finger", "right_finger", "link7", "link6", "link5", "link4"):
                continue
            t, sz = m.geom_type[g], m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * sz
            else:                                   # sphere / capsule / cylinder: bounding box (conservative)
                r = sz[0]; h = sz[1] if t != mujoco.mjtGeom.mjGEOM_SPHERE else 0.0
                v = np.array([[x, y, z] for x in (-r, r) for y in (-r, r) for z in (-h - r, h + r)])
            out.append((g, m.body(m.geom_bodyid[g]).name, v))
        self._cpts = out
        return out

    def clearance(self, q, width, z_table):
        """Smallest height (m) of the hand / finger / wrist-link collision geometry above the plane z = z_table
        (robot base frame), and the body it belongs to. Negative = the robot is inside the table."""
        d = self.data
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = np.clip(width / 2, 0.0, 0.04)
        mujoco.mj_kinematics(self.model, d)
        best, who = np.inf, ""
        for g, body, v in self._collision_points():
            z = (v @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g][2]).min() - z_table
            if z < best:
                best, who = z, body
        return float(best), who

    # --- rendering
    def render(self, q, width, T_world_yellow=None, T_world_blue=None, robot=True):
        """Colour (H,W,3 uint8) and class map (H,W uint8) for arm joints q and finger opening `width` (m).
        robot=False hides the arm (cubes only; Menagerie visual geoms are group 2)."""
        d = self.data
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = np.clip(width / 2, 0.0, 0.04)
        for nm, Tw in (("yellow", T_world_yellow), ("blue", T_world_blue)):
            mid = self.cube_mocap[nm]
            if Tw is None:
                d.mocap_pos[mid] = [0, 0, -5]
            else:
                Tb = self.T_base_world @ Tw
                d.mocap_pos[mid] = Tb[:3, 3]
                d.mocap_quat[mid] = Rot.from_matrix(Tb[:3, :3]).as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(self.model, d)
        r = self.renderer
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 1 if robot else 0
        opt.geomgroup[3] = 0
        r.disable_segmentation_rendering()
        r.update_scene(d, camera="ml2", scene_option=opt)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="ml2", scene_option=opt)
        seg = r.render()[..., 0]
        r.disable_segmentation_rendering()
        cls = self.geom_class[np.where(seg < 0, self.model.ngeom, seg)]
        return rgb, cls

    def set_camera(self, T_world_cam):
        """Move the model's camera to another pose (OpenCV camera in the world frame); intrinsics unchanged."""
        T = self.T_base_world @ np.asarray(T_world_cam, float)
        cid = self.model.camera("ml2").id
        self.model.cam_pos[cid] = T[:3, 3]
        self.model.cam_quat[cid] = Rot.from_matrix(T[:3, :3] @ np.diag([1.0, -1.0, -1.0])).as_quat()[[3, 0, 1, 2]]

    def robot_mask(self, q, width):
        """Pixels covered by the arm for joint angles q and finger opening `width` (H,W bool): what a deployment
        needs to keep the robot out of the cube perception. Segmentation render of the arm alone - no cubes, no
        colour image - so it needs nothing but the joint encoders and the camera calibration."""
        d = self.data
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = np.clip(width / 2, 0.0, 0.04)
        for mid in self.cube_mocap.values():
            d.mocap_pos[mid] = [0, 0, -5]
        mujoco.mj_forward(self.model, d)
        r = self.renderer
        opt = mujoco.MjvOption()
        opt.geomgroup[2], opt.geomgroup[3] = 1, 0
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="ml2", scene_option=opt)
        seg = r.render()[..., 0]
        r.disable_segmentation_rendering()
        return self.geom_class[np.where(seg < 0, self.model.ngeom, seg)] == 1

    def render_depth(self, robot=True):
        """Metric depth (H,W float32, m along the optical axis; 0 = nothing rendered) of the state set by the
        last render() call: the simulated depth camera of the deployment's perception (real2sim.perception)."""
        r = self.renderer
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 1 if robot else 0
        opt.geomgroup[3] = 0
        # depth-buffer precision: MuJoCo's default clip planes (0.06 m .. 300 m for this model) leave a
        # bias of several mm at 0.5 m on a GL without ARB_clip_control (measured 4.6 mm on macOS). The scene
        # is within 0.2 .. 1.5 m of the camera, so clip there while the depth image is rendered.
        vm, ext = self.model.vis.map, self.model.stat.extent
        near0, far0 = float(vm.znear), float(vm.zfar)
        vm.znear, vm.zfar = 0.2 / ext, 1.5 / ext
        r.enable_depth_rendering()
        r.update_scene(self.data, camera="ml2", scene_option=opt)
        z = r.render().copy()
        r.disable_depth_rendering()
        vm.znear, vm.zfar = near0, far0
        z[z > 1.45] = 0.0
        z[z > 5.0] = 0.0                                      # empty pixels come back at the far plane
        return z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()
    if args.register:
        sc = json.loads((S.SCENE_DIR / "scene.json").read_text())
        register_base(sc["table"]["y_at_base_guess_m"] if "table" in sc else sc["table_y_m"])


if __name__ == "__main__":
    main()
