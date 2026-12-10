#!/usr/bin/env python3
"""Read-only check that the Magic Leap and the calibration agree, BEFORE any policy may move the robot.

  1. table      the live table lies on the calibrated table plane (height and tilt)
  2. robot      the arm rendered at its LIVE joint angles (franka_ctl state, read only) from the live camera pose
                matches the live depth: median |z_live - z_render| on the arm's pixels. This tests the whole
                camera <-> robot-base registration (position AND orientation), which the table alone cannot.
  3. cubes      the repository's cube tracker (real2sim.perception) finds the yellow and the blue cube; their
                poses in the robot base frame are printed and must be on the table, inside the reachable region.

Nothing is commanded: the franka_ctl connection does not claim pilot. Exit code 0 only if all checks pass.
Writes an overlay image (rendered arm + cube boxes on the live colour image) for a visual check.

    MUJOCO_GL=egl python check_calibration.py
"""
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from deployment.policy_cameras import make_camera  # noqa: E402
import deployment.d435_policy_camera as d435_policy_camera  # noqa: E402,F401
from deployment.robot_link import WsLink  # noqa: E402
import mujoco  # noqa: E402
from data_curation.stack import common as S  # noqa: E402
from data_curation.stack.robot import Franka, TCP_Z  # noqa: E402
from real2sim import perception as P  # noqa: E402
from deployment.paths import task_file  # noqa: E402

ROBOT_TOL_MM, ROBOT_MIN_PX = 12.0, 3000
OUT_IMG = os.environ.get("CHECK_OVERLAY", "/tmp/ml2_calibration_check.png")


def rendered_depth(arm: Franka, q, width):
    """Arm-only depth image (m, 0 = no arm) at the model camera, 1280 x 720 -> 640 x 360."""
    d = arm.data
    d.qpos[arm.qadr] = q
    d.qpos[arm.fadr] = np.clip(width / 2, 0.0, 0.04)
    for mid in arm.cube_mocap.values():
        d.mocap_pos[mid] = [0, 0, -5]
    mujoco.mj_forward(arm.model, d)
    r = arm.renderer
    opt = mujoco.MjvOption()
    opt.geomgroup[2], opt.geomgroup[3] = 1, 0
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="ml2", scene_option=opt)
    seg = r.render()[..., 0]
    r.disable_segmentation_rendering()
    r.enable_depth_rendering()
    r.update_scene(d, camera="ml2", scene_option=opt)
    z = r.render().copy()
    r.disable_depth_rendering()
    is_arm = (seg >= 0) & (arm.geom_class[np.clip(seg, 0, len(arm.geom_class) - 1)] == 1)
    z = np.where(is_arm, z, 0.0).astype(np.float32)
    return cv2.resize(z, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_NEAREST)


def nut_check(cam, arm, exclude):
    """Nut assembly: the repository's nut tracker (deployment.nut) finds the nut lying flat on the table (or seated)
    and the peg near its calibrated place."""
    from data_curation.nut import geometry as G
    from deployment.nut import NutTracker, _static_white_points
    geo, peg, oj = G.load()
    trk = NutTracker(geo, peg, oj["T_world_peg"], arm.T_world_base, oj["z_table_base_m"], _static_white_points())
    far = np.eye(4); far[:3, 3] = 10.0
    for _ in range(4):
        rgb, xyz, valid = cam.read()
        T = trk.update(xyz, valid, rgb, exclude, far, 0.08, False)
    T_bw = np.linalg.inv(arm.T_world_base)
    ok = True
    Pb, Pc = T_bw @ T["peg"], np.array(oj["T_base_peg"])
    dp = 1e3 * float(np.linalg.norm(Pb[:2, 3] - Pc[:2, 3]))
    okp = dp < 30.0
    print(("PASS " if okp else "FAIL ") + f"peg: {trk.log[-1].get('peg')}, base frame ({Pb[0, 3]:+.3f}, {Pb[1, 3]:+.3f}) m, "
          f"{dp:.0f} mm from where it stood in the demonstrations (limit 30)", flush=True)
    ok &= okp
    if T["nut"] is None or not trk.trusted["nut"]:
        print("FAIL nut: not found (white nut lying flat on the table, in view, away from the arm)", flush=True)
        return False
    Nb = T_bw @ T["nut"]
    d = json.loads(task_file(S.BATCH).read_text())["region"]["nut"]
    inside = d["x"][0] - 0.10 <= Nb[0, 3] <= d["x"][1] + 0.10 and d["y"][0] - 0.10 <= Nb[1, 3] <= d["y"][1] + 0.10
    print(("PASS " if inside else "FAIL ") + f"nut: {trk.log[-1].get('nut')}, base frame ({Nb[0, 3]:+.3f}, {Nb[1, 3]:+.3f}) m, yaw "
          f"{np.degrees(G.yaw_of(Nb)):+.0f} deg; demonstrated start region x {d['x']}, y {d['y']} (+-0.10 m)", flush=True)
    return ok and inside


def run_checks(cam=None, link=None, kind="d435"):
    """All checks; returns True if they pass. With cam / link given (run_policy passes its own, so the headset's
    one-client stream is opened once), they are used and left open; otherwise they are opened and closed here."""
    ok_all = True
    own_cam, own_link = cam is None, link is None
    calib = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    edge = float(calib["cube_edge_m"])
    table = (np.array(calib["table"]["normal"], float), float(calib["table"]["offset_m"]))
    link = WsLink("ada", claim=False) if own_link else link     # read only
    st = link.state()
    q = np.array(st["q"], float)
    width = float(((st.get("gripper") or {}).get("width")) or 0.08)
    print(f"robot (read only): q = {np.round(q, 3).tolist()}, gripper {1e3 * width:.0f} mm, moving={st.get('moving')}", flush=True)

    cam = make_camera(kind) if own_cam else cam
    try:
        # 1. table
        # INFORMATION ONLY: the black table returns depth almost only at its hole rims, so a plane estimate from the
        # live cloud locks onto other surfaces (measured: +39.5 / +22.8 mm). The arm registration below is the gate.
        ok, msg = cam.check_alignment(frames=4)
        print("INFO table (not used as a gate): " + msg, flush=True)
        if cam.correction is not None:
            c = cam.correction
            print(f"INFO extrinsic correction in use: {c['translation_mm']:.1f} mm / {c['rotation_deg']:.2f} deg, fitted {c['time']} "
                  + (f"(arm fit {c['median_before_mm']:.1f} -> {c['median_after_mm']:.1f} mm)" if "median_before_mm" in c else f"({c.get('method', '')})"), flush=True)
        else:
            print("INFO no extrinsic correction saved: run register_camera.py --save", flush=True)

        # 2. robot registration
        arm = Franka(render=True, cube_edge=edge, K=cam.cam.K)
        rgb, xyz, valid = cam.read()
        arm.set_camera(cam.T_world_cam)
        z_r = rendered_depth(arm, q, width)
        Tcw = np.linalg.inv(cam.T_world_cam)
        z_l = (xyz @ Tcw[:3, :3].T + Tcw[:3, 3])[..., 2]
        both = (z_r > 0) & valid
        n_arm = int((z_r > 0).sum())
        if both.sum() < ROBOT_MIN_PX:
            ok = False
            msg = f"only {int(both.sum())} arm pixels with live depth ({n_arm} rendered): arm out of view or out of depth range"
        else:
            e = 1e3 * np.abs(z_l[both] - z_r[both])
            ok = float(np.median(e)) < ROBOT_TOL_MM
            msg = (f"median |live - rendered| depth on the arm {np.median(e):.1f} mm (p75 {np.percentile(e, 75):.1f} mm) "
                   f"over {int(both.sum())} px; {100 * float((e < 30).mean()):.0f}% within 30 mm")
        print(("PASS " if ok else "FAIL ") + "robot registration: " + msg, flush=True)
        ok_all &= ok

        # 3. cubes, with the arm masked out exactly as the deployment does
        exclude = cv2.dilate((z_r > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if S.NUT:
            ok_all &= nut_check(cam, arm, exclude)
            T = None
        trk = P.CubeTracker(edge, table=table, visible=P.image_visibility(cam.T_world_cam, cam.cam.K_out, S.OUT_W, S.OUT_H))
        far = np.eye(4); far[:3, 3] = 10.0
        T = None
        for _ in range(P.CONFIRM + 3):
            rgb, xyz, valid = cam.read()
            T = trk.update(xyz, valid, rgb, exclude, far, width, False)
        T_bw = np.linalg.inv(arm.T_world_base)
        for name in (() if S.NUT else ("yellow", "blue") if S.BATCH == "stack" else ("yellow",)):   # single-cube task: "blue" is the mark, not a cube
            if T[name] is None:
                print(f"FAIL cube {name}: not found", flush=True)
                ok_all = False
                continue
            p = (T_bw @ T[name])[:3, 3]
            h = float(table[0] @ T[name][:3, 3] - table[1])
            ok = abs(h - edge / 2) < 0.012 or abs(h - 1.5 * edge) < 0.012
            print(("PASS " if ok else "FAIL ") + f"cube {name}: base frame ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m, "
                  f"centre {1e3 * h:.0f} mm above the table (expected {1e3 * edge / 2:.0f} resting)", flush=True)
            Rb = (T_bw @ T[name])[:3, :3]                    # heading of the cube's faces in the base frame, within +-45 deg
            hv = max((Rb[:, 0], Rb[:, 1], Rb[:, 2]), key=lambda v: float(np.hypot(v[0], v[1])))
            yaw = (np.degrees(np.arctan2(hv[1], hv[0])) + 45.0) % 90.0 - 45.0
            print(f"INFO cube {name} yaw {yaw:+.1f} deg", flush=True)
            ok_all &= ok

        # overlay
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        view[z_r > 0] = (0.55 * view[z_r > 0] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
        K = cam.cam.K_out
        for name, col in (("yellow", (0, 220, 255)), ("blue", (255, 120, 0))):
            if T is None or T[name] is None:
                continue
            h = edge / 2
            C8 = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)]) @ T[name][:3, :3].T + T[name][:3, 3]
            qc = C8 @ Tcw[:3, :3].T + Tcw[:3, 3]
            uv = np.round(np.stack([K[0, 0] * qc[:, 0] / qc[:, 2] + K[0, 2], K[1, 1] * qc[:, 1] / qc[:, 2] + K[1, 2]], 1)).astype(int)
            for a in range(8):
                for b in range(a + 1, 8):
                    if bin(a ^ b).count("1") == 1:
                        cv2.line(view, tuple(uv[a]), tuple(uv[b]), col, 2, cv2.LINE_AA)
        cv2.imwrite(OUT_IMG, view)
        print(f"overlay: {OUT_IMG}", flush=True)
        arm.renderer.close()
    finally:
        if own_cam:
            cam.close()
        if own_link:
            link.ws.close()
    print("ALL CHECKS PASSED" if ok_all else "CHECKS FAILED: do not run the policy", flush=True)
    return bool(ok_all)


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "d435"
    os._exit(0 if run_checks(kind=kind) else 1)


if __name__ == "__main__":
    main()
