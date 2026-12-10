#!/usr/bin/env python3
"""Camera extrinsics from the AprilTag calibration cube lying on the table (tags 36h11, IDs 0-5, one per face).

GROUND TRUTH: the cube lies FLAT on the table. Any face may be up and it may be turned any way: which face is up and
how the cube is turned are found from the picture. Because the cube's geometry is known (calib/tagcube.json: edge and
tag size), one look at 1-3 of its tags gives the camera's pose relative to the cube, and "flat on the table" turns
that into the camera's exact tilt (roll, pitch) and height over the table. Where the cube lies on the table
(x, y, heading) cannot be seen from the cube alone; it comes from
  * the stored reference (the cube's place, kept in calib/tagcube_reference.json) while the cube has not been moved:
    then all six numbers of the camera pose are recovered ("camera moved"), or
  * the calibration in use, when the cube was turned over / moved: tilt and height are corrected, position and
    heading are kept, and the cube's new place becomes the reference ("cube moved").

    python tag_calib.py measure     where is the camera now? prints the result, changes nothing
    python tag_calib.py auto        measure, and apply only if the camera is off by more than 3 mm
    python tag_calib.py apply       measure, then save it as the calibration every reader uses
    python tag_calib.py reference   store the cube's present place as the reference (changes no
                                                    calibration; for after the CUBE was slid to another spot)
    <python> tag_calib.py selftest                  the solver against made-up views (no camera needed)

Add `ml2` as a second argument for the Magic Leap (on its stand) instead of the RealSense: same cube, same reference.
Every command prints one JSON object. Method: 30 frames, tag corners with sub-pixel refinement, averaged; every way
the visible tags can sit on a cube is tried and the one that fits the picture is kept (cube_solve).
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.join(os.path.dirname(HERE), "deployment", "calibration")
REF = os.path.join(HERE, "calib", "tagcube_reference.json")
CUBE = os.path.join(HERE, "calib", "tagcube.json")
FRAMES = 30


def out(**kw):
    print(json.dumps(kw))
    sys.exit(0 if kw.get("ok") else 1)


def cube_dims():
    """Cube edge, tag (black square) side, table height in the robot base frame [m]."""
    d = {"edge_m": 0.070, "tag_m": 0.056, "table_z_m": None}
    if os.path.exists(CUBE):
        d.update({k: v for k, v in json.load(open(CUBE)).items() if k in d})
    if d["table_z_m"] is None:                               # the table height franka_ctl uses for Ada
        d["table_z_m"] = -0.007
        try:
            import yaml
            d["table_z_m"] = float(yaml.safe_load(open(os.path.expanduser("~/franka_ctl/config/robots.yaml")))["robots"]["ada"]["table_z"])
        except Exception:  # noqa: BLE001
            pass
    return float(d["edge_m"]), float(d["tag_m"]), float(d["table_z_m"])


def _rot24():
    """The 24 ways a tag can sit on a cube: columns = the tag's right, up and outward normal, in the cube's axes."""
    R = []
    for n in range(6):
        nv = np.zeros(3)
        nv[n // 2] = 1.0 if n % 2 == 0 else -1.0
        for r in range(6):
            rv = np.zeros(3)
            rv[r // 2] = 1.0 if r % 2 == 0 else -1.0
            if abs(rv @ nv) < 0.5:
                R.append(np.stack([rv, np.cross(nv, rv), nv], 1))
    return R


def _tag_pts(G, E, s):
    """Corners of a tag placed by G on a cube of edge E centred at the origin, in the detector's order
    (top-left, top-right, bottom-right, bottom-left as seen from outside)."""
    h = s / 2.0
    return np.array([[-h, h, E / 2], [h, h, E / 2], [h, -h, E / 2], [-h, -h, E / 2]]) @ G.T


def _rz(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def _T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def cube_solve(seen, K, T_base_cam0, ref=None, dims=None, ranges=None):
    """seen {tag id: 4 x 2 pixel corners}; K; T_base_cam0 = the calibration in use (only its rough sense of "up"
    and, when the cube was moved, its position/heading are used); ref = the stored reference (or None);
    ranges {tag id: measured distance camera -> tag centre} (optional, checks the tag size).
    Returns a dict: T_new (base <- camera), mode "camera" | "cube", up_tag, corners {id: 4 x 3 in the base frame}, ...
    Raises ValueError with a message for the operator."""
    import cv2
    E, s, table_z = dims or cube_dims()
    ids = sorted(seen)[:3] if len(seen) > 3 else sorted(seen)
    img = {i: np.asarray(seen[i], np.float64).reshape(4, 2) for i in ids}
    ROT = _rot24()
    I3 = np.eye(3)

    def rms_of(obj, rv, tv, pts):
        return float(np.sqrt(((cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2) - pts) ** 2).sum(1).mean()))

    def facing(G_list, R, t):                                # every seen tag must show its front to the camera
        return all((R @ G[:, 2]) @ (R @ (E / 2 * G[:, 2]) + t) < 0 for G in G_list)

    cands = []                                               # (rms, R cam<-cube, t, [G per tag])
    if len(ids) == 1:                                        # one flat tag: two mirror poses fit; both are kept
        h = s / 2.0
        flat = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        n, rvs, tvs, errs = cv2.solvePnPGeneric(flat, img[ids[0]], K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for rv, tv in zip(rvs, tvs):
            R = cv2.Rodrigues(rv)[0]
            t = tv.ravel() - R @ np.array([0, 0, E / 2])     # tag centre -> cube centre
            cands.append((rms_of(_tag_pts(I3, E, s), cv2.Rodrigues(R)[0], t, img[ids[0]]), R, t, [I3]))
    else:
        pts = np.concatenate([img[i] for i in ids])
        combos = [[I3]]
        for _ in ids[1:]:                                    # seen faces are mutually perpendicular
            combos = [c + [G] for c in combos for G in ROT if all(abs(G[:, 2] @ g[:, 2]) < 0.5 for g in c)]
        for c in combos:
            obj = np.concatenate([_tag_pts(G, E, s) for G in c])
            ok, rv, tv = cv2.solvePnP(obj, pts, K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                continue
            rv, tv = cv2.solvePnPRefineLM(obj, pts, K, None, rv, tv)
            R, t = cv2.Rodrigues(rv)[0], tv.ravel()
            if t[2] > 0 and facing(c, R, t):
                cands.append((rms_of(obj, rv, tv, pts), R, t, c))
    if not cands:
        raise ValueError("the tags in the picture do not fit a cube")
    cands.sort(key=lambda c: c[0])
    up0 = T_base_cam0[:3, :3].T @ np.array([0.0, 0.0, 1.0])  # "up" in the camera, by the calibration in use

    def up_axis(R):                                          # the cube axis that points up, and how far off it is
        a = max((sg * I3[k] for k in range(3) for sg in (1.0, -1.0)), key=lambda v: (R @ v) @ up0)
        return a, float(np.degrees(np.arccos(np.clip((R @ a) @ up0, -1, 1))))

    if len(ids) == 1:                                        # the mirror pose is told apart by which one stands flatter
        cands = [c for c in cands if c[0] < cands[0][0] + 1.0]
        cands.sort(key=lambda c: up_axis(c[1])[1])
        certain = len(cands) == 1 or up_axis(cands[1][1])[1] - up_axis(cands[0][1])[1] > 4.0
    else:
        certain = len(cands) == 1 or cands[1][0] > 2.0 * cands[0][0] + 0.3
        if not certain:
            raise ValueError(f"cannot tell how the cube is turned (two readings fit: {cands[0][0]:.2f} and {cands[1][0]:.2f} px): is a tag partly hidden?")
    rms, R, t, Gs = cands[0]
    a, tilt0 = up_axis(R)
    if tilt0 > 35.0:
        raise ValueError(f"the cube does not seem to lie flat on the table (its nearest face is {tilt0:.0f} deg off level by the calibration in use)")
    # F = the cube as it lies: origin under its centre on the table, z up
    x = next(I3[k] for k in range(3) if abs(I3[k] @ a) < 0.5)
    T_body_F = _T(np.stack([x, np.cross(a, x), a], 1), -E / 2 * a)
    T_cam_F = _T(R, t) @ T_body_F
    T_F_cam = np.linalg.inv(T_cam_F)
    T_F_body = np.linalg.inv(T_body_F)
    PF = {i: _tag_pts(G, E, s) @ T_F_body[:3, :3].T + T_F_body[:3, 3] for i, G in zip(ids, Gs)}
    up_tag = next((i for i, G in zip(ids, Gs) if G[:, 2] @ a > 0.5), None)

    def place(x_, y_, yaw):
        return _T(_rz(yaw), [x_, y_, table_z])

    # the cube's place by the calibration in use (its tilt and height errors are dropped: the cube is flat on the table)
    M = T_base_cam0 @ T_cam_F
    lean = float(np.degrees(np.arccos(np.clip(M[2, 2], -1, 1))))
    T_base_F_prior = place(M[0, 3], M[1, 3], np.arctan2(M[1, 0], M[0, 0]))
    T_cube = T_base_F_prior @ T_F_cam
    mode, why, fit_mm = "cube", "no reference stored yet", None
    common = [i for i in ids if ref and str(i) in ref.get("tags", {})]
    if ref and not common:
        why = f"other tags are visible now ({ids}) than in the reference ({sorted(int(k) for k in ref['tags'])})"
    if common:                                               # is the cube still where the reference has it?
        P = np.concatenate([PF[i] for i in common])
        Q = np.concatenate([np.array(ref["tags"][str(i)], float) for i in common])
        p0, q0 = P[:, :2].mean(0), Q[:, :2].mean(0)
        A, B = P[:, :2] - p0, Q[:, :2] - q0
        yaw = np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
        txy = q0 - _rz(yaw)[:2, :2] @ p0
        T_base_F_ref = place(txy[0], txy[1], yaw)
        fit_mm = 1e3 * float(np.sqrt((((P @ T_base_F_ref[:3, :3].T + T_base_F_ref[:3, 3]) - Q) ** 2).sum(1).mean()))
        T_cam = T_base_F_ref @ T_F_cam
        D = np.linalg.inv(T_base_cam0) @ T_cam
        moved = float(np.linalg.norm(T_cam[:3, 3] - T_base_cam0[:3, 3]))
        turned = float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
        tol = 3.0 if ref.get("model") else 10.0              # references from before 2026-11-29 came from depth (noisy)
        if fit_mm > tol:
            why = f"the tags are {fit_mm:.0f} mm from their stored places: another face is up, or the cube was turned over"
        elif moved > 0.20 or turned > 20.0:
            why = f"with the cube at its stored place the camera would have moved {1e3 * moved:.0f} mm / {turned:.0f} deg: the cube was turned or slid instead"
        else:
            mode, why, T_cube, T_base_F_prior = "camera", "", T_cam, T_base_F_ref
    T_new = T_cube
    T_base_F = T_base_F_prior
    res = dict(T_new=T_new, mode=mode, why=why, tags=ids, up_tag=up_tag, rms=rms, certain=bool(certain), tilt_fixed_deg=lean,
               height_fixed_mm=1e3 * float(M[2, 3] - table_z), ref_fit_mm=fit_mm,
               cube_xy=[float(T_base_F[0, 3]), float(T_base_F[1, 3])], cube_yaw_deg=float(np.degrees(np.arctan2(T_base_F[1, 0], T_base_F[0, 0]))),
               corners={i: (PF[i] @ T_base_F[:3, :3].T + T_base_F[:3, 3]) for i in ids}, edge_m=E, tag_m=s, size_note="")
    if ranges:                                               # tag size against measured depth
        k = [ranges[i] / np.linalg.norm(R @ (E / 2 * G[:, 2]) + t) for i, G in zip(ids, Gs) if ranges.get(i)]
        if k and abs(float(np.median(k)) - 1.0) > 0.025:
            res["size_note"] = f"depth says the tags are {1e3 * s * float(np.median(k)):.1f} mm, not {1e3 * s:.0f} mm: check calib/tagcube.json"
    return res


def finish(cmd, camera, fit, T_base_cam, rms_max, auto_mm, save):
    """Shared end of both cameras: the cube reference, the result line, and (apply/auto) save(T_new, method)."""
    T_new = fit["T_new"]

    def store_ref():
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        if os.path.exists(REF):
            shutil.copy(REF, REF + time.strftime(".bak-%Y%m%d_%H%M%S"))
        json.dump({"time": time.strftime("%F %T"), "model": True, "camera": camera, "up_tag": fit["up_tag"], "tag_size_m": fit["tag_m"],
                   "edge_m": fit["edge_m"], "cube_xy": fit["cube_xy"], "cube_yaw_deg": fit["cube_yaw_deg"],
                   "tags": {str(i): np.round(c, 5).tolist() for i, c in fit["corners"].items()}}, open(REF, "w"), indent=1)

    up = f"tag {fit['up_tag']} up" if fit["up_tag"] is not None else "the up face shows no visible tag"
    cube = dict(up_tag=fit["up_tag"], cube_xy_m=[round(v, 4) for v in fit["cube_xy"]], cube_yaw_deg=round(fit["cube_yaw_deg"], 1))
    if fit["rms"] > rms_max:
        out(ok=False, camera=camera, tags=fit["tags"], reprojection_px=round(fit["rms"], 2), **cube,
            error=f"the tags do not fit the cube ({fit['rms']:.1f} px): is a tag bent or partly hidden, or are the sizes in calib/tagcube.json wrong?")
    if cmd == "reference":
        store_ref()
        out(ok=True, camera=camera, tags=fit["tags"], tag_size_mm=round(1e3 * fit["tag_m"], 1), centre_base_m=[round(v, 3) for v in fit["cube_xy"]] + [0.0],
            **cube, note=up)
    D = np.linalg.inv(T_base_cam) @ T_new
    rot = float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
    work = np.array([0.35, -0.10, 0.02, 1.0])                # a point in the middle of the cubes' area (base frame)
    shift = float(np.linalg.norm((T_new @ np.linalg.inv(T_base_cam) @ work - work)[:3]))
    notes = [up, "cube unmoved: full camera pose" if fit["mode"] == "camera" else "cube moved (" + fit["why"] + "): tilt and height corrected, position kept"]
    notes += [] if fit["certain"] else ["only one tag visible: less certain"]
    notes += [fit["size_note"]] if fit["size_note"] else []
    res = dict(ok=True, camera=camera, tags=fit["tags"], points=4 * len(fit["tags"]), reprojection_px=round(fit["rms"], 2),
               camera_moved_mm=round(1e3 * float(np.linalg.norm(T_new[:3, 3] - T_base_cam[:3, 3])), 1), camera_turned_deg=round(rot, 2),
               workspace_shift_mm=round(1e3 * shift, 1), mode=fit["mode"], tilt_fixed_deg=round(fit["tilt_fixed_deg"], 2),
               height_fixed_mm=round(fit["height_fixed_mm"], 1), applied=False, note="; ".join(notes), **cube)
    if cmd == "apply" or (cmd == "auto" and shift >= auto_mm):
        save(T_new, f"AprilTag cube flat on the table, tags {fit['tags']}, {up}, {fit['mode']} moved, {fit['rms']:.2f} px")
        res["applied"] = True
    if cmd in ("apply", "auto") and (fit["mode"] == "cube" or not json.load(open(REF)).get("model")):
        store_ref()                                          # the cube's place as it is now, for the next time
        res["reference_updated"] = True
    out(**res)


def main_ml2(cmd):
    """The same calibration for the Magic Leap (on its stand): its working picture (640 x 360, undistorted) and the
    3D point behind every pixel come from the policy's own camera class, so what is fitted here is exactly what a
    policy run uses. The cube reference is shared with the RealSense: the cube is one physical thing.
    Saved as deploy/camera_correction.json (stacking scene) and camera_correction_<batch>.json (other scenes)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import numpy as np
    os.environ["ML2_STACK_BATCH"] = "stack"
    import deployment.d435_policy_camera as d435_policy_camera  # noqa: F401
    from deployment.policy_cameras import make_camera
    from data_curation.stack import common as S
    from data_curation.stack.robot import load_base

    cam = make_camera("ml2")
    Twb = load_base()
    Tbw = np.linalg.inv(Twb)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    prm = det.getDetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det.setDetectorParameters(prm)
    corners, acc, cnt, Twc = {}, None, None, None
    try:
        for _ in range(FRAMES):
            rgb, xyz, valid = cam.read()
            Twc = cam.T_world_cam.copy()
            c, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            if acc is None:
                acc, cnt = np.zeros(xyz.shape, np.float64), np.zeros(valid.shape, np.int32)
            acc[valid] += xyz[valid]
            cnt += valid
            for cc, i in zip(c, [] if ids is None else ids.ravel().tolist()):
                if i <= 5:
                    corners.setdefault(int(i), []).append(cc[0])
        K = np.array(cam.cam.K_out, float)
    finally:
        cam.close()
    seen = {i: np.mean(v, axis=0) for i, v in corners.items() if len(v) >= FRAMES // 2}
    if not seen:
        out(ok=False, camera="ml2", error="the calibration cube's tags (AprilTag 36h11, IDs 0-5) are not visible in the Magic Leap's picture")
    T_base_cam = Tbw @ Twc
    good = cnt >= FRAMES // 2
    P_w = acc / np.maximum(cnt, 1)[..., None]
    ranges = {}
    for i, c in seen.items():                                # measured distance to each tag's centre (tag size check)
        u, v = np.round(c.mean(0)).astype(int)
        if 0 <= v < good.shape[0] and 0 <= u < good.shape[1] and good[v, u]:
            ranges[i] = float(np.linalg.norm(P_w[v, u] - Twc[:3, 3]))
    try:
        fit = cube_solve(seen, K, T_base_cam, json.load(open(REF)) if os.path.exists(REF) else None, ranges=ranges)
    except ValueError as e:
        out(ok=False, camera="ml2", tags=sorted(seen), error=str(e))

    def save(T_new, method):
        stamp, now = time.strftime("%Y%m%d_%H%M%S"), time.strftime("%F %T")
        proc = S.SCENE_DIR.parent
        for sc in sorted(proc.glob("*_scene")):
            batch = sc.name[:-len("_scene")]
            if not (sc / "scene.json").exists():
                continue
            f = os.path.join(DEPLOY, "camera_correction.json" if batch == "stack" else f"camera_correction_{batch}.json")
            old = json.load(open(f)) if os.path.exists(f) else {}
            if os.path.exists(f):
                shutil.copy(f, f + ".bak-" + stamp)
            # each scene's OWN robot base: the nut scene's world is its recording headset frame, not the stacking
            # scene's "robot base turned +y up" (the stacking Twb here gave the nut scene a 0.7 m correction, 2026-12-08)
            bf = sc / "robot_base.json"
            Twb_sc = np.array(json.loads(bf.read_text())["T_world_base"], float) if bf.exists() else Twb
            C = np.linalg.inv(np.array(json.loads((sc / "scene.json").read_text())["T_world_rgb"], float)) @ Twb_sc @ T_new
            json.dump(dict(old, C_cam=C.tolist(), time=now, method=method,
                           translation_mm=1e3 * float(np.linalg.norm(C[:3, 3])),
                           rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1))))), open(f, "w"), indent=1)

    finish(cmd, "ml2", fit, T_base_cam, 1.5, 0.004, save)    # half-size picture: 1.5 px here is 3 px in the full one


def main(cmd):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import numpy as np
    os.environ["ML2_STACK_BATCH"] = "stack"                 # the calibration is stored relative to the stacking scene
    import deployment.d435_policy_camera as DC
    from data_curation.stack import common as S
    from data_curation.stack.robot import load_base

    cam = DC.D435PolicyCamera()
    K = np.array(cam.K_full, float)
    Twb = load_base()
    Tbw = np.linalg.inv(Twb)
    T_base_cam = Tbw @ cam.T_world_cam                       # the calibration in use now
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    p = det.getDetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det.setDetectorParameters(p)

    corners, depth, n = {}, [], None
    for _ in range(FRAMES):
        n, _, rgb, z16 = cam.hub.read(newer_than=n, timeout=3.0)
        c, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        depth.append(z16.astype(np.float32) * cam.scale)
        for cc, i in zip(c, [] if ids is None else ids.ravel().tolist()):
            if i <= 5:                                       # the calibration cube's own tags are 0..5
                corners.setdefault(int(i), []).append(cc[0])
    cam.close()
    seen = {i: np.mean(v, axis=0) for i, v in corners.items() if len(v) >= FRAMES // 2}
    if not seen:
        out(ok=False, error="the calibration cube's tags (AprilTag 36h11, IDs 0-5) are not visible in the Ada-side camera")
    z = np.nanmedian(np.where(np.array(depth) > 0.1, np.array(depth), np.nan), axis=0)
    ranges = {}
    for i, c in seen.items():                                # measured distance to each tag's centre (tag size check)
        u, v = np.round(c.mean(0)).astype(int)
        if 0 <= v < z.shape[0] and 0 <= u < z.shape[1] and np.isfinite(z[v, u]):
            ranges[i] = float(z[v, u] * np.linalg.norm([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]))
    try:
        fit = cube_solve(seen, K, T_base_cam, json.load(open(REF)) if os.path.exists(REF) else None, ranges=ranges)
    except ValueError as e:
        out(ok=False, camera="d435", tags=sorted(seen), error=str(e))

    def save(T_new, method):
        st = json.loads((S.SCENE_DIR / "scene.json").read_text())
        C = np.linalg.inv(np.array(st["T_world_rgb"], float)) @ Twb @ T_new
        f = os.path.join(DEPLOY, "camera_correction_d435.json")
        old = json.load(open(f)) if os.path.exists(f) else {}
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for g in glob.glob(os.path.join(DEPLOY, "camera_correction_d435*.json")):
            shutil.copy(g, g + ".bak-" + stamp)
        new = dict(old, C_cam=C.tolist(), time=time.strftime("%F %T"), method=method,
                   translation_mm=1e3 * float(np.linalg.norm(C[:3, 3])), rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1)))))
        json.dump(new, open(f, "w"), indent=1)
        # the same physical camera pose for every other recording scene that has its own file (pick and place)
        proc = S.SCENE_DIR.parent
        for g in glob.glob(os.path.join(DEPLOY, "camera_correction_d435_*.json")):
            batch = os.path.basename(g)[len("camera_correction_d435_"):-len(".json")]
            sc = proc / f"{batch}_scene" / "scene.json"
            if sc.exists():
                Cb = np.linalg.inv(np.array(json.loads(sc.read_text())["T_world_rgb"], float)) @ Twb @ T_new
                json.dump(dict(json.load(open(g)), C_cam=Cb.tolist(), time=new["time"], method=new["method"]), open(g, "w"), indent=1)
        try:                                                 # the live cube tracker reads the calibration at start
            os.kill(int(open("/dev/shm/cube_tracker/pid").read()), 15)
        except (OSError, ValueError):
            pass

    finish(cmd, "d435", fit, T_base_cam, 2.0, 0.003, save)   # auto: only when it is off by more than the noise (3 mm)


def selftest(n=300, seed=0):
    """cube_solve against made-up views: the cube flat with a random face up and heading, a random camera, 0.15 px of
    corner noise, and a starting calibration that is off by up to 6 deg / 40 mm."""
    import cv2
    rng = np.random.default_rng(seed)
    E, s, tz = 0.070, 0.056, -0.007
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    ROT = _rot24()
    lay = {i: ROT[j] for i, j in enumerate((0, 5, 9, 14, 18, 23))}      # some fixed layout: one tag per face
    assert len({tuple(np.round(G[:, 2])) for G in lay.values()}) == 6
    bad, stats, done = 0, {"camera": [], "cube": []}, 0
    while done < n:
        Rb = ROT[rng.integers(24)]                                       # which face is up, quarter turns
        T_base_body = _T(_rz(rng.uniform(-np.pi, np.pi)) @ Rb, [rng.uniform(0.2, 0.5), rng.uniform(-0.2, 0.3), tz + E / 2])
        az, el, dist = rng.uniform(-np.pi, np.pi), rng.uniform(0.35, 1.1), rng.uniform(0.45, 0.9)
        eye = T_base_body[:3, 3] + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        zc = (T_base_body[:3, 3] + rng.normal(0, 0.03, 3)) - eye
        zc /= np.linalg.norm(zc)
        xc = np.cross(zc, [0, 0, 1.0]); xc /= np.linalg.norm(xc)
        T_true = _T(np.stack([xc, np.cross(zc, xc), zc], 1), eye)        # base <- camera
        T_cam_body = np.linalg.inv(T_true) @ T_base_body
        seen, truth = {}, {}
        for i, G in lay.items():
            n_c, c_c = T_cam_body[:3, :3] @ G[:, 2], T_cam_body[:3, :3] @ (E / 2 * G[:, 2]) + T_cam_body[:3, 3]
            if n_c @ c_c / np.linalg.norm(c_c) < -0.25:                  # seen from the front, not too flat
                pc = _tag_pts(G, E, s) @ T_cam_body[:3, :3].T + T_cam_body[:3, 3]
                seen[i] = (pc[:, :2] / pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]] + rng.normal(0, 0.15, (4, 2))
                truth[i] = _tag_pts(G, E, s) @ T_base_body[:3, :3].T + T_base_body[:3, 3]
        if not seen:
            continue
        done += 1
        up_true = next((i for i, G in lay.items() if (T_base_body[:3, :3] @ G[:, 2])[2] > 0.5))
        rv = rng.normal(size=3); rv *= np.radians(rng.uniform(0, 6)) / np.linalg.norm(rv)
        T0 = _T(cv2.Rodrigues(rv)[0], rng.uniform(-0.04, 0.04, 3)) @ T_true          # the calibration in use: off
        for mode, ref in (("camera", {"model": True, "tags": {str(i): c.tolist() for i, c in truth.items()}}), ("cube", None)):
            try:
                f = cube_solve(seen, K, T0, ref, dims=(E, s, tz))
            except ValueError as e:
                bad += 1
                print("FAILED", mode, sorted(seen), e)
                continue
            D = np.linalg.inv(T_true) @ f["T_new"]
            tilt = float(np.degrees(np.arccos(np.clip(f["T_new"][:3, 2] @ T_true[:3, 2], -1, 1))))
            up_err = float(np.degrees(np.arccos(np.clip((np.linalg.inv(f["T_new"])[:3, :3] @ [0, 0, 1.0]) @ (np.linalg.inv(T_true)[:3, :3] @ [0, 0, 1.0]), -1, 1))))
            ok_up = f["up_tag"] == (up_true if up_true in seen else None)
            if f["mode"] != mode or not ok_up:
                bad += 1
                print("WRONG", mode, "->", f["mode"], f["why"], "up", f["up_tag"], "true", up_true, sorted(seen))
            stats[mode].append((len(seen), up_err, 1e3 * abs(f["T_new"][2, 3] - T_true[2, 3]), 1e3 * float(np.linalg.norm(D[:3, 3])),
                                float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))), tilt))
    for mode, v in stats.items():
        v = np.array(v)
        for k in (1, 2, 3):
            w = v[v[:, 0] == k]
            if len(w):
                print(f"{mode:6s} moved, {k} tag(s), {len(w):3d} views: level error median {np.median(w[:, 1]):.2f} max {w[:, 1].max():.2f} deg | "
                      f"height median {np.median(w[:, 2]):.1f} max {w[:, 2].max():.1f} mm | full pose median {np.median(w[:, 3]):.1f} mm {np.median(w[:, 4]):.2f} deg")
    print("wrong or failed:", bad, "of", 2 * n)


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
        sys.exit(0)
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("reference", "measure", "apply", "auto") or (len(sys.argv) == 3 and sys.argv[2] not in ("d435", "ml2")):
        sys.exit(__doc__)
    try:
        (main_ml2 if sys.argv[2:] == ["ml2"] else main)(sys.argv[1])
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        sys.exit(1)
