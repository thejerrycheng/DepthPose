#!/usr/bin/env python3
"""run_policy.py as the franka_ctl GUI starts it (franka_ctl/server/policy.py). Same arguments, same code path.

It only adds what a supervised process needs, without changing run_policy.py:
    FRANKA_URL         the franka_ctl server to connect to (default: run_policy's own, https://127.0.0.1:8800)
    POLICY_TELEMETRY   a directory that receives, once per policy cycle,
                           status.json   phase, cube positions, timing
                           camera.jpg    the colour picture the policy camera delivered
                           depth.jpg     its registered depth (distance from the camera; black = no depth)
                           policy.jpg    the picture handed to the policy (rectified to the training camera)
    SIGTERM            ends the run cleanly: run_policy's own `finally` stops the arm, releases the pilot seat and
                       closes the camera. A second SIGTERM exits at once.
"""
import json
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# about the base axis and its height are wrong for the real arm. build_nutreal_scene.py writes a copy with the real base
# (nutreal_scene, tasks/task_nutreal.json, camera_correction_*_nutreal.json). A task started on batch <b> runs on
# <b>real when that copy exists, so the GUI needs no restart to use it. Must run before anything imports data_curation.stack.common.
_b = os.environ.get("ML2_STACK_BATCH", "")
from data_curation import config as _C
_proc = str(_C.PROCESSED_DIR)
if _b and os.path.isdir(os.path.join(_proc, _b + "real_scene")):
    os.environ["ML2_STACK_BATCH"] = _b + "real"
    print(f"scene: {_b} -> {_b}real (the real robot base)", flush=True)

TDIR = os.environ.get("POLICY_TELEMETRY")
URL = os.environ.get("FRANKA_URL")
STATUS = {"phase": "starting", "img_seq": 0}
_terms = [0]


def put(**kv):
    STATUS.update(kv, t=time.time())
    if not TDIR:
        return
    try:
        tmp = os.path.join(TDIR, "status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(STATUS, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        os.replace(tmp, os.path.join(TDIR, "status.json"))
    except OSError:
        pass


def jpg(name, bgr):
    import cv2
    tmp = os.path.join(TDIR, name + ".tmp.jpg")
    if cv2.imwrite(tmp, bgr, [cv2.IMWRITE_JPEG_QUALITY, 80]):
        os.replace(tmp, os.path.join(TDIR, name + ".jpg"))


def on_term(*_):
    _terms[0] += 1
    if _terms[0] > 1:
        os._exit(143)
    put(phase="stopping")
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, on_term)
put(phase="starting: importing")

import numpy as np  # noqa: E402
import deployment.run_policy as RP  # noqa: E402

# Started from the GUI: Stop arrives as SIGTERM / ~/STOP_POLICY, so the ESC-key watcher (raw Xlib) is not used at all.
RP.AutoDeadman.__init__ = lambda self, display=None: setattr(self, "keys", None)

if URL:
    _WsLink = RP.WsLink
    RP.WsLink = lambda robot="ada", **kw: _WsLink(robot, url=URL, **kw)


def snapshot(src, **kv):
    """Pictures and numbers of the cycle that just ran. Never lets a telemetry problem disturb the run."""
    try:
        cubes = {}
        for name, T in (src.dep.cubes() or {}).items():
            cubes[name] = None if T is None else [round(float(v), 4) for v in np.asarray(T)[:3, 3]]
        kv["cubes"] = cubes
        kv["closing"] = bool(src.dep.closing)
        il = getattr(src.dep, "ict_last", None)             # the ICT tokens of the newest plan, for the 3D view
        if il is not None:
            r4 = lambda T: [round(float(v), 4) for v in np.asarray(T, float).ravel()]                # noqa: E731
            kv["ict"] = {"tokens": [[round(float(v), 4) for v in row] for row in np.asarray(il["tokens"])],
                         "tcp": r4(il["tcp"]), "yellow": r4(il["yellow"]), "blue": r4(il["blue"]),
                         "ref": [round(float(v), 4) for v in np.asarray(il["ref"])[:3, 3]], "closing": il["closing"],
                         "frozen": il["frozen"], "k": il["k"], "edge": round(float(src.dep.edge), 4)}
        if src.timing:
            kv["timing"] = {k: round(float(v), 1) for k, v in src.timing[-1].items()}
        fd = getattr(src.dep.policy, "flow_dbg", None)        # the flow's output, for the 3D view (its own small file: it is big)
        ref = getattr(src.dep.tracker, "ref", None)
        if TDIR and fd is not None and ref is not None and fd is not getattr(snapshot, "_fd", None):
            snapshot._fd = fd
            mean, std = (np.asarray(v, float) for v in src.dep.policy.stats)
            o3, R3 = np.asarray(ref, float)[:3, 3], np.asarray(ref, float)[:3, :3]
            # the reference frame may be rotated against the robot base (nutreal_scene: policy_frame.json), so the flow's
            # points take its rotation as well as its origin (until 2026-12-08: origin only, drawn 52 deg off)
            B = lambda X: np.round((np.asarray(X, float) * std + mean) @ R3.T + o3, 3).tolist()         # noqa: E731  -> robot base frame, m
            plan = getattr(src.dep, "plan_", None)
            flow = {"k": int(src.dep.k), "t": time.time(), "n": int(fd["n"]),
                    "steps": [B(x[::2]) for x in fd["steps"]], "samples": [B(x[::2]) for x in fd["samples"]],
                    "path": B(np.asarray(plan)[:, :3]) if plan is not None else [],
                    "close": [bool(v > 0.5) for v in np.asarray(plan)[:, 9]] if plan is not None else []}
            tmp = os.path.join(TDIR, "flow.json.tmp")
            json.dump(flow, open(tmp, "w"))
            os.replace(tmp, os.path.join(TDIR, "flow.json"))
        if TDIR and getattr(src, "_frame", None) is not None:
            import cv2
            rgb, xyz, valid = src._frame
            jpg("camera", np.ascontiguousarray(rgb[..., ::-1]))
            T = np.asarray(src.cam.T_world_cam, float)
            z = (np.asarray(xyz, np.float32) - T[:3, 3].astype(np.float32)) @ T[:3, 2].astype(np.float32)
            ok = np.asarray(valid, bool) & (z > 0.05)
            g = np.zeros(z.shape, np.uint8)
            g[ok] = np.clip(255 * (1.0 - (z[ok] - 0.2) / 1.2), 1, 255).astype(np.uint8)
            dep = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
            dep[~ok] = 0
            jpg("depth", dep)
            kv["depth_valid"] = round(float(ok.mean()), 3)
            view = getattr(src, "_view", None)
            if view is not None:
                jpg("policy", np.ascontiguousarray(np.asarray(view)[..., ::-1]))
            kv["img_seq"] = STATUS["img_seq"] + 1
    except Exception as e:  # noqa: BLE001
        kv["telemetry_error"] = f"{type(e).__name__}: {e}"
    put(**kv)


_init = RP.HumanEgoSource.__init__
_look = RP.HumanEgoSource.look
_next = RP.HumanEgoSource.next_chunk


def go_home(link, timeout=45.0):
    """The arm to its home pose on the server's own collision-checked home path (what the GUI's Home button does)."""
    pid = link._call("plan", kind="home", args={})["plan"]["id"]
    link.hold()
    link.execute(pid)
    t0, seen = time.time(), False
    while time.time() - t0 < timeout:
        link.hold()
        time.sleep(0.1)
        moving = bool(link.state().get("moving"))
        seen = seen or moving
        if (seen and not moving) or (not seen and time.time() - t0 > 3.0):
            break
    time.sleep(0.5)
    return np.max(np.abs(np.array(link.state()["q"]) - np.array(HOME_Q))) < 0.05


HOME_Q = [0.0, -0.7853981634, 0.0, -2.3561944902, 0.0, 1.5707963268, 0.7853981634]


def init(self, *a, **k):
    put(phase="loading: camera, calibration check, policy")
    try:
        _init(self, *a, **k)
    except SystemExit as e:
        # A start-up check failed (typically "cube not found": the arm, left somewhere by hand or by the last run,
        # hides a cube from the camera). On a real run, go home once and check again instead of giving up.
        link = k.get("link")
        if link is None or "--execute" not in sys.argv or "check" not in str(e):
            raise
        print("a start-up check failed with the arm away from home: going home (collision-checked path), then checking once more", flush=True)
        put(phase="going home before checking again")
        try:
            ok = go_home(link)
        except Exception as e2:  # noqa: BLE001
            print(f"could not go home: {type(e2).__name__}: {e2}", flush=True)
            raise e
        print("at the home pose" if ok else "home pose not reached", flush=True)
        if not ok:
            raise
        _init(self, *a, **k)
    self._frame = self._view = None
    read, view = self.cam.read, self.dep.policy_view

    def read2(*aa, **kk):
        self._frame = read(*aa, **kk)
        return self._frame

    def view2(rgb, xyz, valid):
        self._view = view(rgb, xyz, valid)
        return self._view
    self.cam.read, self.dep.policy_view = read2, view2
    put(phase="policy loaded", camera=getattr(self.cam, "name", "ml2"), cube_edge=float(self.edge))


def look(self, *a, **k):
    put(phase="looking for the cubes")
    seen = _look(self, *a, **k)
    snapshot(self, phase="cubes seen: going to the start pose" if seen else "cubes NOT seen")
    return seen


def next_chunk(self, q, opening):
    out = _next(self, q, opening)
    snapshot(self, phase="running" if out[0] is not None else "running: waiting to see the cubes",
             chunks=STATUS.get("chunks", 0) + 1)
    return out


RP.HumanEgoSource.__init__, RP.HumanEgoSource.look, RP.HumanEgoSource.next_chunk = init, look, next_chunk

_snext = RP.ScriptedSource.next_chunk


def scripted_next(self, q, opening):
    put(phase="running", chunks=STATUS.get("chunks", 0) + 1)
    return _snext(self, q, opening)


RP.ScriptedSource.next_chunk = scripted_next

if __name__ == "__main__":
    try:
        RP.main()                                         # ends with os._exit(0) after its own clean-up
    except KeyboardInterrupt:                             # stopped before the run loop (still loading): nothing was moving
        put(phase="stopped")
        sys.exit(130)
