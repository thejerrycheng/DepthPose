"""Links to the robot and the deadman-guarded execution of a vetted segment.

    LocalLink   an in-process franka_ctl Robot (the simulator: fake Desk + fake arm_node). Tests only.
    WsLink      the running franka_ctl server, as its pilot (same WebSocket protocol as the GUI).

run_segment() is the ONLY function that starts a motion. It takes a sealed SafePath from safety_layer, checks
that the robot is still where the path starts, asks the server to plan the same joint segment (the server runs
its own collision filter and limit checks and may cut or refuse it), and executes it while the deadman is held.
Releasing the deadman sends stop.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import ssl
import threading
import time

import numpy as np

from deployment.safety_layer import FRANKA_CTL, SafePath

ARM_HOLD_S = 1.0          # SPACE must be held this long, without a break, before a segment may start


# ----------------------------------------------------------------------------- deadman
class Deadman:
    def held(self) -> bool:
        raise NotImplementedError

    def held_for(self, seconds: float, timeout: float | None = None) -> bool:
        """True once the deadman has been held CONTINUOUSLY for `seconds` (a typed space bar never is).
        Gives up after `timeout` seconds (None: wait for ever). Any release restarts the count."""
        t_start, since = time.time(), None
        while True:
            now = time.time()
            if self.held():
                since = now if since is None else since
                if now - since >= seconds:
                    return True
            else:
                since = None
            if timeout is not None and now - t_start > timeout:
                return False
            time.sleep(0.01)


class KeyDeadman(Deadman):
    """True while the SPACE bar is physically down on this machine's X display (real key state, not key
    repeat). Fails closed: any error reads as 'not held'."""

    def __init__(self, display: str | None = None):
        x = ctypes.CDLL(ctypes.util.find_library("X11"))
        # The key is read from more than one thread (the run loop and the motion heartbeat). Without XInitThreads and
        # one caller at a time Xlib aborts the whole process ("xcb_xlib_threads_sequence_lost", seen 2026-11-27: two
        # ACT runs died with exit code -6 on the way to the start pose).
        x.XInitThreads()
        self._xmu = threading.Lock()
        x.XOpenDisplay.restype = ctypes.c_void_p
        x.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        self.x, self.d = x, x.XOpenDisplay((display or os.environ.get("DISPLAY", ":0")).encode())
        if not self.d:
            raise RuntimeError("cannot open the X display for the deadman key")
        self.code = x.XKeysymToKeycode(self.d, 0x20)

    def held(self) -> bool:
        try:
            keys = (ctypes.c_char * 32)()
            with self._xmu:
                self.x.XQueryKeymap(self.d, keys)
            return bool(keys[self.code // 8][0] & (1 << (self.code % 8)))
        except Exception:
            return False


class AutoDeadman(Deadman):
    """Autonomous mode (no hold-to-run key), as the operator requested. Motion is allowed UNLESS the operator stops it:
    ESC physically held on this machine's keyboard, or the file ~/STOP_POLICY exists. The franka_ctl server still
    stops the arm within 0.5 s if this process stops sending its hold heartbeat (crash, hang, Ctrl+C)."""

    STOP_FILE = os.path.expanduser("~/STOP_POLICY")
    arm_hold_s = 0.0

    def __init__(self, display: str | None = None):
        try:
            self.keys = KeyDeadman(display)
            self.keys.code = self.keys.x.XKeysymToKeycode(self.keys.d, 0xff1b)      # Escape
        except Exception:
            self.keys = None

    def stop_requested(self) -> bool:
        return os.path.exists(self.STOP_FILE) or (self.keys is not None and self.keys.held())

    def held(self) -> bool:
        return not self.stop_requested()


class TestDeadman(Deadman):
    """Programmatic deadman for simulator tests."""

    def __init__(self, held=True):
        self.value = held

    def held(self):
        return self.value


# ----------------------------------------------------------------------------- links
class LocalLink:
    def __init__(self, robot):
        self.r = robot

    def state(self):
        return self.r.snapshot()

    def plan_joints(self, q):
        return self.r.plan("joints", {"q": [float(v) for v in q]})

    def plan_path(self, W, duration=0.0):
        return self.r.plan("path", {"q": [[float(v) for v in q] for q in W], "duration": float(duration)})

    def execute(self, pid):
        self.r.hold()
        self.r.execute(pid)

    def stream(self, W, age_s=0.0, time_scale=1.0):
        self.r.hold()
        return self.r.stream({"q": [[float(v) for v in q] for q in W], "age_s": float(age_s), "time_scale": float(time_scale)})

    def hold(self):
        self.r.hold()

    def stop(self, why="stop"):
        self.r.stop(why)

    def set_speed(self, v):
        self.r.set_speed(v)

    def gripper(self, action, **args):
        return self.r.gripper_action(action, args)

    def recover(self):
        return self.r.node_action("recover")

    def close(self):
        pass


class WsLink:
    """Pilot of the running franka_ctl server. Closing the socket makes the server stop the arm."""

    def __init__(self, robot="ada", url="https://127.0.0.1:8800", name="policy", claim=True):
        import requests
        import urllib3
        import yaml
        from websockets.sync.client import connect
        urllib3.disable_warnings()
        sec = yaml.safe_load(open(os.path.join(FRANKA_CTL, "config", "secrets.yaml")))
        s = requests.Session()
        s.verify = False
        r = s.post(url + "/api/login", json={"name": name, "password": sec["gui_password"]}, timeout=5)
        r.raise_for_status()
        kw = {}
        if url.startswith("https"):
            ctx = ssl.create_default_context()
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
            kw["ssl"] = ctx
        self.ws = connect(url.replace("http", "ws", 1) + "/ws", additional_headers={"Cookie": "fc_session=" + s.cookies.get("fc_session")}, **kw)
        self.robot, self._state, self._replies, self._rid = robot, None, {}, 0
        self._lock, self._cv, self.alive = threading.Lock(), threading.Condition(), True
        threading.Thread(target=self._reader, daemon=True).start()
        t = time.time()
        while self._state is None and time.time() - t < 5:
            time.sleep(0.02)
        if self._state is None:
            raise RuntimeError("no state from the franka_ctl server")
        if claim:
            self._call("claim")

    def _reader(self):
        try:
            for raw in self.ws:
                m = json.loads(raw)
                with self._cv:
                    if m.get("type") == "state":
                        self._state = (time.time(), m)
                    else:
                        self._replies[m.get("rid")] = m
                    self._cv.notify_all()
        finally:
            self.alive = False
            with self._cv:
                self._cv.notify_all()

    def _send(self, op, **args):
        with self._lock:
            self._rid += 1
            self.ws.send(json.dumps({"op": op, "rid": self._rid, "robot": self.robot, **args}))
            return self._rid

    def _call(self, op, timeout=45.0, **args):
        rid = self._send(op, **args)
        with self._cv:
            if not self._cv.wait_for(lambda: rid in self._replies or not self.alive, timeout):
                raise TimeoutError(f"no reply to {op}")
            if rid not in self._replies:
                raise ConnectionError("franka_ctl connection lost")
            m = self._replies.pop(rid)
        if not m.get("ok"):
            raise RuntimeError(m.get("error", f"{op} failed"))
        return m

    def state(self):
        """The newest robot state. The server sends it 20 times a second; when it pauses (a busy moment: one such
        half-second pause ended a real run on 2026-11-28) this waits up to 3 s for the next one before giving up.
        The arm is safe meanwhile: without the heartbeats the server stops it by itself."""
        t, m = self._state
        t0 = time.time()
        while self.alive and time.time() - t > 0.5 and time.time() - t0 < 3.0:
            time.sleep(0.02)
            t, m = self._state
        if not self.alive or time.time() - t > 0.5:
            raise ConnectionError("franka_ctl state is stale (nothing from the server for 3 s)")
        return m["robots"][self.robot]

    def plan_joints(self, q):
        return self._call("plan", kind="joints", args={"q": [float(v) for v in q]})["plan"]

    def plan_path(self, W, duration=0.0):
        return self._call("plan", kind="path", args={"q": [[float(v) for v in q] for q in W], "duration": float(duration)})["plan"]

    stiff = False                                        # True: this run's moves use the robot's stiff factory controller

    def execute(self, pid):
        self._call("execute", id=pid, **({"stiff": True} if self.stiff else {}))

    def stream(self, W, age_s=0.0, time_scale=1.0):
        return self._call("stream", timeout=5.0, args={"q": [[float(v) for v in q] for q in W], "age_s": float(age_s),
                                                       "time_scale": float(time_scale)})["stream"]

    def hold(self):
        self._send("hold")

    def stop(self, why="stop"):
        self._send("stop")

    def set_speed(self, v):
        self._call("speed", value=float(v))

    def gripper(self, action, **args):
        return self._call("gripper", action=action, args=args)["msg"]

    def recover(self):
        return self._call("node", action="recover").get("msg")

    def close(self):
        try:
            self._call("release", timeout=3)
        except Exception:
            pass
        self.ws.close()


# ----------------------------------------------------------------------------- execution
def smooth_move(link, layer, deadman: Deadman, q_goal, rate: float = 0.35, log=print, tol: float = 0.010) -> dict:
    """Joint move to q_goal as long interpolated trajectories (the server's "path" move: one smooth acceleration and
    deceleration each), instead of a chain of short stop-and-go segments. The straight joint line is cut into
    waypoints 0.05 rad apart, vetted by layer.vet_path(), and timed at `rate` rad/s of the fastest joint. One path
    covers up to the layer's span cap (1.2 rad): home -> start pose takes two. Returns {"done", "why", "paths"}."""
    q_goal, paths, last_gap = np.asarray(q_goal, float), 0, None
    for _ in range(12):
        q = np.array(link.state()["q"], float)
        gap = float(np.max(np.abs(q_goal - q)))
        # A compliant arm settles a few mrad off its target (5 mrad measured on Ada at 600 Nm/rad, about 2 mm at the
        # hand): arrived when within 10 mrad, or when another move no longer brings it closer.
        if gap < tol or (last_gap is not None and gap < 0.03 and gap > last_gap - 0.002):
            return {"done": True, "why": "finished", "paths": paths, "gap_rad": gap}
        last_gap = gap
        n = int(np.ceil(gap / 0.05))
        W = np.array([q + (i / n) * (q_goal - q) for i in range(1, n + 1)])
        v = layer.vet_path(q, W)
        if not v.ok:
            return {"done": False, "why": "blocked by the safety layer: " + "; ".join(v.reasons), "paths": paths}
        span = float(np.max(np.abs(v.path.q_goal - q)))
        dur = max(1.0, span / rate)
        log(f"  smooth move {paths + 1}: {span:.2f} rad in {dur:.1f} s  [{v}]")
        r = run_segment(link, deadman, v.path, duration=dur)
        paths += 1
        if r["why"] != "finished":
            return {"done": False, "why": r["why"], "paths": paths}
    return {"done": False, "why": "goal not reached in 12 paths", "paths": paths}



def stream_path(link, deadman: Deadman, path: SafePath, age_s: float, time_scale: float) -> dict:
    """Hand one vetted policy path to the continuous stream (franka_ctl `stream` -> arm_node `splice`): the arm keeps
    moving and takes the new path over a moment ahead of where it is. Only sealed paths from the safety layer."""
    if not isinstance(path, SafePath) or not path.sealed or path.waypoints is None:
        raise PermissionError("stream_path only sends paths produced by PolicySafetyLayer.vet_path()")
    if not deadman.held():
        raise RuntimeError("deadman released")
    return link.stream(path.waypoints, age_s, time_scale)


def run_segment(link, deadman: Deadman, path: SafePath, timeout_s: float = 30.0, log=print, duration: float = 0.0) -> dict:
    """Execute one vetted segment. Returns {"done": bool, "why": str, "server": the server's safety report}."""
    if not isinstance(path, SafePath) or not path.sealed:
        raise PermissionError("run_segment only executes paths produced by PolicySafetyLayer.vet()")
    st = link.state()
    q = np.array(st["q"], float)
    if np.max(np.abs(q - path.q_start)) > 0.02:
        return {"done": False, "why": "robot moved since the path was vetted", "server": None}
    if st.get("moving"):
        return {"done": False, "why": "robot is already moving", "server": None}
    hold = float(getattr(deadman, "arm_hold_s", ARM_HOLD_S))         # autonomous mode: no key, so no hold delay
    if (hold > 0 and not deadman.held_for(hold, timeout=hold + 0.5)) or not deadman.held():
        return {"done": False, "why": f"deadman not held continuously for {hold} s", "server": None}
    try:
        if path.waypoints is not None:                       # one smooth trajectory through the policy's targets
            plan = link.plan_path(path.waypoints, duration)
        else:
            plan = link.plan_joints(path.q_goal)             # second layer: the server's own filter and checks
    except Exception as e:                                   # refused by the server: nothing moves
        return {"done": False, "why": f"server refused the plan: {e}", "server": None}
    rep = plan.get("safety", {})
    if not deadman.held():
        return {"done": False, "why": "deadman released before start", "server": rep}
    try:
        link.execute(plan["id"])
    except Exception as e:
        return {"done": False, "why": f"server refused to execute: {e}", "server": rep}
    t0, started, why = time.time(), False, "finished"
    timeout_s = max(timeout_s, float(plan.get("T_nom", 0.0)) + 10.0) if isinstance(plan, dict) else timeout_s
    while True:
        if deadman.held():
            link.hold()
        else:
            link.stop("deadman released")
            why = "deadman released"
        time.sleep(0.02)
        moving = bool(link.state().get("moving"))
        started = started or moving
        if not moving and (started or time.time() - t0 > 1.5):
            break
        if time.time() - t0 > timeout_s:
            link.stop("segment timeout")
            why = "timeout"
            break
    st_end = link.state()
    q_end = np.array(st_end["q"], float)
    reached = float(np.max(np.abs(q_end - path.q_goal)))
    if st_end.get("node") == "FAULT" or st_end.get("errors"):
        why = f"robot fault (arm_node {st_end.get('node')}, errors {st_end.get('errors')})"
    elif why == "finished" and not started and float(np.max(np.abs(q_end - q))) < 1e-3:
        why = "no motion: the controller did not start the segment"
    return {"done": why == "finished" and (reached < 0.02 or bool(rep.get("blocked") or rep.get("modified"))),
            "why": why, "server": rep, "goal_error_rad": reached}
