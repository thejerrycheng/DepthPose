#!/usr/bin/env python3
"""One connection to the RealSense D435 beside Ada, any number of readers.

librealsense (and V4L2) give a camera to ONE program, so the GUI's camera tile and a policy run could never read it
at the same time ("Device or resource busy"). The hub is that one program: it opens colour + depth at 1280 x 720 /
30 Hz, aligns depth to the colour image and keeps the newest pair in shared memory. Readers map the memory and take
the newest pair whenever they want one; a slow reader never delays the hub or another reader.

    python d435_hub.py serve            the hub (started on demand by any reader; one instance only)
    python d435_hub.py view rgb|depth   JPEG frames on stdout, for the franka_ctl camera tile
    python d435_hub.py status | stop

    from data_collection.d435_hub import Reader                         # numpy only
    r = Reader()                                        # starts the hub if needed
    n, t, rgb, z16 = r.read(newer_than=n)               # rgb (720, 1280, 3) uint8, z16 (720, 1280) uint16 aligned to rgb
    r.meta                                              # {"K": [[...]], "depth_scale": m per unit, "serial": ...}

Behaviour
  - Started by the first reader, detached from it; stops by itself `--idle` seconds after the last read (default
    120 s), so the camera is not left streaming.
  - If the camera stalls or is unplugged the hub reopens it by itself; readers get a TimeoutError meanwhile.
  - Everything lives in /dev/shm/d435_hub_<uid>/: frame.bin (the pair), status.json, hub.log, lock, last_read.
  - The frame is published under a sequence lock: the counter is odd while the hub writes, and a reader retries a copy
    whose counter changed meanwhile, so a reader never returns a torn picture.
"""
from __future__ import annotations

import fcntl
import json
import mmap
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("D435_HUB_PYTHON", sys.executable)
SERIAL = os.environ.get("D435_SERIAL", "017322074829")       # the D435 beside Ada (the D435i 215222078673 is Joe's)
DIR = os.environ.get("D435_HUB_DIR", f"/dev/shm/d435_hub_{os.getuid()}")
FRAME, STATUS, LOG, LOCK, TOUCH = (os.path.join(DIR, n) for n in ("frame.bin", "status.json", "hub.log", "lock", "last_read"))
W, H, FPS = 1280, 720, 30
HEAD = 32                                    # seq (u64), frame number (u64), time ns (u64), reserved
RGB_N, Z_N = H * W * 3, H * W * 2
SIZE = HEAD + RGB_N + Z_N
STALE_S = 3.0
FREE_CPUS = {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17}      # duolith: the cores nobody else is pinned to


def status():
    try:
        st = json.load(open(STATUS))
    except (OSError, ValueError):
        return {"state": "off", "note": "hub not running"}
    if time.time() - float(st.get("t", 0)) > STALE_S + 2.0 and st.get("state") != "stopped":
        return dict(st, state="off", note="hub not running (stale status)")
    return st


def hub_pid():
    try:
        pid = int(json.load(open(STATUS)).get("pid", 0))
        os.kill(pid, 0)
        return pid if "d435_hub" in open(f"/proc/{pid}/cmdline").read() else 0
    except (OSError, ValueError):
        return 0


def ensure_hub(wait_s=30.0, args=()):
    """Start the hub unless one is running (detached: it is not a child of the caller and outlives it)."""
    os.makedirs(DIR, mode=0o700, exist_ok=True)
    _touch()
    if not hub_pid():
        log = open(LOG, "ab")
        subprocess.Popen(["setsid", "-f", PY, os.path.abspath(__file__), "serve", *args], cwd=HERE,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        st = status()
        if st.get("state") == "streaming" and os.path.exists(FRAME):
            return st
        time.sleep(0.2)
    try:
        tail = "".join(open(LOG, errors="replace").readlines()[-4:]).strip()
    except OSError:
        tail = ""
    raise TimeoutError(f"the RealSense hub delivered no frame in {wait_s:.0f} s ({status().get('note', '')})\n{tail}")


def _touch():
    try:
        with open(TOUCH, "a"):
            os.utime(TOUCH, None)
    except OSError:
        pass


class Reader:
    """The newest colour + aligned depth pair from the hub."""

    def __init__(self, start=True, wait_s=30.0):
        self.meta = ensure_hub(wait_s) if start else status()
        self._f = open(FRAME, "rb")
        self._ino = os.fstat(self._f.fileno()).st_ino
        self._m = mmap.mmap(self._f.fileno(), SIZE, prot=mmap.PROT_READ)
        self._touched = 0.0

    def fresh(self):
        """False once the hub has replaced the frame file (restart): open a new Reader."""
        try:
            return os.stat(FRAME).st_ino == self._ino and status().get("state") == "streaming"
        except OSError:
            return False

    def read(self, newer_than=None, timeout=3.0, depth=True):
        """-> (frame number, time [s], rgb, z16). Waits for a frame newer than `newer_than`."""
        t0 = time.time()
        if t0 - self._touched > 1.0:                           # tells the hub somebody is still reading
            _touch()
            self._touched = t0
        while True:
            s1, n, t_ns = struct.unpack_from("<QQQ", self._m, 0)
            if not (s1 & 1) and n > 0 and (newer_than is None or n > newer_than):
                rgb = np.frombuffer(self._m, np.uint8, RGB_N, HEAD).reshape(H, W, 3).copy()
                z = np.frombuffer(self._m, np.uint16, H * W, HEAD + RGB_N).reshape(H, W).copy() if depth else None
                if struct.unpack_from("<Q", self._m, 0)[0] == s1:
                    return n, t_ns * 1e-9, rgb, z
            if time.time() - t0 > timeout:
                raise TimeoutError(f"no new frame from the RealSense hub in {timeout:.0f} s ({status().get('note', status().get('state'))})")
            time.sleep(0.002)

    def close(self):
        try:
            self._m.close()
            self._f.close()
        except (OSError, ValueError, BufferError):
            pass


# ------------------------------------------------------------------------------------------------ the hub
DEPTH_OPTIONS = os.path.join(os.path.dirname(os.path.realpath(__file__)), "calib", "d435_depth_options.json")


def _depth_options(sensor, seen, rs):
    """Depth-sensor options from calib/d435_depth_options.json: {"<serial>": {"laser_power": 60, ...}} (names of
    pyrealsense2's rs.option). Applied at start and again whenever the file changes, so they can be tuned live.
    Why: with the camera's own auto exposure the black table makes it expose long and white paper then burns out,
    leaving no depth on the paper or on a cube lying on it (2026-11-28)."""
    try:
        mt = os.stat(DEPTH_OPTIONS).st_mtime
    except OSError:
        return None
    if mt == seen:
        return seen
    try:
        for k, v in (json.load(open(DEPTH_OPTIONS)).get(SERIAL) or {}).items():
            try:
                sensor.set_option(getattr(rs.option, k), float(v))
                print(f"[{time.strftime('%F %T')}] depth option {k} = {v}", flush=True)
            except Exception as e:  # noqa: BLE001 - an option this camera does not have
                print(f"[{time.strftime('%F %T')}] depth option {k}: {e}", flush=True)
    except (OSError, ValueError) as e:
        print(f"[{time.strftime('%F %T')}] depth options not read: {e}", flush=True)
    return mt


def serve(idle_s=120.0):
    import pyrealsense2 as rs
    os.makedirs(DIR, mode=0o700, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another d435_hub is already serving", flush=True)
        return
    try:
        os.sched_setaffinity(0, FREE_CPUS & os.sched_getaffinity(0) or os.sched_getaffinity(0))
    except OSError:
        pass
    epoch = time.time()

    def say(state, note="", **kw):
        tmp = STATUS + ".tmp"
        json.dump(dict(state=state, note=note, pid=os.getpid(), t=time.time(), epoch=epoch, serial=SERIAL, **kw), open(tmp, "w"))
        os.replace(tmp, STATUS)

    tmp = FRAME + ".new"                                       # a fresh file: old readers notice the new inode
    with open(tmp, "wb") as f:
        f.truncate(SIZE)
    os.replace(tmp, FRAME)
    f = open(FRAME, "r+b")
    m = mmap.mmap(f.fileno(), SIZE)
    _touch()
    n = 0
    print(f"[{time.strftime('%F %T')}] d435_hub serving {SERIAL}, idle stop after {idle_s:.0f} s", flush=True)
    try:
        while True:
            say("connecting", "opening the camera")
            pipe = rs.pipeline()
            try:
                cfg = rs.config()
                cfg.enable_device(SERIAL)
                cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, FPS)
                cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
                prof = pipe.start(cfg)
                dsens = prof.get_device().first_depth_sensor()
                scale = float(dsens.get_depth_scale())
                opt_mt = _depth_options(dsens, None, rs)
                i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                meta = {"K": [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]], "depth_scale": scale, "w": W, "h": H}
                align = rs.align(rs.stream.color)
                t_say, t_fps, k_fps, fps = 0.0, time.time(), 0, 0.0
                while True:
                    fr = align.process(pipe.wait_for_frames(3000))
                    c, d = fr.get_color_frame(), fr.get_depth_frame()
                    if not c or not d:
                        continue
                    n += 1
                    s = struct.unpack_from("<Q", m, 0)[0] + 1          # odd: writing
                    struct.pack_into("<Q", m, 0, s)
                    m[HEAD:HEAD + RGB_N] = np.asanyarray(c.get_data()).tobytes()
                    m[HEAD + RGB_N:SIZE] = np.asanyarray(d.get_data()).tobytes()
                    struct.pack_into("<QQ", m, 8, n, time.time_ns())
                    struct.pack_into("<Q", m, 0, s + 1)                 # even: complete
                    k_fps += 1
                    now = time.time()
                    if now - t_say > 0.5:
                        fps, t_fps, k_fps = k_fps / max(now - t_fps, 1e-3), now, 0
                        try:
                            idle = now - os.stat(TOUCH).st_mtime
                        except OSError:
                            idle = 0.0
                        say("streaming", "", frames=n, fps=round(fps, 1), idle_s=round(idle, 1), **meta)
                        opt_mt = _depth_options(dsens, opt_mt, rs)
                        t_say = now
                        if idle > idle_s:
                            print(f"[{time.strftime('%F %T')}] no reader for {idle_s:.0f} s: stopping", flush=True)
                            return
            except RuntimeError as e:                          # camera stalled / unplugged / busy: try again
                print(f"[{time.strftime('%F %T')}] {type(e).__name__}: {e}; reopening", flush=True)
                say("connecting", str(e)[:160])
                try:
                    if time.time() - os.stat(TOUCH).st_mtime > idle_s:
                        return
                except OSError:
                    pass
                time.sleep(2.0)
            finally:
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
    finally:
        say("stopped", "hub stopped")


def view(kind, fps=15.0, width=640, max_depth=1.5):
    """JPEG frames back to back on stdout: what franka_ctl/server/camera.py expects from a camera command."""
    import cv2
    out, period, last, r = sys.stdout.buffer, 1.0 / fps, None, None
    try:
        while True:
            t0 = time.time()
            p = None
            try:
                if r is None or not r.fresh():
                    if r is not None:
                        r.close()
                    r, last = Reader(), None
                p = r.read(newer_than=last, timeout=1.5, depth=kind == "depth")
            except (TimeoutError, OSError, ValueError):
                time.sleep(1.0)
            if p is not None:
                last = p[0]
                if kind == "rgb":
                    img = cv2.cvtColor(p[2], cv2.COLOR_RGB2BGR)
                else:
                    z = p[3].astype(np.float32) * float(r.meta.get("depth_scale", 0.001))
                    ok = z > 0.05
                    g = np.zeros(z.shape, np.uint8)
                    g[ok] = np.clip(255 * (1.0 - z[ok] / max_depth), 1, 255).astype(np.uint8)
                    img = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
                    img[~ok] = 0
                if img.shape[1] > width:
                    img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
                ok_, jpg = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok_:
                    out.write(jpg.tobytes())
                    out.flush()
            time.sleep(max(0.002, period - (time.time() - t0)))
    except (BrokenPipeError, KeyboardInterrupt):
        pass


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--idle", type=float, default=120.0, help="stop this long after the last read (s)")
    v = sub.add_parser("view")
    v.add_argument("kind", choices=("rgb", "depth"))
    v.add_argument("--fps", type=float, default=15.0)
    v.add_argument("--width", type=int, default=640)
    sub.add_parser("status")
    sub.add_parser("stop")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.idle)
    elif a.cmd == "view":
        view(a.kind, a.fps, a.width)
    elif a.cmd == "status":
        print(json.dumps(status(), indent=1))
    elif a.cmd == "stop":
        pid = hub_pid()
        if pid:
            os.kill(pid, 15)
        print("stopped" if pid else "not running")


if __name__ == "__main__":
    main()
