#!/usr/bin/env python3
"""One connection to the Magic Leap 2, any number of readers.

The headset app (MagicLeapExplore) serves each stream to ONE client per launch, so the GUI's camera tile and a policy
could never watch at the same time. The hub is the single client: it receives and decodes depth + colour once
(ml2_rgbd_sync.RGBDStream: 640 x 480 colour at 60 Hz, raw depth at 30 Hz), pairs each new depth frame with the colour
frame nearest in device time, and keeps the newest pair in shared memory. Readers map that memory and take the newest
pair whenever they want one; a slow reader never delays the hub or another reader.

    <ml2ss venv python> ml2_hub.py serve            the hub (started on demand by any reader; one instance only)
    <ml2ss venv python> ml2_hub.py view rgb|depth   JPEG frames on stdout, for the franka_ctl camera tile
    python ml2_hub.py status | stop

    from data_collection.ml2_hub import HubStream                   # drop-in for RGBDStream in ML2PolicyCamera (numpy only)
    with HubStream() as s:
        stamp, d = s.depth.get_most_recent_frame()  # d.timestamp, d.pose, d.payload.depth, d.payload.ab
        _, r = s.rgb.get_nearest(d.timestamp)       # r.timestamp, r.pose, r.payload.image (BGR)

Behaviour
  - Started by the first reader, detached from it; stops by itself `--idle` seconds after the last read (default
    120 s), so the headset is not left streaming.
  - If the stream stalls (headset asleep, app closed, cable) the hub restarts the app and reconnects by itself.
    Each (re)connection has a new `epoch`. The headset's world frame may be re-created with the app, so a
    HubStream raises instead of silently continuing across an epoch change: a policy aligned to the old world
    must be restarted. The viewer just carries on.
  - Everything lives in /dev/shm/ml2_hub_<uid>/: frame.bin (the pair), status.json, hub.log, lock.
"""
import fcntl
import json
import mmap
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get("ML2_HUB_DIR", f"/dev/shm/ml2_hub_{os.getuid()}")
FRAME, STATUS, LOG, LOCK = (os.path.join(DIR, n) for n in ("frame.bin", "status.json", "hub.log", "lock"))
PY = os.environ.get("ML2SS_PY", sys.executable)

HDR = 4096                   # header bytes; arrays follow
O_SEQ, O_BEAT, O_N, O_TS_RGB, O_TS_DEP, O_POSE_RGB, O_POSE_DEP, O_USED, O_EPOCH, O_META = 0, 8, 16, 24, 32, 40, 168, 296, 304, 1024
STALE_S = 2.5                # a hub whose heartbeat is older than this is treated as gone
FIELDS = ("rgb", "depth", "ab")


# ----------------------------------------------------------------------------- shared layout
def _layout(arrays):
    meta, off = {}, HDR
    for name in FIELDS:
        a = arrays[name]
        meta[name] = {"shape": list(a.shape), "dtype": a.dtype.str, "offset": off}
        off += a.nbytes
    return meta, off


class _Map:
    """The mapped pair file. Numpy views into it, one per array."""

    def __init__(self, path, write):
        self.f = open(path, "r+b")
        self.ino = os.fstat(self.f.fileno()).st_ino
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_WRITE)
        n, = struct.unpack_from("<I", self.mm, O_META)
        self.meta = json.loads(bytes(self.mm[O_META + 4:O_META + 4 + n]))
        self.v = {k: np.frombuffer(self.mm, dtype=np.dtype(m["dtype"]), count=int(np.prod(m["shape"])), offset=m["offset"]).reshape(m["shape"])
                  for k, m in self.meta.items()}
        self.write = write

    def get(self, off, fmt="<Q"):
        return struct.unpack_from(fmt, self.mm, off)[0]

    def put(self, off, val, fmt="<Q"):
        struct.pack_into(fmt, self.mm, off, val)

    def close(self):
        self.v = {}
        try:
            self.mm.close()
        except BufferError:                               # a caller still holds a view; the mapping goes with the process
            pass
        self.f.close()


# ----------------------------------------------------------------------------- reader side (numpy only)
class Pair:
    __slots__ = ("n", "epoch", "rgb", "depth", "ab", "rgb_ts", "depth_ts", "rgb_pose", "depth_pose")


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
        return pid if "ml2_hub" in open(f"/proc/{pid}/cmdline").read() else 0
    except (OSError, ValueError):
        return 0


def ensure_hub(wait_s=45.0, args=()):
    """Start the hub unless one is running (detached: it is not a child of the caller and outlives it)."""
    os.makedirs(DIR, mode=0o700, exist_ok=True)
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
        tail = "".join(open(LOG, errors="replace").readlines()[-6:]).strip()
    except OSError:
        tail = ""
    raise TimeoutError(f"the Magic Leap hub delivered no frame in {wait_s:.0f} s ({status().get('note', '')})\n{tail}")


class Reader:
    """Newest pair from the hub. read() copies only the fields asked for."""

    def __init__(self, fields=FIELDS, start=True, wait_s=45.0):
        self.fields, self.m, self.last_n = tuple(fields), None, -1
        if start:
            ensure_hub(wait_s)
        self._open()

    def _open(self):
        if self.m is not None:
            self.m.close()
        self.m = _Map(FRAME, write=False)

    def fresh(self):
        return time.time() - self.m.get(O_BEAT, "<d") < STALE_S

    def peek(self):
        """(pair number, epoch) without copying a picture. Follows a hub that re-created the file."""
        try:
            if os.stat(FRAME).st_ino != self.m.ino:
                self._open()
        except OSError:
            pass
        return self.m.get(O_N), self.m.get(O_EPOCH, "<d")

    def read(self, newer_than=None, timeout=3.0):
        """The newest pair; with newer_than=n waits (up to timeout) for a pair after n. None on timeout."""
        t0 = time.time()
        while True:
            m = self.m
            s1 = m.get(O_SEQ)
            n, _ = self.peek()
            if m is self.m and not s1 & 1 and n > 0 and (newer_than is None or n != newer_than):
                p = Pair()
                p.n, p.epoch = n, m.get(O_EPOCH, "<d")
                for k in FIELDS:
                    setattr(p, k, np.array(m.v[k]) if k in self.fields else None)
                p.rgb_ts, p.depth_ts = m.get(O_TS_RGB), m.get(O_TS_DEP)
                p.rgb_pose = np.frombuffer(m.mm, np.float64, 16, O_POSE_RGB).reshape(4, 4).copy()
                p.depth_pose = np.frombuffer(m.mm, np.float64, 16, O_POSE_DEP).reshape(4, 4).copy()
                if m.get(O_SEQ) == s1:                    # nothing was written while we copied
                    m.put(O_USED, time.time(), "<d")      # tells the hub somebody is still reading
                    self.last_n = n
                    return p
                continue
            if time.time() - t0 > timeout:
                return None
            time.sleep(0.001)

    def close(self):
        if self.m is not None:
            self.m.close()
            self.m = None


class _Packet:
    def __init__(self, timestamp, pose, **payload):
        self.timestamp, self.pose = timestamp, pose
        self.payload = type("Payload", (), payload)()


class HubStream:
    """Drop-in for ml2_rgbd_sync.RGBDStream where ML2PolicyCamera uses it: .depth.get_most_recent_frame() and
    .rgb.get_nearest(). The pairing (newest depth, nearest colour) is the hub's, the same rule the policy camera used."""

    def __init__(self, wait_s=45.0):
        self.wait_s, self.reader, self.pair, self.epoch = wait_s, None, None, None
        self.depth, self.rgb = self._Depth(self), self._Rgb(self)

    def __enter__(self):
        self.reader = Reader(wait_s=self.wait_s)
        return self

    def __exit__(self, *exc):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def _newest(self):
        r = self.reader
        n, epoch = r.peek()
        if self.epoch is None:
            self.epoch = epoch
        if epoch != self.epoch:
            raise RuntimeError("the Magic Leap stream was restarted during this run: the headset may have a new world "
                               "frame, so the camera alignment is no longer valid. Start the run again.")
        if self.pair is None or n != self.pair.n:
            p = r.read(timeout=0.05)
            if p is not None and p.epoch == self.epoch:
                self.pair = p
        return self.pair

    class _Depth:
        def __init__(self, s):
            self.s = s

        def get_most_recent_frame(self):
            p = self.s._newest()
            if p is None:
                return None, None
            return p.n, _Packet(p.depth_ts, p.depth_pose, depth=p.depth, ab=p.ab)

        def get_source_status(self):
            return self.s.reader is not None and self.s.reader.fresh()

    class _Rgb:
        def __init__(self, s):
            self.s = s

        def get_nearest(self, timestamp):
            p = self.s.pair
            if p is None:
                return None, None
            return p.n, _Packet(p.rgb_ts, p.rgb_pose, image=p.rgb)

        def get_source_status(self):
            return self.s.reader is not None and self.s.reader.fresh()


# ----------------------------------------------------------------------------- hub side
def _descendants(pid):
    out = []
    try:
        kids = open(f"/proc/{pid}/task/{pid}/children").read().split()
    except OSError:
        kids = []
    for k in kids:
        out += _descendants(int(k)) + [int(k)]
    return out


def _kill_children():
    """ml2ss's own shutdown can hang, and a receiver left behind keeps the headset's one-client stream busy."""
    for k in _descendants(os.getpid()):
        try:
            os.kill(k, signal.SIGKILL)
        except OSError:
            pass


class _Hub:
    def __init__(self, idle_s, fake):
        self.idle_s, self.fake, self.m, self.seq, self.n = idle_s, fake, None, 0, 0
        self.epoch, self.t_status, self.rate_t, self.rate_n, self.fps = time.time(), 0.0, time.time(), 0, 0.0
        self.t_start = self.used0 = time.time()

    def say(self, state, note="", force=False):
        now = time.time()
        if not force and now - self.t_status < 0.5:
            return
        self.t_status = now
        tmp = STATUS + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"state": state, "note": note, "pid": os.getpid(), "t": now, "pairs": self.n, "fps": round(self.fps, 1),
                       "epoch": self.epoch, "fake": self.fake, "idle_s": self.idle_s}, f)
        os.replace(tmp, STATUS)

    def _create(self, arrays):
        meta, size = _layout(arrays)
        blob = json.dumps(meta).encode()
        tmp = FRAME + ".tmp"
        with open(tmp, "wb") as f:
            f.truncate(size)
            f.seek(O_META)
            f.write(struct.pack("<I", len(blob)) + blob)
        os.replace(tmp, FRAME)                            # readers notice the new inode and re-map
        if self.m is not None:
            self.m.close()
        self.m = _Map(FRAME, write=True)
        self.m.put(O_USED, self.used0, "<d")
        self.seq = 0

    def publish(self, arrays, rgb_ts, depth_ts, rgb_pose, depth_pose):
        if self.m is None or any(list(arrays[k].shape) != self.m.meta[k]["shape"] or arrays[k].dtype.str != self.m.meta[k]["dtype"] for k in FIELDS):
            self._create(arrays)
        m = self.m
        self.seq += 1
        m.put(O_SEQ, self.seq)                            # odd: a write is in progress
        for k in FIELDS:
            m.v[k][...] = arrays[k]
        self.n += 1
        m.put(O_N, self.n)
        m.put(O_TS_RGB, int(rgb_ts))
        m.put(O_TS_DEP, int(depth_ts))
        m.mm[O_POSE_RGB:O_POSE_RGB + 128] = np.asarray(rgb_pose, np.float64).reshape(16).tobytes()
        m.mm[O_POSE_DEP:O_POSE_DEP + 128] = np.asarray(depth_pose, np.float64).reshape(16).tobytes()
        m.put(O_EPOCH, self.epoch, "<d")
        m.put(O_BEAT, time.time(), "<d")
        self.seq += 1
        m.put(O_SEQ, self.seq)                            # even: consistent
        self.rate_n += 1
        now = time.time()
        if now - self.rate_t >= 1.0:
            self.fps, self.rate_t, self.rate_n = self.rate_n / (now - self.rate_t), now, 0
        self.say("streaming", f"{self.fps:.0f} pairs/s")

    def idle(self):
        """True when nobody has read for idle_s (and the hub itself is at least that old)."""
        now = time.time()
        used = self.m.get(O_USED, "<d") if self.m is not None else self.used0
        return now - max(used, self.t_start) > self.idle_s

    # ---- sources
    def run_fake(self):
        k = 0
        while not self.idle():
            k += 1
            rgb = np.zeros((480, 640, 3), np.uint8)
            rgb[:, :, 1] = 60
            rgb[:, (4 * k) % 640:(4 * k) % 640 + 20] = (40, 200, 255)
            depth = np.full((480, 544), 0.5 + 0.2 * np.sin(k / 15.0), np.float32)
            ab = np.full((480, 544), 300.0, np.float32)
            T = np.eye(4)
            T[0, 3] = k * 1e-3
            ts = time.time_ns()
            self.publish({"rgb": rgb, "depth": depth, "ab": ab}, ts, ts, T, T)
            time.sleep(1 / 30)

    def run_live(self):
        from data_collection.ml2_rgbd_sync import DEPTH_PROFILES, RGBDStream  # needs the ml2ss environment (PyAV)
        self.say("connecting", "starting the app / opening the streams", force=True)
        with RGBDStream(depth_profile=DEPTH_PROFILES["raw"]) as cam:
            self.epoch = time.time()                      # a new connection: possibly a new headset world frame
            last, t_frame, first = None, time.time(), True
            while True:
                for name, sink in (("RGB", cam.rgb), ("depth", cam.depth)):
                    if not sink.get_source_status():
                        raise RuntimeError(f"{name} stream stopped: {str(sink.get_source_string()).strip()[-200:]}")
                stamp, d = cam.depth.get_most_recent_frame()
                now = time.time()
                if d is None or stamp == last:
                    if now - t_frame > (30.0 if first else 5.0):      # the first frames take about 10 s
                        raise TimeoutError("no frame from the headset" + ("" if first else " for 5 s"))
                    if self.idle():
                        return
                    self.say("connecting" if first else "streaming", "waiting for the first frame" if first else f"{self.fps:.0f} pairs/s")
                    time.sleep(0.001)
                    continue
                last = stamp
                _, r = cam.rgb.get_nearest(d.timestamp)
                if r is None:
                    continue
                img = np.asarray(r.payload.image)
                if img.ndim != 3:
                    img = img.reshape(int(r.payload.height), int(r.payload.width), 3)
                self.publish({"rgb": np.ascontiguousarray(img), "depth": np.ascontiguousarray(d.payload.depth),
                              "ab": np.ascontiguousarray(d.payload.ab)}, r.timestamp, d.timestamp, r.pose, d.pose)
                t_frame, first = now, False
                if self.idle():
                    return


def serve(idle_s=120.0, fake=False):
    os.makedirs(DIR, mode=0o700, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another hub is already running", flush=True)
        return 0
    hub = _Hub(idle_s, fake)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    print(f"[{time.strftime('%F %T')}] hub {os.getpid()} starting ({'fake' if fake else 'live'}), idle stop after {idle_s:.0f} s", flush=True)
    why = "idle: nobody is reading"
    try:
        while True:
            try:
                hub.run_fake() if fake else hub.run_live()
                break                                     # returned: idle
            except (SystemExit, KeyboardInterrupt):
                why = "stopped"
                break
            except Exception as e:  # noqa: BLE001 - stream trouble: reconnect
                print(f"[{time.strftime('%F %T')}] {type(e).__name__}: {e}; reconnecting", flush=True)
                hub.say("reconnecting", f"{type(e).__name__}: {str(e)[:160]}", force=True)
                _kill_children()
                if hub.idle():
                    break
                time.sleep(2.0)
    finally:
        print(f"[{time.strftime('%F %T')}] hub {os.getpid()} ending: {why}", flush=True)
        hub.say("stopped", why, force=True)
        try:
            os.remove(FRAME)
        except OSError:
            pass
        _kill_children()
    os._exit(0)                                           # never wait for ml2ss's own shutdown


# ----------------------------------------------------------------------------- GUI viewer
def view(kind, fps=30.0, width=640, brighten=True, max_depth=1.0):
    """JPEG frames back to back on stdout: what franka_ctl/server/camera.py expects from a camera command."""
    import cv2
    out, period, last, lut = sys.stdout.buffer, 1.0 / fps, None, {}
    r = None
    try:
        while True:
            t0 = time.time()
            try:
                if r is None:
                    r = Reader(fields=("rgb",) if kind == "rgb" else ("depth",))
                elif not r.fresh():                       # the hub stopped (idle, or killed): bring it back
                    ensure_hub()
                p = r.read(newer_than=last, timeout=1.0)
            except (TimeoutError, OSError, ValueError):
                r, p = None, None
                time.sleep(1.0)
            if p is not None:
                last = p.n
                if kind == "rgb":
                    img = p.rgb
                    if brighten:                          # gamma from the picture's own mean: dark rooms become readable
                        mean = float(cv2.cvtColor(cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).mean()) / 255.0
                        if 0.002 < mean < 0.38:
                            g = round(float(np.clip(np.log(0.42) / np.log(mean), 0.3, 1.0)), 2)
                            if g not in lut:
                                lut[g] = (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8)
                            img = cv2.LUT(img, lut[g])
                else:
                    z = np.asarray(p.depth, np.float32)
                    ok = np.isfinite(z) & (z > 0.05)
                    g = np.zeros(z.shape, np.uint8)
                    g[ok] = np.clip(255 * (1.0 - z[ok] / max_depth), 1, 255).astype(np.uint8)
                    img = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
                    img[~ok] = 0
                if img.shape[1] > width:
                    img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
                ok_, jpg = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, 72])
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
    s.add_argument("--fake", action="store_true", help="synthetic frames, no headset (tests)")
    v = sub.add_parser("view")
    v.add_argument("kind", choices=("rgb", "depth"))
    v.add_argument("--fps", type=float, default=30.0)
    v.add_argument("--width", type=int, default=640)
    v.add_argument("--no-brighten", action="store_true")
    sub.add_parser("status")
    sub.add_parser("stop")
    a = ap.parse_args()
    if a.cmd == "serve":
        return serve(a.idle, a.fake)
    if a.cmd == "view":
        return view(a.kind, a.fps, a.width, not a.no_brighten)
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
        return 0
    pid = hub_pid()
    if pid:
        os.kill(pid, signal.SIGTERM)
    print(f"stopped hub {pid}" if pid else "no hub running")
    return 0


if __name__ == "__main__":
    sys.exit(main())
