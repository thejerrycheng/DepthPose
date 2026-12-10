#!/usr/bin/env python3
"""Real-time RGB feed from a Magic Leap 2 running the MagicLeapExplore app.

The app serves depth on TCP 50000 and H.264 RGB on TCP 50001. This script starts
the app over adb if needed, forwards the port over USB, and decodes with the
ml2ss library (ml2ss/ in this repository):

    python ml2_live.py        # window, q/Esc quits
    python ml2_live.py --no-view

    from data_collection.ml2_live import ML2Camera
    with ML2Camera() as cam:
        while True:
            frame, pose, t_ns = cam.read()   # newest BGR frame (H, W, 3), 4x4 pose, device timestamp
            ...run inference...
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time

FREE_CPUS = {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17}  # free cores on duolith
try:  # before importing numpy/cv2/av so their thread pools inherit it
    os.sched_setaffinity(0, (FREE_CPUS & os.sched_getaffinity(0)) or os.sched_getaffinity(0))
except (AttributeError, OSError):
    pass

import numpy as np  # noqa: E402
import ml2ss.ml2ss as ml2ss  # noqa: E402
import ml2ss.ml2ss_lnm as ml2ss_lnm  # noqa: E402

# Prefer the platform-tools adb: mixing it with an older system adb restarts the adb server and drops the forwards.
_ADB = os.path.expanduser("~/tools/platform-tools/adb")
ADB = _ADB if os.path.exists(_ADB) else shutil.which("adb")
APP = "com.UnityTechnologies.com.unity.template.urpblank/com.unity3d.player.UnityPlayerActivity"
RGB_PORT, DEPTH_PORT = 50001, 50000
DECODE_CORE = 5  # one free core reserved for receive + H.264 decode


def adb(*args):
    return subprocess.run([ADB, *args], capture_output=True, text=True).stdout


def listening(*ports):
    out = adb("shell", "netstat -ltn")
    return all(f":{p} " in out for p in ports)


def ensure_app(*ports, timeout=30):
    """Make sure MagicLeapExplore is listening on `ports`, then forward them over USB.

    The app accepts one client per port and stops listening once that client
    disconnects, so if a port is closed the app is restarted (this drops any
    other stream currently connected to it)."""
    ports = ports or (RGB_PORT,)
    if "device" not in adb("get-state"):
        raise RuntimeError("Magic Leap 2 not visible to adb (check cable / `adb devices`)")
    if not listening(*ports):
        adb("shell", f"am force-stop {APP.split('/')[0]}; am start -n {APP}")
        t0, nudged = time.time(), False
        while not listening(*ports):
            if time.time() - t0 > timeout:
                raise RuntimeError(f"MagicLeapExplore did not open ports {ports}")
            if not nudged and time.time() - t0 > 10:   # a system overlay holds the focus and the app waits behind it
                adb("shell", "input keyevent KEYCODE_BACK")
                nudged = True
            time.sleep(0.5)
    for p in ports:
        adb("forward", f"tcp:{p}", f"tcp:{p}")


def device_clock_offset_ns():
    """Host time.time_ns() minus the headset's boot clock (best of a few adb round trips)."""
    best = None
    for _ in range(5):
        t0 = time.time_ns()
        out = adb("shell", "cat /proc/uptime").split()
        t1 = time.time_ns()
        if out and (best is None or t1 - t0 < best[0]):
            best = (t1 - t0, (t0 + t1) // 2 - int(float(out[0]) * 1e9))
    return best[1] if best else None


class ML2Camera:
    """Background receiver that always hands back the newest frame, so a slow
    consumer (inference) never builds up lag."""

    def __init__(self, width=640, height=480, fps=60, bitrate=4_000_000, host="127.0.0.1", port=RGB_PORT,
                 decode_core=DECODE_CORE):
        self.decode_core = decode_core
        self.cfg = dict(width=width, height=height, framerate=fps, bitrate=bitrate)
        self.host, self.port = host, port
        self._cond = threading.Condition()
        self._latest, self._seq, self._err, self._run = None, 0, None, False

    def __enter__(self):
        if self.host in ("127.0.0.1", "localhost"):
            ensure_app(self.port)
        self._run = True
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if not self._ready.wait(15) or self._err:
            raise RuntimeError(f"could not open the RGB stream: {self._err or 'timed out'}")
        return self

    def __exit__(self, *exc):
        self._run = False
        self._thread.join(timeout=2)
        try:
            self._client.close()
        except Exception:
            pass

    def _pin(self):
        """Give receive+decode one core to itself: this thread on `decode_core`,
        every other thread of this process on the remaining free cores."""
        core = self.decode_core
        if core is None or core not in os.sched_getaffinity(0):
            return
        rest = os.sched_getaffinity(0) - {core}
        me = threading.get_native_id()
        try:
            if rest:
                for tid in os.listdir("/proc/self/task"):
                    if int(tid) != me:
                        os.sched_setaffinity(int(tid), rest)
            os.sched_setaffinity(me, {core})
        except OSError:
            pass

    def _loop(self):
        try:
            # Pin first: the decoder's worker threads are created from this thread and inherit its core.
            self._pin()
            self._client = ml2ss_lnm.ml_rx_cv(
                self.host, self.port, mode=ml2ss.StreamMode.MODE_1, profile=ml2ss.VideoProfile.H264_MAIN,
                decoded_format="bgr24", **self.cfg)
            self._client.open()
            self._ready.set()
            while self._run:
                d = self._client.get_next_packet()
                p = d.payload
                img = np.asarray(p.image)
                if img.ndim != 3:
                    img = img.reshape(p.height, p.width, 3)
                with self._cond:
                    self._latest = (img, d.pose, d.timestamp)
                    self._seq += 1
                    self._cond.notify_all()
        except Exception as e:  # stream ended / headset unplugged
            with self._cond:
                self._err = e
                self._cond.notify_all()
            self._ready.set()

    def read(self, last_seq=None, timeout=5.0):
        """Newest (frame_bgr, pose_4x4, device_timestamp_ns). Blocks until a frame newer than the last read."""
        with self._cond:
            last = self._read_seq if last_seq is None and hasattr(self, "_read_seq") else (last_seq or 0)
            if not self._cond.wait_for(lambda: self._seq > last or self._err, timeout):
                raise TimeoutError("no frame from the headset - is it awake and the app in front?")
            if self._seq <= last:
                raise RuntimeError(f"stream stopped: {self._err}")
            self._read_seq = self._seq
            return self._latest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", default="640x480", help="WxH the app supports, e.g. 640x480 or 720x1280")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--bitrate", type=int, default=4_000_000)
    ap.add_argument("--decode-core", type=int, default=DECODE_CORE, help="CPU core dedicated to decoding")
    ap.add_argument("--no-view", action="store_true", help="print stats instead of opening a window")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    w, h = (int(x) for x in args.size.split("x"))
    if not args.no_view:
        import cv2

    with ML2Camera(w, h, args.fps, args.bitrate, decode_core=args.decode_core) as cam:
        offset = device_clock_offset_ns()
        n, t0, fps, lat = 0, time.time(), 0.0, None
        while True:
            frame, pose, t_ns = cam.read()
            n += 1
            if offset is not None:
                ms = (time.time_ns() - offset - t_ns) / 1e6
                if 0 < ms < 5000:  # otherwise the stream isn't on the boot clock
                    lat = ms if lat is None else 0.9 * lat + 0.1 * ms
            if n % 30 == 0:
                fps, t0 = 30 / (time.time() - t0), time.time()
                if args.no_view:
                    print(f"frame {n}  {frame.shape[1]}x{frame.shape[0]}  {fps:.1f} fps"
                          + (f"  latency ~{lat:.0f} ms" if lat else ""), flush=True)
            if not args.no_view:
                view = frame.copy()
                label = f"ML2 live  {fps:.0f} fps" + (f"  ~{lat:.0f} ms" if lat else "")
                cv2.putText(view, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Magic Leap 2", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_frames and n >= args.max_frames:
                break


if __name__ == "__main__":
    main()
