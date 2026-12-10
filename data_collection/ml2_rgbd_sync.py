#!/usr/bin/env python3
"""Timestamp-synchronised RGB + depth from a Magic Leap 2 (MagicLeapExplore app).

Same nearest-timestamp pattern as ml2ss-ml2ss_updated/rgb_depth_yes_sync.py:
each sensor is received and decoded in its own process with a ring buffer
(ml2ss_mp.stream); the newest frame of the anchor sensor is paired with the
buffered frame of the other sensor whose device timestamp is closest.

    python ml2_rgbd_sync.py            # windows, q/Esc quits
    python ml2_rgbd_sync.py --no-view  # print sync stats

    from data_collection.ml2_rgbd_sync import RGBDStream
    with RGBDStream() as cam:
        for rgb, depth in cam:   # ml2ss packets: .timestamp (ns), .pose, .payload
            image = rgb.payload.image            # BGR uint8
            z, ab = depth.payload.depth, depth.payload.ab
"""
import argparse
import os
import time

import data_collection.ml2_live as ml2_live  # pins this process to the free cores
from data_collection.ml2_live import DEPTH_PORT, RGB_PORT, ensure_app

import numpy as np  # noqa: E402
import ml2ss.ml2ss as ml2ss  # noqa: E402
import ml2ss.ml2ss_lnm as ml2ss_lnm  # noqa: E402
import ml2ss.ml2ss_mp as ml2ss_mp  # noqa: E402
import ml2ss.ml2ss_3dcv as ml2ss_3dcv  # noqa: E402

DEPTH_PROFILES = {"raw": ml2ss.DepthProfile.RAW, "semi_raw": ml2ss.DepthProfile.SEMI_RAW,
                  "zdepth": ml2ss.DepthProfile.ZDEPTH}
RGB_CORE, DEPTH_CORE = 5, 4  # one dedicated free core per sensor's receive + decode process


class RGBDStream:
    def __init__(self, width=640, height=480, fps=60, bitrate=4_000_000,
                 depth_profile=ml2ss.DepthProfile.SEMI_RAW, anchor="depth", max_delta_ms=20.0,
                 host="127.0.0.1", rgb_core=RGB_CORE, depth_core=DEPTH_CORE):
        self.host, self.anchor, self.max_delta_ns = host, anchor, max_delta_ms * 1e6
        self.cores = (rgb_core, depth_core)
        mode = ml2ss.StreamMode.MODE_1
        self.rgb = ml2ss_mp.stream(ml2ss_lnm.ml_rx_cv(
            host, RGB_PORT, mode=mode, width=width, height=height, framerate=fps,
            profile=ml2ss.VideoProfile.H264_MAIN, bitrate=bitrate, decoded_format="bgr24"))
        self.depth = ml2ss_mp.stream(ml2ss_lnm.ml_rx_rm_depth_sr(
            host, DEPTH_PORT, mode=mode, profile=depth_profile))
        self.rejected = 0

    def __enter__(self):
        if self.host in ("127.0.0.1", "localhost"):
            ensure_app(DEPTH_PORT, RGB_PORT)
        # Child processes inherit the affinity in force when they are started, so
        # narrow it to one core per sensor while opening, then give the rest back.
        free = os.sched_getaffinity(0)
        for sink, core in ((self.rgb, self.cores[0]), (self.depth, self.cores[1])):
            if core in free:
                os.sched_setaffinity(0, {core})
            sink.open()
        os.sched_setaffinity(0, (free - set(self.cores)) or free)
        return self

    def __exit__(self, *exc):
        for sink in (self.rgb, self.depth):
            try:
                sink.close()
            except Exception:
                pass

    def __iter__(self):
        """Yield (rgb_packet, depth_packet), one per new anchor frame, nearest in time."""
        lead, follow = (self.rgb, self.depth) if self.anchor == "rgb" else (self.depth, self.rgb)
        last = None
        while True:
            for name, sink in (("RGB", self.rgb), ("depth", self.depth)):
                if not sink.get_source_status():
                    raise RuntimeError(f"{name} stream stopped:\n{sink.get_source_string()}")
            stamp, a = lead.get_most_recent_frame()
            if a is None or stamp == last:
                time.sleep(0.001)
                continue
            last = stamp
            _, b = follow.get_nearest(a.timestamp)
            if b is None:
                continue
            if abs(int(a.timestamp) - int(b.timestamp)) > self.max_delta_ns:
                self.rejected += 1
                continue
            yield (a, b) if self.anchor == "rgb" else (b, a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", default="640x480", help="RGB WxH, e.g. 640x480 or 720x1280")
    ap.add_argument("--fps", type=int, default=60, help="RGB frame rate")
    ap.add_argument("--bitrate", type=int, default=4_000_000)
    ap.add_argument("--depth-profile", choices=sorted(DEPTH_PROFILES), default="semi_raw",
                    help="depth transport: semi_raw = 8-bit, 0.2-0.9 m; raw = float32; zdepth needs pyzdepth")
    ap.add_argument("--anchor", choices=("rgb", "depth"), default="depth",
                    help="depth (30 Hz, tightest pairs) or rgb (60 Hz, each depth frame reused)")
    ap.add_argument("--max-delta-ms", type=float, default=20.0, help="reject pairs further apart than this")
    ap.add_argument("--max-depth", type=float, default=1.0, help="metres mapped to the top of the colormap")
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--snapshot", help="save the last rgb|depth view to this image on exit")
    args = ap.parse_args()
    w, h = (int(x) for x in args.size.split("x"))
    import cv2

    view, n, t0, fps, deltas = None, 0, time.time(), 0.0, []
    with RGBDStream(w, h, args.fps, args.bitrate, DEPTH_PROFILES[args.depth_profile], anchor=args.anchor, max_delta_ms=args.max_delta_ms) as cam:
        for rgb, depth in cam:
            n += 1
            delta_ms = (int(rgb.timestamp) - int(depth.timestamp)) / 1e6
            deltas.append(delta_ms)
            if n % 30 == 0:
                fps, t0 = 30 / (time.time() - t0), time.time()
                if args.no_view:
                    d = np.array(deltas[-30:])
                    z = np.asarray(depth.payload.depth)
                    print(f"pair {n}  {fps:.1f} pairs/s  rgb-depth delta mean {d.mean():+.1f} ms  "
                          f"max |{np.abs(d).max():.1f}| ms  rejected {cam.rejected}  "
                          f"depth {z.shape} {z.dtype} range {np.nanmin(z):.3f}..{np.nanmax(z):.3f}", flush=True)
            if not args.no_view or args.snapshot:
                img = np.asarray(rgb.payload.image)
                dm = ml2ss_3dcv.rm_depth_colormap(np.clip(depth.payload.depth, 0, args.max_depth), args.max_depth)
                dm = cv2.resize(dm, (int(dm.shape[1] * img.shape[0] / dm.shape[0]), img.shape[0]))
                view = np.hstack([img, dm])
                cv2.putText(view, f"RGB+depth  {fps:.0f} pairs/s  delta {delta_ms:+.1f} ms", (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if not args.no_view:
                cv2.imshow("Magic Leap 2 RGB-D (synced)", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_pairs and n >= args.max_pairs:
                break
    if args.snapshot and view is not None:
        cv2.imwrite(args.snapshot, view)


if __name__ == "__main__":
    main()
