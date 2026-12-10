#!/usr/bin/env python3
"""Record the Magic Leap's RGB camera to a video, from the shared hub (ml2_hub.py): any number of other readers
(the GUI feed, a policy run) keep working while this records.

    <ml2ss venv python> record.py ml2 OUT.mp4 [--max-s 3600]

Stops on Ctrl-C / SIGTERM (the file is closed properly), when the hub has delivered nothing for 20 s, or after
--max-s. Beside OUT.mp4 it writes OUT.frames.jsonl: one line per video frame with the wall-clock time, the
headset's own timestamp and its tracked camera pose, so the video can be lined up with a policy run's log.
The video is H.264 with the frames' real arrival times (variable frame rate), playable while it is being written.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=("ml2",))
    ap.add_argument("out")
    ap.add_argument("--max-s", type=float, default=3600.0)
    a = ap.parse_args()
    import data_collection.ml2_hub as H

    stop = {"now": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(now=True))
    r = H.Reader(fields=("rgb",))
    ff, meta, last, n, t0, t_new = None, None, None, 0, time.time(), time.time()
    try:
        meta = open(os.path.splitext(a.out)[0] + ".frames.jsonl", "w")
        while not stop["now"] and time.time() - t0 < a.max_s:
            try:
                if not r.fresh():
                    H.ensure_hub()
                p = r.read(newer_than=last, timeout=1.0)
            except (TimeoutError, OSError, ValueError):
                p = None
                time.sleep(0.5)
            if p is None or p.rgb is None:
                if time.time() - t_new > 20.0:
                    print("no picture from the Magic Leap for 20 s: stopping", flush=True)
                    break
                continue
            last, t_new = p.n, time.time()
            if ff is None:
                h, w = p.rgb.shape[:2]
                ff = subprocess.Popen(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                     "-use_wallclock_as_timestamps", "1", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                     "-pix_fmt", "yuv420p", "-vsync", "vfr", "-movflags", "+frag_keyframe+empty_moov", a.out], stdin=subprocess.PIPE)
                print(f"recording {w}x{h} to {a.out}", flush=True)
            try:
                ff.stdin.write(p.rgb.tobytes())
            except (BrokenPipeError, OSError):
                print("the video encoder stopped", flush=True)
                break
            meta.write(json.dumps({"i": n, "t": round(t_new, 4), "pair": int(p.n), "rgb_ts": int(p.rgb_ts),
                                   "pose": [round(float(x), 6) for x in p.rgb_pose.ravel()]}) + "\n")
            n += 1
    finally:
        if ff is not None:
            try:
                ff.stdin.close()
                ff.wait(timeout=15)
            except Exception:  # noqa: BLE001
                ff.kill()
        if meta is not None:
            meta.close()
        r.close()
    print(f"recorded {n} frames in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
