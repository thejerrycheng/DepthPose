"""Replay a recorded twin rollout in the interactive MuJoCo viewer: the Franka, the table, the objects and the
planned tool path, at real time (loops; close the window to quit).

    mjpython -m real2sim.replay_viewer media/rollouts/stack_recovery.json        # macOS
    python   -m real2sim.replay_viewer media/rollouts/stack_recovery.json        # Linux

A recording is the JSON written by the rollout recorder: one entry per 30 Hz control tick with the joint angles,
the finger opening and the object poses.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

PANDA = Path(__file__).resolve().parents[1] / "assets" / "franka_emika_panda" / "panda.xml"


def build(meta):
    spec = mujoco.MjSpec.from_file(str(PANDA))
    w = spec.worldbody
    zt = meta["table_z"]
    w.add_light(pos=[0.4, -0.4, 1.6], dir=[0, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.6, 0.6, 0.01], pos=[0.45, 0, zt - 0.01], rgba=[0.12, 0.12, 0.13, 1])
    objects = []
    if meta.get("nut_boxes"):                                   # nut assembly: the nut (moving) and the peg (static)
        for name, boxes, rgba in (("yellow", meta["nut_boxes"], [0.93, 0.93, 0.92, 1]), ("blue", meta["peg_boxes"], [0.96, 0.55, 0.12, 1])):
            b = w.add_body(name=name, mocap=True)
            for bx in boxes:
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=bx["h"], pos=bx["c"], rgba=rgba, contype=0, conaffinity=0)
            objects.append(name)
    else:                                                        # cubes (pick and place: the mark, drawn flat)
        e = meta["edge"] / 2
        for name, rgba in (("yellow", [0.95, 0.85, 0.25, 1]), ("blue", [0.15, 0.35, 0.85, 1])):
            b = w.add_body(name=name, mocap=True)
            flat = meta.get("task") == "place" and name == "blue"
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[e, e, 0.0005 if flat else e], rgba=[0.9, 0.2, 0.2, 1] if flat else rgba,
                       contype=0, conaffinity=0)
            objects.append(name)
    return spec.compile(), objects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    D = json.loads(Path(a.recording).read_text())
    meta, states = D["meta"], D["states"]
    model, objects = build(meta)
    data = mujoco.MjData(model)
    mid = {n: model.body(n).mocapid[0] for n in objects}
    finger = [model.joint(n).qposadr[0] for n in ("finger_joint1", "finger_joint2")]
    dt = 1.0 / meta.get("rate", 30) / a.speed
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.35, -0.15, 0.05]; v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, -125, -25
        while v.is_running():
            for s in states:
                t0 = time.time()
                data.qpos[:7] = s["q"]
                data.qpos[finger] = s["width"] / 2
                for n in objects:
                    if n in s:
                        x, y, z, w_ = s[n]["quat"]
                        data.mocap_pos[mid[n]] = s[n]["pos"]; data.mocap_quat[mid[n]] = [w_, x, y, z]
                mujoco.mj_forward(model, data)
                v.sync()
                if not v.is_running():
                    break
                time.sleep(max(0.0, dt - (time.time() - t0)))
            time.sleep(1.0)


if __name__ == "__main__":
    main()
