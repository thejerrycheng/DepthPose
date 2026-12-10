#!/usr/bin/env python3
"""Smooth single-path move of Ada to a joint pose (same path as goto_pose.py --autonomous), then release the pilot seat.
    python smooth_q.py q1,q2,...,q7 [--rate 0.25]
Every path: safety_layer vet (self/table collision, tool floor, workspace, tilt, joint margins), franka_ctl collision QP,
arm_node 1 kHz check. Stop: ESC held, `touch ~/STOP_POLICY`, the GUI's STOP, or the E-stop."""
import argparse, os, sys
import numpy as np
from deployment.safety_layer import PolicySafetyLayer, Limits  # noqa: E402
from deployment.robot_link import AutoDeadman, WsLink, smooth_move  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("q"); ap.add_argument("--rate", type=float, default=0.25)
a = ap.parse_args()
goal = np.array([float(x) for x in a.q.split(",")], float)
assert goal.shape == (7,)
layer = PolicySafetyLayer.from_franka_ctl("ada")
v = layer.pose_violation(goal)
if v is not None:
    sys.exit(f"goal pose rejected by the safety layer: {v[0]}")
link = WsLink("ada", name="smooth_q", claim=False)
link._call("claim", force=True)
try:
    mover = PolicySafetyLayer.from_franka_ctl("ada", Limits(path_tcp_travel_m=0.9))
    link.set_speed(0.5)
    sm = smooth_move(link, mover, AutoDeadman(), goal, rate=a.rate)
    q = np.array(link.state()["q"], float)
    print((f"REACHED after {sm['paths']} smooth move(s). " if sm["done"] else f"STOPPED: {sm['why']}. ")
          + f"tool point {np.round(layer.arm.fk(q)[:3, 3], 3).tolist()}", flush=True)
finally:
    try:
        link._call("release")
        print("pilot seat released", flush=True)
    except Exception as e:
        print("release:", e, flush=True)
    link.close()
