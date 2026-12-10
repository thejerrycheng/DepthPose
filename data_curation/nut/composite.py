"""Human video -> robot video for one nut_* episode (counterpart of data_curation.stack.composite), with data_curation.nut.render.compose.

    ML2_STACK_BATCH=nut python -m data_curation.nut.composite --fit          # nut colour map from the nut at rest -> nut_appearance.json
    ML2_STACK_BATCH=nut python -m data_curation.nut.composite [trials]       # -> processed/<trial>/composite/{robot,side}.mp4, frames_policy.npy
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.inpaint import write_video
from data_curation.nut.measure import static_white, white_obs
from data_curation.nut.render import NutAppearance, NutFranka, compose, render_classes, to_policy
from data_curation.stack import common as S
from data_curation.stack.episode import RATE_HZ


def fit_appearance(ren):
    sc = S.load_scene()
    model, static = S.gripper_model(), static_white(sc)
    X, Y = [], []
    for n in S.stack_trials()[::2]:
        d = C.PROCESSED_DIR / n
        if not (d / "episode.npz").exists():
            continue
        ep = np.load(d / "episode.npz")
        tr, grip = Trial.open(n), dict(np.load(d / "gripper.npz"))
        K = len(ep["t"])
        for k in list(range(0, 6, 2)) + list(range(K - 6, K, 2)):             # nut at rest (before the grasp / after the fall)
            j = int(ep["rgb_index"][k])
            f, w, ex = white_obs(tr, j, sc, grip, model, static, largest=False)
            small, cov = render_classes(ren, ep["q"][k], float(ep["width_m"][k]), ep["T_world_yellow"][k])
            m = (cov[2][..., 0] > 0.99) & ~ex
            m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            X.append(small[m]); Y.append(f[m])
    X, Y = np.concatenate(X).astype(np.float64), np.concatenate(Y).astype(np.float64)
    A = np.c_[X, np.ones(len(X))]
    M = np.linalg.lstsq(A, Y, rcond=None)[0].T
    err = np.abs(A @ M.T - Y).mean()
    out = {"M": M.tolist(), "pixels": int(len(X)), "mae_grey": float(err), "mae_identity": float(np.abs(X - Y).mean())}
    (S.SCENE_DIR / "nut_appearance.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "M"}))


def process(name, ren, app, scene, verbose=True):
    tr = Trial.open(name)
    d = C.PROCESSED_DIR / name
    ep = dict(np.load(d / "episode.npz"))
    bg = scene["bg"]
    K = len(ep["t"])
    robot_v, side_v = [], []
    policy = np.zeros((K, 192, 320, 3), np.uint8)
    for k in range(K):
        frame = S.rgb_half(tr, int(ep["rgb_index"][k]))
        out = compose(ren, bg, ep["q"][k], float(ep["width_m"][k]), ep["T_world_yellow"][k], app)
        robot_v.append(out)
        side_v.append(np.concatenate([frame, out], 1))
        policy[k] = to_policy(out)
    out_dir = d / "composite"
    out_dir.mkdir(exist_ok=True)
    write_video(out_dir / "robot.mp4", robot_v, RATE_HZ)
    write_video(out_dir / "side.mp4", side_v, RATE_HZ)
    np.save(out_dir / "frames_policy.npy", policy)
    m = {"samples": K, "policy_image": [192, 320]}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    if verbose:
        print(f"{name}: {K} frames composited", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    ren = NutFranka()
    if args.fit:
        fit_appearance(ren)
        return
    app, scene = NutAppearance(), S.load_scene()
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "episode.npz").exists():
            continue
        try:
            process(name, ren, app, scene)
        except Exception as ex:
            import traceback
            print(f"{name}: FAILED {ex}\n{traceback.format_exc()[-500:]}", flush=True)


if __name__ == "__main__":
    main()
