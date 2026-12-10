"""One consistent appearance for the cubes, fitted to the real ones.

v1 of the reconstruction took a free-standing cube from the real frame and a hand-covered cube from a
flat-shaded render, so its colour and shading changed whenever the hand came near (grasp, release, a
gripper parked next to it). Here every cube in every frame is drawn by the same model, whose colours come
from the real cubes.

Model. The cubes are uniformly coloured and matt and the lighting is fixed in the world, so the colour of
a face depends on its WORLD normal n only. To first order (ambient + directional, i.e. spherical
harmonics up to l = 1) it is linear in n:
        c(n) = a + B n            a in R^3 (RGB), B in R^(3x3),
fitted per cube colour by least squares to the median colour of every visible face of every free-standing
cube in the dataset (top faces and side faces at the yaws that occur; the over-exposed, near-white top
face of the yellow cube is part of the data and is reproduced). Faces are filled with c(n), anti-aliased
by 2x supersampling. Limitation: no spatial variation of the light (window highlight) and no cast shadow.

    python -m data_curation.stack.appearance      # -> stack_scene/appearance.json  (+ fit residuals)
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, transform
from data_curation.stack import common as S

FACES = [(ax, sg) for ax in range(3) for sg in (-1.0, 1.0)]
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def faces(T, edge):
    """Visible-or-not list of (world normal, 4 world corners in drawing order, centre)."""
    out = []
    for ax, sg in FACES:
        n = T[:3, ax] * sg
        a, b = [i for i in range(3) if i != ax]
        loc = []
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.zeros(3); p[ax], p[a], p[b] = sg, u, v
            loc.append(p * edge / 2)
        out.append((n, transform(T, np.array(loc)), T[:3, 3] + n * edge / 2))
    return out


def visible(T, edge, T_wr):
    cam = T_wr[:3, 3]
    return [(n, P) for n, P, c in faces(T, edge) if n @ (cam - c) > 0]


def collect(max_frames=4):
    scene = S.load_scene()
    T_wr = scene["T_world_rgb"]
    data = {"yellow": [], "blue": []}
    for name in S.stack_trials():
        d = C.PROCESSED_DIR / name
        if not (d / "episode.npz").exists():
            continue
        ep = np.load(d / "episode.npz")
        edge = float(np.load(d / "cubes.npz")["edge"])
        held = ep["held"].astype(bool)
        if not held.any():
            continue
        tr = Trial.open(name)
        tcp = np.einsum("ij,kjl->kil", np.array(json.loads((S.SCENE_DIR / "robot_base.json").read_text())["T_world_base"]), ep["T_base_hand"])[:, :3, 3]
        pre = [k for k in range(int(np.flatnonzero(held)[0]))
               if min(np.linalg.norm(tcp[k] - ep["T_world_" + c][k][:3, 3]) for c in S.REAL_CUBES) > 0.20
               and ep["image_stale_s"][k] < 0.05]
        for k in pre[::max(1, len(pre) // max_frames)][:max_frames]:
            frame = S.rgb_half(tr, int(ep["rgb_index"][k]))
            for cube, key in [(c, "T_world_" + c) for c in S.REAL_CUBES]:
                for n, P in visible(ep[key][k], edge, T_wr):
                    uv = S.project(T_wr, S.K_OUT, P)[0]
                    if uv.min() < 3 or uv[:, 0].max() > S.OUT_W - 4 or uv[:, 1].max() > S.OUT_H - 4:
                        continue
                    m = np.zeros(frame.shape[:2], np.uint8)
                    cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
                    m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
                    if m.sum() >= 25:
                        data[cube].append((n, np.median(frame[m], axis=0)))
    return data


def fit():
    data = collect()
    out = {}
    if S.VIRTUAL_ANCHOR:                            # no blue cube in this batch: keep the stack batch's model so the file has both keys
        prev = C.PROCESSED_DIR / "stack_scene" / "appearance.json"
        if prev.exists():
            out["blue"] = json.loads(prev.read_text())["blue"]
    for cube, rows in data.items():
        if not rows:
            continue
        N = np.array([r[0] for r in rows]); Cc = np.array([r[1] for r in rows])
        A = np.c_[np.ones(len(N)), N]
        coef, *_ = np.linalg.lstsq(A, Cc, rcond=None)              # (4, 3): rows a, Bx, By, Bz
        res = Cc - A @ coef
        up = N[:, 1] > 0.8
        out[cube] = {"coef": coef.tolist(), "samples": int(len(N)), "rms_grey": float(np.sqrt(np.mean(res ** 2))),
                     "rms_top": float(np.sqrt(np.mean(res[up] ** 2))) if up.any() else None, "rms_side": float(np.sqrt(np.mean(res[~up] ** 2))) if (~up).any() else None,
                     "top_colour": np.median(Cc[up], axis=0).tolist() if up.any() else None, "side_colour_range": [Cc[~up].min(0).tolist(), Cc[~up].max(0).tolist()] if (~up).any() else None}
    (S.SCENE_DIR / "appearance.json").write_text(json.dumps(out, indent=1))
    for cube, o in out.items():
        print(f"{cube}: {o['samples']} face samples, fit RMS {o['rms_grey']:.1f} grey levels (top {o['rms_top']:.1f}, sides {o['rms_side']:.1f}); top colour {np.round(o['top_colour']).tolist()}")
    return out


class CubePainter:
    def __init__(self):
        a = json.loads((S.SCENE_DIR / "appearance.json").read_text())
        self.coef = {k: np.array(v["coef"]) for k, v in a.items()}

        self.fixed, self.offset = {}, {}

    def calibrate_episode(self, tr, ep, edge, T_wr, tcp_world, max_frames=6):
        """Per-episode refinement from this episode's own free-standing frames (before the grasp).
        Blue cube (never moves): its visible faces get exactly their measured median colours.
        Yellow cube (rotates while carried): the global model plus this episode's mean colour offset."""
        self.fixed, self.offset = {"yellow": [], "blue": []}, {"yellow": np.zeros(3), "blue": np.zeros(3)}
        held = ep["held"].astype(bool)
        g = int(np.flatnonzero(held)[0]) if held.any() else len(held)
        pre = [k for k in range(g) if ep["image_stale_s"][k] < 0.05 and
               min(np.linalg.norm(tcp_world[k] - ep["T_world_" + c][k][:3, 3]) for c in S.REAL_CUBES) > 0.16]
        obs = {"yellow": {}, "blue": {}}
        for k in pre[::max(1, len(pre) // max_frames)][:max_frames]:
            frame = S.rgb_half(tr, int(ep["rgb_index"][k]))
            for cube, key in [(c, "T_world_" + c) for c in S.REAL_CUBES]:
                for i, (n, P) in enumerate(visible(ep[key][k], edge, T_wr)):
                    uv = S.project(T_wr, S.K_OUT, P)[0]
                    if uv.min() < 3 or uv[:, 0].max() > S.OUT_W - 4 or uv[:, 1].max() > S.OUT_H - 4:
                        continue
                    m = np.zeros(frame.shape[:2], np.uint8)
                    cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
                    m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
                    if m.sum() >= 25:
                        obs[cube].setdefault(tuple(np.round(n, 2)), []).append((n, np.median(frame[m], axis=0)))
        res = []
        for key, lst in obs["yellow"].items():
            n, c = lst[0][0], np.median([x[1] for x in lst], axis=0)
            res.append(c - (self.coef["yellow"][0] + n @ self.coef["yellow"][1:]))
        if res:
            self.offset["yellow"] = np.mean(res, axis=0)
        for key, lst in obs["blue"].items():
            self.fixed["blue"].append((lst[0][0], np.median([x[1] for x in lst], axis=0)))
        return {"yellow_faces": len(obs["yellow"]), "blue_faces": len(obs["blue"]), "yellow_offset": self.offset["yellow"].tolist()}

    def colour(self, cube, n):
        for m, c in self.fixed.get(cube, []):
            if n @ m > 0.985:                                  # same face (within 10 deg): its measured colour
                return np.clip(c, 0, 255)
        return np.clip(self.coef[cube][0] + n @ self.coef[cube][1:] + self.offset.get(cube, 0), 0, 255)

    def draw(self, canvas, cubes, edge, T_wr, ss=2, K_out=None):
        """Alpha-composite the cubes [(name, T_world_cube), ...] onto canvas (640 x 360 RGB), far one first.
        Returns the new image and the coverage (H, W) of all cubes."""
        H, W = canvas.shape[:2]
        K = (S.K_OUT if K_out is None else K_out).copy(); K[:2] *= ss       # K_out: another camera at the same pose (real2sim.cameras)
        cam = T_wr[:3, 3]
        img = np.zeros((H * ss, W * ss, 3), np.uint8)
        cov = np.zeros((H * ss, W * ss), np.uint8)
        for name, T in sorted(cubes, key=lambda c: -np.linalg.norm(c[1][:3, 3] - cam)):
            for n, P in visible(T, edge, T_wr):
                uv, z = S.project(T_wr, K, P)
                if (z <= 0.05).any():
                    continue
                poly = np.round(uv * 16).astype(np.int32)
                cv2.fillConvexPoly(img, poly, self.colour(name, n).tolist(), lineType=cv2.LINE_8, shift=4)
                cv2.fillConvexPoly(cov, poly, 255, lineType=cv2.LINE_8, shift=4)
        a = cv2.resize(cov, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        col = np.where(a > 1e-3, small / np.maximum(a, 1e-3), 0)      # un-premultiply the down-sampled colour
        return (col * a + canvas * (1 - a)).astype(np.uint8), a[..., 0]


if __name__ == "__main__":
    fit()
