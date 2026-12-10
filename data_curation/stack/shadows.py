"""Cast shadows of the virtual robot and cubes on the real table, calibrated on the real cube shadows.

The reconstructed frames start from a shadow-free background, so without this stage nothing rendered
casts a shadow, while the real robot at deployment will. The lab light is modelled as ONE directional
light. Its direction and the darkness of the shadow are not guessed; they are fitted to the shadows the
real, free-standing cubes cast in the recordings:

  observation  D = 1 - Y(frame) / Y(background)  (fraction by which a pixel is darker than the clean
               background), in frames before the grasp with the gripper away from the cubes.
  prediction   for a light direction l (pointing down), the shadow of a cube on the table plane is the
               convex hull of its eight corners projected along l; S(l) is that hull in the image minus
               the cube's own silhouette.
  fit          l* = argmax over a grid (azimuth x elevation, then a local refinement) of
               mean D inside S(l) - mean D in a 12 px ring around it, averaged over all cubes and frames.
               Strength a = median D inside S(l*); softness = Gaussian blur of the shadow mask.
At render time the shadow mask is the union of the projected convex hulls of every robot visual mesh and
of both cubes; the background is multiplied by 1 - a * blur(mask). Limitations: one light (the lab has
several fixtures and a window), hull shadows (no holes), no shadow of the robot ON the cubes, no
reflection in the glossy table.

    python -m data_curation.stack.shadows      # -> stack_scene/shadows.json
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, transform
from data_curation.stack import common as S

CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BLUR_PX = 3.0
PENUMBRA_PX_PER_M = 40.0     # shadow softness per metre of caster height (assumed, not fitted)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def light_vector(az_deg, el_deg):
    """Unit vector the light travels along, in the robot base frame (z up). el = angle from straight down."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), -np.cos(el)])


def project_to_table(P_base, l, zt):
    return P_base + l * ((zt - P_base[:, 2]) / l[2])[:, None]


def hull_px(P_base, T_world_base, T_wr, shape):
    uv, z = S.project(T_wr, S.K_OUT, transform(T_world_base, P_base))
    if (z <= 0.05).any():
        return np.zeros(shape, bool)
    return S.hull_mask(uv, shape)


def _samples(max_trials=40):
    scene = S.load_scene()
    Twb = np.array(json.loads((S.SCENE_DIR / "robot_base.json").read_text())["T_world_base"])
    Tbw = np.linalg.inv(Twb)
    cal = json.loads((S.SCENE_DIR / "calibration.json").read_text())
    zt = float(cal["table"]["offset_m"] - np.array(cal["table"]["normal"]) @ Twb[:3, 3])
    bgY = scene["bg"].astype(np.float32) @ LUMA
    out = []
    names = [n for n in S.stack_trials() if (C.PROCESSED_DIR / n / "episode.npz").exists()]
    for name in names[::max(1, len(names) // max_trials)]:
        ep = np.load(C.PROCESSED_DIR / name / "episode.npz")
        if "T_base_hand" not in ep or not ep["held"].any():
            continue
        edge = float(np.load(C.PROCESSED_DIR / name / "cubes.npz")["edge"])
        tcp = ep["T_base_hand"][:, :3, 3]
        g = int(np.flatnonzero(ep["held"])[0])
        Yb, Bb = Tbw @ ep["T_world_yellow"][0], Tbw @ ep["T_world_blue"][0]
        ks = [k for k in range(g) if min(np.linalg.norm(tcp[k] - Yb[:3, 3]), np.linalg.norm(tcp[k] - Bb[:3, 3])) > 0.22 and ep["image_stale_s"][k] < 0.05]
        if not ks:
            continue
        tr = Trial.open(name)
        fr = np.median([S.rgb_half(tr, int(ep["rgb_index"][k])).astype(np.float32) @ LUMA for k in ks[:: max(1, len(ks) // 4)][:4]], axis=0)
        D = np.clip(1.0 - (fr + 2) / (bgY + 2), 0, 1)
        sils = [hull_px(transform(T, CORNERS * edge / 2), Twb, scene["T_world_rgb"], D.shape) for T in (Yb, Bb)]
        occ = cv2.dilate((sils[0] | sils[1]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for T in (Yb, Bb):
            out.append((D, transform(T, CORNERS * edge / 2), occ))
    return out, scene, Twb, zt


def _score(l, samples, scene, Twb, zt):
    tot, n = 0.0, 0
    for D, corners, occ in samples:
        Smask = hull_px(np.vstack([project_to_table(corners, l, zt), corners]), Twb, scene["T_world_rgb"], D.shape) & ~occ
        if Smask.sum() < 20:
            continue
        ring = (cv2.dilate(Smask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~Smask & ~occ
        if ring.sum() < 20:
            continue
        tot += float(D[Smask].mean() - D[ring].mean()); n += 1
    return tot / max(n, 1), n


def calibrate(verbose=True):
    samples, scene, Twb, zt = _samples()
    grid = [(az, el) for az in range(0, 360, 15) for el in range(10, 66, 5)]
    sc = [(_score(light_vector(az, el), samples, scene, Twb, zt)[0], az, el) for az, el in grid]
    best = max(sc)
    fine = [(_score(light_vector(az, el), samples, scene, Twb, zt)[0], az, el)
            for az in np.arange(best[1] - 12, best[1] + 13, 3) for el in np.arange(max(best[2] - 4, 4), best[2] + 5, 2)]
    s, az, el = max(fine)
    l = light_vector(az, el)
    inside, ring = [], []
    for D, corners, occ in samples:
        Sm = hull_px(np.vstack([project_to_table(corners, l, zt), corners]), Twb, scene["T_world_rgb"], D.shape) & ~occ
        if Sm.sum() >= 20:
            inside.append(float(np.median(D[Sm])))
            rg = (cv2.dilate(Sm.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~Sm & ~occ
            ring.append(float(np.median(D[rg])))
    scs = np.array([x[0] for x in sc])
    out = {"azimuth_deg": float(az), "elevation_from_vertical_deg": float(el), "light_base": l.tolist(), "score": float(s),
           "score_worst_direction": float(scs.min()), "score_median_direction": float(np.median(scs)),
           "darkening_inside": float(np.median(inside)), "darkening_outside": float(np.median(ring)),
           # the clean background is a bright quantile, so every real frame is a little darker than it; the
           # shadow's own attenuation is the ratio of the two
           "strength": float(1.0 - (1.0 - np.median(inside)) / (1.0 - np.median(ring))), "cube_shadows_used": len(inside),
           "blur_px": BLUR_PX, "table_z_base_m": zt}
    (S.SCENE_DIR / "shadows.json").write_text(json.dumps(out, indent=1))
    if verbose:
        print(f"light: azimuth {az:.0f} deg, {el:.0f} deg from vertical (base frame); a contact shadow darkens the table by {100 * out['strength']:.0f}% "
              f"(inside {100 * out['darkening_inside']:.0f}%, surroundings {100 * out['darkening_outside']:.0f}% vs the bright background); contrast score {s:.3f} vs median direction {out['score_median_direction']:.3f}; "
              f"{len(inside)} real cube shadows")
    return out


class ShadowCaster:
    def __init__(self, franka):
        p = S.SCENE_DIR / "shadows.json"
        self.par = json.loads(p.read_text()) if p.exists() else calibrate(verbose=False)
        self.l, self.zt, self.a = np.array(self.par["light_base"]), self.par["table_z_base_m"], self.par["strength"]
        self.fr = franka
        m = franka.model
        import mujoco
        self.geoms = []
        for g in range(m.ngeom):                                   # visual meshes of the arm (Menagerie: group 2)
            if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                self.geoms.append((g, v[:: max(1, len(v) // 400)].copy()))

    def mask(self, T_world_cubes, edge, T_wr, shape, robot=True, K_out=None):
        """Shadow mask (float, 0..1, blurred) for the robot in its CURRENT kinematic state (after render())."""
        d, Twb = self.fr.data, self.fr.T_world_base
        Tbw = self.fr.T_base_world
        sets = [v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in self.geoms] if robot else []
        sets += [transform(Tbw @ T, CORNERS * edge / 2) for T in T_world_cubes]
        acc = np.zeros(shape, np.float32)
        for P in sets:
            P = P[P[:, 2] >= self.zt - 0.002]
            if len(P) < 3:
                continue
            uv, z = S.project(T_wr, S.K_OUT if K_out is None else K_out, transform(Twb, project_to_table(P, self.l, self.zt)))
            ok = (z > 0.05) & np.isfinite(uv).all(1) & (np.abs(uv) < 4000).all(1)
            if ok.sum() < 3:
                continue
            m = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv[ok]).astype(np.int32)), 1)
            # penumbra grows with the height of the caster above the table (extended light sources):
            # sharp contact shadows, soft and lighter shadows from the arm high above
            h = float(np.clip(P[:, 2].mean() - self.zt, 0.0, 0.6))
            sig = self.par["blur_px"] + PENUMBRA_PX_PER_M * h
            acc = np.maximum(acc, cv2.GaussianBlur(m.astype(np.float32), (0, 0), sig) * (1.0 - 0.5 * h / 0.6))
        return acc

    def apply(self, bg, mask):
        return (bg.astype(np.float32) * (1.0 - self.a * mask[..., None])).astype(np.uint8)


if __name__ == "__main__":
    calibrate()
