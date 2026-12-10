"""Human video -> robot video for one stack_* episode: reconstruct the scene without the human, draw the Franka.

The camera is fixed, so each output frame (640 x 360, 30 Hz) is RECONSTRUCTED rather than patched:
  1. background     the clean, shadow-free static background (data_curation.stack.scene) - true pixels of the same
                    camera. Starting from it removes the demonstrator completely, including the moving
                    shadows of the arm and the handheld gripper, which a mask of "pixels that look like
                    the human" cannot catch reliably (v1 of this stage left them in).
  2. cubes          drawn in every frame at their estimated poses by ONE appearance model fitted to the
                    real cubes (face colour as a linear function of the world normal; the static blue
                    cube takes its own measured face colours), so their look never changes within an
                    episode. No real cube pixels are pasted.
  3. robot          the Franka at the IK solution (data_curation.stack.episode) rendered through the calibrated
                    camera at 1280 x 720 and alpha-composited (2 x 2 coverage = anti-aliasing).
The human mask H (gripper+hand surface model, skin, connected differing pixels) is still computed: it
decides whether a cube is occluded and is used for the hold-out inpainting score.
Evaluation: (a) inpainting error on pixels that are masked in a borrowed mask but truly visible
(PSNR / mean abs error), (b) residual skin after compositing, (c) robot/cube pixel shares.

    python -m data_curation.stack.composite [trials]   # -> processed/<trial>/composite/{robot.mp4,clean.mp4,side.mp4,frames_policy.npy,metrics.json}
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial, transform
from data_curation.inpaint import write_video
from data_curation.stack import common as S
from data_curation.stack.episode import RATE_HZ

DIFF_THR = 28
GROW = 4
FEATHER = 2
OCCLUDED = 0.15
CUBE_DIFF = 18
POLICY_W, POLICY_H = 320, 192          # policy image: 640x360 -> 320x180, padded to a multiple of the 16 px patch


def cube_silhouette(T_world_cube, edge, T_wr, shape, dilate=6):
    cor = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * edge / 2
    return S.hull_mask(S.project(T_wr, S.K_OUT, transform(T_world_cube, cor))[0], shape, dilate)


def human_mask(frame, bg, T_world_cad, model, T_wr, sils):
    shape = frame.shape[:2]
    gm = S.splat_mask(S.project(T_wr, S.K_OUT, transform(T_world_cad, model))[0], shape, 8)
    seed = gm | S.skin_mask(frame, gm)
    diff = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(-1) > DIFF_THR
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    cube = np.zeros(shape, bool)
    for s in sils:
        cube |= s
    cand = (diff & ~cube) | seed
    n, lab = cv2.connectedComponents(cand.astype(np.uint8))
    keep = np.unique(lab[seed])
    m = np.isin(lab, keep[keep > 0])
    m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW + 1, 2 * GROW + 1))) > 0
    m &= ~(cube & ~seed)            # a cube is only ever removed where the gripper/hand itself covers it
    return m, seed


def to_policy(img):
    small = cv2.resize(img, (POLICY_W, 180), interpolation=cv2.INTER_AREA)
    out = np.zeros((POLICY_H, POLICY_W, 3), np.uint8)
    out[6:186] = small
    return out


def process(name, franka, scene, model, verbose=True):
    tr = Trial.open(name)
    d = C.PROCESSED_DIR / name
    ep = dict(np.load(d / "episode.npz"))
    edge = float(np.load(d / "cubes.npz")["edge"])
    bg, T_wr = scene["bg"], scene["T_world_rgb"]
    K = len(ep["t"])
    from data_curation.stack.appearance import CubePainter
    painter = CubePainter()
    tcp_w = np.einsum("ij,kjl->kil", franka.T_world_base, ep["T_base_hand"])[:, :3, 3]
    app = painter.calibrate_episode(tr, ep, edge, T_wr, tcp_w)
    try:
        from data_curation.stack.shadows import ShadowCaster
        caster = ShadowCaster(franka)
    except Exception as ex:                      # shadows are an add-on: never lose an episode over them
        print(f"{name}: shadows disabled ({ex})", flush=True)
        caster = None
    robot_v, clean_v, side_v = [], [], []
    policy = np.zeros((K, POLICY_H, POLICY_W, 3), np.uint8)
    masks = np.zeros((K, S.OUT_H, S.OUT_W), bool)
    stats = {"mask_frac": [], "robot_frac": [], "cube_render_px": [], "skin_before": [], "skin_after": []}
    for k in range(K):
        frame = S.rgb_half(tr, int(ep["rgb_index"][k]))
        sils = [cube_silhouette(ep["T_world_" + c][k], edge, T_wr, frame.shape[:2]) for c in S.REAL_CUBES]
        Hm, gm = human_mask(frame, bg, ep["T_world_cad"][k], model, T_wr, sils)
        masks[k] = Hm
        rgb, cls = franka.render(ep["q"][k], float(ep["width_m"][k]), ep["T_world_yellow"][k], None if S.VIRTUAL_ANCHOR else ep["T_world_blue"][k])
        rs = cv2.resize(rgb, (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)
        cov = lambda c: cv2.resize((cls == c).astype(np.float32), (S.OUT_W, S.OUT_H), interpolation=cv2.INTER_AREA)
        # RECONSTRUCTION: start from the clean, shadow-free background of the fixed camera, so nothing of
        # the demonstrator (arm, sleeve, handheld gripper, and the shadows they cast) can survive. Both
        # cubes are drawn in EVERY frame by one appearance model fitted to the real cubes (data_curation.stack.appearance):
        # switching between real pixels and a render made their colour and shading change at every
        # grasp, release and near-occlusion.
        cube_poses = [ep["T_world_" + c][k] for c in S.REAL_CUBES]
        named = list(zip(S.REAL_CUBES, cube_poses))
        base_cubes, base_robot = bg, bg
        if caster is not None:
            # cast shadows on the real table (light fitted to the real cube shadows, data_curation.stack.shadows): the
            # clean view gets the cubes' shadows, the robot view the robot's as well
            franka.data.qpos[franka.qadr] = ep["q"][k]
            franka.data.qpos[franka.fadr] = float(ep["width_m"][k]) / 2
            import mujoco as _mj
            _mj.mj_kinematics(franka.model, franka.data)
            sh_all = caster.mask(cube_poses, edge, T_wr, bg.shape[:2])
            sh_cubes = caster.mask(cube_poses, edge, T_wr, bg.shape[:2], robot=False)
            base_cubes, base_robot = caster.apply(bg, sh_cubes), caster.apply(bg, sh_all)
        clean, ccov = painter.draw(base_cubes, named, edge, T_wr)
        with_shadow, _ = painter.draw(base_robot, named, edge, T_wr)
        ncube = int((ccov > 0.5).sum())
        out = with_shadow.copy()
        ar = cov(1)[..., None]
        out = (rs * ar + out * (1 - ar)).astype(np.uint8)
        robot_v.append(out); clean_v.append(clean); side_v.append(np.concatenate([frame, out], 1))
        policy[k] = to_policy(out)
        stats["mask_frac"].append(float(Hm.mean())); stats["robot_frac"].append(float((ar > 0.5).mean())); stats["cube_render_px"].append(ncube)
        stats["skin_before"].append(int(S.skin_mask(frame, gm).sum())); stats["skin_after"].append(int((S.skin_mask(out, gm) & (ar[..., 0] < 0.5)).sum()))
    # inpainting accuracy: borrow the mask of a frame half an episode away; score background vs. truth
    # on pixels masked there but genuinely visible here (outside this frame's own mask and the cubes)
    err, sq, npx = 0.0, 0.0, 0
    for k in range(0, K, max(1, K // 25)):
        o = (k + K // 2) % K
        frame = S.rgb_half(tr, int(ep["rgb_index"][k]))
        own = cv2.dilate(masks[k].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for s in [cube_silhouette(ep["T_world_" + c][k], edge, T_wr, frame.shape[:2], 6) for c in S.REAL_CUBES] + [cube_silhouette(ep["T_world_yellow"][0], edge, T_wr, frame.shape[:2], 6)]:
            own |= s
        sel = masks[o] & ~own
        if sel.sum() < 200:
            continue
        df = frame[sel].astype(np.float64) - bg[sel]
        err += np.abs(df).sum(); sq += (df ** 2).sum(); npx += df.size
    out_dir = d / "composite"
    out_dir.mkdir(exist_ok=True)
    write_video(out_dir / "robot.mp4", robot_v, RATE_HZ)
    write_video(out_dir / "clean.mp4", clean_v, RATE_HZ)
    write_video(out_dir / "side.mp4", side_v, RATE_HZ)
    np.save(out_dir / "frames_policy.npy", policy)
    sb, sa = np.array(stats["skin_before"]), np.array(stats["skin_after"])
    m = {"samples": K, "human_mask_frac": {"mean": float(np.mean(stats["mask_frac"])), "max": float(np.max(stats["mask_frac"]))},
         "robot_pixel_frac_mean": float(np.mean(stats["robot_frac"])), "rendered_cube_px_mean": float(np.mean(stats["cube_render_px"])),
         "residual_skin": {"before_px_mean": float(sb.mean()), "after_px_mean": float(sa.mean()), "removed_frac": float(1 - sa.sum() / max(sb.sum(), 1))},
         "inpaint_holdout": {"pixels": int(npx // 3), "mae_grey": float(err / max(npx, 1)), "psnr_db": float(10 * np.log10(255 ** 2 / max(sq / max(npx, 1), 1e-9)))},
         "policy_image": [POLICY_H, POLICY_W], "cube_appearance": app}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    if verbose:
        print(f"{name}: {K} frames | human mask {100 * m['human_mask_frac']['mean']:.1f}% (max {100 * m['human_mask_frac']['max']:.1f}%) | skin removed "
              f"{100 * m['residual_skin']['removed_frac']:.1f}% | hold-out inpaint PSNR {m['inpaint_holdout']['psnr_db']:.1f} dB, MAE {m['inpaint_holdout']['mae_grey']:.1f} | "
              f"robot {100 * m['robot_pixel_frac_mean']:.1f}% of pixels", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="*")
    args = ap.parse_args()
    from data_curation.stack.robot import Franka
    edge = json.loads((S.SCENE_DIR / "calibration.json").read_text())["cube_edge_m"]
    franka, scene, model = Franka(cube_edge=edge), S.load_scene(), S.gripper_model()
    for name in args.trials or S.stack_trials():
        if not (C.PROCESSED_DIR / name / "episode.npz").exists():
            continue
        try:
            process(name, franka, scene, model)
        except Exception as ex:
            print(f"{name}: FAILED {ex}", flush=True)


if __name__ == "__main__":
    main()
