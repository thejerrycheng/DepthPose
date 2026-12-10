"""Training windows from curated real stack episodes (data_curation.stack).

Input per episode: <processed>/<trial>/episode.npz (30 Hz states in the ML2 world frame, the Franka
hand targets in the robot base frame) and composite/frames_policy.npy (human removed, Franka drawn).

Reference frame (the HumanEgo "anchor frame"). Origin at the BLUE cube (the place target, static for the
whole episode), axes of the ROBOT BASE. A cube maps onto itself under 24 rotations, so its own frame
cannot define a reference frame consistently; the base axes are fixed and are what the controller uses
at deployment. Every cube pose is put into one canonical frame (canonical_cube), shared with the rollout.

Tokens (upstream 20-D layout: type, 9-D pose in the reference frame, 9-D hand-in-entity pose, grasp):
    type 2  right gripper : TCP pose, identity, closing command (1 = close)
    type 3  anchor object : blue cube pose, TCP in the blue-cube frame, -1
    type 4  other object  : yellow cube pose, TCP in the yellow-cube frame, -1
Targets: the next `pred_horizon` TCP poses (9-D) + closing command; the last pose is held past the end
of the episode (terminal-hold padding) and `done` marks windows that reach it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.humanego.dataset import matrix_to_pose9

TCP_Z = 0.1034           # Franka hand frame -> TCP (between the fingertip pads), metres
TYPE_HAND_R, TYPE_OBJ_ANCHOR, TYPE_OBJ_OTHER = 2.0, 3.0, 4.0
IDENTITY_STATS = (np.zeros(3), np.ones(3))
MAX_SYNC_PX = 6.0        # carried cube vs. real pixels (640 px wide image); same limit as the studio


def _cube_rotations():
    """The 24 rotations that map a cube onto itself."""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                P[j, i] = sg
            if np.linalg.det(P) > 0:
                out.append(P)
    return out


CUBE_SYMMETRIES = _cube_rotations()


def canonical_cube(T):
    """The ONE frame used for a cube everywhere (training windows and deployment): of the cube's 24
    symmetric orientations, the one whose local z axis is closest to the reference +z (up) and, among
    those, whose local x axis is closest to the reference +x. A cube has no intrinsic 'front', so without
    this the same physical cube gets different rotation and hand-in-cube numbers depending on how its
    frame happened to be labelled - which is exactly what made the first sim rollouts feed the policy
    cube tokens it had never seen (training and rollout labelled the frame differently)."""
    R = T[:3, :3]
    best = max(CUBE_SYMMETRIES, key=lambda P: (round(float((R @ P)[2, 2]), 6), float((R @ P)[0, 0])))
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R @ best, T[:3, 3]
    return out


def canonical_object(T, kind):
    """Canonical frame of a task object. Cubes (stacking, pick and place): canonical_cube. The nut (nut assembly) has a
    handle, so its frame is unique and is used as it is (z up when it lies flat); the square peg is folded like a cube."""
    return T.copy() if kind == "nut" else canonical_cube(T)


def object_kinds(batch):
    """(moved object, anchor) kinds of a recording batch."""
    return ("nut", "peg") if batch.startswith("nut") else ("cube", "cube")


def fold_yaw(T):
    """Kept for callers of the old name: same as canonical_cube."""
    return canonical_cube(T)


@dataclass
class Episode:
    name: str
    tcp: np.ndarray        # (K,4,4) TCP in the reference frame
    yellow: np.ndarray     # (K,4,4)
    blue: np.ndarray       # (K,4,4)
    closing: np.ndarray    # (K,) 0/1
    images: np.ndarray     # (K,H,W,3) uint8
    uv: np.ndarray         # (K,2,2) normalised image coordinates of the TCP and the yellow cube


def load_episode(trial_dir: Path, T_world_base: np.ndarray, K_img: np.ndarray, T_world_cam: np.ndarray, image_hw, pad_top=6, scale=0.25, base_frame=False):
    ep = np.load(trial_dir / "episode.npz")
    # Each recording batch (stack_NNN, pp_NNN, ...) has its own camera and robot-base calibration in <batch>_scene:
    # use the trial's own, whatever the caller passed (callers written for one batch pass the stack scene).
    sd = trial_dir.parent / (trial_dir.name.rsplit("_", 1)[0] + "_scene")
    if (sd / "robot_base.json").exists():
        T_world_base = np.array(json.loads((sd / "robot_base.json").read_text())["T_world_base"])
        T_world_cam = np.array(json.loads((sd / "scene.json").read_text())["T_world_rgb"])
    T_base_world = np.linalg.inv(T_world_base)
    hand = ep["T_base_hand"]
    off = np.eye(4); off[2, 3] = TCP_Z
    tcp_b = hand @ off
    # cubes in the robot base frame (z up); their frames are canonicalised below
    yel_b = np.einsum("ij,kjl->kil", T_base_world, ep["T_world_yellow"])
    blu_b = np.einsum("ij,kjl->kil", T_base_world, ep["T_world_blue"])
    ref = np.eye(4); ref[:3, 3] = blu_b[0][:3, 3]
    if base_frame:                       # end-to-end baselines: robot base frame, no target-anchored origin
        ref = np.eye(4)
    inv = np.linalg.inv(ref)
    to_ref = lambda Ts: np.einsum("ij,kjl->kil", inv, Ts)
    ky, kb = object_kinds(trial_dir.name.rsplit("_", 1)[0])
    yel, blu = np.stack([canonical_object(T, ky) for T in to_ref(yel_b)]), np.stack([canonical_object(T, kb) for T in to_ref(blu_b)])
    images = np.load(trial_dir / "composite" / "frames_policy.npy")
    # projected points for the visual-foresight objective, normalised to the policy image
    Tcw = np.linalg.inv(T_world_cam)
    def proj(pw):
        q = pw @ Tcw[:3, :3].T + Tcw[:3, 3]
        u = (K_img[0, 0] * q[:, 0] / q[:, 2] + K_img[0, 2]) * scale
        v = (K_img[1, 1] * q[:, 1] / q[:, 2] + K_img[1, 2]) * scale + pad_top
        return np.stack([u / (image_hw[1] - 1), v / (image_hw[0] - 1)], 1)
    tcp_w = np.einsum("ij,kjl->kil", T_world_base, tcp_b)[:, :3, 3]
    uv = np.stack([proj(tcp_w), proj(ep["T_world_yellow"][:, :3, 3])], 1).astype(np.float32)
    return Episode(trial_dir.name, to_ref(tcp_b), yel, blu, ep["closing"].astype(np.float32), images, uv)


def tokens(ep: Episode, k: int, stats) -> np.ndarray:
    mean, std = stats
    tcp, yel, blu = ep.tcp[k], ep.yellow[k], ep.blue[k]
    p9 = lambda T: matrix_to_pose9(T, mean, std)
    return np.stack([
        np.concatenate([[TYPE_HAND_R], p9(tcp), p9(np.eye(4)), [ep.closing[k]]]),
        np.concatenate([[TYPE_OBJ_ANCHOR], p9(blu), p9(np.linalg.inv(blu) @ tcp), [-1.0]]),
        np.concatenate([[TYPE_OBJ_OTHER], p9(yel), p9(np.linalg.inv(yel) @ tcp), [-1.0]]),
    ]).astype(np.float32)


def fit_position_stats(episodes):
    P = np.concatenate([e.tcp[:, :3, 3] for e in episodes])
    return P.mean(0).astype(np.float32), np.maximum(P.std(0), 1e-4).astype(np.float32)


def build_windows(episodes, pred_horizon, stats, use_rgb=True):
    b = {k: [] for k in ("icts", "ict_mask", "actions", "objects", "future_icts", "future_ict_mask", "done", "foresight", "images")}
    ids = []
    for e_id, ep in enumerate(episodes):
        K = len(ep.closing)
        for s in range(K):
            idx = np.minimum(np.arange(s + 1, s + 1 + pred_horizon), K - 1)       # next H states, last one held
            b["icts"].append(tokens(ep, s, stats))
            b["ict_mask"].append(np.ones(3, bool))
            b["actions"].append(np.stack([np.concatenate([matrix_to_pose9(ep.tcp[i], *stats), [ep.closing[i]]]) for i in idx]))
            b["objects"].append(np.stack([matrix_to_pose9(ep.yellow[i], *stats) for i in idx]))
            b["future_icts"].append(tokens(ep, int(idx[-1]), stats))
            b["future_ict_mask"].append(np.ones(3, bool))
            b["done"].append(np.array([float(s + pred_horizon >= K - 1)], np.float32))
            b["foresight"].append(ep.uv[idx])
            if use_rgb:
                b["images"].append(ep.images[s])
            ids.append(e_id)
    arrays = {k: np.stack(v).astype(np.uint8 if k == "images" else bool if "mask" in k else np.float32) for k, v in b.items() if v}
    return arrays, np.asarray(ids, np.int64)


MAX_END_OFFSET_MM = 15.0
SANITY_SYNC_PX = 12.0      # fast batches: carried cube vs. real pixels beyond this = the reconstruction is plainly wrong


def find_trials(processed: Path, require_complete=True, batches=None):
    """Curated trials that pass every gate, from all recording batches (or only `batches`, e.g. ("stack",))."""
    out = []
    for d in sorted(processed.glob("*_[0-9][0-9][0-9]")):
        if batches is not None and d.name.rsplit("_", 1)[0] not in batches:
            continue
        if not ((d / "episode.npz").exists() and (d / "composite" / "frames_policy.npy").exists()):
            continue
        info = json.loads((d / "episode.json").read_text())
        ph = info.get("physics") or {}
        sync_px = (ph.get("sync_px_640") or {}).get("carried_median")
        fast = d.name.rsplit("_", 1)[0] != "stack"
        # Batches after the first (user decision 2026-11-26): a trial is discarded only when the ROBOT cannot do the motion
        # (inverse kinematics / workspace, table contact) or the recorder lost the motion (pose gap) or the cube was never
        # let go. Cube-pose quality is no longer a reason to drop a trial there: the poses come from a whole-episode fit,
        # and only a gross mismatch with the real pixels (SANITY_SYNC_PX) still excludes one, so that a plainly wrong
        # reconstruction is never trained on. The first batch keeps its original 6 px gate (frozen curation).
        limit = SANITY_SYNC_PX if fast else MAX_SYNC_PX
        if (require_complete and not info.get("complete")) or not info.get("ik", {}).get("ok", False) or not info.get("gap_ok", True) \
                or not (ph.get("table") or {}).get("ok", False) or (sync_px is not None and sync_px > limit):
            continue
        # stacking batches curated after 2026-11-26: the reconstructed cube must end ON the blue cube (the first
        # batch's usable trials end 3.5 mm median, 9.0 mm max from its centre; a trial reconstructed 27-44 mm off,
        # while the real cube sits squarely on the blue one, is a wrong reconstruction and must not be trained on)
        if ph.get("anchor") == "blue cube" and ph.get("end_offset_from_anchor_mm", 0.0) > MAX_END_OFFSET_MM:
            continue
        out.append(d)
    return out
