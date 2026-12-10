"""100-style randomized evaluation of the cube twins: real2sim.rollout_sim, but every rollout starts from a random cube
layout instead of a demonstration's. The cube positions are uniform over the box of the demonstrated starts (+-1 cm), the
yaw uniform over the demonstrated yaw range; the robot start pose is that of a random demonstration. Pick and place: the
mark (virtual anchor) stays where it is. The per-episode cube colour refinement is that of the demonstration which gives the robot start pose.

    ML2_STACK_BATCH=stack|pp python -m twin.rollout_random --checkpoint ... --policy-type flow --n 100 --out <dir>
"""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from real2sim import rollout_sim as R

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True); ap.add_argument("--policy-type", default="flow"); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--samples", type=int, default=8); ap.add_argument("--eps", default=None, help="folder with <episode>/episode.npz (default: data/processed)"); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--calib", default=None, help="per-episode cube colours (default: twin/assets/cube_colours_<batch>.json)"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
a = ap.parse_args()
batch = os.environ["ML2_STACK_BATCH"]; virt = bool(R.S.VIRTUAL_ANCHOR)
pool = sorted(d for d in Path(a.eps or R.C.PROCESSED_DIR).glob(f"{batch}_[0-9][0-9][0-9]") if (d / "episode.npz").exists())
calib = json.loads((R.S.SCENE_DIR / "calibration.json").read_text()); L = calib["cube_edge_m"]
ren = R.Franka(cube_edge=L); Twb, Tbw = ren.T_world_base, ren.T_base_world
zt = float(calib["table"]["offset_m"] - np.array(calib["table"]["normal"]) @ Twb[:3, 3])
yaw = lambda T: float(np.arctan2(T[1, 0], T[0, 0]))
fold = lambda y: (y + np.pi / 4) % (np.pi / 2) - np.pi / 4          # a cube looks the same every 90 deg
starts = {c: np.array([[T[0, 3], T[1, 3], fold(yaw(T))] for T in (R.upright_base(Tbw @ np.load(d / "episode.npz")[f"T_world_{c}"][0], zt + L / 2) for d in pool)]) for c in ("yellow", "blue")}
lo = {c: starts[c].min(0) - [0.01, 0.01, 0] for c in starts}; hi = {c: starts[c].max(0) + [0.01, 0.01, 0] for c in starts}
rng = np.random.default_rng(a.seed)


def pose(x, y, th):
    T = np.eye(4); T[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]; T[:3, 3] = [x, y, zt + L / 2]; return T


synth = Path(a.out) / "starts"; names, layout = [], {}
while len(names) < a.n:
    d = pool[rng.integers(len(pool))]; ep = dict(np.load(d / "episode.npz"))
    Y = rng.uniform(lo["yellow"], hi["yellow"]); B = rng.uniform(lo["blue"], hi["blue"])
    if virt:
        Ba = R.upright_base(Tbw @ ep["T_world_blue"][0], zt - L / 2)
        if np.linalg.norm(Y[:2] - Ba[:2, 3]) < 1.2 * L: continue                 # not already on the mark
    elif np.linalg.norm(Y[:2] - B[:2]) < 1.6 * L: continue                        # the cubes must not touch
    name = f"rand{len(names):03d}"
    ep["T_world_yellow"] = ep["T_world_yellow"].copy(); ep["T_world_yellow"][0] = Twb @ pose(*Y)
    if not virt:
        ep["T_world_blue"] = ep["T_world_blue"].copy(); ep["T_world_blue"][0] = Twb @ pose(*B)
    if not (synth / name / "episode.npz").exists():
        (synth / name).mkdir(parents=True, exist_ok=True); np.savez(synth / name / "episode.npz", **ep)
    names.append(name); layout[name] = {"robot_start_of": d.name, "yellow": Y.round(4).tolist(), "blue": None if virt else B.round(4).tolist()}
(Path(a.out) / "layouts.json").write_text(json.dumps({"box_lo": {c: lo[c].tolist() for c in lo}, "box_hi": {c: hi[c].tolist() for c in hi}, "pool": [d.name for d in pool], "layouts": layout}, indent=1))
todo = [n for n in names[a.start:a.end] if not (Path(a.out) / f"{n}_policy.json").exists()]      # a shard of the layouts; finished rollouts are kept
print(f"{len(todo)} of {len(names)} rollouts to run", flush=True)
_ik = R.Franka.ik


def safe_ik(self, T, q, **k):
    """A policy output that is not a valid pose (NaN, or a rotation the solver cannot use) holds the arm where it is."""
    if not np.isfinite(T).all():
        return q, float("inf"), None
    try:
        return _ik(self, T, q, **k)
    except np.linalg.LinAlgError:
        return q, float("inf"), None


R.Franka.ik = safe_ik
R.C = SimpleNamespace(PROCESSED_DIR=synth)
CAL = json.loads(Path(a.calib or Path(__file__).resolve().parent / "assets" / f"cube_colours_{batch}.json").read_text())


def calibrate(self, tr, *x, **k):
    """The cube colours of the demonstration whose robot start pose the layout uses (computed on the raw recording)."""
    c = CAL[layout[tr]["robot_start_of"]]
    self.fixed = {cube: [(np.array(n), np.array(col)) for n, col in v] for cube, v in c["fixed"].items()}
    self.offset = {cube: np.array(v) for cube, v in c["offset"].items()}


R.Trial = SimpleNamespace(open=lambda n: n)
R.CubePainter.calibrate_episode = calibrate
R.run(SimpleNamespace(episodes=todo, checkpoint=a.checkpoint, replay=False, max_steps=420, exec_horizon=8, samples=a.samples, inference_steps=0, action_repeat=1,
                      no_smoothing=False, device=a.device, policy_type=a.policy_type, side_by_side=False, no_video=True, out=a.out))
