"""Deployment copy of the nut scene with the REAL robot base (2026-12-08). The training scene nut_scene keeps its own
base (fitted on link0 alone: yaw about the base axis and height were not determined), so the training data stays as is."""
import os, sys, json, shutil, time
os.environ["ML2_STACK_BATCH"] = "nut"; os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from data_curation.stack import common as S
from data_curation.stack.robot import Franka
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = S.SCENE_DIR; dst = src.parent / "nutreal_scene"
    # landmarks: live (true base, D435 fitted to the arm at 4 poses) <-> recorded (scene base)
    live = np.array([[0.2568, -0.1924], [0.3826, -0.1951], [0.4502, -0.3277], [0, 0]]); rec = np.array([[0.308, 0.0784], [0.3859, 0.1723], [0.5196, 0.1566], [0, 0]])
    w = np.array([1, 1, 0.3, 1.0])[:, None]; ca, cb = (w * live).sum(0) / w.sum(), (w * rec).sum(0) / w.sum()
    H = ((live - ca) * w).T @ (rec - cb); yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]); c, s = np.cos(yaw), np.sin(yaw)
    X = np.eye(4); X[:2, :2] = [[c, -s], [s, c]]; X[:2, 3] = cb - X[:2, :2] @ ca
    oj = json.loads((src / "objects.json").read_text()); ZT_TRUE = -0.0155
    X[2, 3] = float(oj["z_table_base_m"]) - ZT_TRUE; Xi = np.linalg.inv(X)
    res = np.linalg.norm(live @ X[:2, :2].T + X[:2, 3] - rec, axis=1) * 1e3
    print("X (scene base <- real base): yaw %.2f deg, t %s; landmark residuals mm [sticker, sticker, peg, base] %s" % (np.degrees(yaw), np.round(X[:3, 3], 4).tolist(), np.round(res, 1).tolist()))
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst)
    rb = json.loads((src / "robot_base.json").read_text()); Twb = np.array(rb["T_world_base"]); Twb_true = Twb @ X
    json.dump({"T_world_base": Twb_true.tolist(), "T_trainbase_realbase": X.tolist(), "yaw_deg_vs_training_base": float(np.degrees(yaw)), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "note": "REAL robot base in the nut recording world. nut_scene/robot_base.json (link0-only ICP) has the right axis position but its yaw and height are off; fixed with the D435 fitted to the arm at 4 poses and the table landmarks (2 red marks, peg, base axis)."}, open(dst / "robot_base.json", "w"), indent=1)
    o2 = dict(oj); o2["T_base_peg"] = (Xi @ np.array(oj["T_base_peg"])).tolist(); o2["z_table_base_m"] = float(oj["z_table_base_m"]) - X[2, 3]; o2["nut_top_base_m"] = float(oj["nut_top_base_m"]) - X[2, 3]
    o2["note"] = oj.get("note", "") + " | nutreal: base-frame values converted to the real robot base (T_world_peg unchanged)"
    json.dump(o2, open(dst / "objects.json", "w"), indent=1)
    json.dump({"R_base_policy": Xi[:3, :3].tolist(), "note": "Checkpoints trained on nut_scene data express poses along the TRAINING base axes. The run reference frame (peg position) takes this rotation so tokens and actions keep that convention on the real base. Delete when a policy is retrained with the real base."}, open(dst / "policy_frame.json", "w"), indent=1)
    # live defaults
    A = os.path.join(HERE, "tasks"); d = json.load(open(os.path.join(A, "task_nut.json")))
    arm = Franka(render=False)
    def conv_q(q):
        q = np.array(q, float); T = Xi @ arm.fk(q); seed = q.copy(); seed[0] -= yaw
        qn, ep, er = arm.ik(T, seed, null=0.0, settle=0, iters=400); assert ep < 1e-3 and er < 5e-3, (ep, er); return [round(float(v), 5) for v in qn]
    def conv_o(o):
        p = Xi @ np.array([o["x"], o["y"], 0, 1.0]); return {"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "yaw": round(float(o["yaw"] - yaw), 4)}
    n = json.loads(json.dumps(d)); n["batch"] = "nutreal"; n["q_start"] = conv_q(d["q_start"]); n["table_z_m"] = d["table_z_m"] - X[2, 3]
    n["starts"] = {k: {"nut": conv_o(v["nut"]), "peg": conv_o(v["peg"]), **({"q": conv_q(v["q"])} if "q" in v else {})} for k, v in d["starts"].items()}
    n["train_starts"] = [{"nut": conv_o(v["nut"]), "peg": conv_o(v["peg"])} for v in d["train_starts"]]
    pts = [v["nut"] for v in n["train_starts"]] + [v["nut"] for v in n["starts"].values()]
    n["region"] = {"nut": {"x": [min(p["x"] for p in pts), max(p["x"] for p in pts)], "y": [min(p["y"] for p in pts), max(p["y"] for p in pts)], "n": d["region"]["nut"]["n"]},
                   "peg": {"x": [o2["T_base_peg"][0][3]] * 2, "y": [o2["T_base_peg"][1][3]] * 2, "n": d["region"]["peg"]["n"]}}
    n["source"] = d.get("source", "") + " | converted to the real robot base (nutreal_scene)"
    json.dump(n, open(os.path.join(A, "task_nutreal.json"), "w"), indent=1)
    print("q_start", d["q_start"], "->", n["q_start"]); print("region", n["region"]); print("peg (real base)", np.round(np.array(o2["T_base_peg"])[:3, 3], 4).tolist(), "table z", round(o2["z_table_base_m"], 4))
    # camera: same physical pose, now expressed in the recording world
    Trgb = np.array(json.loads((src / "scene.json").read_text())["T_world_rgb"]); c0 = json.load(open(os.path.join(HERE, "camera_correction_d435_nut.json"))); C0 = np.array(c0["C_cam"])
    C1 = np.linalg.inv(Trgb) @ Twb @ X @ np.linalg.inv(Twb) @ Trgb @ C0
    out = dict(c0); out["C_cam"] = C1.tolist(); out["translation_mm"] = 1e3 * float(np.linalg.norm(C1[:3, 3])); out["rotation_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(C1[:3, :3]) - 1) / 2, -1, 1))))
    out["method"] = str(c0.get("method", "")) + " | re-expressed for nutreal_scene (real robot base)"
    json.dump(out, open(os.path.join(HERE, "camera_correction_d435_nutreal.json"), "w"), indent=1); print("wrote camera_correction_d435_nutreal.json and", dst)
    os._exit(0)


if __name__ == "__main__":
    main()
