"""Dataset-level constants of the nut batch (-> nut_scene/calibration.json, the file data_curation.stack.episode/physics read).

  table        normal = robot base z axis (4-DoF registration, data_curation.nut.base); height from data_curation.nut.measure.
  grasp point  median handle centre in the handheld gripper's CAD frame at the grasp (the jaws close across the
               handle's width: the nut y axis is the CAD jaw axis). Per-episode values are used by data_curation.nut.physics.
  jaw offset   held jaw gap minus the handle width, so that holding the nut commands exactly the handle width.

    ML2_STACK_BATCH=nut python -m data_curation.nut.calibrate
"""
import json

import numpy as np

from data_curation import config as C
from data_curation.nut import geometry as G
from data_curation.stack import common as S


def main():
    geo, peg, oj = G.load()
    Twb = np.array(json.loads((S.SCENE_DIR / "robot_base.json").read_text())["T_world_base"])
    H, J = [], []
    for n in S.stack_trials():
        p = C.PROCESSED_DIR / n / "cubes.json"
        j = json.loads(p.read_text()) if p.exists() else {"failed": 1}
        if "failed" in j:
            continue
        c = np.load(C.PROCESSED_DIR / n / "cubes.npz")
        H.append((c["G"] @ np.r_[geo.outer / 2 + geo.handle_l / 2, 0, 0, 1])[:3])
        J.append(j["jaw"]["held_mm"])
    H = np.array(H)
    nrm = Twb[:3, 2]
    p_table = (Twb @ np.r_[0, 0, oj["z_table_base_m"], 1])[:3]
    out = {"trials_used": len(H), "cube_edge_m": geo.thick, "object": "nut (yellow slot) on peg (blue slot)",
           "table": {"normal": nrm.tolist(), "offset_m": float(nrm @ p_table), "normal_source": "robot base z axis", "y_median_m": float(p_table[1]),
                     "z_base_m": oj["z_table_base_m"]},
           "grasp_point_cad_m": np.median(H, 0).tolist(), "grasp_point_mad_mm": (1e3 * 1.4826 * np.median(np.abs(H - np.median(H, 0)), 0)).tolist(),
           "jaw_offset_mm": float(np.median(J) - 1e3 * geo.handle_w), "held_gap_mm": float(np.median(J)), "flip": False}
    (S.SCENE_DIR / "calibration.json").write_text(json.dumps(out, indent=1))
    sp = S.SCENE_DIR / "scene.json"
    s = json.loads(sp.read_text()); s["cube_edge_m"], s["table_y_m"] = geo.thick, float(p_table[1]); sp.write_text(json.dumps(s, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
