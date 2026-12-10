"""When does the released nut come to rest on the peg's plate? Measured in the real video (-> <trial>/settle.json).

After the release the nut falls along the column out of view of any model, so the curation models the fall. For the
system identification of the twin the real timing is needed: in every frame after the
release, the IoU of the final rest pose's silhouette (rest B, data_curation.nut.track) with the white pixels (gripper, skin and
peg excluded). The nut is at rest from the first frame at which that IoU reaches 90 % of its final level and stays there.

    ML2_STACK_BATCH=nut python -m data_curation.nut.settle
"""
import json

import numpy as np

from data_curation import config as C
from data_curation.dataset import Trial
from data_curation.nut import geometry as G
from data_curation.nut.measure import static_white, white_obs
from data_curation.stack import common as S


def main():
    geo, peg, oj = G.load()
    sc = S.load_scene()
    model, static = S.gripper_model(), static_white(sc)
    for n in S.stack_trials():
        d = C.PROCESSED_DIR / n
        j = json.loads((d / "cubes.json").read_text())
        if "failed" in j:
            continue
        c = np.load(d / "cubes.npz")
        tr = Trial.open(n)
        grip = dict(np.load(d / "gripper.npz"))
        r = int(c["r"])
        sil = G.silhouette(geo.boxes(), c["B"], sc["T_world_rgb"], S.K_OUT, (S.OUT_H, S.OUT_W))
        ious, ts = [], []
        for i in range(r + 1, tr.n):
            _, w, ex = white_obs(tr, i, sc, grip, model, static, largest=False)
            vis = sil & ~ex
            ious.append(G.iou(vis, w & (sil | ~ex) & ~ex) if vis.sum() > 200 else np.nan)
            ts.append(float(tr.t[i] - tr.t[r]))
        I = np.array(ious)
        fin = np.nanmedian(I[-10:])
        ok = np.nan_to_num(I, nan=0.0) >= 0.9 * fin
        k = next((i for i in range(len(ok)) if ok[i:].mean() > 0.9), None)
        out = {"release_frame": r, "settle_s": None if k is None else ts[k], "final_iou": float(fin)}
        (d / "settle.json").write_text(json.dumps(out))
        print(n, out, flush=True)


if __name__ == "__main__":
    main()
