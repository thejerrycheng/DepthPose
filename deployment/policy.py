"""Policy loading and the two tensor conventions of the deployment (copied verbatim from the training / rollout code
so that this package imports nothing from the simulator): the 192 x 320 policy image and the 6-D rotation."""
from __future__ import annotations

import cv2
import numpy as np


def to_policy(img):
    out = np.zeros((192, 320, 3), np.uint8)
    out[6:186] = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    return out


def rot6d_to_matrix(r):
    c = np.asarray(r, float).reshape(3, 2)
    a = c[:, 0] / max(np.linalg.norm(c[:, 0]), 1e-8)
    b = c[:, 1] - (a @ c[:, 1]) * a
    b /= max(np.linalg.norm(b), 1e-8)
    return np.column_stack([a, b, np.cross(a, b)])


class Policy:
    def __init__(self, ckpt_path, device):
        import torch
        from policy.train import StackConfig
        from policy.humanego.models import create_model
        self.torch = torch
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = {k: v for k, v in ck["config"].items() if k in StackConfig.__dataclass_fields__}
        self.cfg = StackConfig(**cfg)
        self.model = create_model(self.cfg).to(device)
        self.model.load_state_dict(ck["ema"])
        self.model.eval()
        self.device = device
        self.stats = (np.array(ck["metadata"]["position_stats"]["mean"]), np.array(ck["metadata"]["position_stats"]["std"]))
        self.meta = ck["metadata"]
        self.gen = torch.Generator().manual_seed(0)

    def plan(self, image, ict, active=False):
        """Sample the next pred_horizon actions: (H, 10) = normalised position, 6-D rotation, grasp.

        active=True averages only the `active_k` samples that travel farthest instead of all of them. At a
        start the samples split into "wait" and "go" (the demonstrations begin with a pause of varying
        length); their mean moves ~3 mm per executed chunk and the hand stalls. See deploy.core.STALL_*."""
        t = self.torch
        with t.no_grad():
            x_rgb = (t.as_tensor(image, dtype=t.float32).permute(2, 0, 1)[None] / 255.0).to(self.device) if self.cfg.use_rgb else \
                t.zeros((1, 3, self.cfg.image_height, self.cfg.image_width), device=self.device)
            x_ict = t.as_tensor(ict[None], dtype=t.float32, device=self.device)
            mask = t.ones((1, ict.shape[0]), dtype=t.bool, device=self.device)
            S_ = max(1, int(getattr(self, "samples", 1)))
            # S_ independent flow samples in one batch; their MEAN is executed. One sample of this model
            # scatters by ~15 mm around the mean even on training data (measured), which is too coarse for
            # a 41 mm cube; averaging 8 brought the open-loop error at 0.27 s from 17 mm to 10 mm.
            x = t.randn((S_, self.cfg.pred_horizon, 10), generator=self.gen).to(self.device)
            x_rgb, x_ict, mask = x_rgb.expand(S_, -1, -1, -1), x_ict.expand(S_, -1, -1), mask.expand(S_, -1)
            n = self.cfg.num_inference_steps
            steps = [x[..., :3].mean(0).cpu().numpy()]          # for display: the samples' mean position path after every flow step
            for i in range(n):
                tt = t.full((S_, 1), i / n, device=self.device)
                out = self.model(x_rgb=x_rgb, x_ict=x_ict, ict_mask=mask, x_t=x, t=tt)
                x = x + out["v_pred"] / n
                steps.append(x[..., :3].mean(0).cpu().numpy())
            self.flow_dbg = {"steps": steps, "samples": x[..., :3].cpu().numpy(), "n": n}   # (normalised positions, reference frame)
            done = float(t.sigmoid(out["done_logit"])[0, 0])
            k = int(getattr(self, "active_k", 3))
            if active and S_ > k:
                std = t.as_tensor(self.stats[1], dtype=x.dtype, device=x.device)
                travel = ((x[:, -1, :3] - x[:, 0, :3]) * std).norm(dim=1)
                x = x[travel.topk(k).indices]
        return x.mean(0).cpu().numpy(), done


def load_policy(ckpt_path, device, policy_type="flow"):
    """flow: the flow-matching policy above; act / dp: the baselines (policy.baselines, same interface)."""
    if policy_type == "flow":
        return Policy(ckpt_path, device)
    from policy.baselines import BaselinePolicy
    return BaselinePolicy(ckpt_path, device)
