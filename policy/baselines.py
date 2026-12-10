"""Two imitation-learning baselines with the same interface as the flow-matching policy.

    ACT              Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware", RSS 2023
    Diffusion Policy Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", RSS 2023 (CNN / 1-D UNet)

Both see what the flow model sees - one 192x320 RGB image in [0,1] and the 3x20 state tokens (flattened
to 60-D) - and output the next 50 actions (50,10) in the SAME normalised action space as
policy.dataset.build_windows: 3 z-scored positions, 6-D rotation, close command 0/1.

`BaselinePolicy` mirrors real2sim.rollout_sim.Policy (plan(image, ict) -> (actions, done), .cfg, .stats,
.meta, .samples) so the closed loop and the open-loop evaluation run unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_R18 = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"


# ----------------------------------------------------------------------------- shared vision backbone
FORCE_PLAIN_RESNET = False       # test switch: use the torchvision-free ResNet-18 below even when torchvision is installed


class _FrozenBN(nn.Module):
    """torchvision.ops.misc.FrozenBatchNorm2d: fixed statistics and affine, eps 1e-5."""

    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        for k, v in (("weight", torch.ones(n)), ("bias", torch.zeros(n)), ("running_mean", torch.zeros(n)), ("running_var", torch.ones(n))):
            self.register_buffer(k, v)

    def forward(self, x):
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        return x * scale.view(1, -1, 1, 1) + (self.bias - self.running_mean * scale).view(1, -1, 1, 1)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.bn1 = _FrozenBN(cout); self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.bn2 = _FrozenBN(cout)
        self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), _FrozenBN(cout)) if stride != 1 or cin != cout else None

    def forward(self, x):
        y = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(y + (x if self.downsample is None else self.downsample(x)))


class _PlainResNet18(nn.Module):
    """ResNet-18 trunk with torchvision's module names, so checkpoints trained with torchvision load unchanged."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = _FrozenBN(64); self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(_Block(64, 64, 1), _Block(64, 64, 1)); self.layer2 = nn.Sequential(_Block(64, 128, 2), _Block(128, 128, 1))
        self.layer3 = nn.Sequential(_Block(128, 256, 2), _Block(256, 256, 1)); self.layer4 = nn.Sequential(_Block(256, 512, 2), _Block(512, 512, 1))


class Backbone(nn.Module):
    """torchvision ResNet-18 up to layer4 (stride 32): (B,3,192,320) in [0,1] -> (B,512,6,10).
    Batch-norm layers are frozen (as in ACT / DETR); this also keeps weight averaging (EMA) well defined."""

    def __init__(self, pretrained: bool):
        super().__init__()
        try:
            if FORCE_PLAIN_RESNET:
                raise ImportError
            import torchvision
            from torchvision.ops.misc import FrozenBatchNorm2d
            net = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        except ImportError:                       # serving machine without torchvision: same layers, same state-dict keys
            net = _PlainResNet18()
        self.pretrained = bool(pretrained and IMAGENET_R18.exists())
        if self.pretrained:                       # local cache only: never downloads
            net.load_state_dict(torch.load(IMAGENET_R18, map_location="cpu"))
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.body((x - self.mean) / self.std)


def sinusoid_1d(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


def sinusoid_2d(h, w, d):
    """DETR-style 2-D sine embedding, (h*w, d): half the channels encode the row, half the column."""
    py, px = sinusoid_1d(h, d // 2), sinusoid_1d(w, d // 2)
    return torch.cat([py[:, None, :].expand(h, w, -1), px[None, :, :].expand(h, w, -1)], -1).reshape(h * w, d)


# ----------------------------------------------------------------------------- ACT
class ACT(nn.Module):
    """Action Chunking Transformer: CVAE whose decoder is a DETR-style encoder-decoder transformer.

    Style encoder q(z | state, a_1:H): transformer encoder over [CLS, state, actions] -> mean / log-variance.
    Policy: transformer encoder over [z, state, 60 image-feature tokens]; decoder with H learned queries.
    Loss: L1(action) + kl_weight * KL(q || N(0,I)).  Inference: z = 0 (the prior mean)."""

    def __init__(self, state_dim=60, action_dim=10, horizon=50, hidden=256, heads=8, enc_layers=4, dec_layers=4,
                 feedforward=1024, latent=32, dropout=0.1, kl_weight=10.0, pretrained_backbone=True, feat_hw=(6, 10)):
        super().__init__()
        self.horizon, self.latent, self.kl_weight = horizon, latent, kl_weight
        self.backbone = Backbone(pretrained_backbone)
        self.img_proj = nn.Conv2d(512, hidden, 1)
        layer = lambda: nn.TransformerEncoderLayer(hidden, heads, feedforward, dropout, batch_first=True)
        # style-variable (CVAE) encoder
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.sty_state, self.sty_action = nn.Linear(state_dim, hidden), nn.Linear(action_dim, hidden)
        self.style_encoder = nn.TransformerEncoder(layer(), enc_layers, enable_nested_tensor=False)
        self.to_latent = nn.Linear(hidden, 2 * latent)
        self.register_buffer("sty_pos", sinusoid_1d(horizon + 2, hidden)[None])
        # policy
        self.latent_proj, self.state_proj = nn.Linear(latent, hidden), nn.Linear(state_dim, hidden)
        self.extra_pos = nn.Parameter(torch.zeros(1, 2, hidden))           # learned positions of [z, state]
        self.register_buffer("img_pos", sinusoid_2d(feat_hw[0], feat_hw[1], hidden)[None])
        self.encoder = nn.TransformerEncoder(layer(), enc_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(hidden, heads, feedforward, dropout, batch_first=True), dec_layers,
                                             norm=nn.LayerNorm(hidden))
        self.queries = nn.Parameter(torch.randn(1, horizon, hidden) * 0.02)
        self.head = nn.Linear(hidden, action_dim)
        nn.init.normal_(self.cls, std=0.02); nn.init.normal_(self.extra_pos, std=0.02)

    def encode_style(self, state, actions):
        B = state.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1), self.sty_state(state)[:, None], self.sty_action(actions)], 1) + self.sty_pos
        mu, logvar = self.to_latent(self.style_encoder(x)[:, 0]).chunk(2, -1)
        return mu, logvar

    def decode(self, image, state, z):
        B = state.shape[0]
        f = self.img_proj(self.backbone(image)).flatten(2).transpose(1, 2) + self.img_pos       # (B,60,hidden)
        src = torch.cat([torch.stack([self.latent_proj(z), self.state_proj(state)], 1) + self.extra_pos, f], 1)
        memory = self.encoder(src)
        return self.head(self.decoder(self.queries.expand(B, -1, -1), memory))

    def compute_loss(self, image, state, actions):
        mu, logvar = self.encode_style(state, actions)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        pred = self.decode(image, state, z)
        l1 = F.l1_loss(pred, actions)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return l1 + self.kl_weight * kl, {"loss_l1": l1.detach(), "loss_kl": kl.detach()}

    @torch.no_grad()
    def predict(self, image, state, generator=None, samples=1, steps=None):
        """Deterministic (z = 0): `samples` and `steps` are accepted for interface parity and ignored."""
        return self.decode(image, state, torch.zeros(state.shape[0], self.latent, device=state.device))


# ----------------------------------------------------------------------------- Diffusion Policy (CNN)
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        e = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / (half - 1)))
        e = t.float()[:, None] * e[None]
        return torch.cat([e.sin(), e.cos()], -1)


class Conv1dBlock(nn.Sequential):
    def __init__(self, cin, cout, k, groups=8):
        super().__init__(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish())


class CondResBlock1d(nn.Module):
    """Two conv blocks; the conditioning vector modulates the first one's output by FiLM (scale and bias)."""

    def __init__(self, cin, cout, cond_dim, k=5, groups=8):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(cin, cout, k, groups), Conv1dBlock(cout, cout, k, groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond)[:, :, None].chunk(2, 1)
        return self.b2(scale * h + bias) + self.skip(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, action_dim, global_cond_dim, down_dims=(128, 256, 512), step_dim=128, k=5, groups=8):
        super().__init__()
        self.step = nn.Sequential(SinusoidalPosEmb(step_dim), nn.Linear(step_dim, 4 * step_dim), nn.Mish(), nn.Linear(4 * step_dim, step_dim))
        cd = step_dim + global_cond_dim
        dims = [action_dim, *down_dims]
        pairs = list(zip(dims[:-1], dims[1:]))
        self.down = nn.ModuleList([nn.ModuleList([CondResBlock1d(a, b, cd, k, groups), CondResBlock1d(b, b, cd, k, groups),
                                                  nn.Conv1d(b, b, 3, 2, 1) if i < len(pairs) - 1 else nn.Identity()]) for i, (a, b) in enumerate(pairs)])
        self.mid = nn.ModuleList([CondResBlock1d(dims[-1], dims[-1], cd, k, groups), CondResBlock1d(dims[-1], dims[-1], cd, k, groups)])
        ups = list(reversed(pairs[1:]))
        self.up = nn.ModuleList([nn.ModuleList([CondResBlock1d(2 * b, a, cd, k, groups), CondResBlock1d(a, a, cd, k, groups),
                                                nn.ConvTranspose1d(a, a, 4, 2, 1)]) for (a, b) in ups])
        self.final = nn.Sequential(Conv1dBlock(down_dims[0], down_dims[0], k, groups), nn.Conv1d(down_dims[0], action_dim, 1))
        self.multiple = 2 ** (len(down_dims) - 1)

    def forward(self, x, t, cond):
        """x (B,T,A) noisy actions, t (B,) diffusion step, cond (B,C) -> (B,T,A). T is padded to a multiple of
        2^(levels-1) by repeating the last step (50 -> 52) and the output is cropped back."""
        T = x.shape[1]
        pad = (-T) % self.multiple
        x = x.transpose(1, 2)
        if pad:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pad)], 2)
        c = torch.cat([self.step(t), cond], -1)
        skips = []
        for r1, r2, dn in self.down:
            x = r2(r1(x, c), c)
            skips.append(x)
            x = dn(x)
        for m in self.mid:
            x = m(x, c)
        for r1, r2, up in self.up:                    # as in the reference implementation: the top-level skip is unused
            x = up(r2(r1(torch.cat([x, skips.pop()], 1), c), c))
        return self.final(x)[:, :, :T].transpose(1, 2)


class SpatialSoftmax(nn.Module):
    """Feature map -> expected (x, y) image coordinates of `kp` learned keypoints (2*kp numbers in [-1,1])."""

    def __init__(self, cin, kp, hw):
        super().__init__()
        self.conv = nn.Conv2d(cin, kp, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, hw[0]), torch.linspace(-1, 1, hw[1]), indexing="ij")
        self.register_buffer("grid", torch.stack([xs.reshape(-1), ys.reshape(-1)], 1))      # (HW,2)

    def forward(self, f):
        p = F.softmax(self.conv(f).flatten(2), -1)                                            # (B,kp,HW)
        return (p @ self.grid).flatten(1)                                                     # (B,2kp)


class DiffusionPolicy(nn.Module):
    """DDPM over the action chunk (epsilon prediction, squared-cosine schedule, `train_steps` steps), 1-D FiLM UNet
    conditioned on [image keypoints, state MLP]; DDIM (eta = 0) with `infer_steps` steps at inference.
    Actions are min-max scaled to [-1,1] inside the model (as in the paper) and returned in the input space."""

    def __init__(self, state_dim=60, action_dim=10, horizon=50, down_dims=(128, 256, 512), keypoints=32, state_embed=64,
                 train_steps=100, infer_steps=10, pretrained_backbone=True, feat_hw=(6, 10)):
        super().__init__()
        self.horizon, self.action_dim, self.train_steps, self.infer_steps = horizon, action_dim, train_steps, infer_steps
        self.backbone = Backbone(pretrained_backbone)
        self.pool = SpatialSoftmax(512, keypoints, feat_hw)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, 128), nn.Mish(), nn.Linear(128, state_embed))
        self.unet = ConditionalUnet1D(action_dim, 2 * keypoints + state_embed, down_dims)
        # squared-cosine schedule (Nichol & Dhariwal 2021), betas capped at 0.999
        s = 0.008
        f = lambda i: math.cos((i / train_steps + s) / (1 + s) * math.pi / 2) ** 2
        betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(train_steps)], dtype=torch.float32)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, 0))
        self.register_buffer("a_min", -torch.ones(action_dim))
        self.register_buffer("a_max", torch.ones(action_dim))

    def set_action_range(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32).reshape(-1, self.action_dim)
        self.a_min.copy_(a.min(0).values); self.a_max.copy_(a.max(0).values)

    def _norm(self, a):
        return 2 * (a - self.a_min) / (self.a_max - self.a_min).clamp_min(1e-6) - 1

    def _unnorm(self, x):
        return (x + 1) / 2 * (self.a_max - self.a_min).clamp_min(1e-6) + self.a_min

    def condition(self, image, state):
        return torch.cat([self.pool(self.backbone(image)), self.state_mlp(state)], -1)

    def compute_loss(self, image, state, actions, noise=None, t=None):
        x0 = self._norm(actions)
        if noise is None:
            noise = torch.randn_like(x0)
        if t is None:
            t = torch.randint(0, self.train_steps, (x0.shape[0],), device=x0.device)
        ab = self.alpha_bar[t][:, None, None]
        eps = self.unet(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t, self.condition(image, state))
        loss = F.mse_loss(eps, noise)
        return loss, {"loss_eps": loss.detach()}

    @torch.no_grad()
    def predict(self, image, state, generator=None, samples=1, steps=None):
        """DDIM, eta = 0, clipped x0. `samples` > 1 returns the mean of independent samples (default 1 = the paper);
        `steps` overrides the number of DDIM steps."""
        B, dev = state.shape[0], state.device
        cond = self.condition(image, state).repeat_interleave(samples, 0)
        x = torch.randn((B * samples, self.horizon, self.action_dim), generator=generator).to(dev)
        ts = np.round(np.linspace(self.train_steps - 1, 0, int(steps or self.infer_steps))).astype(int)
        for i, t in enumerate(ts):
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=dev)
            eps = self.unet(x, torch.full((x.shape[0],), int(t), device=dev), cond)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return self._unnorm(x).reshape(B, samples, self.horizon, self.action_dim).mean(1)


# ----------------------------------------------------------------------------- construction / deployment
DEFAULTS = {
    "act": dict(hidden=256, heads=8, enc_layers=4, dec_layers=4, feedforward=1024, latent=32, dropout=0.1, kl_weight=10.0),
    "dp": dict(down_dims=(128, 256, 512), keypoints=32, state_embed=64, train_steps=100, infer_steps=10),
}


def build_model(config: dict, pretrained_backbone=None):
    """config: {"policy_type": "act"|"dp", "pred_horizon", "state_dim", "action_dim", "model": {...}}."""
    kw = dict(config["model"])
    if pretrained_backbone is not None:
        kw["pretrained_backbone"] = pretrained_backbone
    cls = {"act": ACT, "dp": DiffusionPolicy}[config["policy_type"]]
    if "down_dims" in kw:
        kw["down_dims"] = tuple(kw["down_dims"])
    return cls(state_dim=config["state_dim"], action_dim=config["action_dim"], horizon=config["pred_horizon"], **kw)


class BaselinePolicy:
    """Drop-in for real2sim.rollout_sim.Policy."""

    def __init__(self, ckpt_path, device):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        c = ck["config"]
        self.type = c["policy_type"]
        self.model = build_model(c, pretrained_backbone=False)       # weights come from the checkpoint
        self.model.load_state_dict(ck["ema"])
        self.model.to(device).eval()
        self.device = device
        self.cfg = SimpleNamespace(pred_horizon=c["pred_horizon"], image_height=c["image_height"], image_width=c["image_width"], use_rgb=True)
        self.stats = (np.array(ck["metadata"]["position_stats"]["mean"]), np.array(ck["metadata"]["position_stats"]["std"]))
        self.meta = ck["metadata"]
        if self.type == "dp":                    # rollout_sim --inference-steps sets this (number of DDIM steps); ACT has no sampler
            self.cfg.num_inference_steps = self.model.infer_steps
        self.gen = torch.Generator().manual_seed(0)
        self.samples = 1
        self.state_mode = c.get("state", "ict")    # proprio: end-to-end, the policy sees only the gripper token
        self.base_frame = self.state_mode == "proprio"   # its tokens and actions live in the robot base frame (rollouts set ref = identity)

    def plan(self, image, ict):
        with torch.no_grad():
            x = (torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0).to(self.device)
            t = np.asarray(ict, np.float32).reshape(-1, 20)
            v = np.concatenate([t[0, 1:10], t[0, 19:20]]) if self.state_mode == "proprio" else t.reshape(-1)
            s = torch.as_tensor(v.reshape(1, -1), device=self.device)
            a = self.model.predict(x, s, generator=self.gen, samples=max(1, int(self.samples)), steps=getattr(self.cfg, "num_inference_steps", None))
        return a[0].cpu().numpy(), 0.0
