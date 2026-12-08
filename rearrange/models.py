"""The two imitation-learning policies.

Both map the last OBS_HORIZON observations to a chunk of HORIZON future actions.
  * MLPPolicy       - behaviour cloning, direct regression with MSE.
  * DiffusionPolicy - DDPM over the action chunk, conditioned on the observations with
                      FiLM in a small 1-D temporal U-Net (Chi et al., 2023). Trained with
                      the epsilon objective (Ho et al., 2020), sampled with DDIM.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .expert import ACT_DIM, OBS_DIM

HORIZON = 16
OBS_HORIZON = 2
COND_DIM = OBS_DIM * OBS_HORIZON


class Normalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(OBS_DIM))
        self.register_buffer("obs_std", torch.ones(OBS_DIM))
        self.register_buffer("act_scale", torch.ones(ACT_DIM))

    def fit(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        self.obs_mean.copy_(obs.mean(0))
        self.obs_std.copy_(obs.std(0).clamp_min(1e-4))
        self.act_scale.copy_(act.abs().amax(0).clamp_min(1e-4))

    def obs(self, o):  # (..., OBS_HORIZON, OBS_DIM) -> (..., COND_DIM)
        return ((o - self.obs_mean) / self.obs_std).flatten(-2)

    def act(self, a):
        return a / self.act_scale

    def unact(self, a):
        return a * self.act_scale


# ------------------------------------------------------------------ MLP BC
class MLPPolicy(nn.Module):
    name = "mlp"

    def __init__(self, hidden: int = 512, depth: int = 4):
        super().__init__()
        self.norm = Normalizer()
        layers, d = [], COND_DIM
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, HORIZON * ACT_DIM))
        self.net = nn.Sequential(*layers)

    def forward(self, cond):
        return self.net(cond).view(-1, HORIZON, ACT_DIM)

    def loss(self, obs, act):
        return F.mse_loss(self(self.norm.obs(obs)), self.norm.act(act))

    @torch.no_grad()
    def predict(self, obs, **_):
        return self.norm.unact(self(self.norm.obs(obs))).clamp(-1, 1)


# ------------------------------------------------------------ diffusion
class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        x = t.float()[:, None] * freqs[None]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(8, cout), nn.Mish())

    def forward(self, x):
        return self.block(x)


class FiLMResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.b1, self.b2 = ConvBlock(cin, cout), ConvBlock(cout, cout)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cout * 2))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond).chunk(2, dim=-1)
        h = h * (1 + scale[..., None]) + bias[..., None]
        return self.b2(h) + self.skip(x)


class UNet1D(nn.Module):
    def __init__(self, dims=(32, 64, 128), t_dim=64):
        super().__init__()
        self.t_emb = nn.Sequential(SinusoidalEmb(t_dim), nn.Linear(t_dim, t_dim * 4), nn.Mish(), nn.Linear(t_dim * 4, t_dim))
        c = t_dim + COND_DIM
        chans = [ACT_DIM, *dims]
        self.down = nn.ModuleList()
        for i in range(len(dims)):
            last = i == len(dims) - 1
            self.down.append(nn.ModuleList([
                FiLMResBlock(chans[i], chans[i + 1], c),
                FiLMResBlock(chans[i + 1], chans[i + 1], c),
                nn.Identity() if last else nn.Conv1d(chans[i + 1], chans[i + 1], 3, 2, 1),
            ]))
        self.mid = nn.ModuleList([FiLMResBlock(dims[-1], dims[-1], c), FiLMResBlock(dims[-1], dims[-1], c)])
        self.up = nn.ModuleList()
        for i in reversed(range(len(dims) - 1)):
            self.up.append(nn.ModuleList([
                FiLMResBlock(dims[i + 1] * 2, dims[i], c),
                FiLMResBlock(dims[i], dims[i], c),
                nn.ConvTranspose1d(dims[i], dims[i], 4, 2, 1),
            ]))
        self.out = nn.Sequential(ConvBlock(dims[0], dims[0]), nn.Conv1d(dims[0], ACT_DIM, 1))

    def forward(self, x, t, cond):  # x: (B, H, A)
        x = x.transpose(1, 2)
        c = torch.cat([self.t_emb(t), cond], dim=-1)
        skips = []
        for r1, r2, down in self.down:
            x = r2(r1(x, c), c)
            skips.append(x)
            x = down(x)
        for r in self.mid:
            x = r(x, c)
        for r1, r2, up in self.up:
            x = up(r2(r1(torch.cat([x, skips.pop()], dim=1), c), c))
        return self.out(x).transpose(1, 2)


class DiffusionPolicy(nn.Module):
    name = "diffusion"

    def __init__(self, train_steps: int = 100):
        super().__init__()
        self.norm = Normalizer()
        self.net = UNet1D()
        self.T = train_steps
        # squared-cosine schedule (Nichol & Dhariwal)
        s = 0.008
        x = torch.linspace(0, train_steps, train_steps + 1)
        ac = torch.cos(((x / train_steps) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(1e-5, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, dim=0))

    def loss(self, obs, act):
        x0 = self.norm.act(act)
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self.alpha_bar[t][:, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(self.net(xt, t, self.norm.obs(obs)), eps)

    @torch.no_grad()
    def predict(self, obs, steps: int = 10, generator: torch.Generator | None = None):
        """Deterministic DDIM sampling (eta = 0) with `steps` denoising iterations."""
        cond = self.norm.obs(obs)
        B = cond.shape[0]
        x = torch.randn((B, HORIZON, ACT_DIM), generator=generator).to(cond.device)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for i, t in enumerate(ts):
            ab = self.alpha_bar[t]
            eps = self.net(x, torch.full((B,), t, device=cond.device), cond)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.2, 1.2)
            if i == len(ts) - 1:
                x = x0
            else:
                ab_prev = self.alpha_bar[ts[i + 1]]
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return self.norm.unact(x).clamp(-1, 1)


class UNetBCPolicy(nn.Module):
    """Ablation: the diffusion policy's exact U-Net, trained by plain regression (MSE),
    one forward pass, no noise and no denoising. Separates 'architecture' from 'diffusion'."""
    name = "unet_bc"

    def __init__(self):
        super().__init__()
        self.norm = Normalizer()
        self.net = UNet1D()

    def forward(self, cond):
        x = torch.zeros((cond.shape[0], HORIZON, ACT_DIM), device=cond.device)
        return self.net(x, torch.zeros(cond.shape[0], dtype=torch.long, device=cond.device), cond)

    def loss(self, obs, act):
        return F.mse_loss(self(self.norm.obs(obs)), self.norm.act(act))

    @torch.no_grad()
    def predict(self, obs, **_):
        return self.norm.unact(self(self.norm.obs(obs))).clamp(-1, 1)


def build_policy(kind: str, **config):
    if kind == "mlp":
        return MLPPolicy(**config)
    if kind == "unet_bc":
        return UNetBCPolicy()
    return DiffusionPolicy()


def load_policy(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_policy(ckpt["kind"], **ckpt.get("config", {}))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
