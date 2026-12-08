"""Train the MLP behaviour-cloning baseline and the diffusion policy on the same data.

    python -m scripts.train --model mlp
    python -m scripts.train --model diffusion
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from rearrange.models import HORIZON, OBS_HORIZON, build_policy


def build_windows(d, episodes: np.ndarray):
    """Index arrays for (obs history, action chunk) windows. A window never crosses a
    change of active cube; chunks are padded by repeating the segment's last action."""
    ep, active = d["episode"], d["active"]
    keep = np.isin(ep, episodes)
    seg_break = np.r_[True, (ep[1:] != ep[:-1]) | (active[1:] != active[:-1])]
    seg_id = np.cumsum(seg_break) - 1
    n = len(ep)
    idx = np.arange(n)
    seg_start = np.maximum.accumulate(np.where(seg_break, idx, 0))
    last_of_seg = np.r_[seg_break[1:], True]
    seg_end = np.minimum.accumulate(np.where(last_of_seg, idx, n)[::-1])[::-1]
    t = idx[keep]
    obs_idx = np.stack([np.maximum(t - (OBS_HORIZON - 1 - j), seg_start[t]) for j in range(OBS_HORIZON)], 1)
    act_idx = np.minimum(t[:, None] + np.arange(HORIZON)[None], seg_end[t][:, None])
    return obs_idx, act_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "diffusion", "unet_bc"], required=True)
    ap.add_argument("--name", default=None, help="checkpoint name (default: the model kind)")
    ap.add_argument("--hidden", type=int, default=512, help="MLP width")
    ap.add_argument("--depth", type=int, default=4, help="MLP hidden layers")
    ap.add_argument("--extra-data", nargs="*", default=[], help="more dataset folders to train on (e.g. DAgger rounds)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(a.out, exist_ok=True)
    epochs = a.epochs or 40

    d = np.load(f"{a.data}/demos.npz")
    eps = pd.read_csv(f"{a.data}/episodes.csv")
    eps = eps[eps.success]  # imitate successful demonstrations only
    obs_all = torch.from_numpy(d["obs"]).float()
    act_all = torch.from_numpy(d["act"]).float()
    tr_o, tr_a = build_windows(d, eps[eps.split == "train"].episode.values)
    va_o, va_a = build_windows(d, eps[eps.split == "val"].episode.values)
    base_o, base_a = tr_o, tr_a
    for extra in a.extra_data:  # DAgger rounds: (obs history, expert action chunk) pairs, already windowed
        x = np.load(f"{extra}/dagger.npz")
        n_new, o0, a0 = len(x["obs_hist"]), len(obs_all), len(act_all)
        obs_all = torch.cat([obs_all, torch.from_numpy(x["obs_hist"].reshape(-1, x["obs_hist"].shape[-1])).float()])
        act_all = torch.cat([act_all, torch.from_numpy(x["act_chunk"].reshape(-1, x["act_chunk"].shape[-1])).float()])
        tr_o = np.concatenate([tr_o, o0 + np.arange(n_new * OBS_HORIZON).reshape(n_new, OBS_HORIZON)])
        tr_a = np.concatenate([tr_a, a0 + np.arange(n_new * HORIZON).reshape(n_new, HORIZON)])
        print(f"  + {n_new} DAgger windows from {extra}")
    print(f"{a.model}: {len(tr_o)} train windows, {len(va_o)} val windows, device {a.device}")

    config = dict(hidden=a.hidden, depth=a.depth) if a.model == "mlp" else {}
    model = build_policy(a.model, **config)
    model.norm.fit(obs_all[np.unique(base_o)], act_all[np.unique(base_a)])
    model.to(a.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    obs_dev, act_dev = obs_all.to(a.device), act_all.to(a.device)
    tr_o, tr_a, va_o, va_a = (torch.from_numpy(x).to(a.device) for x in (tr_o, tr_a, va_o, va_a))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    steps_per_epoch = len(tr_o) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=epochs * steps_per_epoch, pct_start=0.05)
    log, t0 = [], time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_o), device=a.device)
        tot = 0.0
        for b in range(steps_per_epoch):
            j = perm[b * a.batch:(b + 1) * a.batch]
            loss = model.loss(obs_dev[tr_o[j]], act_dev[tr_a[j]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.005)
            tot += loss.item()
        # validation: training objective + open-loop action error of the predicted chunk
        with torch.no_grad():
            torch.manual_seed(1)
            j = torch.randperm(len(va_o), device=a.device)[:4096]
            vo, va = obs_dev[va_o[j]], act_dev[va_a[j]]
            val_loss = ema.loss(vo, va).item()
            val_act_mse = ((ema.predict(vo) - va) ** 2).mean().item()
        log.append(dict(epoch=epoch + 1, train_loss=tot / steps_per_epoch, val_loss=val_loss,
                        val_action_mse=val_act_mse, seconds=time.time() - t0))
        print(json.dumps(log[-1]), flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    name = a.name or a.model
    torch.save({"kind": a.model, "config": config, "state_dict": ema.cpu().state_dict(), "params": n_params}, f"{a.out}/{name}.pt")
    pd.DataFrame(log).assign(model=name, params=n_params).to_csv(f"{a.out}/{name}_log.csv", index=False)
    print(f"saved {a.out}/{name}.pt ({n_params / 1e6:.2f}M params, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
