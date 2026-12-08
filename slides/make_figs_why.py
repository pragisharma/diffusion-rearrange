"""Slide-sized charts for 'why does diffusion win?'.  python slides/make_figs_why.py"""
import os
import sys

sys.path.insert(0, ".")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.why_horizon import open_loop

BG, INK, DIM = "#F6F4EE", "#0F1620", "#5B6472"
plt.rcParams.update({"font.size": 17, "font.family": "Helvetica Neue", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": DIM, "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})

# 1. plans go soft further into the future
LINES = [("mlp", "MLP", "#2F6FB0", "-"), ("mlp_4m", "MLP, 4x larger", "#8FB3D9", "-"),
         ("unet_bc", "U-Net, no diffusion", "#5FA777", "-"), ("diffusion", "Diffusion", "#E8890C", "-"), ("expert", "Expert", INK, "--")]
if "--skip-plans" in sys.argv:
    paths = None
else:
    _, paths, _, _ = open_loop([n for n, *_ in LINES if n != "expert"])
x = np.arange(1, 17)
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
for name, lab, col, ls in (LINES if paths else []):
    _, sp, und, _ = paths[name]
    kw = dict(color=col, ls=ls, lw=3.5 if name in ("mlp", "diffusion") else 2.5)
    axs[0].plot(x, sp * 100, **kw)
    axs[1].plot(x, und * 100, label=lab, **kw)
axs[0].set(xlabel="step into the 16-step plan", ylabel="% of the expert's speed", ylim=(78, 102), title="Planned hand speed")
axs[1].set(xlabel="step into the 16-step plan", ylabel="% of steps", ylim=(0, 27), title="Gripper command undecided")
for ax in axs:
    ax.grid(axis="y", color="#DAD6CB", lw=1); ax.set_xticks([1, 4, 8, 12, 16])
    ax.title.set_fontweight("bold")
axs[1].legend(frameon=False, fontsize=14, loc="upper left")
if paths:
    fig.tight_layout(); fig.savefig("slides/assets/plan_softening.png", dpi=170)
plt.close(fig)

# 2. ablation ladder: corrected success at k = 16
e = pd.read_csv("results/eval.csv")
v = pd.read_csv("results/eval_variants.csv")
df = pd.concat([e[(e.exp == "B") & ~e.event & (e.k == 16)], v[(v.exp == "B") & (v.k == 16)]])
BARS = [("mlp", "MLP  0.83M", "#2F6FB0"), ("mlp_1m", "MLP, size-matched  1.14M", "#2F6FB0"),
        ("mlp_4m", "MLP, 4x larger  4.29M", "#2F6FB0"),
        ("unet_bc", "U-Net, no diffusion  1.16M", "#5FA777"), ("diffusion", "Diffusion  1.16M", "#E8890C")]
BARS = [b for b in BARS if b[0] in set(df.policy)]
s = df.groupby("policy").success.mean() * 100
fig, ax = plt.subplots(figsize=(11, 0.9 * len(BARS) + 1.2))
y = np.arange(len(BARS))
ax.barh(y, [s[p] for p, *_ in BARS], color=[c for *_, c in BARS], height=0.62)
for i, (p, *_) in enumerate(BARS):
    ax.text(s[p] + 1, i, f"{s[p]:.0f}%", va="center", fontweight="bold", fontsize=19)
ax.set_yticks(y, [l for _, l, _ in BARS]); ax.invert_yaxis()
ax.set(xlim=(0, 105), xlabel="success after a mid-task correction, k = 16 (360 episodes each)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig("slides/assets/ablation.png", dpi=170); plt.close(fig)

# 3. DAgger: corrected success by k
d = pd.concat([e[(e.exp == "B") & ~e.event], v[v.exp == "B"]])
d = d[d.k.isin([4, 8, 16])]
G = [("mlp", "MLP (behaviour cloning)", "#2F6FB0"), ("mlp_dagger1", "MLP + DAgger, 1 round", "#9C86C4"),
     ("mlp_dagger2", "MLP + DAgger, 2 rounds", "#7A5BA8"), ("diffusion", "Diffusion (behaviour cloning)", "#E8890C")]
m = d.groupby(["policy", "k"]).success.mean() * 100
fig, ax = plt.subplots(figsize=(11, 5.8))
for j, (p, lab, col) in enumerate(G):
    xs = np.arange(3) + (j - 1.5) * 0.2
    vals = [m[(p, k)] for k in (4, 8, 16)]
    ax.bar(xs, vals, 0.19, color=col, label=lab)
    for xx, vv in zip(xs, vals):
        ax.text(xx, vv + 1, f"{vv:.0f}", ha="center", fontsize=14, color=INK)
ax.set_xticks(range(3), ["k = 4", "k = 8", "k = 16"]); ax.set(ylim=(40, 110), ylabel="success after a correction (%)")
ax.legend(frameon=False, fontsize=14, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.grid(axis="y", color="#DAD6CB", lw=1); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("slides/assets/dagger.png", dpi=170); plt.close(fig)
print("ok", dict(s.round(1)))
