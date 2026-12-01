"""Exploratory analysis of the demonstration dataset.  python -m scripts.eda"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rearrange.env import X_RANGE, Y_RANGE

OUT = "results/figures"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load("data/demos.npz")
    eps = pd.read_csv("data/episodes.csv")
    lines = ["# Dataset summary", "", f"- episodes: {len(eps)}  |  control steps: {len(d['obs'])}",
             f"- split: {eps.split.value_counts().to_dict()}", f"- expert success rate: {eps.success.mean():.3f}", "",
             eps.groupby("n_objects").agg(episodes=("steps", "size"), mean_steps=("steps", "mean"),
                                          success=("success", "mean"), mean_final_err_mm=("max_final_err", lambda x: 1000 * x.mean()),
                                          passive_disturbance_mm=("passive_disturbance", lambda x: 1000 * x.mean())).round(3).to_markdown()]

    # 1. example trajectories (top-down) for single-cube demos
    fig, ax = plt.subplots(figsize=(5, 4.2))
    one = eps[(eps.n_objects == 1) & eps.success].head(40)
    for _, r in one.iterrows():
        m = d["episode"] == r.episode
        c = d["cubes"][m, 0]
        ax.plot(c[:, 1], c[:, 0], lw=0.8, alpha=0.7)
        ax.plot(r.goal_y, r.goal_x, "kx", ms=4)
    ax.set(xlabel="y (m)", ylabel="x (m)", title="Cube paths in 40 single-cube demonstrations (x = target)",
           xlim=(Y_RANGE[0] - 0.04, Y_RANGE[1] + 0.04), ylim=(X_RANGE[0] - 0.04, X_RANGE[1] + 0.04))
    ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_trajectories.png"); plt.close(fig)

    # 2. travel distance / reach distance vs episode length (task difficulty proxy)
    s1 = eps[(eps.n_objects == 1) & eps.success]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    axs[0].scatter(s1.travel * 100, s1.steps, s=6, alpha=0.5, c=s1.gain, cmap="viridis")
    axs[0].set(xlabel="cube travel distance (cm)", ylabel="steps to finish", title="Longer moves take longer")
    axs[1].scatter(s1.reach * 100, s1.steps, s=6, alpha=0.5, color="tab:orange")
    axs[1].set(xlabel="hand-to-cube distance at start (cm)", ylabel="steps to finish", title="Reach distance")
    hb = axs[2].hexbin(s1.start_y, s1.start_x, C=s1.steps, gridsize=9, cmap="magma_r")
    fig.colorbar(hb, ax=axs[2], label="mean steps")
    axs[2].set(xlabel="start y (m)", ylabel="start x (m)", title="Steps by cube start position")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_difficulty.png"); plt.close(fig)
    lines += ["", f"- corr(travel distance, steps) = {s1.travel.corr(s1.steps):.2f};  corr(reach distance, steps) = {s1.reach.corr(s1.steps):.2f}"]

    # 3. action distribution (multi-modality check) and phase mix
    act = d["act"]
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
    for j, name in enumerate(["dx", "dy", "dz", "gripper"]):
        axs[j].hist(act[:, j], bins=60, color="tab:blue")
        axs[j].set(title=f"action: {name}", yscale="log")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_actions.png"); plt.close(fig)

    # 4. how much do the *other* cubes get moved while one is being handled?
    multi = eps[eps.n_objects > 1]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for n, g in multi.groupby("n_objects"):
        ax.hist(g.passive_disturbance * 1000, bins=np.linspace(0, 20, 41), alpha=0.6, label=f"{n} cubes")
    ax.set(xlabel="total movement of non-active cubes (mm)", ylabel="episodes", title="Side effects on other cubes (expert)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_side_effects.png"); plt.close(fig)
    lines += [f"- episodes where non-active cubes moved > 5 mm in total: {(multi.passive_disturbance > 0.005).mean():.1%}"]

    open("results/eda_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
