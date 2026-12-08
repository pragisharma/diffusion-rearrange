"""What is actually in the demonstrations?  python -m scripts.analyze_dataset

1. Which expert demonstrations failed, and how.
2. Recoveries: how often the expert had to fix a mistake (re-grasps, corrections of
   drift caused by the injected noise).
3. Coverage: do the training data ever contain the situations a mid-task correction
   creates? Behaviour cloning only learns what it has seen, so a gap here predicts
   where the learned policies fail after a correction.

Writes results/dataset_analysis.md and results/figures/data_*.png.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rearrange.env import CUBE, X_RANGE, Y_RANGE

OUT = "results/figures"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def phases(obs: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """Label every step from what the policy sees (its two latest observations):
    0 reach, 1 carry (holding), 2 done (cube on target, not holding),
    3 'rising away, gripper open, right above a cube that is NOT on its target'.
    Label 3 is the situation a correction after placing creates. Its single frame looks
    exactly like reaching down for a cube; only the direction of motion (up, not down),
    visible in the two-frame history, tells them apart."""
    width, rel = obs[:, 1], obs[:, 2:5]          # cube - hand
    to_tgt = np.linalg.norm(obs[:, 5:7], axis=1)  # target - cube (xy)
    holding = (width < CUBE + 0.006) & (np.linalg.norm(rel[:, :2], axis=1) < 0.02) & (np.abs(rel[:, 2]) < 0.02)
    lab = np.where(holding, 1, np.where(to_tgt < 0.02, 2, 0))
    dz = np.r_[0.0, np.diff(obs[:, 0])]
    dz[np.r_[True, episode[1:] != episode[:-1]]] = 0.0
    rising_off = (~holding) & (width > 0.06) & (rel[:, 2] < -0.01) & (np.linalg.norm(rel[:, :2], axis=1) < 0.03) \
        & (to_tgt > 0.03) & (dz > 0.002)
    lab[rising_off] = 3
    return lab


def releases(d, lab):
    """Every moment the gripper lets go of a cube, and whether that cube still needed to be
    moved again afterwards (its target > 3 cm away during the next 10 steps). In real use
    this is what a correction after placing looks like."""
    out = []
    ep, act = d["episode"], d["active"]
    to_tgt = np.linalg.norm(d["obs"][:, 5:7], axis=1)
    rel = np.where((lab[:-1] == 1) & (lab[1:] != 1) & (ep[:-1] == ep[1:]))[0] + 1
    for i in rel:
        j = np.arange(i, min(i + 10, len(ep)))
        j = j[(ep[j] == ep[i]) & (act[j] == act[i])]
        out.append(dict(episode=ep[i], needs_redo=bool(to_tgt[j].max() > 0.03)))
    return pd.DataFrame(out)


def episode_events(d, eps_ids):
    """Per episode: number of grasps (a grasp after an earlier release = a re-grasp)."""
    rows = []
    lab = phases(d["obs"], d["episode"])
    for e in eps_ids:
        m = d["episode"] == e
        ph, act = lab[m], d["active"][m]
        regrasps = 0
        for c in np.unique(act):
            hold = (ph[act == c] == 1).astype(int)
            grasps = int(((np.diff(hold) == 1)).sum() + hold[0])
            regrasps += max(0, grasps - 1)
        rows.append(dict(episode=e, regrasps=regrasps, hover_steps=int((ph == 3).sum())))
    return pd.DataFrame(rows)


def describe_failures(d, eps):
    out = []
    for _, r in eps[~eps.success].iterrows():
        m = d["episode"] == r.episode
        o = d["obs"][m][-1]
        to_tgt = np.linalg.norm(o[5:7])
        holding = o[1] < CUBE + 0.006 and np.linalg.norm(o[2:4]) < 0.02
        cube_z = d["cubes"][m][-1, int(d["active"][m][-1]), 2]
        if cube_z < -0.05:
            why = "cube fell off the table"
        elif holding and to_tgt < 0.04:
            why = "time ran out while still settling the cube onto its target (< 4 cm away)"
        elif holding:
            why = "time ran out while still carrying the cube"
        elif cube_z > CUBE:
            why = "cube resting tilted or on another cube"
        else:
            why = "cube left off target after a slip"
        out.append(dict(episode=int(r.episode), cubes=int(r.n_objects), noise=r.noise, steps=int(r.steps), cause=why))
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# What is in the demonstrations", ""]
    sets = {"plain (training data of the main models)": "data", "with corrections (data_corr)": "data_corr"}
    loaded = {k: (np.load(f"{v}/demos.npz"), pd.read_csv(f"{v}/episodes.csv")) for k, v in sets.items() if os.path.exists(f"{v}/demos.npz")}

    for name, (d, eps) in loaded.items():
        lab = phases(d["obs"], d["episode"])
        md += [f"## {name}", "",
               f"- {len(eps)} episodes, {len(d['obs'])} steps; expert success {eps.success.mean():.1%} ({(~eps.success).sum()} failures)."]
        if "corr_t" in eps:
            c = eps[eps.corr_t.notna()]
            md += [f"- {len(c)} episodes contain a mid-task target move "
                   f"({', '.join(f'{k}: {v}' for k, v in c.corr_phase.value_counts().items())}); expert success on them {c.success.mean():.1%}."]
        share = pd.Series(lab).value_counts(normalize=True).reindex(range(4), fill_value=0)
        md += [f"- Share of steps by situation: reaching {share[0] + share[3]:.1%}, carrying {share[1]:.1%}, done/waiting {share[2]:.1%}."]
        r = releases(d, lab)
        md += [f"- The gripper lets go of a cube {len(r)} times. **After {int(r.needs_redo.sum())} of those releases "
               f"({r.needs_redo.mean():.2%}) the cube still had to be moved again** — the situation a user's correction after "
               f"placing creates."]
        ev = episode_events(d, eps.episode.values)
        ev = ev.merge(eps[["episode", "noise", "n_objects"]], on="episode")
        md += ["", "Re-grasps (the expert lost or had to re-take a cube) by injected noise level:", "",
               ev.groupby("noise").agg(episodes=("regrasps", "size"), share_with_regrasp=("regrasps", lambda x: (x > 0).mean()),
                                       regrasps=("regrasps", "sum")).round(3).to_markdown(), ""]
        f = describe_failures(d, eps)
        if len(f):
            md += ["Expert failures:", "", f.cause.value_counts().to_frame("episodes").to_markdown(), ""]
            md += ["Failure rate by injected noise level: " + ", ".join(f"{k}: {v:.1%}" for k, v in (1 - eps.groupby('noise').success.mean()).items()), ""]

    # ---- figures
    d, eps = loaded["plain (training data of the main models)"]
    lab = phases(d["obs"], d["episode"])
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, noise in zip(axs, [0.0, 0.1, 0.2]):
        pick = eps[(eps.n_objects == 1) & (eps.noise == noise)].head(25)
        for _, r in pick.iterrows():
            m = d["episode"] == r.episode
            ee = d["ee"][m]
            ax.plot(ee[:, 1], ee[:, 0], lw=0.7, alpha=0.75)
            ax.plot(r.goal_y, r.goal_x, "kx", ms=4)
            ax.plot(r.start_y, r.start_x, "o", ms=3, mfc="none", color="0.4")
        ax.set(title=f"Hand paths, noise level {noise}", xlabel="y (m)", ylabel="x (m)",
               xlim=(Y_RANGE[0] - 0.12, Y_RANGE[1] + 0.12), ylim=(X_RANGE[0] - 0.12, X_RANGE[1] + 0.12))
        ax.set_aspect("equal")
    fig.suptitle("Single-cube demonstrations (o = cube start, x = target): more injected noise = wobblier paths the expert has to correct")
    fig.tight_layout(); fig.savefig(f"{OUT}/data_paths_by_noise.png"); plt.close(fig)

    # coverage: of all releases, how many leave a cube that must be moved again?
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names, vals = [], []
    for name, (dd, _) in loaded.items():
        r = releases(dd, phases(dd["obs"], dd["episode"]))
        names.append(name.split(" (")[0]); vals.append(int(r.needs_redo.sum()))
    bars = ax.barh(names, vals, color=["tab:blue", "tab:orange"][: len(vals)])
    for b, v in zip(bars, vals):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {v}", va="center")
    ax.set(xlabel="times the expert let go of a cube that then had to be moved again",
           title="Training examples of 'I just placed it, now it must move again'")
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(f"{OUT}/data_coverage_after_release.png"); plt.close(fig)

    if "with corrections (data_corr)" in loaded:
        dc, ec = loaded["with corrections (data_corr)"]
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        for ax, ph in zip(axs, ["reach", "transport", "placed"]):
            pick = ec[(ec.n_objects == 1) & (ec.corr_phase == ph) & ec.corr_t.notna()].head(12)
            for _, r in pick.iterrows():
                m = dc["episode"] == r.episode
                ee, t = dc["ee"][m], int(r.corr_t)
                line, = ax.plot(ee[: t + 1, 1], ee[: t + 1, 0], lw=0.8, alpha=0.5)
                ax.plot(ee[t:, 1], ee[t:, 0], lw=1.4, color=line.get_color())
                ax.plot(ee[t, 1], ee[t, 0], "o", ms=4, color=line.get_color())
                ax.plot(r.goal_y, r.goal_x, "x", ms=5, color=line.get_color())
            ax.set(title=f"Correction {ph if ph != 'transport' else 'while carrying'}", xlabel="y (m)", ylabel="x (m)",
                   xlim=(Y_RANGE[0] - 0.12, Y_RANGE[1] + 0.12), ylim=(X_RANGE[0] - 0.12, X_RANGE[1] + 0.12))
            ax.set_aspect("equal")
        fig.suptitle("Corrected demonstrations: faint = before the target moved, bold = after (dot = moment of the move, x = new target)")
        fig.tight_layout(); fig.savefig(f"{OUT}/data_corrected_paths.png"); plt.close(fig)

    open("results/dataset_analysis.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
