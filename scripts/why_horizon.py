"""Why does the diffusion policy cope with long open-loop plans (large k) better?

    python -m scripts.why_horizon --policies mlp mlp_4m unet_bc diffusion

Part 1, open loop, on held-out validation windows (no simulator):
  * where the planned hand path ends up vs the expert's, step by step into the plan;
  * how wrong the gripper command is (open vs close) step by step into the plan;
  * the same, restricted to the hard moments: about to grasp, about to release.
Part 2, closed loop, in the simulator with static targets and long plans (k = 16):
  * what exactly goes wrong in failed episodes (missed grasps, drops, ...).

Writes results/why_horizon.md, results/why_horizon_rollouts.csv, results/figures/why_*.png.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rearrange.env import CUBE
from rearrange.models import HORIZON, load_policy
from scripts.train import build_windows

OUT = "results/figures"
COL = {"mlp": "#1f77b4", "mlp_1m": "#6baed6", "mlp_4m": "#08306b", "unet_bc": "#2ca02c", "diffusion": "#ff7f0e",
       "mlp_corr": "#9467bd", "diffusion_corr": "#d62728", "mlp_dagger3": "#17becf"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def open_loop(policies, n_windows=6000):
    d = np.load("data/demos.npz")
    eps = pd.read_csv("data/episodes.csv")
    eps = eps[eps.success & (eps.split == "val")]
    o_idx, a_idx = build_windows(d, eps.episode.values)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(o_idx), size=min(n_windows, len(o_idx)), replace=False)
    obs = torch.from_numpy(d["obs"][o_idx[pick]]).float()
    exp = d["act"][a_idx[pick]]                                    # (N, 16, 4) expert chunks
    last = d["obs"][o_idx[pick][:, -1]]
    # hard moments: the expert changes the gripper command somewhere in this chunk (grasp or release)
    g = exp[:, :, 3]
    switches = (np.abs(np.diff(np.sign(np.where(np.abs(g) < 0.5, 0, g)), axis=1)) > 0).any(axis=1)
    rows, paths = [], {}
    for name in policies:
        torch.manual_seed(0)
        pol = load_policy(f"checkpoints/{name}.pt")
        preds = []
        with torch.no_grad():
            for i in range(0, len(obs), 1000):
                preds.append(pol.predict(obs[i:i + 1000], steps=10, generator=torch.Generator().manual_seed(i)).numpy())
        pr = np.concatenate(preds)
        # integrated hand path: each action moves the hand by action * 5 cm (a commanded, not achieved, path)
        drift = np.linalg.norm(np.cumsum(pr[:, :, :3] - exp[:, :, :3], axis=1) * 5.0, axis=2)  # cm
        grip_wrong = np.sign(pr[:, :, 3]) != np.sign(np.where(np.abs(exp[:, :, 3]) < 0.5, pr[:, :, 3], exp[:, :, 3]))
        jerk = np.abs(np.diff(pr[:, :, :3], n=2, axis=1)).mean()
        speed = np.linalg.norm(pr[:, :, :3], axis=2).mean(0) / np.linalg.norm(exp[:, :, :3], axis=2).mean(0)
        undecided = (np.abs(pr[:, :, 3]) < 0.5).mean(0)  # gripper command stuck between open (+1) and close (-1)
        paths[name] = (drift.mean(0), speed, undecided, grip_wrong[switches].mean(0))
        rows.append(dict(policy=name, drift_cm_step4=drift[:, 3].mean(), drift_cm_step8=drift[:, 7].mean(),
                         drift_cm_step16=drift[:, 15].mean(), drift_cm_step16_at_grasp_or_release=drift[switches, 15].mean(),
                         gripper_wrong_steps9_16=grip_wrong[:, 8:].mean(), gripper_wrong_steps9_16_at_grasp_or_release=grip_wrong[switches, 8:].mean(),
                         speed_vs_expert_step16=speed[15], gripper_undecided_steps1_8=undecided[:8].mean(),
                         gripper_undecided_steps9_16=undecided[8:].mean(), plan_jerk=jerk))
    exp_jerk = np.abs(np.diff(exp[:, :, :3], n=2, axis=1)).mean()
    paths["expert"] = (np.zeros(HORIZON), np.ones(HORIZON), (np.abs(exp[:, :, 3]) < 0.5).mean(0), np.zeros(HORIZON))
    return pd.DataFrame(rows), paths, float(switches.mean()), exp_jerk


def diagnose(job):
    """One closed-loop episode with a static target; classify what went wrong."""
    name, k, seed = job
    from rearrange.env import RearrangeEnv
    from rearrange.expert import all_placed, is_holding
    from rearrange.runner import Runner
    torch.set_num_threads(1)
    env = RearrangeEnv(1)
    env.reset(1, seed=seed)
    runner = Runner(load_policy(f"checkpoints/{name}.pt"), k=k, seed=seed)
    closes = grasps = drops = 0
    was_holding, was_closed, streak, done = False, False, 0, None
    for t in range(450):
        s = env.state()
        a = runner.step(s)
        env.step(a)
        s2 = env.state()
        h = is_holding(s2, 0)
        closed = s2["width"] < CUBE + 0.006
        if closed and not was_closed:
            closes += 1
        if h and not was_holding:
            grasps += 1
        if was_holding and not h and np.linalg.norm(s2["cubes"][0, :2] - s2["targets"][0, :2]) > 0.02:
            drops += 1
        was_holding, was_closed = h, closed
        if all_placed(s2):
            streak += 1
            if streak >= 5:
                done = t
                break
        else:
            streak = 0
    s = env.state()
    err = float(np.linalg.norm(s["cubes"][0, :2] - s["targets"][0, :2]))
    env.close()
    if done is not None:
        cause = "success"
    elif grasps == 0:
        cause = "never grasped the cube"
    elif is_holding(s, 0):
        cause = "still holding the cube at time-out" if err > 0.02 else "holding it on target, never let go"
    elif err > 0.02:
        cause = "let go / dropped it off target"
    else:
        cause = "on target, but gripper or cube not settled"
    return dict(policy=name, k=k, seed=seed, success=done is not None, cause=cause, missed_grasps=max(0, closes - grasps),
                drops=drops, final_err_mm=err * 1000, steps=done if done is not None else 450)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["mlp", "mlp_1m", "mlp_4m", "unet_bc", "diffusion"])
    ap.add_argument("--seeds", type=int, default=80)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    pols = [p for p in a.policies if os.path.exists(f"checkpoints/{p}.pt")]
    os.makedirs(OUT, exist_ok=True)

    tab, paths, share_sw, exp_jerk = open_loop(pols)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(1, HORIZON + 1)
    for name in pols + ["expert"]:
        dr, sp, und, _ = paths[name]
        st = dict(color=COL.get(name, "k"), label=name, ls="--" if name == "expert" else "-", marker="o" if name != "expert" else None, ms=3)
        axs[0].plot(x, sp * 100, **st)
        axs[1].plot(x, und * 100, **st)
        if name != "expert":
            axs[2].plot(x, dr, **st)
    axs[0].set(xlabel="step into the plan", ylabel="% of the expert's speed", title="How fast the plan moves the hand")
    axs[1].set(xlabel="step into the plan", ylabel="% of steps", title="Gripper command undecided (|g| < 0.5)")
    axs[2].set(xlabel="step into the plan", ylabel="cm", title="Average distance from the expert's own plan")
    for ax in axs:
        ax.axvline(8, color="0.7", ls=":", lw=1)
    axs[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Open-loop plans on unseen validation states, step by step into the 16-step plan (dotted line: k = 8)")
    fig.tight_layout(); fig.savefig(f"{OUT}/why_plan_drift.png"); plt.close(fig)

    jobs = [(p, k, 60_000 + i) for p in pols for k in (8, 16) for i in range(a.seeds)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        roll = pd.DataFrame(pool.map(diagnose, jobs, chunksize=4))
    roll.to_csv("results/why_horizon_rollouts.csv", index=False)
    causes = roll.pivot_table(index=["policy", "k"], columns="cause", values="seed", aggfunc="count", fill_value=0)
    summ = roll.groupby(["policy", "k"]).agg(success=("success", "mean"), missed_grasps_per_ep=("missed_grasps", "mean"),
                                             drops_per_ep=("drops", "mean"), median_err_mm=("final_err_mm", "median")).round(3)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    order = [c for c in ["never grasped the cube", "still holding the cube at time-out", "let go / dropped it off target",
                         "holding it on target, never let go", "on target, but gripper or cube not settled"] if c in causes]
    sub = causes[order].xs(16, level="k").reindex(pols)
    left = np.zeros(len(sub))
    for c, colr in zip(order, ["#c8553d", "#f28f3b", "#ffc857", "#588b8b", "#93b7be"]):
        ax.barh(sub.index, sub[c], left=left, color=colr, label=c)
        left += sub[c].values
    ax.set(xlabel=f"failed episodes out of {a.seeds} (one cube, static target, k = 16)", title="What goes wrong with long plans")
    ax.invert_yaxis(); ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/why_failure_causes.png"); plt.close(fig)

    md = ["# Why the diffusion policy tolerates long plans", "",
          f"## Open loop: plans vs the expert on {6000} unseen validation states", "",
          f"{share_sw:.0%} of these windows contain a grasp or release. Drift = distance between the hand path the model "
          f"plans and the one the expert planned, if each were executed blindly. Gripper wrong = the model says open "
          f"where the expert says close or vice versa. Plan jerk = how much the planned motion changes from step to step "
          f"(expert: {exp_jerk:.4f}).", "", tab.round(4).to_markdown(index=False), "",
          f"## Closed loop: {a.seeds} single-cube scenes, static target", "", summ.to_markdown(), "",
          "Failure causes:", "", causes.to_markdown(), ""]
    open("results/why_horizon.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
