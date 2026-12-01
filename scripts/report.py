"""Turn results/eval.csv into figures and a markdown summary.  python -m scripts.report"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/figures"
C = {"expert": "#7f7f7f", "mlp": "#1f77b4", "diffusion": "#ff7f0e"}
NAME = {"expert": "Scripted expert", "mlp": "MLP BC", "diffusion": "Diffusion policy"}
PHASE = {"reach": "while reaching", "transport": "while carrying", "placed": "after placing"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, p - (c - h)), max(0.0, (c + h) - p)


def rate(g):
    lo, hi = wilson(g.success.sum(), len(g))
    return pd.Series({"success": g.success.mean(), "lo": lo, "hi": hi, "episodes": len(g)})


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv("results/eval.csv")
    md = ["# Evaluation summary", "", "All numbers are closed-loop rollouts in simulation on held-out scenes. "
          "Success = every cube within 2 cm of its target, on the table, gripper open, held for 5 steps before the time limit. "
          "Intervals in figures are 95% Wilson intervals.", ""]

    # ---------------------------------------------------------------- A: static
    A = df[df.exp == "A"]
    a = A.groupby(["policy", "n"]).apply(rate, include_groups=False).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    w = 0.26
    for j, pol in enumerate(["expert", "mlp", "diffusion"]):
        g = a[a.policy == pol]
        axs[0].bar(g.n + (j - 1) * w, g.success, w, yerr=[g.lo, g.hi], color=C[pol], label=NAME[pol], capsize=2)
        ok = A[(A.policy == pol) & A.success]
        axs[1].bar(np.arange(1, 4) + (j - 1) * w, [ok[ok.n == n].steps.mean() * 0.04 for n in (1, 2, 3)], w, color=C[pol])
    axs[0].set(xlabel="cubes in the scene", ylabel="success rate", title="A. Static targets: success", xticks=[1, 2, 3], ylim=(0, 1.05))
    axs[1].set(xlabel="cubes in the scene", ylabel="seconds (successful episodes)", title="A. Static targets: time to finish", xticks=[1, 2, 3])
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/static_success.png"); plt.close(fig)
    tA = A.groupby(["policy", "n"]).agg(episodes=("success", "size"), success=("success", "mean"),
                                        median_final_err_mm=("final_err", lambda x: 1000 * x.median()),
                                        mean_steps_when_successful=("steps", lambda x: x[A.loc[x.index, "success"]].mean())).round(3)
    md += ["## A. Static targets (k = 8)", "", tA.to_markdown(), ""]

    # difficulty: success vs travel distance (single cube)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    A1 = A[A.n == 1].copy()
    A1["bin"] = pd.cut(A1.travel * 100, [0, 15, 25, 35, 60])
    for pol in ["expert", "mlp", "diffusion"]:
        g = A1[A1.policy == pol].groupby("bin", observed=True).success.mean()
        ax.plot(range(len(g)), g.values, "o-", color=C[pol], label=NAME[pol])
    ax.set(xticks=range(4), xticklabels=["<15", "15-25", "25-35", ">35"], xlabel="cube travel distance (cm)", ylabel="success rate",
           title="Task difficulty vs travel distance (1 cube)", ylim=(0, 1.05))
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/difficulty_travel.png"); plt.close(fig)

    # ---------------------------------------------------------------- B: corrections
    B = df[df.exp == "B"]
    per = B[~B.event]
    # RQ1 heatmaps at k=8
    fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, pol in zip(axs, ["expert", "mlp", "diffusion"]):
        g = per[(per.policy == pol) & (per.k == 8)].pivot_table(index="phase", columns="dist", values="success").reindex(list(PHASE))
        im = ax.imshow(g.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        for (i, j), v in np.ndenumerate(g.values):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10)
        ax.set(xticks=range(g.shape[1]), xticklabels=[f"{int(d * 100)} cm" for d in g.columns], yticks=range(3),
               yticklabels=[PHASE[p] for p in g.index], xlabel="how far the target was moved", title=f"{NAME[pol]}" + ("" if pol == "expert" else " (k = 8)"))
    fig.suptitle("B. Success after a mid-episode target correction, by timing and size", y=1.02)
    fig.colorbar(im, ax=axs, fraction=0.02)
    fig.savefig(f"{OUT}/correction_heatmap.png", bbox_inches="tight"); plt.close(fig)

    tB1 = B[(B.k == 8) & ~B.event].groupby("policy").agg(
        episodes=("success", "size"), success=("success", "mean"), median_final_err_mm=("final_err", lambda x: 1000 * x.median()),
        recovery_s=("recovery_steps", lambda x: 0.04 * x.mean()), model_calls=("n_infer", "mean"), infer_ms_per_call=("infer_ms", "sum")).round(3)
    calls = B[(B.k == 8) & ~B.event].groupby("policy").n_infer.sum()
    tB1["infer_ms_per_call"] = (tB1["infer_ms_per_call"] / calls.replace(0, np.nan)).round(2)
    md += ["## B. One cube, target moved mid-episode (RQ1, k = 8)", "", tB1.to_markdown(), "",
           "By correction timing:", "", B[(B.k == 8) & ~B.event].pivot_table(index="policy", columns="phase", values="success").round(3).to_markdown(), "",
           "By correction size (m):", "", B[(B.k == 8) & ~B.event].pivot_table(index="policy", columns="dist", values="success").round(3).to_markdown(), ""]

    # RQ2: sweep over k
    L = per[per.policy != "expert"]
    sweep = L.groupby(["policy", "k"]).apply(rate, include_groups=False).reset_index()
    agg = L.groupby(["policy", "k"]).agg(corrected=("corrected", "mean"), recovery=("recovery_steps", "mean"), delay=("replan_delay", "mean"), calls=("n_infer", "mean"),
                                         ms=("infer_ms", "mean"), err=("final_err", "median")).reset_index()
    ev = B[B.event].groupby(["policy", "k"]).agg(success=("success", "mean"), recovery=("recovery_steps", "mean"),
                                                 calls=("n_infer", "mean"), ms=("infer_ms", "mean"), delay=("replan_delay", "mean")).reset_index()
    S = df[df.exp == "S"]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for pol in ["mlp", "diffusion"]:
        g, h, e = sweep[sweep.policy == pol], agg[agg.policy == pol], ev[ev.policy == pol]
        axs[0].errorbar(g.k, g.success, yerr=[g.lo, g.hi], fmt="o-", color=C[pol], label=NAME[pol], capsize=2)
        ctrl = S[S.policy == pol].groupby("k").success.mean()
        axs[0].plot(ctrl.index, ctrl.values, ":", color=C[pol], label=f"{NAME[pol]}, target never moved")
        axs[0].plot(e.k, e.success, "*", ms=11, mfc="none", color=C[pol], label=f"{NAME[pol]} + replan on correction")
        axs[1].plot(h.k, h.delay * 40, "o-", color=C[pol])
        axs[1].plot(e.k, e.delay * 40, "*", ms=11, mfc="none", color=C[pol])
        axs[2].plot(h.k, h.recovery * 0.04, "o-", color=C[pol])
        axs[2].plot(e.k, e.recovery * 0.04, "*", ms=11, mfc="none", color=C[pol])
        axs[3].plot(h.ms, g.success, "o-", color=C[pol])
        for _, r in h.iterrows():
            axs[3].annotate(f"k={int(r.k)}", (r.ms, g[g.k == r.k].success.iloc[0]), textcoords="offset points", xytext=(4, -10), fontsize=7)
    for ax in axs[:3]:
        ax.set(xscale="log", xticks=[1, 2, 4, 8, 16], xticklabels=[1, 2, 4, 8, 16], xlabel="action horizon k (steps executed per plan)")
    axs[0].set(ylabel="success rate", title="Success after a correction", ylim=(0, 1.05)); axs[0].legend(frameon=False, fontsize=7, loc="lower left")
    axs[1].set(ylabel="ms", title="Delay until the plan reacts")
    axs[2].set(ylabel="seconds", title="Recovery time (successful episodes)")
    axs[3].set(xscale="log", xlabel="model compute per episode (ms, 1 CPU thread)", ylabel="success rate", title="Success vs compute", ylim=(0, 1.05))
    fig.suptitle("B. Replanning-rate trade-off (RQ2): all correction timings and sizes pooled", y=1.03)
    fig.tight_layout(); fig.savefig(f"{OUT}/replanning_tradeoff.png", bbox_inches="tight"); plt.close(fig)
    t2 = sweep.merge(agg, on=["policy", "k"])
    t2 = t2.assign(react_ms=t2.delay * 40, recovery_s=t2.recovery * 0.04)[["policy", "k", "episodes", "corrected", "success", "react_ms", "recovery_s", "calls", "ms"]]
    t2.columns = ["policy", "k", "episodes", "correction_issued", "success", "reaction_ms", "recovery_s", "model_calls", "compute_ms_per_episode"]
    pv = B[(B.k == 8) & ~B.event & (B.policy != "expert")].pivot_table(index=["seed", "phase", "dist"], columns="policy", values="success")
    md += [f"Paired comparison at k = 8 over the same {len(pv)} scene/correction pairs: diffusion succeeded where the MLP failed in "
           f"{int((pv.diffusion > pv.mlp).sum())}, the MLP succeeded where diffusion failed in {int((pv.mlp > pv.diffusion).sum())}.", ""]
    md += ["## B. Replanning-rate sweep (RQ2)", "", t2.round(3).to_markdown(index=False), "",
           "Event-triggered replanning (plan is thrown away the moment a target moves):", "",
           ev.assign(reaction_ms=ev.delay * 40, recovery_s=ev.recovery * 0.04)[["policy", "k", "success", "reaction_ms", "recovery_s", "calls"]].round(3).to_markdown(index=False), ""]

    tS = S.pivot_table(index="policy", columns="k", values="success").round(3)
    md += ["Control - same scenes and time limit, target never moved (success by k):", "", tS.to_markdown(), ""]

    # which corrections fail most (pooled over learned policies and k)
    fail = L.assign(fail=~L.success).pivot_table(index="phase", columns="dist", values="fail").reindex(list(PHASE)).round(3)
    md += ["Failure rate by correction type (both learned policies, all k):", "", fail.to_markdown(), ""]

    # ---------------------------------------------------------------- C: multi-cube
    Cd = df[df.exp == "C"]
    tC = Cd.groupby(["policy", "corr_cube"]).agg(episodes=("success", "size"), corrected=("corrected", "mean"), success=("success", "mean"),
                                                 success_when_corrected=("success", lambda x: x[Cd.loc[x.index, "corrected"]].mean()),
                                                 bystander_shift_mm_median=("disturbed_other", lambda x: 1000 * x.median()),
                                                 bystander_shift_mm_max=("disturbed_other", lambda x: 1000 * x.max())).round(3)
    md += ["## C. Three cubes, one target moved by 10 cm while the last cube is being carried", "",
           "corr_cube 0 = an already-placed cube must be re-done; corr_cube 2 = the cube in the gripper is redirected. "
           "`corrected` = share of episodes in which the trigger state was reached, so the correction was actually issued "
           "(episodes where it never fired count as failures in `success`). `bystander_shift` = how far the already-placed cubes whose targets did NOT change ended up from where they were.", "", tC.to_markdown(), ""]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for j, pol in enumerate(["expert", "mlp", "diffusion"]):
        g = Cd[Cd.policy == pol].groupby("corr_cube").apply(rate, include_groups=False)
        axs[0].bar(np.arange(2) + (j - 1) * w, g.success, w, yerr=[g.lo, g.hi], color=C[pol], label=NAME[pol], capsize=2)
        d = Cd[(Cd.policy == pol) & Cd.corrected].disturbed_other.dropna() * 1000
        axs[1].hist(np.clip(d, 0, 30), bins=np.linspace(0, 30, 31), histtype="step", lw=1.5, color=C[pol], label=NAME[pol])
    axs[0].set(xticks=[0, 1], xticklabels=["placed cube's target moved", "carried cube's target moved"], ylabel="success rate",
               title="C. Three cubes: success after a correction", ylim=(0, 1.05))
    axs[0].legend(frameon=False, loc="lower left")
    axs[1].set(xlabel="shift of untouched, already-placed cubes (mm, clipped at 30)", ylabel="episodes", title="C. Is the rest of the arrangement preserved?", yscale="log")
    fig.tight_layout(); fig.savefig(f"{OUT}/multi_cube.png"); plt.close(fig)

    # ---------------------------------------------------------------- training curves
    logs = [pd.read_csv(f"checkpoints/{m}_log.csv") for m in ("mlp", "diffusion") if os.path.exists(f"checkpoints/{m}_log.csv")]
    if logs:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3))
        for lg in logs:
            m = lg.model.iloc[0]
            axs[0].plot(lg.epoch, lg.train_loss, color=C[m], label=f"{NAME[m]} train")
            axs[0].plot(lg.epoch, lg.val_loss, "--", color=C[m], label=f"{NAME[m]} val")
            axs[1].plot(lg.epoch, lg.val_action_mse, color=C[m], label=NAME[m])
        axs[0].set(xlabel="epoch", ylabel="training objective", yscale="log", title="Loss (objectives differ: MSE vs noise prediction)")
        axs[1].set(xlabel="epoch", ylabel="MSE vs expert chunk", title="Validation open-loop action error")
        axs[0].legend(frameon=False, fontsize=7); axs[1].legend(frameon=False)
        fig.tight_layout(); fig.savefig(f"{OUT}/training_curves.png"); plt.close(fig)
        md += ["## Models", "", pd.concat([lg.tail(1) for lg in logs])[["model", "params", "epoch", "train_loss", "val_loss", "val_action_mse", "seconds"]].round(4).to_markdown(index=False), ""]

    open("results/summary.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
