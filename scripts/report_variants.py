"""Why does diffusion beat the MLP? Ablations and alternatives.  python -m scripts.report_variants

Combines results/eval.csv (mlp, diffusion) and results/eval_variants.csv (everything else)
on identical scenes and corrections: experiment B (one cube, target moved mid-task) and the
no-correction control S, at k = 4, 8, 16. Writes results/variants.md and
results/figures/variants_success.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

LABEL = {
    "mlp": "MLP (0.83M)", "mlp_1m": "MLP, size-matched (1.14M)", "mlp_4m": "MLP, 4x larger (4.29M)",
    "unet_bc": "U-Net, no diffusion (1.16M)", "diffusion": "Diffusion (1.16M)",
    "mlp_corr": "MLP + correction demos", "diffusion_corr": "Diffusion + correction demos",
    "mlp_dagger1": "MLP + DAgger round 1", "mlp_dagger2": "MLP + DAgger round 2", "mlp_dagger3": "MLP + DAgger round 3",
}
ORDER = list(LABEL)


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def main():
    e = pd.read_csv("results/eval.csv")
    e = e[e.exp.isin(["B", "S"]) & ~e.event & e.k.isin([4, 8, 16]) & (e.policy != "expert")]
    df = pd.concat([e, pd.read_csv("results/eval_variants.csv")])
    pols = [p for p in ORDER if p in set(df.policy)]
    g = df.groupby(["exp", "policy", "k"]).success.agg(["mean", "size"]).reset_index()

    fig, axs = plt.subplots(1, 2, figsize=(13, 0.42 * len(pols) + 1.6), sharey=True)
    y = np.arange(len(pols))
    for ax, k in zip(axs, (8, 16)):
        for j, (exp, col, lab) in enumerate([("S", "0.75", "target never moves"), ("B", "tab:orange", "target moved mid-task")]):
            r = g[(g.exp == exp) & (g.k == k)].set_index("policy").reindex(pols)
            lo, hi = wilson(r["mean"].values, r["size"].values)
            ax.barh(y + (j - 0.5) * 0.38, r["mean"] * 100, 0.36, color=col, label=lab,
                    xerr=[(r["mean"] - lo) * 100, (hi - r["mean"]) * 100], error_kw=dict(lw=0.7, ecolor="0.3"))
        ax.set(xlim=(0, 100), xlabel="success (%)", title=f"k = {k} actions per plan")
        ax.axvline(100, color="0.85", lw=0.8)
    axs[0].set_yticks(y, [LABEL[p] for p in pols]); axs[0].invert_yaxis()
    axs[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle("One cube, 360 corrected / 40 static scenes per bar (95% Wilson intervals). Same scenes for every model.")
    fig.tight_layout(); fig.savefig("results/figures/variants_success.png", dpi=130); plt.close(fig)

    params = {}
    for p in pols:
        params[p] = torch.load(f"checkpoints/{p}.pt", map_location="cpu", weights_only=False).get("params", np.nan)
    t = g.pivot_table(index="policy", columns=["exp", "k"], values="mean").reindex(pols)
    t.columns = [f"{'corrected' if a == 'B' else 'static'} k={k}" for a, k in t.columns]
    t.insert(0, "params (M)", [params[p] / 1e6 if params[p] == params[p] else np.nan for p in pols])
    t.index = [LABEL[p] for p in pols]
    ph = df[(df.exp == "B") & (df.k == 16)].groupby(["policy", "phase"]).success.mean().unstack().reindex(pols)
    ph.index = [LABEL[p] for p in pols]
    md = ["# Why does diffusion beat the MLP? Ablations and alternatives", "",
          "Success rate. 'corrected' = experiment B (target moved 5/10/20 cm while reaching, carrying, "
          "or after placing; 360 episodes per cell). 'static' = the same scenes with no correction (40 per cell).", "",
          t.round(3).to_markdown(), "", "Corrected, k = 16, by when the correction happened:", "",
          ph.round(3).to_markdown(), ""]
    open("results/variants.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
