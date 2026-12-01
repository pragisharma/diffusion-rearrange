"""Slide-sized versions of the two key result charts.  python slides/make_figs.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
BG, INK, DIM = "#F6F4EE", "#0F1620", "#5B6472"
C = {"mlp": "#2F6FB0", "diffusion": "#E8890C"}; NAME = {"mlp": "MLP BC", "diffusion": "Diffusion policy"}
plt.rcParams.update({"font.size": 17, "font.family": "Helvetica Neue", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": DIM, "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
df = pd.read_csv("results/eval.csv")
B = df[(df.exp == "B") & ~df.event]; S = df[df.exp == "S"]
fig, ax = plt.subplots(figsize=(10, 6.2))
for pol in ("mlp", "diffusion"):
    g = B[B.policy == pol].groupby("k").success.mean() * 100
    c = S[S.policy == pol].groupby("k").success.mean() * 100
    ax.plot(c.index, c.values, ":", lw=2.5, color=C[pol])
    ax.plot(g.index, g.values, "o-", lw=3.5, ms=10, color=C[pol])
    ax.annotate(f"{NAME[pol]}  {g.iloc[-1]:.0f}%", (16, g.iloc[-1]), xytext=(-12, -30 if pol == "mlp" else 16), textcoords="offset points",
                color=C[pol], fontweight="bold", ha="right")
    ax.annotate(f"no correction  {c.iloc[-1]:.0f}%", (16, c.iloc[-1]), xytext=(-12, 10 if pol == "mlp" else 16), textcoords="offset points", color=C[pol], ha="right", fontsize=14) if pol == "mlp" else None
ax.set(xscale="log", xticks=[1, 2, 4, 8, 16], xticklabels=["1", "2", "4", "8", "16"], ylim=(40, 103), xlabel="actions executed before replanning (k)", ylabel="success after a correction (%)")
ax.minorticks_off(); ax.grid(axis="y", color="#DAD6CB", lw=1)
fig.tight_layout(); fig.savefig("slides/assets/success_vs_k.png", dpi=170); plt.close(fig)

per = B[B.k == 8]; PH = {"reach": "while reaching", "transport": "while carrying", "placed": "after placing"}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("s", ["#C8553D", "#F1E3B6", "#5FA777"])
for ax, pol in zip(axs, ("mlp", "diffusion")):
    g = per[per.policy == pol].pivot_table(index="phase", columns="dist", values="success").reindex(list(PH))
    ax.imshow(g.values, vmin=0.4, vmax=1, cmap=cm, aspect="auto")
    for (i, j), v in np.ndenumerate(g.values): ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=24, fontweight="bold", color=INK)
    ax.set(xticks=range(3), xticklabels=["5 cm", "10 cm", "20 cm"], yticks=range(3), yticklabels=list(PH.values()), xlabel="how far the target moved")
    ax.set_title(NAME[pol], color=C[pol], fontweight="bold", pad=14); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("slides/assets/heatmap.png", dpi=170); plt.close(fig)
