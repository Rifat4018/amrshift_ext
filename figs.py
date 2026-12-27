"""Figures for notebook 12, drawn from the recomputed metric tables only."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CELL = ["species", "drug"]


def gap_heatmap(G, ml_models, path):
    H = G[G.model.isin(ml_models)].groupby(["species", "drug", "key"])["gap_balanced_accuracy"].mean().unstack("key")
    if H.shape[1] == 0:
        return None
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * H.shape[1], 0.6 + 0.38 * len(H)))
    im = ax.imshow(H.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(H.shape[1]))
    ax.set_xticklabels(H.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(H)))
    ax.set_yticklabels([f"{a} | {b}" for a, b in H.index], fontsize=7)
    top = np.nanmax(H.values)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v < top * 0.6 else "black")
    fig.colorbar(im, label="gap in balanced accuracy (S0 - shifted)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def performance_vs_protocol(M, path):
    keys = ["S0"] + sorted(k for k in M.key.unique() if k != "S0")
    piv = M.pivot_table(index="key", columns="model", values="balanced_accuracy").reindex(keys)
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in piv.columns:
        ax.plot(range(len(piv)), piv[m].values, marker="o", label=m, ls="--" if m.startswith(("R0", "K0")) else "-")
    ax.set_xticks(range(len(piv)))
    ax.set_xticklabels(piv.index, rotation=45, ha="right")
    ax.set_ylabel("balanced accuracy (mean over cells)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return piv


def reliability(P, model, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    Pb = P[P.model == model]
    fam = Pb.key.str.split("@").str[0]
    for f, g in Pb.groupby(fam):
        b = pd.cut(g.y_score, np.linspace(0, 1, 11), include_lowest=True)
        r = g.groupby(b, observed=True).agg(p=("y_score", "mean"), f=("y_true", "mean"), n=("y_true", "size"))
        r = r[r.n >= 20]
        ax.plot(r.p, r.f, marker="o", ms=3, label=f)
    ax.set_xlabel("predicted P(resistant)")
    ax.set_ylabel("observed fraction resistant")
    ax.set_title(f"reliability: {model}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def prevalence_drift(L, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for (sp, dr), g in L.dropna(subset=["year"]).groupby(CELL):
        r = g.groupby("year").y.agg(["mean", "size"])
        r = r[r["size"] >= 15]
        if len(r) > 2:
            ax.plot(r.index, r["mean"], lw=1, label=f"{sp.split()[0][0]}. {sp.split()[-1]} {dr}")
    ax.set_xlabel("collection year")
    ax.set_ylabel("resistant fraction")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
