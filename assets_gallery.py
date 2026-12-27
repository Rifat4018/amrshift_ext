"""Large figure set for the supplement / extended version, built only from stored CSVs. Every figure: png+pdf, readable axes, no truncated bars."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["ps.fonttype"] = 42  # no Type 3 fonts (venue rule)

AB = {"Escherichia coli": "Ec", "Klebsiella pneumoniae": "Kp", "Salmonella enterica": "Se", "Staphylococcus aureus": "Sa"}
SD = {"amoxicillin/clavulanic acid": "AMC", "trimethoprim/sulfamethoxazole": "TMP/SMX"}
KEYS = ["S0", "S1@0.97", "S1@0.99", "S1@0.995", "S1@0.999", "S2", "S2c", "S3", "S4@0.97", "S4@0.99"]
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999", "#000000"]


def _cell(s, d):
    return f"{AB.get(s, s)} {SD.get(d, d)}"


def _save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name + ".pdf")); fig.savefig(os.path.join(outdir, name + ".png"), dpi=200); plt.close(fig)
    return name


def build_gallery(T, FIG):
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(FIG, exist_ok=True); out = []
    rd = lambda n: pd.read_csv(os.path.join(T, n)) if os.path.exists(os.path.join(T, n)) else None
    ci, gt, mt = rd("gap_bootstrap_ci_v2.csv"), rd("gap_table_v2.csv"), rd("metrics_by_cell_model_protocol_v2.csv")
    # A. forest of gap with 95% CI: model x protocol
    if ci is not None:
        for m in sorted(ci.model.unique()):
            for k in sorted(ci.key.unique(), key=KEYS.index):
                d = ci[(ci.model == m) & (ci.key == k)].sort_values("gap_bacc")
                if not len(d):
                    continue
                fig, ax = plt.subplots(figsize=(3.4, 4.0)); y = np.arange(len(d))
                ax.errorbar(d.gap_bacc, y, xerr=[d.gap_bacc - d.gap_bacc_lo, d.gap_bacc_hi - d.gap_bacc], fmt="o", ms=3, lw=0.8, color=COL[0])
                ax.axvline(0, color="k", lw=0.6); ax.set_yticks(y); ax.set_yticklabels([_cell(s, x) for s, x in zip(d.species, d.drug)], fontsize=6)
                ax.set_xlabel(f"gap in BA (S0 minus {k})"); ax.set_title(f"{m}, 95% cluster-bootstrap CI", fontsize=7)
                out.append(_save(fig, FIG, f"gal_gapci_{m}_{k.replace('@', '_')}"))
    # B. per-species BA / ECE / VME across protocols, XGB, one line per drug
    if mt is not None:
        x = mt[mt.model == "XGB"]
        for met, lab in (("balanced_accuracy", "balanced accuracy"), ("ece", "expected calibration error"), ("vme", "very-major error rate")):
            for sp in AB:
                d = x[x.species == sp]
                if not len(d):
                    continue
                fig, ax = plt.subplots(figsize=(3.4, 2.5))
                for i, dr in enumerate(sorted(d.drug.unique())):
                    q = d[d.drug == dr].set_index("key").reindex(KEYS)[met]
                    ax.plot(range(len(KEYS)), q.values, "-o", ms=2.5, lw=0.9, color=COL[i % 8], label=SD.get(dr, dr))
                ax.set_xticks(range(len(KEYS))); ax.set_xticklabels(KEYS, rotation=60, ha="right", fontsize=6); ax.set_ylabel(lab)
                ax.set_title(f"{sp} (XGBoost)", fontsize=7, style="italic"); ax.legend(fontsize=5.5, frameon=False, ncol=2)
                out.append(_save(fig, FIG, f"gal_{met}_{AB[sp]}"))
    # C. model comparison on gaps, by species
    if gt is not None:
        g = gt[gt.model.isin(["LR_L2", "RF", "XGB", "R0_rules", "K0_nn"])]
        for k in ["S2", "S3"]:
            d = g[g.key == k].groupby(["species", "model"]).gap_balanced_accuracy.mean().unstack()
            fig, ax = plt.subplots(figsize=(3.4, 2.4)); w = 0.16
            for i, m in enumerate(d.columns):
                ax.bar(np.arange(len(d)) + i * w, d[m], w, label=m, color=COL[i])
            ax.axhline(0, color="k", lw=0.6); ax.set_xticks(np.arange(len(d)) + 2 * w); ax.set_xticklabels([AB[s] for s in d.index]); ax.set_ylabel(f"mean gap in BA (S0 minus {k})"); ax.legend(fontsize=5.5, frameon=False, ncol=2)
            out.append(_save(fig, FIG, f"gal_gap_by_species_{k}"))
        d = gt[gt.model == "XGB"].groupby(["species", "key"]).gap_balanced_accuracy.mean().unstack().reindex(columns=[k for k in KEYS[1:] if k in gt.key.unique()])
        fig, ax = plt.subplots(figsize=(3.4, 2.4)); w = 0.2
        for i, sp in enumerate(d.index):
            ax.bar(np.arange(d.shape[1]) + i * w, d.loc[sp], w, label=AB[sp], color=COL[i])
        ax.set_xticks(np.arange(d.shape[1]) + 1.5 * w); ax.set_xticklabels(d.columns, rotation=45, ha="right"); ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("mean gap in BA (XGBoost)"); ax.legend(fontsize=6, frameon=False, ncol=4)
        out.append(_save(fig, FIG, "gal_gap_species_protocol_XGB"))
    # D. McNemar: share of cells with a Holm-significant difference
    mc = rd("mcnemar_summary_v2.csv")
    if mc is not None:
        mc["pair"] = mc.model_a + " vs " + mc.model_b; p = mc.pivot(index="pair", columns="key", values="significant_holm").reindex(columns=[k for k in KEYS if k in mc.key.unique()]) / 24
        fig, ax = plt.subplots(figsize=(3.6, 2.2)); im = ax.imshow(p.values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(p.shape[1])); ax.set_xticklabels(p.columns, rotation=60, ha="right", fontsize=6); ax.set_yticks(range(p.shape[0])); ax.set_yticklabels(p.index, fontsize=6)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{int(round(p.values[i, j] * 24))}", ha="center", va="center", fontsize=5.5, color="w" if p.values[i, j] > 0.55 else "k")
        fig.colorbar(im, ax=ax, label="share of 24 cells", shrink=0.8); out.append(_save(fig, FIG, "gal_mcnemar_heatmap"))
    # E. ensemble vs members
    en = rd("ensemble_vs_members_v2.csv")
    if en is not None:
        e = en.set_index("key"); fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for i, m in enumerate(["LR_L2", "RF", "XGB", "ENS_mean"]):
            ax.plot(range(len(e)), e[m].values, "-o", ms=3, lw=0.9, color=COL[i], label=m)
        ax.set_xticks(range(len(e))); ax.set_xticklabels(e.index, rotation=60, ha="right", fontsize=6); ax.set_ylabel("mean BA over 24 cells"); ax.legend(fontsize=6, frameon=False, ncol=2)
        out.append(_save(fig, FIG, "gal_ensemble_vs_members"))
        fig, ax = plt.subplots(figsize=(3.4, 2.2)); best = e[["LR_L2", "RF", "XGB"]].max(axis=1)
        ax.bar(range(len(e)), (e.ENS_mean - best).values, color=COL[2]); ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(e))); ax.set_xticklabels(e.index, rotation=60, ha="right", fontsize=6); ax.set_ylabel("ensemble minus best single learner (BA)")
        out.append(_save(fig, FIG, "gal_ensemble_gain"))
    # F. ablation dot plot (honest zero-free axis, dots not bars)
    ab = rd("ablation_summary_v2.csv")
    if ab is not None:
        ab = ab.set_index("variant"); ks = [k for k in ["S0", "S1@0.97", "S2", "S3", "S4@0.97"] if k in ab.columns]
        fig, ax = plt.subplots(figsize=(3.6, 2.6)); y = np.arange(len(ab))[::-1]
        for i, k in enumerate(ks):
            ax.scatter(ab[k].values, y, s=14, color=COL[i], label=k)
        ax.set_yticks(y); ax.set_yticklabels(ab.index, fontsize=6); ax.set_xlabel("mean BA over 24 cells (axis does not start at 0)"); ax.legend(fontsize=5.5, frameon=False, ncol=3, loc="lower left")
        out.append(_save(fig, FIG, "gal_ablation_dots"))
    # G. v1 vs v2 per cell scatter for S2 and S3
    pv = rd("v1_vs_v2_paired.csv")
    if pv is not None:
        for k in ["S2", "S3"]:
            d = pv[(pv.model == "LR_L2") & (pv.key == k)]
            if len(d):
                fig, ax = plt.subplots(figsize=(3.0, 3.0)); ax.scatter(d.balanced_accuracy_v1, d.balanced_accuracy_v2, s=12, c=[COL[list(AB).index(s)] for s in d.species])
                ax.plot([0.5, 1], [0.5, 1], "k:", lw=0.6)
                for i_, sp_ in enumerate(AB): ax.scatter([], [], s=12, color=COL[i_], label=AB[sp_])
                ax.legend(fontsize=6, frameon=False); ax.set_xlabel(f"BA with raw genes (v1), {k}"); ax.set_ylabel("BA with determinant families (v2)")
                out.append(_save(fig, FIG, f"gal_v1_vs_v2_cells_{k}"))
    # H. calibration vs accuracy over models, time split
    if mt is not None:
        d = mt[mt.key == "S2"].groupby("model")[["ece", "brier", "balanced_accuracy"]].mean()
        fig, ax = plt.subplots(figsize=(3.4, 2.4)); ax.scatter(d.ece, d.balanced_accuracy, s=18, color=COL[0])
        for m, r in d.iterrows():
            ax.annotate(m, (r.ece, r.balanced_accuracy), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean expected calibration error (S2)"); ax.set_ylabel("mean BA (S2)")
        out.append(_save(fig, FIG, "gal_ece_vs_ba_S2"))
    return out
