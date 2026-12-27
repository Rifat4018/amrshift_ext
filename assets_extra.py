"""Paper visuals added after the first pack: designed Figure 1 and the external summary (table + per-cell figure), all from stored CSV."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["ps.fonttype"] = 42  # no Type 3 fonts (venue rule)
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle  # noqa: E402

AB = {"Escherichia coli": "Ec", "Klebsiella pneumoniae": "Kp", "Salmonella enterica": "Se", "Staphylococcus aureus": "Sa"}
SD = {"amoxicillin/clavulanic acid": "AMC", "ampicillin": "AMP", "ceftazidime": "CAZ", "ciprofloxacin": "CIP", "gentamicin": "GEN",
      "trimethoprim/sulfamethoxazole": "SXT", "ceftriaxone": "CRO", "chloramphenicol": "CHL", "tetracycline": "TET", "meropenem": "MEM",
      "clindamycin": "CLI", "erythromycin": "ERY", "streptomycin": "STR", "cefoxitin": "FOX"}


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".pdf")); fig.savefig(os.path.join(outdir, name + ".png"), dpi=300); plt.close(fig)
    return True


def fig_framework_v2(outdir, name="fig_framework"):
    plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(7.16, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    C = {"data": "#DCEBF7", "feat": "#E3F2E1", "split": "#FFF1CC", "model": "#F8DCE0", "eval": "#E8E0F4", "ext": "#FDE3CF"}
    E = {"data": "#2B6CA3", "feat": "#3A8A3A", "split": "#B8860B", "model": "#B5445A", "eval": "#6B4FA0", "ext": "#C2641B"}

    def box(x, y, w, h, k, title, n):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=1.2", fc=C[k], ec=E[k], lw=1))
        ax.add_patch(Circle((x + 1.9, y + h - 2.1), 1.35, fc=E[k], ec="none")); ax.text(x + 1.9, y + h - 2.1, str(n), color="w", ha="center", va="center", fontsize=7, weight="bold")
        ax.text(x + 4.0, y + h - 2.1, title, ha="left", va="center", fontsize=7.5, weight="bold", color=E[k])

    def arrow(x1, y1, x2, y2, c="#555"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.1, color=c))
    box(0.8, 25, 17, 23, "data", "Data", 1); ax.text(2, 43, "BV-BRC AST +\ngenome annotations", fontsize=7, va="center")
    for i, (s, col) in enumerate(zip(["E. coli", "K. pneumoniae", "S. enterica", "S. aureus"], ["#0072B2", "#D55E00", "#009E73", "#CC79A7"])):
        ax.add_patch(Rectangle((2, 35.6 - i * 2.5), 1.8, 2, fc=col, ec="none")); ax.text(4.6, 36.6 - i * 2.5, s, fontsize=6.5, style="italic", va="center")
    ax.text(2, 27.0, "19,886 genomes, 24 cells", fontsize=6.0, va="center", weight="bold")
    box(0.8, 1.5, 17, 21, "feat", "Features", 2)
    ax.text(2, 15.8, "v1  raw gene columns", fontsize=7, va="center", color="#8a2b2b"); ax.text(2, 13.2, "duplicates, accessions,\nchromosomal genes", fontsize=6.3, va="center", color="#8a2b2b")
    arrow(9, 11, 9, 8.6, "#3A8A3A"); ax.text(2, 6.2, "v2  55 acquired\nfamilies", fontsize=7, va="center", weight="bold", color="#2b6b2b")
    arrow(18, 36.5, 20.6, 36.5, E["data"]); arrow(9.3, 24.8, 9.3, 22.8, E["data"])
    box(20.6, 1.5, 29, 46.5, "split", "Frozen splits (hashed)", 3)
    rng = np.random.RandomState(3)
    for name_, k in [("S0 random", 0), ("S1 lineage-held-out (4 thresholds)", 1), ("S2 time-forward (S2c: no clones)", 2), ("S3 leave-one-country-out", 3), ("S4 lineage + time", 4)]:
        y0 = 39.2 - k * 8.1; ax.text(22, y0 + 4.2, name_, fontsize=6.6, va="center", weight="bold")
        ax.add_patch(Rectangle((22, y0 - 2.2), 24.5, 5.0, fc="white", ec="#999", lw=0.5))
        for px, py in rng.rand(34, 2):
            x = 22.6 + px * 23.3; y = y0 - 1.8 + py * 4.2
            if k == 0: col = "#2B6CA3" if rng.rand() < 0.75 else "#D55E00"
            elif k == 1: col = "#D55E00" if (px > 0.55 and py > 0.45) or px > 0.8 else "#2B6CA3"
            elif k == 2: col = "#D55E00" if px > 0.72 else "#2B6CA3"
            elif k == 3: col = "#D55E00" if py < 0.28 else "#2B6CA3"
            else: col = "#D55E00" if (px > 0.72 or (px > 0.45 and py > 0.55)) else ("#BBBBBB" if px > 0.45 else "#2B6CA3")
            ax.add_patch(Circle((x, y), 0.42, fc=col, ec="none"))
    ax.text(22.5, 3.2, "train", color="#2B6CA3", fontsize=6.3, ha="left", weight="bold"); ax.text(46.5, 3.2, "test", color="#D55E00", fontsize=6.3, ha="right", weight="bold")
    arrow(18, 12, 20.6, 12, E["feat"])
    box(52, 25, 20, 23, "model", "Models", 4)
    for i, t in enumerate(["LR (L1, L2)", "random forest", "LightGBM, XGBoost", "ensemble (mean of 3)"]): ax.text(53.3, 40.4 - i * 3.4, "■  " + t, fontsize=6.8, va="center")
    ax.text(53.3, 26.9, "same data and splits", fontsize=6.3, style="italic", va="center")
    box(52, 1.5, 20, 21, "model", "Baselines", 4)
    for i, t in enumerate(["R0 fixed rule table", "K0 nearest neighbour", "K0 lineage majority"]): ax.text(53.3, 15.2 - i * 3.4, "■  " + t, fontsize=6.8, va="center")
    ax.text(53.3, 3.4, "no training / trivial memory", fontsize=6.3, style="italic", va="center")
    arrow(49.7, 36, 52, 36, E["split"]); arrow(49.7, 12, 52, 12, E["split"])
    box(74, 25, 25, 23, "eval", "Evaluation", 5)
    for i, t in enumerate(["balanced accuracy (primary)", "MCC, AUROC, VME / ME", "calibration, conformal", "gap = S0 − shifted split"]): ax.text(75.3, 40.4 - i * 3.4, "■  " + t, fontsize=6.8, va="center")
    ax.text(75.3, 26.9, "cluster bootstrap, McNemar", fontsize=6, style="italic", va="center")
    arrow(72, 36, 74, 36, E["model"]); arrow(72, 14, 74, 14, E["model"])
    box(74, 1.5, 25, 21, "ext", "External check", 6)
    ax.text(75.3, 17.4, "scored once on 2 sources", fontsize=6.3, va="center"); ax.text(75.3, 14.2, "EBI portal (no overlap)", fontsize=6.8, va="center"); ax.text(75.3, 10.9, "Liverpool E. coli", fontsize=6.8, va="center")
    ax.text(75.3, 6.4, "frozen models, threshold 0.5,\nno tuning", fontsize=6.3, style="italic", va="center")
    arrow(86.5, 22.8, 86.5, 24.8, E["ext"])
    return _save(fig, outdir, name)


def external_summary(T, FIG, TAB):
    """Table (mean over evaluated cells, internal S0/S2 vs external) and per-cell figure, from ext_vs_internal_{ebi,liverpool}.csv."""
    src = {"ebi": "EBI portal", "liverpool": "Liverpool"}; data = {}
    for t in src:
        p = os.path.join(T, f"ext_vs_internal_{t}.csv")
        if os.path.exists(p):
            data[t] = pd.read_csv(p)
    if not data:
        return False
    names = {"LR_L2": "LR\\_L2", "RF": "RF", "XGB": "XGB", "R0_rules": "R0\\_rules"}
    L = [r"\begin{table}[t]", r"\centering", r"\caption{One-shot external scoring of the frozen models. Mean over the cells that meet the floor. Internal columns use the same cells and model on the BV-BRC random (S0) and time-forward (S2) splits. VME very-major and ME major error rate. Best external BA per source in bold.}", r"\label{tab:ext}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule", "Source & Model & S0 & S2 & External BA & AUROC & VME & ME \\\\", r"\midrule"]
    rows = []
    for t, d in data.items():
        d = d[d.model.isin(names)]
        g = d.groupby("model").agg(S0=("ba_internal_S0", "mean"), S2=("ba_internal_S2", "mean"), ext=("ba_external", "mean"), auroc=("auroc_external", "mean"), vme=("vme", "mean"), me=("me", "mean")).reindex(list(names))
        best = g.ext.max(); f = lambda v: f"{v:.3f}"
        for m, r in g.iterrows():
            b = (lambda v: r"\textbf{" + f(v) + "}") if abs(r.ext - best) < 5e-4 else f
            L.append(f"{src[t] if m == 'LR_L2' else ''} & {names[m]} & {f(r.S0)} & {f(r.S2)} & {b(r.ext)} & {f(r.auroc)} & {f(r.vme)} & {f(r.me)} \\\\")
            rows.append(dict(source=src[t], model=m, **r.to_dict()))
        if t != list(data)[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, "tab_external_summary.tex"), "w").write("\n".join(L)); pd.DataFrame(rows).to_csv(os.path.join(TAB, "tab_external_summary.csv"), index=False)
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    ks = [k for k in ("ebi", "liverpool") if k in data]
    fig, axs = plt.subplots(1, len(ks), figsize=(7.16, 3.05), gridspec_kw={"width_ratios": [3, 1.2][:len(ks)]}, squeeze=False)
    for a, t in zip(axs[0], ks):
        d = data[t]; x = d[d.model == "XGB"].set_index(["species", "drug"]); r0 = d[d.model == "R0_rules"].set_index(["species", "drug"])
        order = sorted(x.index, key=lambda k: (list(AB).index(k[0]), k[1])); x = x.loc[order]; y = np.arange(len(order))[::-1]
        a.errorbar(x.ba_external, y, xerr=[x.ba_external - x.ba_lo, x.ba_hi - x.ba_external], fmt="o", ms=4, color="#0072B2", capsize=1.5, lw=0.8, label="XGB external (95% CI)")
        a.scatter(x.ba_internal_S2, y, marker="D", s=14, color="#E69F00", label="XGB internal S2", zorder=3)
        a.scatter(r0.loc[order].ba_external, y, marker="s", s=14, facecolor="none", edgecolor="#009E73", label="R0 rules external", zorder=3)
        a.set_yticks(y); a.set_yticklabels([f"{AB[k[0]]} {SD.get(k[1], k[1])}" for k in order]); a.set_xlim(0.45, 1.0); a.set_xlabel("balanced accuracy"); a.axvline(0.5, color="grey", lw=0.5, ls=":")
        a.set_title({"ebi": "EBI portal (overlap removed)", "liverpool": "Liverpool (disk labels)"}[t], fontsize=7.5)
    axs[0][0].legend(loc="lower left", fontsize=6, frameon=False)
    plt.tight_layout(); _save(fig, FIG, "fig_external")
    return True


def learner_table(T, TAB):
    """Ensemble vs members (mean BA) and McNemar+Holm counts, by split."""
    en = pd.read_csv(os.path.join(T, "ensemble_vs_members_v2.csv")).set_index("key"); mc = pd.read_csv(os.path.join(T, "mcnemar_summary_v2.csv"))
    keys = [k for k in ["S0", "S1@0.97", "S2", "S3", "S4@0.97"] if k in en.index]
    cnt = lambda k, a, b: int(mc[(mc.key == k) & (mc.model_a == a) & (mc.model_b == b)].significant_holm.iloc[0])
    L = [r"\begin{table}[H]", r"\centering", r"\caption{Ensemble and paired tests. Left: mean BA over 24 cells of the ensemble (ENS), the best single learner and their difference. Right: number of the 24 cells in which a McNemar test, Holm-corrected across all tests, finds the two learners different (LR L2 logistic regression, RF random forest, K0 lineage-majority baseline).}", r"\label{tab:learners}", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & \multicolumn{3}{c}{mean BA} & \multicolumn{3}{c}{cells different (of 24)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Split & ENS & best single & diff. & LR vs RF & XGB vs RF & LR vs K0 \\", r"\midrule"]
    for k in keys:
        b = en.loc[k, ["LR_L2", "RF", "XGB"]].max(); e = en.loc[k, "ENS_mean"]
        L.append(f"{k} & {e:.3f} & {b:.3f} & {e - b:+.3f} & {cnt(k, 'LR_L2', 'RF')} & {cnt(k, 'XGB', 'RF')} & {cnt(k, 'LR_L2', 'K0_cluster')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(TAB, exist_ok=True); open(os.path.join(TAB, "tab_learners.tex"), "w").write("\n".join(L)); return True


def _tex_escape(x):
    return str(x).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def supp_tables(T, TAB):
    """Tables for the supplement and the extended version, all from stored CSVs."""
    os.makedirs(TAB, exist_ok=True); rd = lambda n: pd.read_csv(os.path.join(T, n)) if os.path.exists(os.path.join(T, n)) else None
    ok = False
    ab = rd("ablation_summary_v2.csv")
    if ab is not None:
        names = {"cluster_only": "lineage ID only", "genes": "families (reference)", "genes+cluster": "families + lineage ID", "genes_C0.01": "families, C=0.01", "genes_C100": "families, C=100", "genes_L1": "families, L1 penalty", "genes_no_class_weight": "families, no class weights"}
        cols = [c for c in ["S0", "S1@0.97", "S2", "S3", "S4@0.97"] if c in ab.columns]
        L = [r"\begin{table}[H]", r"\centering", r"\caption{Ablation of the logistic-regression learner (mean balanced accuracy over the 24 cells, v2 features). Best value per split in bold.}", r"\label{tab:abl}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule", "Variant & " + " & ".join(cols) + r" \\", r"\midrule"]
        best = {c: ab[c].max() for c in cols}
        for r in ab.itertuples(index=False):
            d = r._asdict() if hasattr(r, "_asdict") else {}
        for _, r in ab.iterrows():
            L.append(names.get(r.variant, _tex_escape(r.variant)) + " & " + " & ".join((r"\textbf{%.3f}" if abs(r[c] - best[c]) < 5e-4 else "%.3f") % r[c] for c in cols) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open(os.path.join(TAB, "tab_ablation.tex"), "w").write("\n".join(L)); ok = True
    mc = rd("mcnemar_summary_v2.csv")
    if mc is not None:
        mc["pair"] = (mc.model_a + " vs " + mc.model_b).map(_tex_escape); p = mc.pivot(index="pair", columns="key", values="significant_holm"); ks = [k for k in ["S0", "S1@0.97", "S1@0.99", "S1@0.995", "S1@0.999", "S2", "S2c", "S3", "S4@0.97", "S4@0.99"] if k in p.columns]; p = p[ks]
        L = [r"\begin{table}[H]", r"\centering", r"\caption{Cells (of 24) with a Holm-corrected exact McNemar difference between two learners, by split.}", r"\label{tab:mcfull}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l" + "r" * len(ks) + "}", r"\toprule", "Pair & " + " & ".join(ks) + r" \\", r"\midrule"]
        for pr, r in p.iterrows():
            L.append(pr + " & " + " & ".join(str(int(r[k])) for k in ks) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open(os.path.join(TAB, "tab_mcnemar_full.tex"), "w").write("\n".join(L)); ok = True
    mt = rd("metrics_by_cell_model_protocol_v2.csv")
    if mt is not None and "ece" in mt.columns:
        L = [r"\begin{table}[H]", r"\centering", r"\caption{Mean over the 24 cells of expected calibration error (ECE), Brier score and very-major error rate (VME) by model on three splits (v2 features).}", r"\label{tab:calib}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule", r" & \multicolumn{3}{c}{ECE} & \multicolumn{3}{c}{Brier} & \multicolumn{3}{c}{VME} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}", r"Model & S0 & S2 & S3 & S0 & S2 & S3 & S0 & S2 & S3 \\", r"\midrule"]
        for m in ["LR_L2", "RF", "LGBM", "XGB", "R0_rules", "K0_nn"]:
            d = mt[mt.model == m]; v = [d[d.key == k][c].mean() for c in ("ece", "brier", "vme") for k in ("S0", "S2", "S3")]
            L.append(_tex_escape(m) + " & " + " & ".join("%.3f" % x for x in v) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open(os.path.join(TAB, "tab_calibration.tex"), "w").write("\n".join(L)); ok = True
    for tag, nm in (("ebi", "EBI AMR Portal"), ("liverpool", "Liverpool")):
        e = rd(f"ext_vs_internal_{tag}.csv")
        if e is None:
            continue
        x = e[e.model == "XGB"].set_index(["species", "drug"]); r0 = e[e.model == "R0_rules"].set_index(["species", "drug"])
        L = [r"\begin{table}[H]", r"\centering", r"\caption{Per-cell external result for XGBoost and the rule table, " + nm + r". n isolates, BA external with 95\% interval, internal XGBoost BA on S0 and S2, rule-table external BA.}", r"\label{tab:cells" + tag + "}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{llrrrrr}", r"\toprule", r"Species & Drug & n & XGB external & XGB S0 & XGB S2 & R0 external \\", r"\midrule"]
        for (sp, dr), r in x.iterrows():
            L.append(f"{AB.get(sp, sp)} & {_tex_escape(SD.get(dr, dr))} & {int(r.n_external)} & {r.ba_external:.3f} ({r.ba_lo:.3f}--{r.ba_hi:.3f}) & {r.ba_internal_S0:.3f} & {r.ba_internal_S2:.3f} & {r0.loc[(sp, dr)].ba_external:.3f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open(os.path.join(TAB, f"tab_ext_cells_{tag}.tex"), "w").write("\n".join(L)); ok = True
    return ok


def rule_table(TAB):
    """Appendix table of the fixed rule table R0: drug -> determinant families (from features_v2.R0_RULES)."""
    import features_v2 as F
    by = {}
    for fam, drugs in F.R0_RULES.items():
        for d in drugs:
            by.setdefault(d, []).append(fam)
    L = [r"\begin{table}[H]", r"\centering", r"\caption{The fixed rule table R0: an isolate is called resistant to a drug if any listed determinant family is present. Families with an empty list (\textit{blaZ}) predict no drug.}", r"\label{tab:r0}", r"\scriptsize", r"\begin{tabular}{p{2.6cm}p{11cm}}", r"\toprule", r"Drug & Determinant families \\", r"\midrule"]
    for d in sorted(by):
        L.append(_tex_escape(d) + " & " + ", ".join(r"\textit{" + _tex_escape(f) + "}" for f in sorted(by[d])) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(TAB, exist_ok=True); open(os.path.join(TAB, "tab_rule_table.tex"), "w").write("\n".join(L)); return True


def paper_figures(T, FIG):
    """Figures drawn at their printed size (one column 3.4 in) with 7 pt text, so they stay legible in the paper."""
    rd = lambda n: pd.read_csv(os.path.join(T, n)) if os.path.exists(os.path.join(T, n)) else None
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    C = {"Escherichia coli": "#0072B2", "Klebsiella pneumoniae": "#D55E00", "Salmonella enterica": "#009E73", "Staphylococcus aureus": "#CC79A7"}
    KE = ["S0", "S1@0.97", "S1@0.99", "S1@0.995", "S1@0.999", "S2", "S2c", "S3", "S4@0.97", "S4@0.99"]; n = 0
    J = rd("v1_vs_v2_paired.csv")
    if J is not None:
        t = J[J.model.isin(["LR_L2", "RF", "XGB"])].groupby("key")[["balanced_accuracy_v1", "balanced_accuracy_v2"]].mean(); ks = ["S1@0.97", "S2", "S3", "S4@0.97"]
        fig, ax = plt.subplots(figsize=(3.4, 2.05))
        for j, (v, c, lab) in enumerate([("v1", "#8c8c8c", "raw genes (v1)"), ("v2", "#0072B2", "families (v2)")]):
            g = [t.loc["S0", f"balanced_accuracy_{v}"] - t.loc[k, f"balanced_accuracy_{v}"] for k in ks]
            b = ax.bar(np.arange(4) + j * 0.38, g, 0.38, color=c, label=lab)
            for x_, y_ in zip(np.arange(4) + j * 0.38, g): ax.text(x_, y_ + 0.004, f"{y_:.2f}", ha="center", fontsize=6.5)
        ax.set_xticks(np.arange(4) + 0.19); ax.set_xticklabels(ks); ax.set_ylabel("gap in balanced accuracy"); ax.set_ylim(0, 0.31); ax.legend(frameon=False, loc="upper right")
        fig.tight_layout(); _save(fig, FIG, "fig_p_v1v2"); n += 1
    ci = rd("gap_bootstrap_ci_v2.csv")
    if ci is not None:
        d = ci[(ci.model == "LR_L2") & (ci.key == "S2")].sort_values("gap_bacc"); y = np.arange(len(d))
        fig, ax = plt.subplots(figsize=(3.4, 3.35))
        ax.errorbar(d.gap_bacc, y, xerr=[d.gap_bacc - d.gap_bacc_lo, d.gap_bacc_hi - d.gap_bacc], fmt="o", ms=3, lw=0.9, color="#0072B2")
        ax.axvline(0, color="k", lw=0.6); ax.set_yticks(y); ax.set_yticklabels([f"{AB.get(s, s)} {SD.get(x, x)}" for s, x in zip(d.species, d.drug)], fontsize=6.5)
        ax.set_xlabel("gap in balanced accuracy (S0 minus S2)"); fig.tight_layout(); _save(fig, FIG, "fig_p_cells"); n += 1
    sm = rd("s2_drift_summary_v2.csv")
    if sm is not None:
        fig, ax = plt.subplots(figsize=(3.4, 2.25))
        for sp, g in sm.groupby("species"):
            ax.scatter(g.psi_mean, g.gap_vs_oracle, s=18, color=C.get(sp, "#888"), label=f"{AB.get(sp, sp)}")
        ax.set_xlabel("mean PSI of determinant families (covariate drift)"); ax.set_ylabel("AUROC gap to oracle"); ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.02), columnspacing=1.0, handletextpad=0.2)
        fig.tight_layout(); _save(fig, FIG, "fig_p_drift"); n += 1
    gt = rd("gap_table_v2.csv")
    if gt is not None:
        ks = ["S1@0.97", "S2", "S3", "S4@0.97"]; d = gt[gt.model == "XGB"].groupby(["species", "key"]).gap_balanced_accuracy.mean().unstack()[ks]
        fig, ax = plt.subplots(figsize=(3.4, 2.1)); w = 0.2
        for i, sp in enumerate(d.index):
            ax.bar(np.arange(4) + i * w, d.loc[sp], w, color=C[sp], label=AB[sp])
        ax.set_xticks(np.arange(4) + 1.5 * w); ax.set_xticklabels(ks); ax.set_ylabel("mean gap in BA (XGBoost)"); ax.legend(frameon=False, ncol=4, loc="upper left"); ax.set_ylim(0, 0.19)
        fig.tight_layout(); _save(fig, FIG, "fig_p_species"); n += 1
    mc = rd("mcnemar_summary_v2.csv")
    if mc is not None:
        mc["pair"] = (mc.model_a + " vs " + mc.model_b).str.replace("_L2", "").str.replace("K0_cluster", "K0")
        p = mc.pivot(index="pair", columns="key", values="significant_holm"); p = p[[k for k in ["S0", "S1@0.97", "S2", "S3", "S4@0.97"] if k in p.columns]].reindex(["LR vs RF", "XGB vs RF", "LR vs K0"])
        fig, ax = plt.subplots(figsize=(3.4, 1.5)); im = ax.imshow(p.values / 24, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(p.shape[1])); ax.set_xticklabels(p.columns); ax.set_yticks(range(p.shape[0])); ax.set_yticklabels(p.index)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = int(p.values[i, j]); ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5, color="w" if v > 13 else "k")
        for s_ in ax.spines.values(): s_.set_visible(False)
        fig.tight_layout(); _save(fig, FIG, "fig_p_mcnemar"); n += 1
    return n
