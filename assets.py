"""Figures (PNG + PDF) and tables (CSV + LaTeX) drawn from stored result tables only. Every function skips quietly when its input is missing."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["ps.fonttype"] = 42  # no Type 3 fonts (venue rule)
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAL = {"LR_L2": "#0072B2", "RF": "#009E73", "XGB": "#D55E00", "ENS_mean": "#CC79A7", "R0_rules": "#444444", "K0_nn": "#E69F00", "K0_cluster": "#999999", "LR_L1": "#56B4E9", "LGBM": "#F0E442"}
KEYS = ["S0", "S1@0.97", "S1@0.99", "S1@0.995", "S1@0.999", "S2", "S2c", "S3", "S4@0.97", "S4@0.99"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)
    return name


def framework(outdir, name="fig_framework", extended=False, ext=None):
    ext = extended if ext is None else ext
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 36)
    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))
    box(1, 14, 15, 10, "BV-BRC\nAST + genomes\n4 species,\n24 cells", "#DCE9F5")
    box(21, 20, 17, 11, "Labels (S/R)\ncleaned,\nyear, country", "#E8F3E6")
    box(21, 5, 17, 11, "Features\nv1 raw genes\nv2 acquired\nfamilies", "#E8F3E6")
    box(43, 12, 18, 14, "Frozen splits\nS0 random  S1 lineage\nS2 time  S3 country\nS4 lineage+time" + ("\nS5 BioProject" if extended else ""), "#FFF2CC")
    box(66, 21, 16, 10, "Models\nLR, RF, XGB,\nensemble", "#F5E1E1")
    box(66, 5, 16, 10, "Baselines\nrule table R0\nK0 lineage / kNN", "#F5E1E1")
    box(86, 13, 13, 14, "Gaps, CIs,\ndrift, calibration,\nablations" + (",\nexternal checks" if ext else ""), "#EADCF4")
    for a in [(16, 19, 21, 25), (16, 19, 21, 11), (38, 25, 43, 21), (38, 11, 43, 17), (61, 21, 66, 26), (61, 17, 66, 10), (82, 26, 86, 22), (82, 10, 86, 17)]:
        arrow(*a)
    ax.text(50, 1, "All models see only training-fold rows; splits, features and the rule table are frozen before evaluation.", ha="center", fontsize=6.4, style="italic")
    return _save(fig, outdir, name)


def fig_gap_by_protocol(M, outdir, name="fig_gap_by_protocol", models=("LR_L2", "RF", "XGB", "R0_rules", "K0_nn")):
    """M: metrics_by_cell_model_protocol_v2 (cell x model x key). Mean balanced accuracy over cells."""
    if M is None or M.empty:
        return None
    t = M.groupby(["model", "key"]).balanced_accuracy.mean().unstack("key")
    keys = [k for k in KEYS if k in t.columns]
    fig, ax = plt.subplots(figsize=(7.0, 2.7)); w = 0.8 / len(models)
    for i, m in enumerate([m for m in models if m in t.index]):
        ax.bar(np.arange(len(keys)) + i * w, t.loc[m, keys].values, w, label=m, color=PAL.get(m, "#888"))
    ax.set_xticks(np.arange(len(keys)) + 0.4 - w / 2); ax.set_xticklabels(keys, rotation=30, ha="right"); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("balanced accuracy (mean over cells)"); ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper right")
    return _save(fig, outdir, name)


def fig_v1_v2(J, outdir, name="fig_v1_vs_v2", models=("LR_L2", "RF", "XGB")):
    """J: v1_vs_v2_paired. Gap = BA(S0) - BA(key), mean over cells, for the old and cleaned features."""
    if J is None or J.empty:
        return None
    t = J.groupby(["model", "key"])[["balanced_accuracy_v1", "balanced_accuracy_v2"]].mean()
    keys = ["S1@0.97", "S2", "S3", "S4@0.97"]
    fig, axs = plt.subplots(1, len(models), figsize=(7.0, 2.3), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), models):
        for j, (ver, c) in enumerate([("v1", "#999999"), ("v2", PAL.get(m, "#0072B2"))]):
            g = [t.loc[(m, "S0"), f"balanced_accuracy_{ver}"] - t.loc[(m, k), f"balanced_accuracy_{ver}"] for k in keys if (m, k) in t.index]
            ax.bar(np.arange(len(g)) + j * 0.38, g, 0.38, color=c, label="raw genes (v1)" if ver == "v1" else "families (v2)")
        ax.set_xticks(np.arange(len(keys)) + 0.19); ax.set_xticklabels(keys, rotation=30, ha="right"); ax.set_title(m); ax.set_ylim(0, 0.31)
    np.atleast_1d(axs)[0].set_ylabel("gap in balanced accuracy"); np.atleast_1d(axs)[0].legend(fontsize=6.5, frameon=False)
    return _save(fig, outdir, name)


def fig_cell_gaps(ci, outdir, name="fig_cell_gaps_s2", model="LR_L2", key="S2"):
    if ci is None or ci.empty:
        return None
    d = ci[(ci.model == model) & (ci.key == key)].sort_values("gap_bacc")
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 0.17 * len(d) + 0.9)); y = np.arange(len(d))
    ax.errorbar(d.gap_bacc, y, xerr=[d.gap_bacc - d.gap_bacc_lo, d.gap_bacc_hi - d.gap_bacc], fmt="o", ms=3, color=PAL.get(model, "#0072B2"), lw=0.9)
    ax.axvline(0, color="#333", lw=0.6); ax.set_yticks(y); ax.set_yticklabels([f"{ {'Escherichia coli':'Ec','Klebsiella pneumoniae':'Kp','Salmonella enterica':'Se','Staphylococcus aureus':'Sa'}.get(a, a)} {c.replace('trimethoprim/sulfamethoxazole','TMP/SMX').replace('amoxicillin/clavulanic acid','AMC')}" for a, c in zip(d.species, d.drug)], fontsize=5.5)
    ax.set_xlabel(f"gap in balanced accuracy (S0 minus {key})", fontsize=7)
    return _save(fig, outdir, name)


def fig_drift(sm, outdir, name="fig_drift_quadrant"):
    if sm is None or sm.empty:
        return None
    fig, ax = plt.subplots(figsize=(3.6, 3.0)); cm = {"Escherichia coli": "#0072B2", "Klebsiella pneumoniae": "#D55E00", "Salmonella enterica": "#009E73", "Staphylococcus aureus": "#CC79A7"}
    for sp, g in sm.groupby("species"):
        ax.scatter(g.psi_mean, g.gap_vs_oracle, s=16, color=cm.get(sp, "#888"), label=sp)
    ax.set_xlabel("mean PSI of determinant families (covariate drift)"); ax.set_ylabel("AUROC gap to oracle (concept drift)"); ax.legend(fontsize=6, frameon=False)
    return _save(fig, outdir, name)


def fig_ablation(ab, outdir, name="fig_ablation"):
    if ab is None or ab.empty:
        return None
    keys = [k for k in ["S0", "S1@0.97", "S2", "S3"] if k in ab.columns]
    fig, ax = plt.subplots(figsize=(5.2, 2.5)); w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(ab)) + i * w, ab[k].values, w, label=k)
    ax.set_xticks(np.arange(len(ab)) + 0.4 - w / 2); ax.set_xticklabels(ab.index, rotation=35, ha="right"); ax.set_ylim(0.4, 1.0); ax.set_ylabel("balanced accuracy"); ax.legend(fontsize=6.5, frameon=False, ncol=4)
    return _save(fig, outdir, name)


def fig_external(j, outdir, name="fig_external"):
    if j is None or j.empty:
        return None
    d = j[j.model.isin(["LR_L2", "RF", "XGB", "R0_rules"])]
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    for m, g in d.groupby("model"):
        ax.scatter(g["ba_internal_S0"], g["ba_external"], s=14, color=PAL.get(m, "#888"), label=m)
    ax.plot([0.4, 1], [0.4, 1], color="#333", lw=0.6); ax.set_xlabel("balanced accuracy, internal random split"); ax.set_ylabel("balanced accuracy, external set"); ax.legend(fontsize=6.5, frameon=False)
    return _save(fig, outdir, name)


def fig_rules_vs_ml(r, outdir, name="fig_rules_vs_ml"):
    if r is None or r.empty:
        return None
    d = r.sort_values("diff_ba"); fig, ax = plt.subplots(figsize=(4.2, 0.17 * len(d) + 0.9)); y = np.arange(len(d))
    ax.errorbar(d.diff_ba, y, xerr=[d.diff_ba - d.lo, d.hi - d.diff_ba], fmt="o", ms=3, color="#444", lw=0.9); ax.axvline(0, color="#333", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([f"{b}" for b in d.drug], fontsize=5.5); ax.set_xlabel("balanced accuracy: rule table minus ML (time-forward)")
    return _save(fig, outdir, name)


def latex_table(df, path, caption, label, best=None, floatfmt="{:.3f}", index=True):
    """LaTeX tabular with the best value per column in bold. best: dict {column: 'max'|'min'}; None = no bolding. Also writes a CSV next to it."""
    d = df.copy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d.to_csv(os.path.splitext(path)[0] + ".csv", index=index)
    cells = d.copy().astype(object)
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            col = d[c]
            tgt = None
            if best and c in best and col.notna().any():
                tgt = col.max() if best[c] == "max" else col.min()
            cells[c] = [("" if pd.isna(v) else (r"\textbf{" + floatfmt.format(v) + "}" if tgt is not None and np.isclose(v, tgt) else floatfmt.format(v))) for v in col]
    body = cells.reset_index() if index else cells
    esc = lambda x: str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    cols = [esc(c) for c in body.columns]
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in body.iterrows():
        lines.append(" & ".join(v if str(v).startswith(r"\textbf") else esc(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(lines))
    return path


def build_conference_assets(T, FIG, TAB):
    """Everything the conference paper shows, from stored result tables only (T = tables dir). Returns (made, skipped). Missing inputs are skipped."""
    rd = lambda n, **k: pd.read_csv(os.path.join(T, n), **k) if os.path.exists(os.path.join(T, n)) else None
    made, skipped = [], []
    def do(name, r):
        (made if r else skipped).append(name)
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    do("fig_framework", framework(FIG, ext=True)); do("fig_framework_extended", framework(FIG, "fig_framework_extended", extended=True))
    M2 = rd("metrics_by_cell_model_protocol_v2.csv"); J = rd("v1_vs_v2_paired.csv"); CI = rd("gap_bootstrap_ci_v2.csv")
    keys = ["S0", "S1@0.97", "S2", "S2c", "S3", "S4@0.97"]
    # Table I: mean BA by split; ensemble row from the mean of the three members' predictions if the 19 table exists
    if M2 is not None:
        piv = M2.groupby(["model", "key"]).balanced_accuracy.mean().unstack("key")
        keys = [k for k in keys if k in piv.columns]
        ens = rd("ensemble_vs_members_v2.csv", index_col=0)
        if ens is not None and "ENS_mean" in ens.columns:
            piv.loc["ENS_mean"] = ens["ENS_mean"].reindex(piv.columns)
        order = [m for m in ["LR_L2", "RF", "XGB", "ENS_mean", "R0_rules", "K0_nn", "K0_cluster"] if m in piv.index]
        t1 = piv.loc[order, keys]; t1.index.name = "Model"
        latex_table(t1, os.path.join(TAB, "tab_ba_by_protocol.tex"), "Mean balanced accuracy over the 24 species--drug cells (cleaned features v2). Best value per split in bold. S0 random, S1 lineage-held-out (0.97), S2 time-forward, S2c S2 without near-clones, S3 leave-one-country-out, S4 lineage and time.", "tab:ba", best={k: "max" for k in keys}); made.append("tab_ba_by_protocol")
        full = piv.T; full.index.name = "Split"
        latex_table(piv.loc[[m for m in ["LR_L1", "LR_L2", "RF", "LGBM", "XGB", "ENS_mean", "R0_rules", "K0_nn", "K0_cluster"] if m in piv.index]].T.rename_axis("Split"), os.path.join(TAB, "tab_ba_full.tex"), "Mean balanced accuracy for every model and split (v2).", "tab:bafull"); made.append("tab_ba_full")
    else:
        skipped.append("tab_ba_by_protocol")
    do("fig_gap_by_protocol", fig_gap_by_protocol(M2, FIG))
    do("fig_v1_vs_v2", fig_v1_v2(J, FIG))
    if J is not None:
        g = J.groupby(["model", "key"])[["balanced_accuracy_v1", "balanced_accuracy_v2"]].mean(); rows = {}
        for m in [m for m in ["LR_L2", "RF", "XGB"] if (m, "S0") in g.index]:
            rows[m] = {f"{v} {k}": g.loc[(m, "S0"), f"balanced_accuracy_{v}"] - g.loc[(m, k), f"balanced_accuracy_{v}"] for k in ("S2", "S3") for v in ("v1", "v2")}
        tb = pd.DataFrame(rows).T; tb.index.name = "Model"
        latex_table(tb, os.path.join(TAB, "tab_gap_v1_v2.tex"), "Gap in balanced accuracy (S0 minus shifted split) with raw genes (v1) and acquired-determinant families (v2). Smallest gap per column in bold.", "tab:gapv", best={c: "min" for c in tb.columns}); made.append("tab_gap_v1_v2")
    # bootstrap intervals: per-cell figure and a summary table (cells whose 95% cluster-bootstrap interval excludes zero)
    if CI is not None and len(CI):
        for mdl in ("LR_L2", "RF"):
            do(f"fig_cell_gaps_s2_{mdl}", fig_cell_gaps(CI, FIG, f"fig_cell_gaps_s2_{mdl}", model=mdl, key="S2"))
        CI = CI.assign(sig=CI.gap_bacc_lo > 0)
        s = CI.groupby(["model", "key"]).agg(cells=("sig", "size"), excl_zero=("sig", "sum"), mean_gap=("gap_bacc", "mean")).reset_index()
        s = s[s.key.isin(["S1@0.97", "S2", "S2c", "S3", "S4@0.97"])]
        wide = s.pivot(index="model", columns="key", values="excl_zero").astype(int)
        wide = wide[[k for k in ["S1@0.97", "S2", "S2c", "S3", "S4@0.97"] if k in wide.columns]]; wide.index.name = "Model"
        wide.to_csv(os.path.join(TAB, "tab_ci_excludes_zero.csv"))
        latex_table(wide.astype(float), os.path.join(TAB, "tab_ci_excludes_zero.tex"), "Number of the 24 cells whose 95\\% cluster-bootstrap interval for the gap (S0 minus shifted split) excludes zero. Intervals use seed-averaged scores, so their point estimates differ slightly from the seed-mean tables.", "tab:ci", floatfmt="{:.0f}"); made.append("tab_ci_excludes_zero")
    else:
        skipped.append("tab_ci_excludes_zero")
    G = rd("cell_ranking_by_gap_v2.csv")
    if G is not None:
        ab2 = {"Escherichia coli": "Ec", "Klebsiella pneumoniae": "Kp", "Salmonella enterica": "Se", "Staphylococcus aureus": "Sa"}
        sh = G.assign(Cell=[f"{ab2.get(s, s)} {d.replace('trimethoprim/sulfamethoxazole', 'TMP/SMX').replace('amoxicillin/clavulanic acid', 'AMC')}" for s, d in zip(G.species, G.drug)]).set_index("Cell")
        sh = sh[[c for c in ["S1@0.97", "S2", "S2c", "S3", "S4@0.97"] if c in sh.columns]].sort_index()
        latex_table(sh, os.path.join(TAB, "tab_cell_gaps.tex"), "Gap in balanced accuracy (S0 minus shifted split), mean of the learners, per cell. Largest gap per column in bold. Ec E. coli, Kp K. pneumoniae, Se S. enterica, Sa S. aureus.", "tab:cellgaps", best={c: "max" for c in sh.columns}); made.append("tab_cell_gaps")
    do("fig_drift", fig_drift(rd("s2_drift_summary_v2.csv"), FIG))
    ab = rd("ablation_summary_v2.csv"); do("fig_ablation", fig_ablation(ab.set_index("variant") if ab is not None and "variant" in ab.columns else ab, FIG))
    mc = rd("mcnemar_summary_v2.csv")
    if mc is not None:
        mc.to_csv(os.path.join(TAB, "tab_mcnemar_summary.csv"), index=False); made.append("tab_mcnemar_summary.csv")
    cal = rd("calibration_by_cell_v2.csv"); cf = rd("conformal_coverage_v2.csv")
    for nm, d in (("tab_calibration_by_cell", cal), ("tab_conformal_coverage", cf)):
        if d is not None:
            d.to_csv(os.path.join(TAB, nm + ".csv"), index=False); made.append(nm + ".csv")
        else:
            skipped.append(nm)
    for tag in ("ebi", "liverpool"):
        e = rd(f"ext_vs_internal_{tag}.csv")
        if e is not None and len(e):
            do(f"fig_external_{tag}", fig_external(e, FIG, f"fig_external_{tag}"))
            cols = [c for c in ["ba_internal_S0", "ba_internal_S2", "ba_internal_S3", "ba_external"] if c in e.columns]
            tb = e.groupby("model")[cols].mean(); tb.index.name = "Model"
            latex_table(tb, os.path.join(TAB, f"tab_external_{tag}.tex"), f"Balanced accuracy on the external set ({tag}) next to internal splits, mean over evaluated cells. Best external value in bold.", f"tab:ext{tag}", best={"ba_external": "max"}); made.append(f"tab_external_{tag}")
        else:
            skipped.append(f"external_{tag} (run 25-27 first)")
    try:
        import assets_extra as AX
        for nm, f in (("fig_framework", lambda: AX.fig_framework_v2(FIG)), ("fig_external_dumbbell+tab_external_summary", lambda: AX.external_summary(T, FIG, TAB)), ("tab_learners", lambda: AX.learner_table(T, TAB)), ("supplement tables", lambda: AX.supp_tables(T, TAB)), ("tab_rule_table", lambda: AX.rule_table(TAB)), ("paper figures", lambda: AX.paper_figures(T, FIG))):
            r = f()
            (made if r else skipped).append(nm)
    except Exception as ex:  # never stop the paper pack
        skipped.append("assets_extra: " + repr(ex))
    try:
        import assets_gallery as AG
        gal = AG.build_gallery(T, FIG); made.append(f"gallery: {len(gal)} figures")
    except Exception as ex:
        skipped.append("assets_gallery: " + repr(ex))
    idx = ["# Asset index (generated)", "", "figures/ : PNG+PDF", "paper/tables/ : tab_*.tex (LaTeX, bold = best) and tab_*.csv", "", "Made: " + ", ".join(made), "", "Skipped (input table missing): " + ", ".join(skipped)]
    open(os.path.join(os.path.dirname(TAB), "ASSET_INDEX.md"), "w").write("\n".join(idx))
    return made, skipped
