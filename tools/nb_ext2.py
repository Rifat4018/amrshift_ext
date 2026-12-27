"""Notebooks 24-27, 30-36, 38-40 (amendment 03). Registered into build_notebooks.py. Thin: logic lives in ext_eval.py, extras2.py, assets.py, release.py."""


def register(add, header, md, code, BOOT, RESTORE, CODE_DS):
    B6 = "Outputs of 06 (carries 03, 04, 05) and 13 (v2 features)."

    # ------------------------------------------------------------------------------------------------ 24
    add("24_external_freeze.ipynb", [
        header("24", "Freeze the final models for external scoring (amendment 03)",
               "Fits, for each of the 24 cells, the final LR_L2, RF and XGB models (same seeds, same settings as notebook 15) on ALL BV-BRC rows of the cell and stores them with their feature columns and the training matrix of the K0_nn baseline. Nothing external is read. Hashes of every model file and the configuration are written, so notebooks 25 and 26 score with exactly these files.",
               [CODE_DS, B6], "none", "Accelerator: None. Internet: Off.", "20-60 minutes.",
               ["models/final__<species>__<drug>.joblib (24 files)", "audit/external_freeze.json"],
               "The JSON lists 24 cells with n_train and the sha256 of each file. File sizes are printed; if the total is above a few GB tell me.", "Re-run; finished cells are skipped.", "Notebooks 25 and 26 (attach this output and the output of 23)."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, ext_eval as XE, pandas as pd, hashlib, json, os, glob, sklearn
        data = R.Data(feature_set="v2"); out_dir = os.path.join(cfg.ROOT, "models"); rows = []
        for sp, drug in data.cells():
            path = os.path.join(out_dir, f"final__{PL.slug(sp)}__{PL.slug(drug)}.joblib")
            if not os.path.exists(path):
                path = XE.freeze_cell(data, sp, drug, out_dir)
            rows.append({"species": sp, "drug": drug, "file": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
            print("frozen", sp, "|", drug, "|", round(rows[-1]["bytes"] / 1e6, 1), "MB")
        info = {"cells": rows, "seeds": list(cfg.SEEDS), "C_GRID": cfg.C_GRID, "RF_TREES": cfg.RF_TREES, "GBM_TREES": cfg.GBM_TREES, "threshold": 0.5,
                "sklearn": sklearn.__version__, "total_mb": round(sum(r["bytes"] for r in rows) / 1e6, 1), "code_version": cfg.CODE_VERSION}
        write_json(os.path.join(cfg.ROOT, "audit", "external_freeze.json"), info); print("total MB:", info["total_mb"])
        PL.write_stage("24", True, notes=["final models frozen"], config={"cells": len(rows)})
        """),
    ])

    # ------------------------------------------------------------------------------------------------ 25 / 26
    def eval_nb(nid, title, tag, src, exclude_overlap, attach_extra, verify):
        return [
            header(nid, title,
                   f"One-shot scoring of the frozen models on {src}. Reports balanced accuracy, AUROC, VME, ME and MCC per cell and model with isolate-bootstrap 95% intervals, next to the rule table (R0_rules) and the K0_nn baseline and a mean-probability ensemble, for the cells that meet the floor (n >= 100, each class >= 20). Also stratified by collection-year band. Run it once; if it is edited and re-run after seeing results, report both runs (amendment 03, rule 7).",
                   [CODE_DS, "Output of 24 (final models).", attach_extra], "none", "Accelerator: None. Internet: Off.", "5-20 minutes.",
                   [f"tables/ext_eval_{tag}.csv", f"tables/ext_eval_{tag}_by_year.csv", f"audit/ext_eval_{tag}_report.json"], verify,
                   "Re-run (it does not change anything stored).", "Notebook 27 (internal versus external)."),
            md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
            code(f"""
            import runner as R, ext_eval as XE, joblib, glob, pandas as pd, numpy as np
            if cfg.SMOKE:
                data = R.Data(feature_set="v2"); L, F, _ = XE.smoke_external(data)
                {"L = L.drop(columns='in_bvbrc')" if not exclude_overlap else "pass"}
            else:
                L = PL.load_table("{src_stem(tag)}_labels"); F = PL.load_table("{src_stem(tag)}_features").set_index("id")
            L["year_band"] = XE.year_band(L["year"])
            MIN_N, MIN_C, NB = (30, 5, 30) if cfg.SMOKE else (XE.MIN_N, XE.MIN_CLASS, 500)
            scores, rep = {{}}, []
            for f in sorted(glob.glob(os.path.join(cfg.ROOT, "models", "final__*.joblib"))):
                pack = joblib.load(f); sp, drug = pack["species"], pack["drug"]
                g = L[(L.species == sp) & (L.drug == drug)]
                {"g = g[~g['in_bvbrc'].fillna(False).astype(bool)]" if exclude_overlap else "pass"}
                ids = g["id"].drop_duplicates().tolist()
                if not ids:
                    continue
                S, miss = XE.score_cell(pack, F, ids); scores[(sp, drug)] = S
                rep.append({{"species": sp, "drug": drug, "n_scored": len(ids), "train_families_absent_externally": len(miss)}})
            print("cells scored:", len(scores))
            res = XE.evaluate(scores, L, min_n=MIN_N, min_class=MIN_C, n_boot=NB, exclude_overlap={exclude_overlap})
            res["overlap_with_bvbrc"] = {"'removed by BioSample'" if exclude_overlap else "'UNKNOWN (no shared identifier)'"}
            res.to_csv(os.path.join(P["tables"], "ext_eval_{tag}.csv"), index=False)
            yb = XE.evaluate(scores, L, min_n=MIN_N, min_class=MIN_C, n_boot=NB, exclude_overlap={exclude_overlap}, group_col="year_band")
            yb.to_csv(os.path.join(P["tables"], "ext_eval_{tag}_by_year.csv"), index=False)
            ev = res[res.evaluated == True]
            print("cells evaluated:", ev[["species", "drug"]].drop_duplicates().shape[0], "| listed but below the floor:", res[res.evaluated == False][["species", "drug"]].drop_duplicates().shape[0])
            if len(ev):
                print(ev.groupby("model")[["balanced_accuracy", "auroc", "vme", "me"]].mean().round(3).to_string())
                print(ev[ev.model.isin(["LR_L2", "RF", "XGB", "R0_rules"])][["species", "drug", "model", "n", "prevalence", "balanced_accuracy", "ba_lo", "ba_hi", "auroc", "vme", "me"]].round(3).to_string())
            print(res[res.evaluated == False][["species", "drug", "n", "n_resistant", "n_susceptible", "reason"]].drop_duplicates(["species", "drug"]).to_string())
            write_json(os.path.join(cfg.ROOT, "audit", "ext_eval_{tag}_report.json"), {{"cells": rep, "floor": [MIN_N, MIN_C]}})
            PL.write_stage("{nid}", True, notes=["one-shot external evaluation {tag}"], config={{"floor": [MIN_N, MIN_C]}})
            """),
        ]

    def src_stem(tag):
        return {"ebi": "ext_ebi", "liverpool": "ext_liverpool"}[tag]
    # make src_stem visible inside the f-string template above
    eval_nb.__globals__["src_stem"] = src_stem

    add("25_external_eval_ebi.ipynb", eval_nb("25", "One-shot external evaluation on the EBI AMR Portal data (overlap removed)", "ebi", "the EBI AMR Portal isolates whose BioSample is NOT in the BV-BRC benchmark", True,
                                              "Output of 23 (ext_ebi_labels / ext_ebi_features).",
                                              "Read the evaluated-cell count first (amendment 03 gate G1). Compare prevalence of each cell with the internal prevalence before reading balanced accuracy. A big drop is not interpreted until 30 and 31 are read."))
    add("26_external_eval_liverpool.ipynb", eval_nb("26", "One-shot external evaluation on the Liverpool E. coli set", "liverpool", "the Liverpool clinical E. coli isolates (disk S/I/R labels); overlap with BV-BRC cannot be checked and is reported as unknown", False,
                                                    "Output of 23 (ext_liverpool_labels / ext_liverpool_features).",
                                                    "The set over-samples rare phenotypes: read AUROC, sensitivity (VME) and specificity (ME) with the prevalence beside them, not accuracy alone."))

    # ------------------------------------------------------------------------------------------------ 27
    add("27_internal_vs_external.ipynb", [
        header("27", "Internal versus external performance (amendment 03)",
               "Joins the external balanced accuracy of 25 and 26 with the internal balanced accuracy of the same cell and model under S0, S1@0.97, S2 and S3 (notebook 16) and prints the gap.",
               [CODE_DS, "Outputs of 16 (internal metrics), 25 and 26."], "none", "Accelerator: None. Internet: Off.", "Under a minute.",
               ["tables/ext_vs_internal_ebi.csv", "tables/ext_vs_internal_liverpool.csv"], "gap_vs_S0 is the external drop against a random split; gap_vs_S2 against the time-forward split. External balanced accuracy near the S2 or S3 value means the benchmark's shifted splits are the realistic ones.",
               "Re-run.", "Send me the printout."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import ext_eval as XE, pandas as pd
        internal = pd.read_csv(os.path.join(P["tables"], "metrics_by_cell_model_protocol_v2.csv"))
        for tag in ("ebi", "liverpool"):
            fp = os.path.join(P["tables"], f"ext_eval_{tag}.csv")
            if not os.path.exists(fp):
                print(tag, ": no external table (run 25 / 26 first)"); continue
            j = XE.internal_vs_external(pd.read_csv(fp), internal); j.to_csv(os.path.join(P["tables"], f"ext_vs_internal_{tag}.csv"), index=False)
            print("==", tag, "cells x models:", len(j))
            if len(j):
                cols = [c for c in ["ba_internal_S0", "ba_internal_S1@0.97", "ba_internal_S2", "ba_internal_S3", "ba_external", "gap_vs_S0", "gap_vs_S2"] if c in j.columns]
                print(j.groupby("model")[cols].mean().round(3).to_string())
                print(j[j.model.isin(["LR_L2", "XGB", "R0_rules"])][["species", "drug", "model", "n_external", "prevalence_external", "ba_external", "ba_internal_S0", "ba_internal_S2"]].round(3).to_string())
        PL.write_stage("27", True, notes=["internal vs external"], config={})
        """),
    ])

    # ------------------------------------------------------------------------------------------------ 30 / 31
    ext_attach = "Output of 23 (ext_ebi_features, ext_bvbrc_biosamples)."
    add("30_annotation_concordance.ipynb", [
        header("30", "BV-BRC versus AMRFinderPlus annotation on the same isolates (amendment 03)",
               "The isolates present in BOTH BV-BRC and the EBI portal (excluded from the external score in 25) are the only place where the two annotations can be compared directly. For each species and v2 family: prevalence under each annotation, agreement, Cohen's kappa and the counts of isolates called by one annotation only.",
               [CODE_DS, B6, ext_attach], "none", "Accelerator: None. Internet: Off.", "Minutes.", ["tables/annotation_concordance.csv", "tables/annotation_overlap_counts.csv"],
               "Low kappa for a family used by the rule table means external drops can be annotation mismatch. Look at the families with the largest only_bvbrc / only_external counts.", "Re-run.", "Notebook 31."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, extras2 as X2, ext_eval as XE, pandas as pd
        data = R.Data(feature_set="v2"); F_bv = data.feats.copy(); F_bv.index = F_bv.index.astype(str)
        sp_of = dict(zip(data.lab["genome_id"].astype(str), data.lab["species"]))
        if cfg.SMOKE:
            _, F_ext, pairs = XE.smoke_external(data)
        else:
            F_ext = PL.load_table("ext_ebi_features").set_index("id"); BS = PL.load_table("ext_bvbrc_biosamples")
            pairs = BS.dropna(subset=["biosample_accession"]).rename(columns={"biosample_accession": "id"})[["genome_id", "id"]]; pairs["genome_id"] = pairs["genome_id"].astype(str)
        pairs = pairs[pairs["id"].isin(F_ext.index)]
        oc = pairs.assign(species=[sp_of.get(g) for g in pairs.genome_id]).groupby("species").size().rename("isolates_in_both").reset_index()
        oc.to_csv(os.path.join(P["tables"], "annotation_overlap_counts.csv"), index=False); print(oc.to_string())
        C = X2.concordance(F_bv, F_ext, pairs, sp_of); C.to_csv(os.path.join(P["tables"], "annotation_concordance.csv"), index=False)
        if len(C):
            print(C[(C.prev_bvbrc >= 0.02) | (C.prev_external >= 0.02)].sort_values("kappa").head(30).round(3).to_string())
        PL.write_stage("30", True, notes=["annotation concordance"], config={})
        """),
    ])
    add("31_cross_annotation_transfer.ipynb", [
        header("31", "Train on one annotation, test on the other (amendment 03)",
               "On the isolates present in both sources, with the BV-BRC phenotype as label, an L2 logistic regression is trained on one annotation and tested on the other (5-fold, folds grouped by lineage). BV>BV is the in-source reference; the drop BV>EXT minus BV>BV is the cost of the annotation change alone, with the biology fixed.",
               [CODE_DS, B6, ext_attach], "none", "Accelerator: None. Internet: Off.", "Minutes.", ["tables/cross_annotation.csv"],
               "If BV>EXT is close to BV>BV the annotation change is not what drives an external drop; if it is much lower, read notebook 30 for the families responsible.", "Re-run.", "Send me the printout of 30 and 31."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, extras2 as X2, ext_eval as XE, pandas as pd
        data = R.Data(feature_set="v2")
        if cfg.SMOKE:
            _, F_ext, pairs = XE.smoke_external(data); mn = 40
        else:
            F_ext = PL.load_table("ext_ebi_features").set_index("id"); BS = PL.load_table("ext_bvbrc_biosamples"); mn = 100
            pairs = BS.dropna(subset=["biosample_accession"]).rename(columns={"biosample_accession": "id"})[["genome_id", "id"]]
        data.feats.index = data.feats.index.astype(str); pairs["genome_id"] = pairs["genome_id"].astype(str)
        data.lab["genome_id"] = data.lab["genome_id"].astype(str)
        C = X2.cross_annotation(data, F_ext, pairs, min_n=mn); C.to_csv(os.path.join(P["tables"], "cross_annotation.csv"), index=False)
        if len(C):
            print(C.pivot_table(index=["species", "drug"], columns="direction", values="balanced_accuracy").round(3).to_string())
            print(C.groupby("direction")[["balanced_accuracy", "auroc"]].mean().round(3).to_string())
        PL.write_stage("31", True, notes=["cross-annotation transfer"], config={})
        """),
    ])

    # ------------------------------------------------------------------------------------------------ 32 / 33 / 34
    add("32_bioproject_ids_S5.ipynb", [
        header("32", "BioProject identifiers and the frozen S5 split (amendment 03)",
               "Fetches the BioProject accession of every benchmark genome from BV-BRC and freezes S5 (leave-one-BioProject-out for BioProjects with at least max(100, 5% of the cell) genomes) and S5g (grouped 5-fold by BioProject). A BioProject is roughly one submitting study, so S5 tests transfer to a new study, which lineage and country do not.",
               [CODE_DS, "Output of 06 (carries 03, 04, 05)."], "none", "Accelerator: None. **Internet: ON.**", "10-20 minutes (about 100 API calls).",
               ["data/bvbrc_bioprojects.parquet", "splits/splits_s5.parquet", "splits/splits_s5_skipped.csv", "audit/s5_report.json"],
               "Read the printed BioProject coverage (share filled) and the number of S5 / S5g splits per species. A low coverage means S5 covers a subset only.", "Re-run.", "Notebook 33."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import bvbrc, extras2 as X2, pandas as pd, numpy as np, hashlib
        lab = PL.load_shards("labels_v1"); lab["genome_id"] = lab["genome_id"].astype(str)
        ids = lab["genome_id"].unique()
        if cfg.SMOKE:
            bp = pd.DataFrame({"genome_id": ids, "bioproject_accession": ["PRJ" + str(abs(hash(i)) % 6) for i in ids], "biosample_accession": ["SAM" + i for i in ids]})
        else:
            bp = X2.bvbrc_bioprojects(ids, bvbrc.api_get)
        cov = float((bp["bioproject_accession"].astype(str).str.len() > 3).mean()) if len(bp) else 0.0
        print("genomes:", len(ids), "| BioProject filled:", round(cov, 3), "| distinct BioProjects:", bp["bioproject_accession"].nunique())
        PL.save_table(bp, "bvbrc_bioprojects")
        s5, sk = X2.build_s5(lab, bp)
        print("verified splits:", X2.verify_s5(s5, lab, bp))
        p = PL.save_table(s5, "splits_s5", "splits"); sk.to_csv(os.path.join(P["splits"] if "splits" in P else os.path.join(cfg.ROOT, "splits"), "splits_s5_skipped.csv"), index=False)
        cnt = s5.groupby(["species", "protocol"]).split_id.nunique().unstack(fill_value=0); print(cnt.to_string())
        write_json(os.path.join(cfg.ROOT, "audit", "s5_report.json"), {"bioproject_coverage": cov, "n_splits": int(s5.split_id.nunique()), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "skipped": int(len(sk))})
        PL.write_stage("32", True, notes=["S5 frozen"], config={})
        """),
    ], internet=True)

    add("33_ml_s5_v2.ipynb", [
        header("33", "Models on the S5 split (BioProject-held-out), feature set v2",
               "Runs R0_rules, K0_cluster, K0_nn, LR_L2, RF and XGB (same settings and seeds as notebooks 14 and 15) on the frozen S5 / S5g splits. Resumable: finished jobs are skipped.",
               [CODE_DS, B6, "Output of 32 (splits_s5)."], "none", "Accelerator: None. Internet: Off.", "About 1 hour (a quarter of notebook 15).",
               ["results/preds_v2_s5/<species>__<drug>__<model>__s<seed>.npz"], "The pending count printed at the end must be 0; if not, re-run.", "Re-run; finished jobs are skipped.", "Notebook 34."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, models as M
        from splits import SplitStore
        TIME_BUDGET_H = 9.0
        data = R.Data(feature_set="v2"); data.store = SplitStore(PL.load_table("splits_s5", "splits"))
        kinds = R.BASE_KINDS_V2 + [k for k in ("LR_L2", "RF", "XGB") if k in M.available_ml()]
        out_dir = os.path.join(cfg.ROOT, "results", "preds_v2_s5")
        n = R.run_grid(data, out_dir, kinds=kinds, time_budget_h=TIME_BUDGET_H)
        pend = R.pending_jobs(data, out_dir, kinds=kinds); print("new jobs:", n, "| pending:", len(pend))
        PL.write_stage("33", len(pend) == 0, notes=[f"pending {len(pend)}"], config={"kinds": kinds})
        """),
    ])

    add("34_s5_analysis.ipynb", [
        header("34", "S5 gaps with bootstrap intervals and comparison with country and lineage splits",
               "Balanced-accuracy gap of S5 / S5g against the random split S0 (same models, same cells), cluster-bootstrap intervals for LR_L2 and RF, and the same mean gap for S1@0.97, S2 and S3 for comparison.",
               [CODE_DS, B6, "Output of 15 (main predictions, for S0).", "Outputs of 32 and 33."], "none", "Accelerator: None. Internet: Off.", "5-10 minutes.",
               ["tables/s5_metrics.csv", "tables/s5_gap.csv", "tables/s5_gap_bootstrap_ci.csv"], "Interpret a gap only where its interval excludes zero. A gap larger than S3 means study identity carries signal that country does not.", "Re-run.", "Send me the printout."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, rstats as RS, pandas as pd
        Pm = RS.add_keys(R.collect_preds(P["preds_v2"])); Ps = RS.add_keys(R.collect_preds(os.path.join(cfg.ROOT, "results", "preds_v2_s5")))
        Pm = Pm[Pm.key.isin(["S0", "S1@0.97", "S2", "S3"])]
        Pa = pd.concat([Pm, Ps], ignore_index=True); cl = PL.load_shards("clusters_v1").set_index("genome_id")
        M_ = RS.seed_mean(RS.metric_table(Pa)); M_.to_csv(os.path.join(P["tables"], "s5_metrics.csv"), index=False)
        G = RS.gap_table(M_); g = G.groupby(["model", "key"], as_index=False).agg(mean_gap=("gap_balanced_accuracy", "mean"), n_cells=("drug", "size"))
        g.to_csv(os.path.join(P["tables"], "s5_gap.csv"), index=False); print(g.pivot(index="model", columns="key", values="mean_gap").round(3).to_string())
        ci = pd.concat([RS.bootstrap_gap_ci(Pa, cl, m) for m in ("LR_L2", "RF") if m in set(Pa.model)], ignore_index=True)
        ci.to_csv(os.path.join(P["tables"], "s5_gap_bootstrap_ci.csv"), index=False)
        print(ci[ci.key.isin(["S5", "S5g"])].groupby(["model", "key"]).apply(lambda d: pd.Series({"cells": len(d), "ci_excludes_zero": int((d.gap_bacc_lo > 0).sum())})).to_string())
        PL.write_stage("34", True, notes=["S5 analysis"], config={})
        """),
    ])

    # ------------------------------------------------------------------------------------------------ 35 / 36
    add("35_rules_vs_ml_and_recalibration.ipynb", [
        header("35", "Rule table versus ML per cell, and threshold recalibration (amendment 03)",
               "(a) For the cells where the rule table has at least one applicable family, the difference in balanced accuracy R0_rules minus XGB (and minus LR_L2) per protocol with a cluster-bootstrap interval. (b) Time-forward recalibration: LR_L2 fitted on years before the last training year, threshold chosen on the last training year (no test labels), scored on the S2 test rows at 0.5, at that threshold and at the oracle threshold (an upper bound). Tests whether a threshold or prevalence shift explains part of the E. coli time gap.",
               [CODE_DS, B6, "Outputs of 14 and 15."], "none", "Accelerator: None. Internet: Off.", "10-20 minutes.",
               ["tables/rule_coverage.csv", "tables/r0_vs_ml_all.csv", "tables/r0_vs_ml_cells.csv", "tables/recal_s2.csv", "tables/recal_s2_by_cell.csv"],
               "Rules and ML are compared only on rule-covered cells; fluoroquinolone cells without acquired determinants are excluded from (a). In (b) ba_at_selected above ba_at_0.5 means a threshold shift explains part of the gap; ba_oracle_threshold is not a method.", "Re-run.", "Send me the printout."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, rstats as RS, extras2 as X2, pandas as pd
        data = R.Data(feature_set="v2"); cov = X2.rule_covered(data); cov.to_csv(os.path.join(P["tables"], "rule_coverage.csv"), index=False)
        print("rule-covered cells:", int(cov.rule_covered.sum()), "of", len(cov)); print(cov[~cov.rule_covered].to_string())
        Pr = RS.add_keys(R.collect_preds(P["preds_v2"])); cl = PL.load_shards("clusters_v1").set_index("genome_id")
        keep = set(map(tuple, cov[cov.rule_covered][["species", "drug"]].values)); rows = []
        for key in ("S0", "S1@0.97", "S2", "S3", "S4@0.97"):
            for mb in ("XGB", "LR_L2"):
                rows.append(X2.paired_bootstrap(Pr, cl, "R0_rules", mb, key))
        A = pd.concat(rows, ignore_index=True); A = A[[(s, d) in keep for s, d in zip(A.species, A.drug)]]; A.to_csv(os.path.join(P["tables"], "r0_vs_ml_all.csv"), index=False)
        S2 = A[(A.key == "S2") & (A.model_b == "XGB")]; S2.to_csv(os.path.join(P["tables"], "r0_vs_ml_cells.csv"), index=False)
        print(A.groupby(["key", "model_b"]).agg(cells=("diff_ba", "size"), median_diff=("diff_ba", "median"), rules_better_ci=("lo", lambda x: int((x > 0).sum())), ml_better_ci=("hi", lambda x: int((x < 0).sum()))).round(3).to_string())
        rc = X2.recalibration_s2(data); rc.to_csv(os.path.join(P["tables"], "recal_s2.csv"), index=False)
        if len(rc):
            bc = rc.groupby(["species", "drug"])[["prev_val", "prev_test", "ba_at_0.5", "ba_at_selected", "ba_oracle_threshold", "auroc"]].mean().reset_index(); bc.to_csv(os.path.join(P["tables"], "recal_s2_by_cell.csv"), index=False)
            print(bc.round(3).to_string()); print(rc[["ba_at_0.5", "ba_at_selected", "ba_oracle_threshold"]].mean().round(3).to_string())
        PL.write_stage("35", True, notes=["rules vs ML", "recalibration"], config={})
        """),
    ])

    add("36_method_standard_confound.ipynb", [
        header("36", "Laboratory method and time: is the time gap a change of method? (amendment 03)",
               "Notebook 11 showed that prevalence and median collection year differ by laboratory typing method. Here the S2 (time-forward) balanced accuracy is stratified by the method of each test row, and recomputed on the dominant method of each cell only, with the rule table R0_rules (not the discarded old rule baseline). Also the method mix by year.",
               [CODE_DS, B6, "Outputs of 14 and 15."], "none", "Accelerator: None. Internet: Off.", "A few minutes.",
               ["tables/method_confound_cells.csv", "tables/method_confound_strata.csv", "tables/method_mix_by_year.csv"],
               "If ba_dominant_only is clearly higher than ba_all for many cells, part of the time gap is a change of method mix; if similar, method is not the main driver.", "Re-run.", "Send me the printout."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import runner as R, rstats as RS, extras2 as X2, pandas as pd
        data = R.Data(feature_set="v2"); Pr = R.collect_preds(P["preds_v2"])
        cells, strata, mix = X2.method_confound(data, Pr)
        cells.to_csv(os.path.join(P["tables"], "method_confound_cells.csv"), index=False); strata.to_csv(os.path.join(P["tables"], "method_confound_strata.csv"), index=False); mix.to_csv(os.path.join(P["tables"], "method_mix_by_year.csv"), index=False)
        if len(cells):
            c = cells.assign(delta=cells.ba_dominant_only - cells.ba_all)
            print(c.groupby("model")[["ba_all", "ba_dominant_only", "delta", "share_dominant", "n_methods"]].mean().round(3).to_string())
            print(c[c.model == "XGB"][["species", "drug", "dominant_method", "share_dominant", "ba_all", "ba_dominant_only", "delta"]].round(3).to_string())
        PL.write_stage("36", True, notes=["method confound"], config={})
        """),
    ])

    # ------------------------------------------------------------------------------------------------ 38 / 39 / 40
    add("38_assets_figures_tables.ipynb", [
        header("38", "Figures and tables for the paper (images and tables only)",
               "Draws every paper figure (PNG and PDF) and table (LaTeX and CSV) from stored result tables only: framework figure, balanced accuracy by protocol, old versus cleaned features, per-cell time gaps with intervals, drift quadrant, ablation, rules versus ML, external transfer. Missing inputs are skipped and listed. Best values in tables are in bold.",
               [CODE_DS, "Outputs of 16, 18, 19, 20, 22, 27, 34 and 35 (any that exist; 06 is needed for restore)."], "none", "Accelerator: None. Internet: Off.", "A few minutes.",
               ["figures/fig_*.png and fig_*.pdf", "paper/tables/tab_*.tex and tab_*.csv"], "Open every figure once; the printout lists what was made and what was skipped.", "Re-run.", "Notebook 40, then the paper."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import assets as A, pandas as pd
        T, FIG, TAB = P["tables"], P["figures"], os.path.join(cfg.ROOT, "paper", "tables")
        rd = lambda n: pd.read_csv(os.path.join(T, n)) if os.path.exists(os.path.join(T, n)) else None
        made, skipped = [], []
        def do(name, r):
            (made if r else skipped).append(name)
        do("framework", A.framework(FIG))
        M2 = rd("metrics_by_cell_model_protocol_v2.csv"); do("gap_by_protocol", A.fig_gap_by_protocol(M2, FIG))
        do("v1_vs_v2", A.fig_v1_v2(rd("v1_vs_v2_paired.csv"), FIG)); do("cell_gaps_s2", A.fig_cell_gaps(rd("gap_bootstrap_ci_v2.csv"), FIG))
        do("drift", A.fig_drift(rd("s2_drift_summary_v2.csv"), FIG))
        ab = rd("ablation_summary_v2.csv"); do("ablation", A.fig_ablation(ab.set_index("variant") if ab is not None else None, FIG))
        do("rules_vs_ml", A.fig_rules_vs_ml(rd("r0_vs_ml_cells.csv"), FIG))
        for tag in ("ebi", "liverpool"):
            do("external_" + tag, A.fig_external(rd(f"ext_vs_internal_{tag}.csv"), FIG, "fig_external_" + tag))
        keys = ["S0", "S1@0.97", "S2", "S2c", "S3", "S4@0.97"]
        if M2 is not None:
            keys = [k for k in keys if k in set(M2.key)]
            piv = M2.groupby(["model", "key"]).balanced_accuracy.mean().unstack("key")[keys].loc[[m for m in ["LR_L2", "RF", "XGB", "R0_rules", "K0_nn", "K0_cluster"] if m in set(M2.model)]]
            A.latex_table(piv, os.path.join(TAB, "tab_ba_by_protocol.tex"), "Mean balanced accuracy over the 24 cells (feature set v2). Best value per protocol in bold.", "tab:ba", best={k: "max" for k in keys}); made.append("tab_ba_by_protocol")
        J = rd("v1_vs_v2_paired.csv")
        if J is not None:
            g = J.groupby(["model", "key"])[["balanced_accuracy_v1", "balanced_accuracy_v2"]].mean(); rows = {}
            for m in [m for m in ["LR_L2", "RF", "XGB"] if (m, "S0") in g.index]:
                rows[m] = {f"{v} {k}": g.loc[(m, "S0"), f"balanced_accuracy_{v}"] - g.loc[(m, k), f"balanced_accuracy_{v}"] for k in ("S2", "S3") for v in ("v1", "v2")}
            tb = pd.DataFrame(rows).T; A.latex_table(tb, os.path.join(TAB, "tab_gap_v1_v2.tex"), "Gap in balanced accuracy (S0 minus shifted split) with raw genes (v1) and acquired-determinant families (v2). Smallest gap per column in bold.", "tab:gapv", best={c: "min" for c in tb.columns}); made.append("tab_gap_v1_v2")
        for tag in ("ebi", "liverpool"):
            e = rd(f"ext_vs_internal_{tag}.csv")
            if e is not None and len(e):
                tb = e.groupby("model")[[c for c in ["ba_internal_S0", "ba_internal_S2", "ba_external"] if c in e.columns]].mean()
                A.latex_table(tb, os.path.join(TAB, f"tab_external_{tag}.tex"), f"External balanced accuracy ({tag}) next to internal values, mean over evaluated cells.", f"tab:ext{tag}", best={"ba_external": "max"}); made.append("tab_external_" + tag)
        print("made:", made); print("skipped (input missing):", skipped)
        PL.write_stage("38", True, notes=[f"made {len(made)}"], config={})
        """),
    ])

    add("39_release_manifest.ipynb", [
        header("39", "Release manifest: hashes, licences, availability text",
               "Hashes every result table, split, audit file and figure; writes the licence table (with the BV-BRC terms flagged as NOT CHECKED until you fill it) and the data and code availability paragraph in anonymous form.",
               [CODE_DS, "Outputs of 06 and every later notebook you want in the release (attach as many as needed)."], "none", "Accelerator: None. Internet: Off.", "A few minutes.",
               ["release/manifest.csv", "release/LICENSES.md", "release/DATA_CODE_AVAILABILITY.md"], "Open LICENSES.md and fill every TODO before submission.", "Re-run.", "Paper submission checklist."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import release as REL
        rd_ = os.path.join(cfg.ROOT, "release"); os.makedirs(rd_, exist_ok=True)
        mf = REL.manifest(cfg.ROOT); mf.to_csv(os.path.join(rd_, "manifest.csv"), index=False); print(len(mf), "files hashed")
        open(os.path.join(rd_, "LICENSES.md"), "w").write(REL.LICENCES)
        open(os.path.join(rd_, "DATA_CODE_AVAILABILITY.md"), "w").write(\"\"\"Data and code availability. All training and test data are public (BV-BRC; EMBL-EBI AMR Portal release 2026-07; the Liverpool clinical E. coli dataset). Frozen split files, final models' hashes, all result tables and the code for every notebook are provided in an anonymous repository (link withheld for blind review) with a manifest of SHA-256 hashes. Amendments to the analysis plan, with dates, are included.\"\"\")
        PL.write_stage("39", True, notes=["release manifest"], config={"files": int(len(mf))})
        """),
    ])

    add("40_paper_numbers.ipynb", [
        header("40", "Every number quoted in the paper, generated from stored tables",
               "Collects, from the result tables that exist, the numbers the manuscript quotes (mean balanced accuracy by model and protocol, gaps, old versus cleaned features, ensemble, McNemar counts, ablation, drift, rules versus ML, recalibration, S5, external) into one JSON and one readable markdown file. The text of the paper must take its numbers from here.",
               [CODE_DS, "Outputs of 16, 18, 19, 20, 21, 22, 27, 34, 35 (any that exist; 06 for restore)."], "none", "Accelerator: None. Internet: Off.", "Under a minute.",
               ["paper/numbers.json", "paper/RESULTS_FROM_TABLES.md"], "Skim the markdown; a missing section means that notebook's output was not attached.", "Re-run.", "Paper writing."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import release as REL, json
        nums = REL.paper_numbers(P["tables"]); os.makedirs(os.path.join(cfg.ROOT, "paper"), exist_ok=True)
        json.dump(nums, open(os.path.join(cfg.ROOT, "paper", "numbers.json"), "w"), indent=1)
        md_ = REL.numbers_markdown(nums); open(os.path.join(cfg.ROOT, "paper", "RESULTS_FROM_TABLES.md"), "w").write(md_); print(md_[:6000])
        PL.write_stage("40", True, notes=["paper numbers"], config={"sections": list(nums)})
        """),
    ])
