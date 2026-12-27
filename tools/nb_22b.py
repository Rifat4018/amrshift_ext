"""Notebook 22b: every figure and table of the conference paper, from stored tables only."""


def register(add, header, md, code, BOOT, RESTORE, CODE_DS):
    add("22b_paper_figures_tables.ipynb", [
        header("22b", "Paper figures and tables (images and tables only, nothing else)",
               "Draws every figure (PNG and PDF) and table (LaTeX with the best value in bold, and CSV) of the conference paper from the stored result tables of notebooks 16, 18, 19, 20 and 22 (and 27 once the external check has run). It computes no model and no new statistic: the bootstrap table counts cells whose interval excludes zero, read from the CI table of notebook 16. Inputs that are missing are skipped and listed, so you can run it now and run it again after 27.",
               [CODE_DS, "Output of 06 (restore only).", "Outputs of 16, 18, 19, 20, 22 (all that you have).", "Later, also the outputs of 25, 26 and 27 for the external figure and tables."],
               "none", "Accelerator: None. Internet: Off.", "Under a minute.",
               ["PAPER_PACK/figures/fig*.png and fig*.pdf", "PAPER_PACK/tables/tab*.tex and tab*.csv", "PAPER_PACK/source_csv/ (the CSVs behind the numbers)"],
               "The printout lists what was made and what was skipped. Open every figure once before it goes into the paper.",
               "Re-run (nothing is changed).", "Send me the made / skipped lines; then the paper numbers come from these tables."),
        md("## 0. Bootstrap"), code(BOOT), code(RESTORE),
        code("""
        import assets as A
        made, skipped = A.build_conference_assets(P["tables"], P["figures"], os.path.join(cfg.ROOT, "paper", "tables"))
        print("made:", made); print("skipped (input table missing):", skipped)
        PL.write_stage("22b", True, notes=[f"made {len(made)}", f"skipped {len(skipped)}"], config={})
        """),
        md("## Pack only the images and tables"),
        code("""
        # keep ONLY figures (png + pdf) and tables (tex + csv) in the notebook output; the restored inputs are removed from the output
        import shutil, glob
        work = os.path.dirname(os.path.dirname(cfg.ROOT)); pack = os.path.join(work, "PAPER_PACK")
        for sub, pats in (("figures", ("fig*.png", "fig*.pdf", "gal_*.png", "gal_*.pdf")), ("tables", ("tab*.tex", "tab*.csv"))):
            os.makedirs(os.path.join(pack, sub), exist_ok=True)
            base = P["figures"] if sub == "figures" else os.path.join(cfg.ROOT, "paper", "tables")
            for pt in pats:
                for f in glob.glob(os.path.join(base, pt)):
                    shutil.copy(f, os.path.join(pack, sub))
        for f in glob.glob(os.path.join(P["tables"], "*.csv")):          # source CSVs of the numbers (small)
            os.makedirs(os.path.join(pack, "source_csv"), exist_ok=True); shutil.copy(f, os.path.join(pack, "source_csv"))
        shutil.rmtree(os.path.join(work, "research_program"), ignore_errors=True)
        for root, d, fs in os.walk(pack):
            print(root.replace(work, "."), len(fs), "files")
        """),
    ])
