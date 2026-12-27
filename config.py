"""Configuration for the AMR-shift benchmark (Plan B, BV-BRC). Nothing here is a result."""
CODE_VERSION = "v1x"   # printed by every notebook; if Kaggle prints an older one, the code dataset was not updated
import os
from rp_utils import INPUT_ROOT, WORK_DIR  # noqa: F401

TRACK = "amrshift"
ROOT = os.path.join(WORK_DIR, "research_program", TRACK)
SUBDIRS = ["configs", "logs", "results", "figures", "tables", "manifests", "literature", "audit", "splits", "paper",
           "data", "results/preds"]
SMOKE = os.environ.get("RP_SMOKE", "0") == "1"
SEED = 42
SEEDS = (11, 22, 33, 44, 55)         # passed explicitly to every stochastic model

# ---------------------------------------------------------------------------------------------
# Data source. UNVERIFIED from here (no network access when this was written): endpoint and field names are
# from memory. Notebook 02 prints the real schemas; fix the candidate lists below only after reading them.
# ---------------------------------------------------------------------------------------------
BVBRC_API = "https://www.bv-brc.org/api"
SPECIES = {"Escherichia coli": "Escherichia*coli*",
           "Klebsiella pneumoniae": "Klebsiella*pneumoniae*",
           "Staphylococcus aureus": "Staphylococcus*aureus*",
           "Salmonella enterica": "Salmonella*enterica*"}
YEAR_CANDIDATES = ["collection_year", "isolation_year", "collection_date"]   # a *_date column is reduced to its 4-digit year
COUNTRY_CANDIDATES = ["isolation_country", "geographic_location", "geographic_group", "country"]
YEAR_MIN, YEAR_MAX = 1980, 2026     # collection years outside this range are treated as data-entry errors (real run had 86, 1928, 1937)
DRUG_ALIASES = {   # spellings found in the real BV-BRC data (notebook 03 output, 2026-11-06); applied before drugs are selected
    "trimotheprim": "trimethoprim", "trimethoprim_sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "amoxicilin/clavulanate_acid": "amoxicillin/clavulanic acid", "amoxicillin/clavulanic_acid": "amoxicillin/clavulanic acid",
    "nalidixic_acid": "nalidixic acid", "ceftarolin": "ceftaroline"}
INVALID_COUNTRY = {"", "uncalculated", "unknown", "missing", "not available", "not collected", "na", "n/a", "nan", "none", "-", "control"}   # plus any all-digit value (years leaked into the country field)
COUNTRY_ALIASES = {"United Kingdom (England, Wales & N. Ireland)": "United Kingdom", "Viet Nam": "Vietnam"}                # optional {"usa": "united states", ...}; keys compared lower-case. Decide from the country list printed by notebook 03.
# cgMLST hierarchical-cluster levels used for the four lineage thresholds (finest -> coarsest); nearest available level is used.
CGMLST_TARGET_LEVELS = {0.999: 0, 0.995: 5, 0.99: 20, 0.97: 100}
CGMLST_MIN_COVERAGE = 0.90

# ---------------------------------------------------------------------------------------------
# Gate (notebook 02). Starting values from the plan; change only with a written reason (plan/AMENDMENT_*.md).
# ---------------------------------------------------------------------------------------------
MIN_N = 500                # labelled isolates per drug (after all inclusion rules)
MIN_MINOR_FRAC = 0.10      # minority-class share
MIN_DRUGS = 4              # drugs per species that must pass for the species to be GO
MIN_YEAR_SPAN = 5          # informational flag: distinct collection years for the time protocols
MIN_COUNTRIES_100 = 3      # informational flag: countries with >= 100 isolates for the geography protocol
REQUIRE_TIME_GEO = True    # all protocols of a cell use ONE population: genomes with collection year AND country

# ---------------------------------------------------------------------------------------------
# Lineage (notebook 05)
# ---------------------------------------------------------------------------------------------
ANI_THRESHOLDS = [0.999, 0.995, 0.99, 0.97]
FINE_T, MID_T = 0.999, 0.99          # near-clone threshold (S2c) and default lineage threshold (tuning groups, K0, bootstrap)
SKETCH_KSIZE, SKETCH_SCALED = 21, 1000
STREAM_MAX_HOURS = 6.0               # smoke test projects total time; above this the sketch mode refuses to start
STREAM_SMOKE_N = 20

# ---------------------------------------------------------------------------------------------
# Splits (notebook 06) - frozen once written
# ---------------------------------------------------------------------------------------------
N_FOLDS = 5
S4_THRESHOLDS = [0.99, 0.97]
MIN_TEST_PER_CLASS = 5
MIN_TRAIN_PER_CLASS = 20
S2_MIN_TRAIN, S2_MIN_TEST, MAX_ORIGINS = 200, 100, 4
S3_MIN_N, S3_MIN_FRAC = 100, 0.05
SPLIT_SEED = 11

# ---------------------------------------------------------------------------------------------
# Models and analysis
# ---------------------------------------------------------------------------------------------
C_GRID = [0.01, 0.1, 1.0, 10.0]      # logistic regression, tuned by grouped CV INSIDE the training fold
RF_TREES = 300
GBM_TREES = 300
BOOTSTRAP_B = 200                    # cluster bootstrap resamples
ALPHA = 0.1                          # split-conformal miscoverage
PERM_REPEATS = 5
TIME_BUDGET_H = 9.0                  # long notebooks stop cleanly after this many hours; re-run to resume
MIN_BOOT_CELL_CLUSTERS = 5


def apply_smoke():
    """Tiny settings for the offline dry run on SYNTHETIC data. Never used for real results."""
    global MIN_N, MIN_DRUGS, N_FOLDS, SEEDS, C_GRID, RF_TREES, GBM_TREES, BOOTSTRAP_B, PERM_REPEATS
    global MIN_TRAIN_PER_CLASS, S2_MIN_TRAIN, S2_MIN_TEST, STREAM_SMOKE_N
    MIN_N, MIN_DRUGS, N_FOLDS, SEEDS = 200, 2, 3, (11, 22)
    C_GRID, RF_TREES, GBM_TREES, BOOTSTRAP_B, PERM_REPEATS = [1.0], 40, 40, 30, 2
    MIN_TRAIN_PER_CLASS, S2_MIN_TRAIN, S2_MIN_TEST = 15, 150, 80
