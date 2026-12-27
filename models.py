"""Learners. Logistic regression tunes C by grouped CV inside the training fold; tree models use fixed documented settings."""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import config as cfg

warnings.filterwarnings("ignore")
DETERMINISTIC_ML = {"LR_L1", "LR_L2"}


def available_ml():
    kinds = ["LR_L1", "LR_L2", "RF"]
    try:
        import lightgbm  # noqa: F401
        kinds.append("LGBM")
    except Exception:
        pass
    try:
        import xgboost  # noqa: F401
        kinds.append("XGB")
    except Exception:
        pass
    return kinds


def tune_lr(X, y, groups, penalty):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    grid = list(cfg.C_GRID)
    if len(grid) == 1 or len(np.unique(groups)) < 3 or min(y.sum(), (1 - y).sum()) < 6:
        return 1.0 if 1.0 in grid else grid[len(grid) // 2]
    best, bs = grid[0], -1.0
    for C in grid:
        sc = []
        for a, b in GroupKFold(3).split(X, y, groups):
            if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                continue
            m = LogisticRegression(penalty=penalty, C=C, solver=solver, max_iter=2000, class_weight="balanced").fit(X[a], y[a])
            sc.append(roc_auc_score(y[b], m.predict_proba(X[b])[:, 1]))
        if sc and np.mean(sc) > bs:
            bs, best = float(np.mean(sc)), C
    return best


def fit_model(kind, seed, Xtr, ytr, groups_tr):
    """Fitted sklearn-style model with predict_proba. Xtr already restricted to features seen in the training fold."""
    if kind in ("LR_L1", "LR_L2"):
        pen = "l1" if kind == "LR_L1" else "l2"
        C = tune_lr(Xtr, ytr, groups_tr, pen)
        m = LogisticRegression(penalty=pen, C=C, solver="liblinear" if pen == "l1" else "lbfgs", max_iter=2000,
                               class_weight="balanced").fit(Xtr, ytr)
    elif kind == "RF":
        m = RandomForestClassifier(cfg.RF_TREES, min_samples_leaf=2, n_jobs=-1, random_state=seed, class_weight="balanced").fit(Xtr, ytr)
    elif kind == "LGBM":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=cfg.GBM_TREES, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, verbose=-1, class_weight="balanced").fit(Xtr, ytr)
    elif kind == "XGB":
        import xgboost as xgb
        spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
        m = xgb.XGBClassifier(n_estimators=cfg.GBM_TREES, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                              random_state=seed, n_jobs=-1, eval_metric="logloss", scale_pos_weight=spw).fit(Xtr, ytr)
    else:
        raise ValueError(kind)
    return m


def fit_predict(kind, seed, Xtr, ytr, groups_tr, Xte):
    """Probability of resistance for each test row (fit and predict in one call; used by the benchmark grid)."""
    return fit_model(kind, seed, Xtr, ytr, groups_tr).predict_proba(Xte)[:, 1]
