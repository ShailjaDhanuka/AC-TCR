"""
actcr.metrics -- evaluation at cell and clonotype level.

Everything here takes already-made calls and already-known truth. Nothing in
this module fits a threshold; that is thresholds.py's job, so a metric can
never quietly re-tune the cut it is grading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             roc_auc_score)

__all__ = ["counts_and_rates", "ranking_metrics", "per_group_table",
           "bootstrap_clonotypes"]


def counts_and_rates(y_true, y_pred) -> dict:
    """Confusion counts and the rates derived from them.

    G-mean (sqrt of sensitivity x specificity) is reported alongside accuracy
    because the classes are near-balanced at clonotype level but not at cell
    level, where a few large clones dominate.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    return {
        "n": n, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": (tp + tn) / n if n else np.nan,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "balanced_accuracy": np.nanmean([sens, spec]),
        "gmean": float(np.sqrt(sens * spec)) if np.isfinite(sens * spec) else np.nan,
        "f1": 2 * prec * sens / (prec + sens) if np.isfinite(prec * sens) and (prec + sens) else np.nan,
        "mcc": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan,
        "n_called_reactive": tp + fp,
    }


def ranking_metrics(y_true, score) -> dict:
    """Threshold-free: judges the score alone, with no cut involved."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"auc": np.nan, "average_precision": np.nan}
    return {"auc": roc_auc_score(y_true, score),
            "average_precision": average_precision_score(y_true, score)}


def per_group_table(df, group_col, label_col, score_col, call_col) -> pd.DataFrame:
    """One row per group (usually patient): counts, AUC where it is defined,
    and the true and called reactive fractions.

    AUC is NaN for a single-class group rather than 0.5 or an error -- a
    patient with no bystander clonotypes has no ranking to get right.
    """
    rows = []
    for key, s in df.groupby(group_col, observed=True):
        y = s[label_col].values.astype(int)
        r = {group_col: key, "n": len(s), "n_true_reactive": int(y.sum())}
        r.update(ranking_metrics(y, s[score_col].values))
        r.update({k: v for k, v in counts_and_rates(y, s[call_col].values).items()
                  if k in ("accuracy", "sensitivity", "specificity", "gmean")})
        r["true_reactive_fraction"] = float(y.mean())
        r["called_reactive_fraction"] = float(np.asarray(s[call_col]).astype(int).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_clonotypes(clono: pd.DataFrame, label_col: str, call_col: str,
                         score_col: str, n_boot: int = 2000, seed: int = 0):
    """Cluster bootstrap over CLONOTYPES, which are the independent units.

    Cells are not independent: 3,990 of them carry only 118 clonotype labels,
    so resampling cells would understate the interval by roughly
    sqrt(3990/118) ~ 5.8x. Resampling clonotypes with replacement is the
    honest version.
    """
    rng = np.random.default_rng(seed)
    y = clono[label_col].values.astype(int)
    call = clono[call_col].values.astype(int)
    score = clono[score_col].values.astype(float)
    n = len(clono)
    keys = ["accuracy", "balanced_accuracy", "gmean", "sensitivity",
            "specificity", "precision", "f1", "mcc"]
    draws = {k: [] for k in keys + ["auc"]}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = counts_and_rates(y[idx], call[idx])
        for k in keys:
            draws[k].append(m[k])
        draws["auc"].append(roc_auc_score(y[idx], score[idx]))
    rows = []
    for k, v in draws.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        rows.append({"metric": k, "median": float(np.median(v)),
                     "lo": float(np.percentile(v, 2.5)),
                     "hi": float(np.percentile(v, 97.5)),
                     "n_draws": int(v.size)})
    return pd.DataFrame(rows)
