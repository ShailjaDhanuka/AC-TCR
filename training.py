#!/usr/bin/env python
"""
training.py -- step 1: fit and cross-validate the 11-gene random forest.

Two things happen here, kept apart on purpose:

  CROSS-VALIDATION  Leave-one-patient-out over all 9 PDAC patients. Every
                    patient is held out in turn, hyperparameters are tuned by
                    an INNER leave-one-patient-out on the remaining 8, and the
                    held-out patient is scored by a model that never saw it.
                    Every reported number comes from here.

  PRODUCTION REFIT  One final model on all 9 patients at the hyperparameters
                    the CV chose, saved to models/. This is what scoring.py
                    ships. It is never graded -- nothing is held out from it.

Why patient-level folds and not cell-level
------------------------------------------
3,990 labelled cells carry only 118 independent clonotype labels, and
clonotypes sit inside patients. Splitting cells at random would put cells of
the same clone on both sides of the split and measure memorisation rather
than transfer.

Evaluation unit
---------------
Reported at both levels, because they answer different questions:

  clonotype  the unit the label belongs to, and the one that gets reported.
             Out-of-fold cell scores are aggregated by the SHIPPED rule --
             mean of the top quartile, then Fisher-Jenks -- so what is graded
             here is exactly what inference_classification.py does.
  cell       comparable with the cell-level literature, but pseudo-replicated:
             a 122-cell clone counts 122 times.

Two patients are single-class under n=118 (TIPC249 all TR, TIPC418 all NTR),
so a per-patient AUC is undefined for them. They are NOT dropped: being
useless as a TEST fold does not make a patient useless as TRAINING data, and
dropping them would cost 377 labelled cells in every fold. Their folds run and
record auc = NaN.

Usage
-----
  python training.py --input-h5ad final_dataset/pdac_training/pdac_training_cd8_final.h5ad

  # the 12-feature variant, for comparison only -- not deployable, since five
  # of the six external datasets have no TCR data at all
  python training.py --input-h5ad ... --clonal-col clone_size_norm \\
                     --results-dir results/training_12feat --model-out /dev/null
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from actcr import (GENE_PANEL, TOP_FRACTION, classify_with_clonotypes,
                   counts_and_rates, per_group_table, ranking_metrics)
from actcr.panel import (CLONAL_FEATURE_COL, CLONOTYPE_COL, LABEL_COL,
                         PATIENT_COL, SUBSET_COL, SUBSET_VALUE)

HERE = Path(__file__).resolve().parent

RANDOM_STATE = 0
SEEDS_FOR_SENSITIVITY = [0, 1, 2, 3, 4]

# The same grid the earlier multi-model comparison used, so these numbers
# cannot drift from it.
RF_PARAM_GRID = {"n_estimators": [300, 500], "max_depth": [3, 4, 6]}
RF_FIXED = dict(max_features="sqrt", class_weight="balanced", min_samples_leaf=20)


def make_rf(random_state=RANDOM_STATE, **override):
    return RandomForestClassifier(**{**RF_FIXED, "random_state": random_state, **override})


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def build_dataset(adata, label_col, patient_col, clonal_col, subset_col, subset_value):
    obs = adata.obs
    for col in (label_col, patient_col):
        if col not in obs.columns:
            raise ValueError(f"column '{col}' not in adata.obs. Available: {list(obs.columns)}")

    if subset_col and subset_col in obs.columns:
        cd8 = obs[subset_col].astype(str).eq(subset_value)
        print(f"CD8 filter: {cd8.sum():,} / {adata.n_obs:,} cells")
    else:
        cd8 = pd.Series(True, index=obs.index)
        print(f"CD8 filter: no '{subset_col}' column -- assuming the input is CD8-only")

    labelled = obs[label_col].astype(str).isin(["TR", "NTR"]) & cd8
    print(f"Labelled cells: {labelled.sum():,} / {adata.n_obs:,} "
          f"(TR={(obs[label_col] == 'TR').sum():,}, NTR={(obs[label_col] == 'NTR').sum():,})")

    missing = [g for g in GENE_PANEL if g not in adata.var_names]
    if missing:
        raise ValueError(f"{len(missing)} of the {len(GENE_PANEL)} panel genes are "
                         f"missing from adata.var_names: {missing}")
    if clonal_col and clonal_col not in obs.columns:
        raise ValueError(f"'{clonal_col}' not in adata.obs. Pass --clonal-col '' to "
                         f"train on gene expression alone (the shipped model).")

    sub = adata[labelled.values, GENE_PANEL].copy()
    Xm = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
    X = pd.DataFrame(Xm, index=sub.obs_names, columns=GENE_PANEL)
    feature_cols = list(GENE_PANEL)
    if clonal_col:
        X[clonal_col] = sub.obs[clonal_col].values
        feature_cols.append(clonal_col)

    y = (sub.obs[label_col].astype(str) == "TR").astype(int)
    groups = sub.obs[patient_col].astype(str).values
    clono = (sub.obs[CLONOTYPE_COL].astype(str).values
             if CLONOTYPE_COL in sub.obs.columns else None)
    if clono is None:
        print(f"NOTE: no '{CLONOTYPE_COL}' column -- clonotype-level evaluation "
              f"will be skipped.")

    print(f"Features ({len(feature_cols)}): {feature_cols}")
    return X, y, groups, clono, feature_cols


def valid_logo_splits(X, y, groups):
    """LeaveOneGroupOut splits with single-class test folds removed.

    GridSearchCV averages fold scores with a plain mean, not nanmean. One
    NaN-scoring fold poisons every candidate's mean identically, at which
    point GridSearchCV cannot tell candidates apart and silently returns the
    first grid entry every time. Filtering those folds before they reach cv=
    fixes it at the source.
    """
    return [(tr, te) for tr, te in LeaveOneGroupOut().split(X, y, groups)
            if len(np.unique(np.asarray(y)[te])) > 1]


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def run_logo_cv(X, y, groups, clono, feature_cols, results_dir, fold_dir):
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_rows, oof_rows = [], []

    for i, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups)):
        held = np.unique(groups[te])[0]
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        single = yte.nunique() < 2

        gs = GridSearchCV(make_rf(), RF_PARAM_GRID,
                          cv=valid_logo_splits(Xtr, ytr.values, groups[tr]),
                          scoring="roc_auc", n_jobs=-1)
        gs.fit(Xtr, ytr)
        best = gs.best_estimator_
        proba = best.predict_proba(Xte)[:, 1]
        auc = np.nan if single else roc_auc_score(yte, proba)
        acc = accuracy_score(yte, best.predict(Xte))
        shown = "n/a (single class)" if single else f"{auc:.3f}"
        print(f"  fold {i} [{held}]: AUC={shown} acc={acc:.3f} "
              f"n_test={len(yte)} params={gs.best_params_}")

        fold_rows.append({"held_out_patient": held, "fold": i, "auc": auc,
                          "accuracy": acc, "n_train": len(ytr), "n_test": len(yte),
                          "best_params": json.dumps(gs.best_params_)})
        for j, (cid, p, yt) in enumerate(zip(Xte.index, proba, yte.values)):
            row = {"cell_id": cid, "held_out_patient": held, "P_TR": p, "y_true": yt}
            if clono is not None:
                row[CLONOTYPE_COL] = clono[te[j]]
            oof_rows.append(row)

        joblib.dump({"model": best, "feature_cols": feature_cols,
                     "held_out_patient": held, "best_params": gs.best_params_},
                    fold_dir / f"fold_{held}.joblib")

    metrics = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(oof_rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(results_dir / "logo_cv_metrics.csv", index=False)
    oof.to_csv(results_dir / "oof_predictions.csv", index=False)

    scored = int(metrics.auc.notna().sum())
    print(f"\nCELL level")
    print(f"  Macro AUC  (mean of {scored} per-patient AUCs): {metrics.auc.mean():.4f}")
    if scored < len(metrics):
        sk = sorted(metrics.loc[metrics.auc.isna(), "held_out_patient"])
        print(f"             {len(metrics) - scored} patient(s) single-class, no AUC: "
              f"{', '.join(sk)} (their cells still count toward pooled)")
    print(f"  Pooled AUC (all {len(oof):,} held-out cells): "
          f"{roc_auc_score(oof.y_true, oof.P_TR):.4f}")
    return metrics, oof


def evaluate_clonotypes(oof, top_fraction, results_dir):
    """Grade the out-of-fold scores under the SHIPPED rule.

    This is the headline number. The aggregation and the break are exactly
    what inference_classification.py applies, so nothing here is tuned on the
    answer it is graded against.
    """
    cells = oof.rename(columns={"held_out_patient": "patient"})
    called, clono, thr = classify_with_clonotypes(
        cells, score_col="P_TR", clonotype_col=CLONOTYPE_COL,
        fraction=top_fraction, extra={"patient": "patient", "y_true": "y_true"})

    clono["call_int"] = (clono["call"] == "Reactive").astype(int)
    m = counts_and_rates(clono.y_true, clono.call_int)
    m.update(ranking_metrics(clono.y_true, clono.clonotype_score))

    cell_pred = (called["reactivity_call"] == "Reactive").astype(int)
    mc = counts_and_rates(called.y_true, cell_pred)
    mc.update(ranking_metrics(called.y_true, called.P_TR))

    pct = int(round(top_fraction * 100))
    print(f"\nCLONOTYPE level -- shipped rule (top {pct}% of each clone, then Fisher-Jenks)")
    print(f"  threshold {thr:.4f} over {len(clono)} clonotypes")
    print(f"  accuracy {m['accuracy']:.4f}  sens {m['sensitivity']:.4f}  "
          f"spec {m['specificity']:.4f}  gmean {m['gmean']:.4f}  "
          f"MCC {m['mcc']:.4f}  AUC {m['auc']:.4f}")
    print(f"  cells, call broadcast back: accuracy {mc['accuracy']:.4f}")

    clono.to_csv(results_dir / "oof_clonotype_calls.csv", index=False)
    pd.DataFrame([{"unit": "clonotype", "threshold": thr, "top_fraction": top_fraction, **m},
                  {"unit": "cell", "threshold": thr, "top_fraction": top_fraction, **mc}]) \
        .to_csv(results_dir / "oof_clonotype_metrics.csv", index=False)
    per_group_table(clono, "patient", "y_true", "clonotype_score", "call_int") \
        .to_csv(results_dir / "oof_per_patient_clonotype.csv", index=False)
    return clono, thr


def seed_sensitivity(X, y, groups, results_dir, seeds=SEEDS_FOR_SENSITIVITY):
    """How much of the reported performance is the random seed? Every fold is
    refit at each seed, with hyperparameters re-tuned inside that fold."""
    rows = []
    for seed in seeds:
        preds, truth = [], []
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            gs = GridSearchCV(make_rf(random_state=seed), RF_PARAM_GRID,
                              cv=valid_logo_splits(Xtr, ytr.values, groups[tr]),
                              scoring="roc_auc", n_jobs=-1)
            gs.fit(Xtr, ytr)
            p = gs.best_estimator_.predict_proba(Xte)[:, 1]
            rows.append({"seed": seed, "patient": np.unique(groups[te])[0],
                         "auc": np.nan if yte.nunique() < 2 else roc_auc_score(yte, p)})
            preds.append(p)
            truth.append(yte.values)
        pooled = roc_auc_score(np.concatenate(truth), np.concatenate(preds))
        print(f"  seed {seed}: pooled cell AUC {pooled:.4f}")
        rows.append({"seed": seed, "patient": "POOLED", "auc": pooled})
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "seed_sensitivity.csv", index=False)
    p = df[df.patient == "POOLED"].auc
    print(f"  across {len(seeds)} seeds: pooled AUC {p.mean():.4f} +/- {p.std():.4f} "
          f"(range {p.min():.4f}-{p.max():.4f})")
    return df


def fit_production(X, y, groups, feature_cols, model_out, results_dir):
    """Final model on every patient, at hyperparameters chosen by the same
    inner protocol. Never graded: nothing is held out from it."""
    gs = GridSearchCV(make_rf(), RF_PARAM_GRID,
                      cv=valid_logo_splits(X, y.values, groups),
                      scoring="roc_auc", n_jobs=-1)
    gs.fit(X, y)
    model = gs.best_estimator_
    imp = pd.DataFrame({"feature": feature_cols,
                        "gini_importance": model.feature_importances_}) \
        .sort_values("gini_importance", ascending=False)
    print(f"\nPRODUCTION REFIT on all {len(y):,} cells / {len(np.unique(groups))} patients")
    print(f"  params: {gs.best_params_}")
    print(imp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols,
                 "arm": "random_forest", "best_params": gs.best_params_,
                 "n_train_cells": int(len(y)),
                 "n_train_patients": int(len(np.unique(groups))),
                 "gene_panel": list(GENE_PANEL),
                 "uses_clonal_feature": CLONAL_FEATURE_COL in feature_cols},
                model_out)
    imp.to_csv(results_dir / "production_feature_importance.csv", index=False)
    print(f"  saved {model_out}")
    return model, gs.best_params_


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Train and cross-validate the 11-gene random forest. The "
                    "input .X must be LOG-NORMALISED (normalize_total + log1p).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input-h5ad", required=True,
                    help="training .h5ad. .X must be log-normalised "
                         "(normalize_total + log1p)")
    ap.add_argument("--results-dir", default=str(HERE / "results" / "training"))
    ap.add_argument("--model-out", default=str(HERE / "models" / "random_forest_11gene.joblib"))
    ap.add_argument("--label-col", default=LABEL_COL)
    ap.add_argument("--patient-col", default=PATIENT_COL)
    ap.add_argument("--clonal-col", default="",
                    help="obs column holding the clonal-expansion feature. EMPTY "
                         "(the default) trains the shipped 11-gene model; pass "
                         f"'{CLONAL_FEATURE_COL}' for the 12-feature variant.")
    ap.add_argument("--subset-col", default=SUBSET_COL)
    ap.add_argument("--subset-value", default=SUBSET_VALUE)
    ap.add_argument("--top-fraction", type=float, default=TOP_FRACTION)
    ap.add_argument("--skip-seed-sensitivity", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow --model-out to replace an existing model file")
    args = ap.parse_args()

    # The default --model-out is the shipped model that scoring.py loads, and
    # the default --results-dir holds the metrics behind the published numbers.
    # Refuse to replace a model that is already there unless asked to, so a
    # bare `python training.py --input-h5ad ...` cannot quietly destroy it.
    model_out = Path(args.model_out)
    if model_out.exists() and not args.overwrite:
        raise SystemExit(
            f"""{model_out} already exists.
Re-training would replace the model scoring.py loads by default.
  --model-out PATH    write the new model elsewhere (recommended)
  --overwrite         replace it on purpose""")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.input_h5ad}")
    adata = ad.read_h5ad(args.input_h5ad)
    X, y, groups, clono, feature_cols = build_dataset(
        adata, args.label_col, args.patient_col, args.clonal_col,
        args.subset_col, args.subset_value)

    print(f"\n{'=' * 78}\nLEAVE-ONE-PATIENT-OUT CROSS-VALIDATION")
    metrics, oof = run_logo_cv(X, y, groups, clono, feature_cols,
                               results_dir, results_dir / "fold_models")

    thr = None
    if clono is not None:
        _, thr = evaluate_clonotypes(oof, args.top_fraction, results_dir)

    if not args.skip_seed_sensitivity:
        print(f"\n{'=' * 78}\nSEED SENSITIVITY")
        seed_sensitivity(X, y, groups, results_dir)

    print(f"\n{'=' * 78}")
    _, best_params = fit_production(X, y, groups, feature_cols,
                                    args.model_out, results_dir)

    (results_dir / "training_summary.json").write_text(json.dumps({
        "input": args.input_h5ad,
        "label_col": args.label_col,
        "n_cells": int(len(y)), "n_patients": int(len(np.unique(groups))),
        "feature_cols": feature_cols,
        "uses_clonal_feature": bool(args.clonal_col),
        "top_fraction": args.top_fraction,
        "clonotype_threshold": None if thr is None else float(thr),
        "cv_macro_auc_cell": float(metrics.auc.mean()),
        "cv_pooled_auc_cell": float(roc_auc_score(oof.y_true, oof.P_TR)),
        "production_params": best_params,
        "model_out": args.model_out,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {results_dir}")


if __name__ == "__main__":
    main()
