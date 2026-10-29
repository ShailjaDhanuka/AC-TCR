"""
predictcr_style_training.py

predicTCR's evaluation protocol (Hanada/Chen et al., Nat Biotechnol 2025,
Table 3 / Fig. 3d), run end to end on THIS project's PDAC CD8 T-cell data
(final_dataset/pdac_training/pdac_training_cd8_final.h5ad), so our numbers and
their reported 0.88 are a like-for-like comparison rather than two different
protocols reported side by side.

Why this exists
---------------
Our main pipeline (training.py) and predicTCR differ in THREE places at once,
so the headline gap (our clonotype accuracy 0.754 vs their 0.88) cannot be
attributed to any one of them:

  1. the learner          -- we fit a Random Forest, they fit gradient-boosted
                             trees (XGBoost)
  2. the unit of analysis -- we report per cell, they average each clonotype's
                             per-cell probabilities into one clonotype score
  3. the decision rule    -- they threshold those clonotype scores at a
                             Fisher-Jenks natural break fitted on the dataset
                             itself (0.39 for their PDAC run)

clonotype_metrics.py already applies (2) and (3) to the Random Forest's
out-of-fold predictions. This script swaps in (1) as well: same patient-level
LOGO cross-validation, same gene panel, same labels, same clonotype
aggregation and same Fisher-Jenks rule -- XGBoost instead of Random Forest.
Everything else is held fixed, so the difference between this script's output
and results/clonotype_metrics_summary.csv is attributable to the learner alone.

Protocol, in order
------------------
  1. Patient-level Leave-One-Group-Out CV (training.py's folds exactly, via
     its build_dataset/valid_logo_splits), with an inner GridSearchCV per fold
     over a deliberately small XGBoost grid. Held-out cells are never from a
     training patient.
  2. Out-of-fold cell-level P_TR for every labelled cell.
  3. Clonotype score = MEAN of that clonotype's out-of-fold cell P_TR.
  4. TR / NTR call = clonotype score >= a Fisher-Jenks 2-class break fitted on
     the clonotype-score distribution (clonotype_metrics.py's fj_threshold,
     reused rather than reimplemented). The break on the cell-level
     distribution is reported too, for continuity.
  5. AUC and the TP/FP/TN/FN grid at clonotype level per held-out patient and
     pooled, cell level as well, head to head against predicTCR's published
     values. Plus the best accuracy reachable at ANY threshold on the
     clonotype scores, which separates "the model ranks clonotypes worse than
     theirs" from "the Fisher-Jenks break landed in the wrong place".
  6. Seed sensitivity: every fold refit at 5 seeds with its chosen
     hyperparameters held fixed, scored at clonotype level -- so a comparison
     against a single published number is not read off one lucky seed.

Reads nothing but its inputs and writes nothing outside --results-dir
(default results/predictcr_style/). It refuses to run with --results-dir
pointing at results/ itself: the Random Forest results there are the baseline
this script is meant to be compared against, and must stay untouched.

Deliberately NOT included
  - Any plotting. Same split as training.py / plots_training.py: computation
    writes CSVs, a separate plotting script renders them, so figures can be
    restyled without rerunning cross-validation.
  - A production/deployable XGBoost fit. This script estimates generalization
    only; production_model.py is the template if a shippable XGBoost model is
    ever wanted.

Output (all under --results-dir)
  logo_cv_metrics_xgb.csv              one row per held-out patient: cell-level auc, accuracy, n_train, n_test, best_params
  oof_predictions_xgb.csv              one row per labelled cell: out-of-fold P_TR, y_true, held_out_patient (same shape as results/oof_predictions.csv)
  clonotype_predictions_xgb.csv        one row per clonotype: patient, n_cells, score mean/sd/min/max, label, call
  clonotype_metrics_per_patient_xgb.csv  per-patient metrics at both units
  clonotype_metrics_summary_xgb.csv    macro / pooled / n-weighted, both denominators (all 9 patients and predicTCR's 7)
  predictcr_comparison_xgb.csv         our per-patient clonotype AUC beside their Fig. 3d values
  threshold_sweep_xgb.csv              Fisher-Jenks vs best-achievable-accuracy threshold, clonotype level
  seed_sensitivity_clonotype_xgb.csv   clonotype pooled AUC / accuracy per seed
  feature_cols.json                    the exact feature order used (11 genes + clone_size_norm)

Usage (from MANUSCRIPT/)
  python predictcr_style_training.py
  python predictcr_style_training.py --input-h5ad final_dataset/pdac_training/pdac_training_cd8_final.h5ad \
      --results-dir results/predictcr_style
  python predictcr_style_training.py --skip-seed-sensitivity

Requires: anndata, scikit-learn, pandas, numpy, xgboost (jenkspy optional --
clonotype_metrics.fj_threshold falls back to an exact O(n) solver without it)
"""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

# Single source of truth for the panel, the labels, the CD8 filter, the folds
# and the seeds -- imported, not copied, so this script cannot drift from the
# Random Forest pipeline it is being compared against.
import training as t
import clonotype_metrics as cm

HERE = Path(__file__).resolve().parent

# =============================================================================
# 0. Config. Placeholders below are always set from the CLI (see main()).
#    Column names, GENE_PANEL, LABEL_COL, PATIENT_COL, CLONAL_FEATURE_COL,
#    RANDOM_STATE and SEEDS_FOR_SENSITIVITY all come from training.py.
# =============================================================================
IN_H5AD = None
RESULTS_DIR = None

# predicTCR's pooled PDAC confusion grid over all 118 clonotypes, from their
# Table 3 -- the thing their headline accuracy of 0.88 is computed from.
# (PREDICTCR_FIG3D / PREDICTCR_N / PREDICTCR_POOLED / PREDICTCR_THRESHOLD all
# live in clonotype_metrics.py and are used from there.)
PREDICTCR_POOLED_GRID = dict(TP=55, FP=6, TN=49, FN=8)
PREDICTCR_POOLED_ACCURACY = (PREDICTCR_POOLED_GRID["TP"] + PREDICTCR_POOLED_GRID["TN"]) / 118  # 0.8814

# XGBoost hyperparameter grid. Kept small ON PURPOSE: 16 candidates x 8 inner
# folds x 9 outer folds is already 1,152 fits, and the point of this script is
# a protocol comparison at a fixed sensible operating point, not a hyperparameter
# hunt that would hand XGBoost an advantage training.py's 6-candidate Random
# Forest grid never had. max_depth stays shallow for the same reason it does in
# RF_PARAM_GRID: 12 features, ~4k cells, 9 patients.
XGB_PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [2, 3],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}
# --wide-grid swaps in this 432-candidate grid (27x the default). It exists to
# answer one question only: is the shortfall against predicTCR a tuning
# artifact? It deliberately opens up the three axes most likely to matter --
# depth, learning rate and min_child_weight -- and reaches well past anything
# RF_PARAM_GRID can express, so a null result here is evidence about the
# data/panel rather than about the search budget. colsample_bytree stays fixed
# (see below). This is NOT the grid to quote as the method: the headline run is
# the default grid, which is matched in size to the Random Forest's.
WIDE_XGB_PARAM_GRID = {
    "n_estimators": [200, 400, 800],
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "min_child_weight": [1, 5, 20],
    "subsample": [0.6, 0.8, 1.0],
}
# colsample_bytree is fixed rather than tuned (it is the analogue of the Random
# Forest's max_features="sqrt", which training.py also fixes). min_child_weight
# plays the role of RF_FIXED_PARAMS' min_samples_leaf=20 -- it is a sum of
# hessians, not a cell count, so it is not set to 20. n_jobs=1 because
# GridSearchCV already parallelises over candidates with n_jobs=-1.
XGB_FIXED_PARAMS = dict(
    objective="binary:logistic",
    eval_metric="logloss",      # fixed, with random_state, for reproducibility
    tree_method="hist",
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    n_jobs=1,
)


def make_xgb(random_state=t.RANDOM_STATE, scale_pos_weight=1.0, **override_params):
    """Build an XGBClassifier with this script's fixed settings.

    scale_pos_weight is XGBoost's equivalent of the Random Forest's
    class_weight="balanced": set to n_negative / n_positive it makes the two
    classes contribute equal total weight. The cell-level split is 1608 TR /
    2382 NTR overall, and much more lopsided within some patients, so leaving
    it at 1.0 would quietly tune and fit for the majority class.
    """
    params = {**XGB_FIXED_PARAMS, "random_state": random_state,
              "scale_pos_weight": scale_pos_weight}
    params.update(override_params)
    return XGBClassifier(**params)


def balanced_spw(y) -> float:
    """n_negative / n_positive, i.e. the scale_pos_weight that makes the
    classes weigh the same. Computed from the OUTER training fold and then held
    fixed for that fold's inner GridSearchCV -- the inner folds' own class
    ratios are close enough to the outer one that re-deriving it per inner fit
    (which would mean routing sample_weight through GridSearchCV) buys nothing."""
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return (n_neg / n_pos) if n_pos else 1.0


# =============================================================================
# 1. Patient-level LOGO cross-validation with XGBoost
# =============================================================================
def run_logo_cv_xgb(X, y, groups, feature_cols):
    """training.py's run_logo_cv, with XGBoost in place of the Random Forest.

    Each of the 9 patients is held out entirely; hyperparameters are tuned by
    an inner LOGO-CV over the remaining patients (via t.valid_logo_splits,
    which drops single-class inner folds before GridSearchCV can average a NaN
    into every candidate's score -- see its docstring); the winning model is
    scored on the held-out patient.

    A single-class held-out patient (TIPC249: 242 TR, 0 NTR; TIPC418 under
    n=118: 0 TR, 135 NTR) has no defined AUC. It is still trained and its
    predictions still count toward every pooled metric -- only its own AUC is
    NaN, same convention as training.py and predicTCR's Table 3.

    No per-fold models are saved (training.py's fold_models/ exists so the
    production model can be audited against them; nothing downstream of this
    script needs them).

    Returns metrics_df (one row per held-out patient) and oof_df (one row per
    labelled cell), the latter in exactly results/oof_predictions.csv's shape.
    """
    logo = LeaveOneGroupOut()
    fold_records = []
    oof_records = []

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        held_out_patient = np.unique(groups[test_idx])[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        single_class = y_test.nunique() < 2

        spw = balanced_spw(y_train)
        inner_splits = t.valid_logo_splits(X_train, y_train.values, groups[train_idx])
        gs = GridSearchCV(make_xgb(scale_pos_weight=spw), XGB_PARAM_GRID,
                          cv=inner_splits, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)
        best_model = gs.best_estimator_

        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        y_pred = best_model.predict(X_test)
        auc_p = np.nan if single_class else roc_auc_score(y_test, y_pred_proba)
        acc_p = accuracy_score(y_test, y_pred)
        auc_str = "n/a (single class)" if single_class else f"{auc_p:.3f}"
        print(f"  fold {fold_i} [{held_out_patient}]: AUC={auc_str} acc={acc_p:.3f} "
              f"n_test={len(y_test)} spw={spw:.2f} params={gs.best_params_}")

        fold_records.append({
            "held_out_patient": held_out_patient, "fold": fold_i,
            "auc": auc_p, "accuracy": acc_p,
            "n_train": len(y_train), "n_test": len(y_test),
            "scale_pos_weight": spw,
            "best_params": json.dumps(gs.best_params_),
        })
        for cell_id, p_tr, y_true in zip(X_test.index, y_pred_proba, y_test.values):
            oof_records.append({
                "cell_id": cell_id, "held_out_patient": held_out_patient,
                "P_TR": p_tr, "y_true": y_true,
            })

    metrics_df = pd.DataFrame(fold_records)
    oof_df = pd.DataFrame(oof_records)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(RESULTS_DIR / "logo_cv_metrics_xgb.csv", index=False)
    oof_df.to_csv(RESULTS_DIR / "oof_predictions_xgb.csv", index=False)

    macro_auc = metrics_df["auc"].mean()          # skips NaN (single-class patients)
    n_scored = int(metrics_df["auc"].notna().sum())
    n_nan = len(metrics_df) - n_scored
    pooled_auc = roc_auc_score(oof_df["y_true"], oof_df["P_TR"])
    print(f"\nCell-level macro AUC  (mean of {n_scored} per-patient AUCs, unweighted): {macro_auc:.4f}")
    if n_nan:
        skipped = sorted(metrics_df.loc[metrics_df["auc"].isna(), "held_out_patient"])
        print(f"           {n_nan} patient(s) single-class, no per-patient AUC: {', '.join(skipped)}")
        print(f"           (their held-out cells still count toward the pooled AUC)")
    print(f"Cell-level pooled AUC (all {len(oof_df)} held-out cells, {len(metrics_df)} patients): {pooled_auc:.4f}")

    return metrics_df, oof_df


# =============================================================================
# 2. Clonotype aggregation -- predicTCR's step: mean of the cells' P_TR.
#    Mirrors clonotype_metrics.py's join/groupby (observed=True matters:
#    clonotype_id is categorical and carries every clonotype in the full
#    object, so the pandas default emits an all-NaN row per unobserved
#    category), with n_cells/sd/min/max kept and the label homogeneity
#    asserted instead of majority-voted.
# =============================================================================
def attach_clonotypes(oof, h5ad_path, clonotype_col):
    """Join clonotype_id and clone_size from the h5ad obs onto the out-of-fold
    predictions, by cell_id. Only obs is read."""
    obs = ad.read_h5ad(h5ad_path, backed="r").obs
    missing = set(oof["cell_id"]) - set(obs.index)
    if missing:
        sys.exit(f"{len(missing)} out-of-fold cell_ids are not in {h5ad_path}")
    oof = oof.join(obs[[clonotype_col, "clone_size"]], on="cell_id")
    unassigned = oof[clonotype_col].isna().sum()
    if unassigned:
        print(f"note: dropping {unassigned} held-out cells with no clonotype assignment")
        oof = oof.dropna(subset=[clonotype_col])
    return oof


def aggregate_clonotypes(oof, clonotype_col):
    """One row per clonotype: score = mean of its cells' out-of-fold P_TR,
    plus n_cells / sd / min / max and the clonotype's own TR/NTR label.

    The ground truth is clonotype-level by construction in this dataset -- the
    reactivity label was measured per clonotype and broadcast to its cells --
    so every clonotype must be label-homogeneous. That is asserted rather than
    assumed: clonotype_metrics.py tolerates mixed labels with a majority vote
    because it is a general-purpose evaluator, but if a mixed clonotype ever
    appeared here it would mean the cell/clonotype join had gone wrong, and
    silently voting on it would hide that.
    """
    clono = (oof.groupby(clonotype_col, observed=True)
             .agg(patient=("held_out_patient", "first"),
                  n_cells=("P_TR", "size"),
                  clone_size=("clone_size", "first"),
                  score=("P_TR", "mean"),
                  score_sd=("P_TR", "std"),
                  score_min=("P_TR", "min"),
                  score_max=("P_TR", "max"),
                  label_frac=("y_true", "mean"))
             .reset_index())
    mixed = clono.loc[(clono["label_frac"] > 0) & (clono["label_frac"] < 1), clonotype_col]
    if len(mixed):
        raise ValueError(
            f"{len(mixed)} clonotype(s) have mixed TR/NTR cell labels, which cannot happen "
            f"if the label is clonotype-level: {list(mixed)[:5]}. Check the cell_id -> "
            f"{clonotype_col} join and the label column."
        )
    clono["y_true"] = clono["label_frac"].astype(int)
    n_pt = clono["patient"].nunique()
    print(f"Clonotypes: {len(clono)} across {n_pt} patients "
          f"(TR={int(clono['y_true'].sum())}, NTR={int((clono['y_true'] == 0).sum())}); "
          f"all label-homogeneous")
    return clono


# =============================================================================
# 3. Threshold diagnostics -- is a shortfall against 0.88 a ranking problem or
#    a thresholding artifact?
# =============================================================================
def best_accuracy_at_any_threshold(y_true, score):
    """The highest accuracy any `score >= threshold` rule can reach, and the
    threshold that reaches it.

    Candidate thresholds are the observed scores themselves plus one above the
    maximum (the all-NTR rule); with >= as the comparison these are the only
    distinct classifiers available, so this is an exhaustive search, not a
    sample. It is an OPTIMISTIC, in-sample bound -- the threshold is chosen
    with the labels in hand, which Fisher-Jenks never sees -- and is reported
    only to bound what thresholding can cost, never as a headline number.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    candidates = np.concatenate((np.unique(s), [np.nextafter(s.max(), np.inf)]))
    accs = np.array([accuracy_score(y, (s >= thr).astype(int)) for thr in candidates])
    i = int(np.argmax(accs))
    return dict(best_threshold=float(candidates[i]), best_accuracy=float(accs[i]),
                **cm.counts_and_rates(y, (s >= candidates[i]).astype(int)))


# =============================================================================
# 4. Seed sensitivity -- same folds and hyperparameters as run_logo_cv_xgb,
#    only the model's random_state varies, scored at CLONOTYPE level because
#    that is the unit the 0.88 comparison is made at. Separates "XGBoost's own
#    stochasticity (row subsampling, column subsampling) moved the result"
#    from a genuine difference in protocol.
# =============================================================================
def run_seed_sensitivity(X, y, groups, metrics_df, oof_with_clono, clonotype_col):
    cell_to_clono = oof_with_clono.set_index("cell_id")[clonotype_col]
    params_by_patient = {row["held_out_patient"]: json.loads(row["best_params"])
                         for _, row in metrics_df.iterrows()}
    spw_by_patient = dict(zip(metrics_df["held_out_patient"], metrics_df["scale_pos_weight"]))
    logo = LeaveOneGroupOut()
    records = []

    for seed in t.SEEDS_FOR_SENSITIVITY:
        oof = pd.Series(index=X.index, dtype=float)
        for train_idx, test_idx in logo.split(X, y, groups):
            held_out_patient = np.unique(groups[test_idx])[0]
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            model = make_xgb(random_state=seed,
                             scale_pos_weight=spw_by_patient[held_out_patient],
                             **params_by_patient[held_out_patient])
            model.fit(X_train, y.iloc[train_idx])
            oof.loc[X_test.index] = model.predict_proba(X_test)[:, 1]

        oof = oof.dropna()
        per_cell = pd.DataFrame({"P_TR": oof.values, "y_true": y.reindex(oof.index).values},
                                index=oof.index)
        per_cell[clonotype_col] = cell_to_clono.reindex(per_cell.index).values
        per_cell = per_cell.dropna(subset=[clonotype_col])
        cl = per_cell.groupby(clonotype_col, observed=True).agg(
            score=("P_TR", "mean"), y_true=("y_true", "max"))
        thr = cm.fj_threshold(cl["score"])
        records.append({
            "seed": seed, "n_clonotypes": len(cl), "fj_threshold": thr,
            "clonotype_pooled_auc": roc_auc_score(cl["y_true"], cl["score"]),
            "clonotype_accuracy": accuracy_score(cl["y_true"], (cl["score"] >= thr).astype(int)),
            "cell_pooled_auc": roc_auc_score(per_cell["y_true"], per_cell["P_TR"]),
        })
        r = records[-1]
        print(f"  seed {seed}: clonotype pooled AUC={r['clonotype_pooled_auc']:.4f} "
              f"acc={r['clonotype_accuracy']:.4f} (FJ break {thr:.3f})")

    seed_df = pd.DataFrame(records)
    seed_df.round(6).to_csv(RESULTS_DIR / "seed_sensitivity_clonotype_xgb.csv", index=False)
    print(f"Clonotype pooled AUC across seeds: mean={seed_df['clonotype_pooled_auc'].mean():.4f} "
          f"sd={seed_df['clonotype_pooled_auc'].std(ddof=1):.4f}")
    print(f"Clonotype accuracy across seeds:   mean={seed_df['clonotype_accuracy'].mean():.4f} "
          f"sd={seed_df['clonotype_accuracy'].std(ddof=1):.4f}")
    return seed_df


# =============================================================================
# 5. Orchestration
# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Reproduce predicTCR's protocol (XGBoost + clonotype-mean + Fisher-Jenks) "
                    "on this project's PDAC CD8 data, under training.py's LOGO-CV folds.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"),
                    help="training AnnData: log-normalised CD8 T cells with TR/NTR labels, "
                         "the 11 panel genes in .var_names, and clone_size_norm / clonotype_id in .obs")
    ap.add_argument("--results-dir", default=str(HERE / "results" / "predictcr_style"),
                    help="directory for every output of this script (default: results/predictcr_style). "
                         "May not be results/ itself -- the Random Forest results there are the "
                         "baseline for this comparison and are never modified.")
    ap.add_argument("--clonotype-col", default="clonotype_id",
                    help="obs column with the clonotype ID used for the aggregation "
                         "(default: 'clonotype_id')")
    ap.add_argument("--fig3d-patients", default=",".join(sorted(cm.PREDICTCR_FIG3D)),
                    help="the patient subset predicTCR's Fig. 3d scores (104 clonotypes)")
    ap.add_argument("--skip-seed-sensitivity", action="store_true",
                    help="skip the 5-seed refit (section 4); the LOGO-CV itself is unaffected")
    ap.add_argument("--wide-grid", action="store_true",
                    help="use WIDE_XGB_PARAM_GRID (432 candidates) instead of the default 16, "
                         "to test whether the shortfall against predicTCR is a tuning artifact. "
                         "Much slower; write it to its own --results-dir.")
    t.add_column_args(ap)
    args = ap.parse_args()
    t.apply_column_args(args)

    global IN_H5AD, RESULTS_DIR, XGB_PARAM_GRID
    if args.wide_grid:
        XGB_PARAM_GRID = WIDE_XGB_PARAM_GRID
    IN_H5AD = Path(args.input_h5ad)
    RESULTS_DIR = Path(args.results_dir).resolve()
    if not IN_H5AD.exists():
        sys.exit(f"input not found: {IN_H5AD}")
    if RESULTS_DIR == (HERE / "results").resolve():
        sys.exit("--results-dir may not be MANUSCRIPT/results -- that holds the Random Forest "
                 "baseline. Use results/predictcr_style (the default) or another new directory.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig3d = [p for p in args.fig3d_patients.split(",") if p]

    print(f"Loading {IN_H5AD}")
    adata = ad.read_h5ad(IN_H5AD)
    X, y, groups, feature_cols = t.build_dataset(adata)
    print(f"Dataset: {len(y)} cells, {len(np.unique(groups))} patients")
    X, y, groups = t.cv_subset(X, y, groups)
    with open(RESULTS_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    print(f"\n=== LOGO cross-validation, XGBoost ({np.prod([len(v) for v in XGB_PARAM_GRID.values()])} "
          f"candidates per fold) ===")
    metrics_df, oof_df = run_logo_cv_xgb(X, y, groups, feature_cols)

    print("\n=== Clonotype aggregation (predicTCR's step) ===")
    oof_df = attach_clonotypes(oof_df, IN_H5AD, args.clonotype_col)
    clono = aggregate_clonotypes(oof_df, args.clonotype_col)

    # ---- Fisher-Jenks breaks, clonotype and cell level ---------------------
    thr_clono = cm.fj_threshold(clono["score"])
    thr_cell = cm.fj_threshold(oof_df["P_TR"])
    clono["call"] = np.where(clono["score"] >= thr_clono, "Reactive", "Non-reactive")
    print(f"\nFisher-Jenks break, clonotype scores: {thr_clono:.3f} "
          f"(predicTCR's PDAC threshold: {cm.PREDICTCR_THRESHOLD})")
    print(f"Fisher-Jenks break, cell scores:      {thr_cell:.3f}")

    # ---- per-patient and summary tables, both units ------------------------
    # clonotype_metrics.py's own evaluators, so the XGBoost and Random Forest
    # tables are computed by identical code and differ only in their inputs.
    pp_clono = cm.per_group_table(clono, "patient", "y_true", "score", thr_clono)
    pp_cell = cm.per_group_table(oof_df.rename(columns={"held_out_patient": "patient"}),
                                 "patient", "y_true", "P_TR", thr_cell)
    summary = pd.DataFrame([
        cm.summarise(clono, pp_clono, "y_true", "score", thr_clono, "clonotype", "all patients"),
        cm.summarise(clono[clono.patient.isin(fig3d)], pp_clono[pp_clono.patient.isin(fig3d)],
                     "y_true", "score", thr_clono, "clonotype", "predicTCR Fig. 3d patients"),
        cm.summarise(oof_df, pp_cell, "y_true", "P_TR", thr_cell, "cell", "all patients"),
        cm.summarise(oof_df[oof_df.held_out_patient.isin(fig3d)], pp_cell[pp_cell.patient.isin(fig3d)],
                     "y_true", "P_TR", thr_cell, "cell", "predicTCR Fig. 3d patients"),
    ])

    # ---- thresholding: Fisher-Jenks vs the best any threshold could do -----
    sweep_rows = []
    for scope, sub in [("all patients", clono),
                       ("predicTCR Fig. 3d patients", clono[clono.patient.isin(fig3d)])]:
        best = best_accuracy_at_any_threshold(sub["y_true"], sub["score"])
        fj = cm.counts_and_rates(sub["y_true"], (sub["score"] >= thr_clono).astype(int))
        sweep_rows.append(dict(scope=scope, n_clonotypes=len(sub), rule="fisher_jenks",
                               threshold=thr_clono, **fj))
        sweep_rows.append(dict(scope=scope, n_clonotypes=len(sub), rule="best_at_any_threshold",
                               threshold=best.pop("best_threshold"),
                               **{k: v for k, v in best.items() if k != "best_accuracy"}))
    sweep = pd.DataFrame(sweep_rows)

    # ---- predicTCR side by side -------------------------------------------
    cmp_rows = []
    for p in sorted(set(pp_clono.patient) | set(cm.PREDICTCR_FIG3D)):
        r = pp_clono[pp_clono.patient == p]
        cmp_rows.append(dict(patient=p,
                             our_n_clonotypes=int(r["n"].iloc[0]) if len(r) else np.nan,
                             predicTCR_n_clonotypes=cm.PREDICTCR_N.get(p, np.nan),
                             our_auc=(r["auc"].iloc[0] if len(r) else np.nan),
                             predicTCR_auc=cm.PREDICTCR_FIG3D.get(p, np.nan),
                             our_gmean=(r["gmean"].iloc[0] if len(r) else np.nan),
                             in_predictcr_fig3d=p in cm.PREDICTCR_FIG3D))
    cmp = pd.DataFrame(cmp_rows)
    cmp["auc_difference"] = cmp["our_auc"] - cmp["predicTCR_auc"]

    # ---- write -------------------------------------------------------------
    clono.round(6).to_csv(RESULTS_DIR / "clonotype_predictions_xgb.csv", index=False)
    pd.concat([pp_clono.assign(unit="clonotype", threshold=thr_clono),
               pp_cell.assign(unit="cell", threshold=thr_cell)]).round(6).to_csv(
        RESULTS_DIR / "clonotype_metrics_per_patient_xgb.csv", index=False)
    summary.round(6).to_csv(RESULTS_DIR / "clonotype_metrics_summary_xgb.csv", index=False)
    sweep.round(6).to_csv(RESULTS_DIR / "threshold_sweep_xgb.csv", index=False)
    cmp.round(6).to_csv(RESULTS_DIR / "predictcr_comparison_xgb.csv", index=False)

    if not args.skip_seed_sensitivity:
        print("\n=== Seed sensitivity (clonotype level) ===")
        run_seed_sensitivity(X, y, groups, metrics_df, oof_df, args.clonotype_col)

    # ---- report ------------------------------------------------------------
    show = ["patient", "n", "n_TR", "n_NTR", "auc", "pr_auc", "accuracy",
            "sensitivity", "specificity", "gmean", "TP", "FP", "TN", "FN"]
    print("\n" + "=" * 100)
    print("PER PATIENT, CLONOTYPE LEVEL  (XGBoost, out-of-fold, clonotype-mean P_TR)")
    print("=" * 100)
    print(pp_clono[show].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("PER PATIENT, CELL LEVEL")
    print("=" * 100)
    print(pp_cell[show].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("SUMMARY (macro over both-class patients; pooled over all)")
    print("=" * 100)
    cols = ["unit", "scope", "n_units", "n_TR", "n_NTR", "n_patients_scored",
            "macro_auc", "macro_auc_sd", "n_weighted_auc", "pooled_auc",
            "pooled_accuracy", "pooled_gmean", "pooled_balanced_accuracy"]
    print(summary[cols].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("vs predicTCR, per patient (their Fig. 3d / Table 3)")
    print("=" * 100)
    print(cmp.round(3).to_string(index=False))
    not_reported = sorted(set(cmp.patient) - set(cm.PREDICTCR_FIG3D))
    if not_reported:
        print(f"\n  predicTCR's Fig. 3d does not report {', '.join(not_reported)}: each is "
              f"single-class under n=118 (TIPC249 all TR, TIPC418 all NTR), so a per-patient AUC "
              f"is undefined and their Table 3 lists AUC = NA. They are carried here with "
              f"auc = NaN, not dropped -- their clonotypes still count in every pooled number.")

    cl_all = summary[(summary.unit == "clonotype") & (summary.scope == "all patients")].iloc[0]
    cl_7 = summary[(summary.unit == "clonotype") & (summary.scope != "all patients")].iloc[0]
    ce_all = summary[(summary.unit == "cell") & (summary.scope == "all patients")].iloc[0]
    best_all = best_accuracy_at_any_threshold(clono["y_true"], clono["score"])
    g = PREDICTCR_POOLED_GRID
    print("\n" + "=" * 100)
    print("HEAD TO HEAD, POOLED OVER ALL 118 CLONOTYPES")
    print("=" * 100)
    print(f"  ours (XGBoost)   AUC {cl_all['pooled_auc']:.3f}   accuracy {cl_all['pooled_accuracy']:.3f}"
          f"   TP {int(cl_all['pooled_TP'])} FP {int(cl_all['pooled_FP'])} "
          f"TN {int(cl_all['pooled_TN'])} FN {int(cl_all['pooled_FN'])}"
          f"   (Fisher-Jenks break {thr_clono:.3f})")
    print(f"  predicTCR        AUC {cm.PREDICTCR_POOLED:.2f}    accuracy {PREDICTCR_POOLED_ACCURACY:.3f}"
          f"   TP {g['TP']} FP {g['FP']} TN {g['TN']} FN {g['FN']}"
          f"   (their break {cm.PREDICTCR_THRESHOLD})")
    print(f"  ours, best accuracy reachable at ANY threshold: {best_all['best_accuracy']:.3f} "
          f"at {best_all['best_threshold']:.3f} "
          f"(TP {best_all['TP']} FP {best_all['FP']} TN {best_all['TN']} FN {best_all['FN']}) "
          f"-- in-sample, labels in hand; the gap between this and the Fisher-Jenks accuracy is "
          f"what thresholding costs, the gap from 1.0 is what ranking costs")
    print(f"\n  macro, predicTCR's 7 Fig. 3d patients:  ours {cl_7['macro_auc']:.3f} "
          f"vs theirs {cm.PREDICTCR_MACRO:.3f}")
    print(f"  cell level (ours only):  macro AUC {ce_all['macro_auc']:.3f}   "
          f"pooled AUC {ce_all['pooled_auc']:.3f}")

    print(f"\nDone. Wrote outputs to {RESULTS_DIR}/")
    print("Compare against the Random Forest baseline in results/clonotype_metrics_summary.csv "
          "and results/predictcr_comparison.csv (not modified by this script).")


if __name__ == "__main__":
    main()
