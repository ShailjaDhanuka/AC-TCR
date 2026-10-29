"""
SUPERSEDED -- builds the 12-FEATURE Random Forest (11 genes + clone_size_norm).

The shipped model is now the 11-gene elastic net, built by
production_models_11gene.py into results/production_final/. Seven of this
project's eight datasets have no TCR, so clone_size_norm cannot be computed
for them, and at clonotype level the feature buys nothing even where it can
(pooled AUC 0.783 with it, 0.814 without). Kept so the 12-feature run stays
reproducible; do not use it for new results.

production_model.py

Trains the FINAL, deployable Random Forest for the "modified11genes"
identification panel -- fit on ALL 9 PDAC patients' labeled cells, with no
patient held out. This is NOT a generalization estimate (that is what
training.py's LOGO cross-validation is for); it is the model you would
actually apply to a new, unseen patient's cells.

Hyperparameters are still chosen by cross-validation -- patient-level
LOGO-CV over all 9 patients, same grid as training.py -- so the choice of
hyperparameters is not just "whatever overfits the full dataset best":
for each candidate (n_estimators, max_depth) combination, GridSearchCV
holds out each patient in turn, trains on the rest, and scores on the
held-out one, then averages that HELD-OUT score across all 9 patients.
Only the FINAL fit, at the winning hyperparameters, uses 100% of the
labeled data -- the selection step never sees a "test" it will later be
graded on.

Run this only after training.py's cross-validated results look
acceptable -- this script does not re-validate anything on its own, it
trains and saves the model you would ship.

Output (under manuscript/results/production/):
  random_forest_production.joblib
    {model, feature_cols, gene_panel, label_col, patient_col,
     clonal_feature_col, best_params, cv_auc_at_selection, in_sample_auc,
     in_sample_acc, train_patients, n_train_cells, trained_on}
  production_summary.csv
  in_sample_predictions.csv   per-cell P_TR from the final model on its own
                               training data (feeds plots_training.py's
                               production-model fit-check plot)

Also provides score_new_data(adata_new), for applying the saved model to
a genuinely new patient's cells later (see its docstring for requirements).

Requires: anndata, scikit-learn, pandas, numpy, joblib
"""

import argparse
import json
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import joblib

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score

import training as t  # shared config + build_dataset -- single source of truth for the gene panel

# Placeholder -- always set by --output-dir when run from the CLI (see main()).
PRODUCTION_DIR = None


# =============================================================================
# 1. Train and save the final production model
# =============================================================================
def train_production_model(X, y, groups, feature_cols):
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)

    # Hyperparameters chosen via patient-level LOGO-CV over all 9 patients
    # (valid_logo_splits drops any single-class fold before it reaches
    # GridSearchCV -- see training.py's docstring for why that matters).
    gs = GridSearchCV(
        t.make_rf(), t.RF_PARAM_GRID,
        cv=t.valid_logo_splits(X, y.values, groups),
        scoring="roc_auc", n_jobs=-1,
    )
    gs.fit(X, y)
    print(f"Best hyperparameters (via full LOGO-CV over all {len(np.unique(groups))} patients): {gs.best_params_} "
          f"(mean held-out CV AUC: {gs.best_score_:.4f})")

    # GridSearchCV(refit=True, the default) already refit best_estimator_ on
    # the FULL X, y passed to .fit() above, using the winning hyperparameters
    # -- that refit uses all 9 patients, no held-out patient, so it IS the
    # production model already, not a per-fold stand-in for it.
    final_model = gs.best_estimator_

    # In-sample fit check -- NOT a generalization estimate (that's what
    # training.py's LOGO-CV is for); just confirms the fit isn't degenerate.
    y_pred_proba = final_model.predict_proba(X)[:, 1]
    y_pred = final_model.predict(X)
    in_sample_auc = roc_auc_score(y, y_pred_proba)
    in_sample_acc = accuracy_score(y, y_pred)
    print(f"In-sample AUC={in_sample_auc:.4f} acc={in_sample_acc:.4f} "
          f"(fit-quality check only -- NOT a generalization estimate)")

    bundle = {
        "model": final_model,
        "feature_cols": feature_cols,
        "gene_panel": t.GENE_PANEL,
        "label_col": t.LABEL_COL,
        "patient_col": t.PATIENT_COL,
        "clonal_feature_col": t.CLONAL_FEATURE_COL,
        "cell_subset": f"{t.SUBSET_COL} == {t.SUBSET_VALUE}",
        "best_params": gs.best_params_,
        "cv_auc_at_selection": gs.best_score_,
        "in_sample_auc": in_sample_auc,
        "in_sample_acc": in_sample_acc,
        "train_patients": sorted(np.unique(groups).tolist()),
        "n_train_cells": len(y),
        "trained_on": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    out_path = PRODUCTION_DIR / "random_forest_production.joblib"
    joblib.dump(bundle, out_path)
    print(f"Saved: {out_path}")

    pd.DataFrame([{
        "best_params": json.dumps(gs.best_params_),
        "cv_auc_at_selection": gs.best_score_,
        "in_sample_auc": in_sample_auc, "in_sample_acc": in_sample_acc,
        "n_train_cells": len(y),
    }]).to_csv(PRODUCTION_DIR / "production_summary.csv", index=False)

    # cell-level in-sample predictions, so plots_training.py can draw the
    # production-model fit-check plot without retraining anything itself
    pd.DataFrame({
        "cell_id": X.index, "patient": groups, "y_true": y.values, "P_TR": y_pred_proba,
    }).to_csv(PRODUCTION_DIR / "in_sample_predictions.csv", index=False)

    return bundle


# =============================================================================
# 2. Score a new, unseen patient's cells with the saved production model
# =============================================================================
def score_new_data(adata_new: ad.AnnData, production_path) -> pd.Series:
    """Apply the saved production model to a new, unseen patient's cells.

    production_path: path to the .joblib bundle saved by train_production_model
    (or downloaded from the model's Hugging Face repo) -- always required
    explicitly here, not read from a global, so this function works the same
    whether called from this script's CLI or imported standalone.

    Requirements on adata_new:
      - .X must be log-normalized expression on the SAME scale as training
        (normalize_total + log1p, no additional scaling -- Random Forest
        needs none, unlike a linear model).
      - .var_names must contain all 11 modified11genes panel genes
        (missing genes raise -- there is no sensible way to impute a
        missing gene).
      - .obs must already have 'clone_size_norm' computed by running
        NEW_MODEL_ANALYSIS/1_preprocessing.py's
        add_clonal_expansion_features(adata_new) on this patient's
        COMPLETE clonotype distribution first. It is a within-patient
        z-score, so it cannot be computed correctly from a handful of
        cells in isolation -- add_clonal_expansion_features needs the
        new patient's full population to get the right mean/std baseline.
        This function does NOT compute or re-derive it -- it only reads
        whatever is already in that column, unchanged.

    Cells with no recovered TCR (clone_size_norm is NaN) are imputed to
    0.0 (cohort-average expansion) rather than dropped, so their real gene
    expression evidence is not thrown away -- see the module docstring
    discussion of this tradeoff.
    """
    bundle = joblib.load(production_path)
    feature_cols = bundle["feature_cols"]
    clonal_col = bundle["clonal_feature_col"]

    genes_needed = [c for c in feature_cols if c != clonal_col]
    missing_genes = [g for g in genes_needed if g not in adata_new.var_names]
    if missing_genes:
        raise ValueError(f"adata_new is missing {len(missing_genes)} required genes: {missing_genes}")
    if clonal_col not in adata_new.obs.columns:
        raise ValueError(
            f"adata_new.obs is missing '{clonal_col}'. Run "
            f"add_clonal_expansion_features(adata_new) (NEW_MODEL_ANALYSIS/1_preprocessing.py) "
            f"on this patient's FULL cell population first -- it's a within-patient z-score and "
            f"cannot be computed correctly from a partial/single-cell subset."
        )

    Xn = adata_new[:, genes_needed].X
    Xn = Xn.toarray() if hasattr(Xn, "toarray") else np.asarray(Xn)
    X_new = pd.DataFrame(Xn, index=adata_new.obs_names, columns=genes_needed)
    X_new[clonal_col] = adata_new.obs[clonal_col].values
    X_new = X_new[feature_cols]  # enforce exact training column order

    n_nan = X_new.isna().any(axis=1).sum()
    if n_nan:
        print(f"NOTE: {n_nan} cells have NaN in '{clonal_col}' (no recovered TCR) -- "
              f"imputing to 0.0 (cohort-average expansion) for scoring.")
        X_new = X_new.fillna(0.0)

    proba_tr = bundle["model"].predict_proba(X_new)[:, 1]
    return pd.Series(proba_tr, index=adata_new.obs_names, name="P_TR")


# =============================================================================
# 3. Orchestration
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train the final deployable modified11genes Random Forest "
                    "(all labeled patients, no held-out patient)."
    )
    parser.add_argument("--input-h5ad", required=True,
                        help="Path to the training .h5ad (log-normalized CD8 T cell expression, "
                             "with clone_size_norm in .obs) -- same file training.py used")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to write random_forest_production.joblib and summaries to")
    t.add_column_args(parser)
    args = parser.parse_args()
    t.apply_column_args(args)

    global PRODUCTION_DIR
    PRODUCTION_DIR = Path(args.output_dir)

    print(f"Loading {args.input_h5ad}")
    adata = ad.read_h5ad(args.input_h5ad)
    X, y, groups, feature_cols = t.build_dataset(adata)
    print(f"Training production model on ALL {len(y)} labeled cells from "
          f"{len(np.unique(groups))} patients (no held-out patient).")

    train_production_model(X, y, groups, feature_cols)
    print(f"\nDone. Production model saved to {PRODUCTION_DIR}/")


if __name__ == "__main__":
    main()
