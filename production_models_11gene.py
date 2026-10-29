"""
production_models_11gene.py

Trains the deployable 11-GENE production models -- elastic-net logistic
regression, Random Forest and XGBoost -- fit on ALL 9 PDAC patients' labelled
cells with no patient held out, for transfer to the external datasets.

Why 11 genes and not the 12-feature panel
-----------------------------------------
The shipped production model (production_model.py) uses the 11 panel genes
PLUS clone_size_norm, and puts 41.9% of its Gini importance on that one
feature. Five of the six external datasets have no TCR/VDJ data at all, so
clone_size_norm cannot be computed for them -- inference.py imputes a constant
0.0. Handing a constant to a feature carrying 42% of the model's importance is
not a mild degradation: every tree routes every cell down its "average clone
size" branch, so the scores collapse toward whatever the model predicts for an
average-sized clone rather than merely getting noisier.

A model that never had the feature is the honest alternative, and the ablation
(results/ablation_clonal/) says it costs nothing at the unit that gets
reported:

                      clonotype macro   clonotype pooled   cell pooled
  elastic net  12 ft        0.829             0.783            0.796
  elastic net  11 gn        0.814             0.814            0.756
  RF           12 ft        0.811             0.797            0.879
  RF           11 gn        0.816             0.812            0.763
  XGBoost      12 ft        0.779             0.756            0.813
  XGBoost      11 gn        0.771             0.808            0.746

Clonotype-level transfer is unaffected (RF even improves). The cost lands at
CELL level, heaviest for the RF (-0.116) -- because clone_size_norm is constant
WITHIN a clonotype, so at cell level it handed every cell of a large clone the
same confident push, and large reactive clones contribute hundreds of cells
each. Much of the RF's 0.879 cell-level AUC was clone size amplified by
pseudo-replication, not per-cell biology.

Hyperparameter selection
------------------------
Patient-level LOGO-CV over all 9 patients (valid_logo_splits drops single-class
inner folds), scoring roc_auc -- identical protocol to production_model.py and
model_comparison_clonotype.py, and the same grids as
NEW_MODEL_ANALYSIS/model_config.py so these arms cannot drift from the
comparison. Only the FINAL refit at the winning hyperparameters uses 100% of
the labelled data; the selection step never sees a test it is later graded on.

The elastic net and plain logistic arms are shipped as a
Pipeline(StandardScaler, LogisticRegression) so the scaler travels INSIDE the
bundle. inference.py then needs to know nothing about which arms want scaling
-- it calls predict_proba on the pipeline and the right thing happens. The
scaler is fitted on the same 3,990 labelled PDAC cells as the classifier.

Output (under --output-dir, default results/production_11gene/):
  <arm>_production_11gene.joblib   {model, feature_cols, gene_panel, arm,
                                    label_col, patient_col,
                                    clonal_feature_col: None, best_params,
                                    cv_auc_at_selection, in_sample_auc,
                                    in_sample_acc, train_patients,
                                    n_train_cells, sklearn_version,
                                    trained_on}
  production_11gene_summary.csv    one row per arm
  in_sample_predictions_<arm>.csv  per-cell P_TR on the training data

Usage (from MANUSCRIPT/):
  python production_models_11gene.py
  python production_models_11gene.py --arms elasticnet_lr random_forest

Requires: anndata, scikit-learn, xgboost, pandas, numpy, joblib
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import training as t                    # noqa: E402

try:
    import model_config as mc           # noqa: E402
except ImportError as exc:              # pragma: no cover
    sys.exit(f"could not import NEW_MODEL_ANALYSIS/model_config.py: {exc}")

ARMS = ["elasticnet_lr", "random_forest", "xgboost"]

# Arms whose estimator must be wrapped in a scaler. Keeping the scaler inside
# the shipped pipeline is what lets inference.py stay model-agnostic -- see the
# module docstring.
SCALED_ARMS = {"elasticnet_lr", "logistic"}


def build_arm(arm, y):
    """(estimator, param_grid) for one arm, with the grid keys prefixed for a
    pipeline where one is used. XGBoost's scale_pos_weight is its analogue of
    class_weight='balanced'; here it is fitted on the full labelled set because
    this is the final no-held-out-patient model."""
    models = dict(mc.get_models())

    if arm == "xgboost":
        # Imported here, not at module scope: predictcr_style_training pulls in
        # xgboost, and the shipped production model is the elastic net, which
        # must build in an environment that has no xgboost installed.
        import predictcr_style_training as px   # noqa: PLC0415
        est, grid = px.make_xgb(scale_pos_weight=px.balanced_spw(y)), dict(px.XGB_PARAM_GRID)
    elif arm == "logistic":
        est = LogisticRegression(penalty=None, solver="lbfgs", class_weight="balanced",
                                 max_iter=5000, random_state=t.RANDOM_STATE)
        grid = {}
    elif arm in models:
        est, grid = models[arm]
        grid = dict(grid)
    else:
        raise SystemExit(f"unknown arm {arm!r}; choose from {ARMS + ['logistic', 'gbt']}")

    if arm in SCALED_ARMS:
        est = Pipeline([("scaler", StandardScaler()), ("clf", est)])
        grid = {f"clf__{k}": v for k, v in grid.items()}
    return est, grid


def train_arm(arm, X, y, groups, feature_cols, out_dir):
    est, grid = build_arm(arm, y)
    n_patients = len(np.unique(groups))
    print(f"\n{'=' * 70}\n{arm}: selecting hyperparameters by LOGO-CV over "
          f"{n_patients} patients ({len(grid) and np.prod([len(v) for v in grid.values()]) or 1} "
          f"candidates)", flush=True)

    gs = GridSearchCV(est, grid, cv=t.valid_logo_splits(X, y.values, groups),
                      scoring="roc_auc", n_jobs=-1)
    gs.fit(X, y)
    print(f"  best: {gs.best_params_}  (mean held-out CV AUC {gs.best_score_:.4f})")

    # GridSearchCV(refit=True) has already refit on the full X, y at the
    # winning hyperparameters -- that refit used all 9 patients, so it IS the
    # production model, not a per-fold stand-in.
    final = gs.best_estimator_
    p_tr = final.predict_proba(X)[:, 1]
    in_auc = roc_auc_score(y, p_tr)
    in_acc = accuracy_score(y, final.predict(X))
    print(f"  in-sample AUC={in_auc:.4f} acc={in_acc:.4f} "
          f"(fit check only -- NOT a generalisation estimate)")

    bundle = {
        "model": final,
        "arm": arm,
        "feature_cols": list(feature_cols),
        "gene_panel": list(t.GENE_PANEL),
        "label_col": t.LABEL_COL,
        "patient_col": t.PATIENT_COL,
        # Explicitly None, not absent: inference.py reads this to decide
        # whether to build the clonal feature at all, and a missing key would
        # be indistinguishable from an older bundle.
        "clonal_feature_col": None,
        "cell_subset": f"{t.SUBSET_COL} == {t.SUBSET_VALUE}",
        "best_params": gs.best_params_,
        "cv_auc_at_selection": gs.best_score_,
        "in_sample_auc": in_auc,
        "in_sample_acc": in_acc,
        "train_patients": sorted(np.unique(groups).tolist()),
        "n_train_cells": int(len(y)),
        "sklearn_version": sklearn.__version__,
        "trained_on": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    path = out_dir / f"{arm}_production_11gene.joblib"
    joblib.dump(bundle, path)
    print(f"  saved {path}")

    pd.DataFrame({"cell_id": X.index, "patient": groups,
                  "y_true": y.values, "P_TR": p_tr}).to_csv(
        out_dir / f"in_sample_predictions_{arm}.csv", index=False)

    return {"arm": arm, "n_features": len(feature_cols),
            "best_params": json.dumps({k: str(v) for k, v in gs.best_params_.items()}),
            "cv_auc_at_selection": gs.best_score_,
            "in_sample_auc": in_auc, "in_sample_acc": in_acc,
            "n_train_cells": int(len(y)), "sklearn_version": sklearn.__version__}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--output-dir", default=str(HERE / "results" / "production_11gene"))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    t.add_column_args(ap)
    args = ap.parse_args()
    t.apply_column_args(args)

    # The whole point of this script: no clonal feature anywhere. Setting it to
    # None makes build_dataset return the 11 panel genes only, so the training
    # matrix cannot accidentally carry a column the external data lacks.
    t.CLONAL_FEATURE_COL = None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.input_h5ad}")
    adata = ad.read_h5ad(args.input_h5ad)
    X, y, groups, feature_cols = t.build_dataset(adata)
    assert "clone_size_norm" not in feature_cols, "clonal feature leaked into the 11-gene matrix"
    print(f"Training on ALL {len(y):,} labelled cells from {len(np.unique(groups))} patients "
          f"(no held-out patient), {len(feature_cols)} features.")

    rows = [train_arm(arm, X, y, groups, feature_cols, out_dir) for arm in args.arms]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "production_11gene_summary.csv", index=False)
    print(f"\n{'=' * 70}")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDone. {len(rows)} bundles in {out_dir}/")


if __name__ == "__main__":
    main()
