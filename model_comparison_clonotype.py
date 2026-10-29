"""
model_comparison_clonotype.py

Five learners, one evaluation protocol, at clonotype level on the n=118 label
set -- so the architecture comparison and the predicTCR comparison can finally
be read off the same table.

Why this exists
---------------
The three-arm comparison in NEW_MODEL_ANALYSIS/2_train_models.py is CELL-level
and was last run against the n=149 labels. REPORT_n149_vs_n118.md quotes n=118
macro AUCs for all three arms (RF 0.811, elastic net 0.830, GBT 0.808) but no
per-cell out-of-fold probabilities for the elastic net or GBT were ever saved,
so nothing downstream -- clonotype aggregation, Fisher-Jenks calls, the
per-clonotype workbook -- could be built for them. This script retrains every
arm at n=118, keeps the out-of-fold probabilities, and runs all five through
clonotype_metrics.py's scoring code so no arm gets a different yardstick.

The arms
--------
Three come straight from NEW_MODEL_ANALYSIS/model_config.py's get_models(), so
they are the SAME estimators and grids as the original comparison rather than
look-alikes:
  elasticnet_lr   elastic-net-penalised logistic regression (the linear arm)
  gbt             sklearn GradientBoostingClassifier
  random_forest   the current production architecture
and two are added here:
  logistic        plain unpenalised logistic regression -- the floor. Shows how
                  much the elastic net's penalty is actually buying.
  xgboost         predictcr_style_training.py's arm, the learner predicTCR use.

elasticnet_lr and logistic are standardised with a StandardScaler fitted on the
training patients only, refitted inside every fold; the tree arms are not. That
split is copied from 2_train_models.py.

Protocol (identical for all five)
---------------------------------
  1. Patient-level LOGO-CV, inner GridSearchCV on the training patients only.
     A held-out cell is never from a training patient.
  2. Out-of-fold P_TR per cell -> mean per clonotype = clonotype score.
  3. Fisher-Jenks natural break on THIS arm's clonotype-score distribution
     (each arm gets its own break -- that is predicTCR's convention, and a
     shared break would hand whichever arm happens to be better calibrated
     an advantage that has nothing to do with ranking).
  4. Per-patient and pooled AUC / accuracy / TP-FP-TN-FN at clonotype level.

Deliberately NOT included
-------------------------
  - Plotting. Same split as training.py / plots_training.py.
  - SHAP. Out of scope here, as in training.py.
  - Any write outside --results-dir. results/ (the Random Forest baseline) and
     results/predictcr_style*/ (the XGBoost runs) are refused outright.

Output (all under --results-dir, default results/model_comparison/)
  oof_predictions_<arm>.csv            one row per labelled cell
  clonotype_predictions_<arm>.csv      one row per clonotype: score, call, label
  clonotype_metrics_per_patient_<arm>.csv
  logo_cv_metrics_<arm>.csv            per fold: AUC, accuracy, best_params
  per_clonotype_cell_calls_<arm>.xlsx  the workbook, same 15 columns + summary
                                       sheet as to_delete_later/per_clonotype_cell_calls.xlsx
  model_comparison_summary.csv         one row per arm: the headline numbers
  clonotype_calls_all_models.csv       118 rows x all five arms, scores + calls
  feature_cols.json

Usage
  python model_comparison_clonotype.py                     # all five arms
  python model_comparison_clonotype.py --models gbt,logistic
  python model_comparison_clonotype.py --results-dir results/model_comparison

Requires: anndata, scikit-learn, xgboost, pandas, numpy, openpyxl, jenkspy
"""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# model_config.py lives in the older analysis tree; import it rather than
# restating its estimators, so this comparison cannot drift from that one.
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import clonotype_metrics as cm          # noqa: E402
import predictcr_style_training as px    # noqa: E402
import training as t                     # noqa: E402

try:
    import model_config as mc            # noqa: E402
except ImportError as exc:               # pragma: no cover
    sys.exit(f"could not import NEW_MODEL_ANALYSIS/model_config.py: {exc}")

IN_H5AD = None
RESULTS_DIR = None

# Arms needing standardised features. The tree arms are scale-invariant, so
# scaling them would change nothing but would make the fold code lie about it.
SCALED_ARMS = {"elasticnet_lr", "logistic"}

# Plain unpenalised logistic regression. class_weight matches the elastic net's
# so the two differ ONLY in the penalty -- that is the whole point of the arm.
# An empty grid still goes through GridSearchCV, so every arm takes the same
# code path and the same inner-CV folds.
LOGISTIC_ARM = (
    LogisticRegression(penalty=None, solver="lbfgs", class_weight="balanced",
                       max_iter=5000, random_state=t.RANDOM_STATE),
    {},
)


def get_arms():
    """The five arms, keyed by name. Three are model_config.get_models()'s own
    objects; two are added here. XGBoost's scale_pos_weight is per fold, so it
    is built inside the fold loop and carries None as its base estimator."""
    arms = dict(mc.get_models())
    arms["logistic"] = LOGISTIC_ARM
    arms["xgboost"] = (None, px.XGB_PARAM_GRID)
    return arms


def run_logo_cv(arm, X, y, groups):
    """LOGO-CV for one arm. Returns (per-fold metrics, out-of-fold predictions).

    Single-class held-out patients (TIPC249 all TR, TIPC418 all NTR under
    n=118) have an undefined AUC. They are still FITTED and still contribute
    their predictions to the pooled numbers -- only the per-patient AUC is NaN.
    Same convention as training.py and predicTCR's Table 3.
    """
    base_model, param_grid = get_arms()[arm]
    logo = LeaveOneGroupOut()
    fold_records, oof_frames = [], []

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        held_out = np.unique(groups[test_idx])[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        single_class = y_test.nunique() < 2

        if arm in SCALED_ARMS:
            scaler = StandardScaler().fit(X_train)
            X_train = pd.DataFrame(scaler.transform(X_train),
                                   columns=X_train.columns, index=X_train.index)
            X_test = pd.DataFrame(scaler.transform(X_test),
                                  columns=X_test.columns, index=X_test.index)

        # XGBoost's class-imbalance correction is a per-fold scalar, so its
        # estimator can only be built once the training fold is known.
        spw = px.balanced_spw(y_train) if arm == "xgboost" else np.nan
        est = px.make_xgb(scale_pos_weight=spw) if arm == "xgboost" else base_model

        inner_splits = t.valid_logo_splits(X_train, y_train.values, groups[train_idx])
        gs = GridSearchCV(est, param_grid, cv=inner_splits,
                          scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)

        proba = gs.best_estimator_.predict_proba(X_test)[:, 1]
        auc_p = np.nan if single_class else roc_auc_score(y_test, proba)
        acc_p = accuracy_score(y_test, gs.best_estimator_.predict(X_test))
        print(f"  fold {fold_i} [{held_out}]: "
              f"AUC={'n/a (single class)' if single_class else format(auc_p, '.3f')} "
              f"acc={acc_p:.3f} n_test={len(y_test)} params={gs.best_params_}")

        fold_records.append({
            "held_out_patient": held_out, "fold": fold_i, "auc": auc_p,
            "accuracy": acc_p, "n_train": len(y_train), "n_test": len(y_test),
            "scale_pos_weight": spw, "best_params": json.dumps(gs.best_params_),
        })
        oof_frames.append(pd.DataFrame({
            "cell_id": X_test.index, "P_TR": proba,
            "y_true": y_test.values, "held_out_patient": held_out,
        }))

    return pd.DataFrame(fold_records), pd.concat(oof_frames, ignore_index=True)


def score_arm(arm, oof, clonotype_col, fig3d):
    """Aggregate to clonotypes, fit this arm's Fisher-Jenks break, and score.
    Returns (clonotype table, per-patient table, headline dict)."""
    clono = px.aggregate_clonotypes(oof, clonotype_col)
    # How many of a clonotype's own cells clear 0.5, for the workbook's
    # "all cells agree?" column. Carried here rather than inside
    # aggregate_clonotypes so that function stays as predicTCR's step alone.
    ge_half = (oof.assign(hit=(oof["P_TR"] >= 0.5).astype(int))
               .groupby(clonotype_col, observed=True)["hit"].sum())
    clono["cells_ge_half"] = clono[clonotype_col].map(ge_half).astype(int)
    thr = cm.fj_threshold(clono["score"])
    clono["call"] = np.where(clono["score"] >= thr, "Reactive", "Non-reactive")
    clono["call_correct"] = (clono["call"] == "Reactive") == (clono["y_true"] == 1)

    per_pt = cm.per_group_table(clono, "patient", "y_true", "score", thr)
    summ_all = cm.summarise(clono, per_pt, "y_true", "score", thr,
                            "clonotype", "all patients")
    sub = clono[clono["patient"].isin(fig3d)]
    summ_7 = cm.summarise(sub, cm.per_group_table(sub, "patient", "y_true", "score", thr),
                          "y_true", "score", thr, "clonotype",
                          "predicTCR Fig. 3d patients")
    best = px.best_accuracy_at_any_threshold(clono["y_true"], clono["score"])

    head = {
        "model": arm, "fj_threshold": thr, "n_clonotypes": len(clono),
        "macro_auc": summ_all["macro_auc"], "n_weighted_auc": summ_all["n_weighted_auc"],
        "pooled_auc": summ_all["pooled_auc"], "pooled_accuracy": summ_all["pooled_accuracy"],
        "pooled_TP": summ_all["pooled_TP"], "pooled_FP": summ_all["pooled_FP"],
        "pooled_TN": summ_all["pooled_TN"], "pooled_FN": summ_all["pooled_FN"],
        "pooled_gmean": summ_all["pooled_gmean"],
        "macro_auc_fig3d": summ_7["macro_auc"], "pooled_auc_fig3d": summ_7["pooled_auc"],
        "pooled_accuracy_fig3d": summ_7["pooled_accuracy"],
        "best_accuracy_any_threshold": best["best_accuracy"],
        "best_threshold": best["best_threshold"],
        "clonotypes_split_across_half": int(((clono["n_cells"] > 1) &
                                             (clono["cells_ge_half"] > 0) &
                                             (clono["cells_ge_half"] < clono["n_cells"])).sum()),
    }
    return clono, per_pt, head


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--results-dir", default=str(HERE / "results" / "model_comparison_11gene"))
    ap.add_argument("--models", default="all",
                    help="comma-separated subset of: " + ",".join(get_arms()) + " (default all)")
    ap.add_argument("--clonotype-col", default="clonotype_id")
    ap.add_argument("--fig3d-patients", default=",".join(sorted(cm.PREDICTCR_FIG3D)))
    ap.add_argument("--no-xlsx", action="store_true",
                    help="write the CSVs only, skip the per-arm workbooks")
    t.add_column_args(ap)
    args = ap.parse_args()
    t.apply_column_args(args)

    global IN_H5AD, RESULTS_DIR
    IN_H5AD = Path(args.input_h5ad)
    RESULTS_DIR = Path(args.results_dir).resolve()
    if not IN_H5AD.exists():
        sys.exit(f"input not found: {IN_H5AD}")
    protected = [(HERE / "results").resolve(),
                 (HERE / "results" / "predictcr_style").resolve(),
                 (HERE / "results" / "predictcr_style_wide").resolve()]
    if RESULTS_DIR in protected:
        sys.exit(f"--results-dir may not be {RESULTS_DIR} -- that holds an existing "
                 "baseline. Use results/model_comparison (the default) or a new directory.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    arms = list(get_arms()) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    unknown = [m for m in arms if m not in get_arms()]
    if unknown:
        sys.exit(f"unknown model(s): {unknown}. Choose from {list(get_arms())}")
    fig3d = [p for p in args.fig3d_patients.split(",") if p]

    print(f"Loading {IN_H5AD}")
    adata = ad.read_h5ad(IN_H5AD)
    X, y, groups, feature_cols = t.build_dataset(adata)
    X, y, groups = t.cv_subset(X, y, groups)
    print(f"Dataset: {len(y)} cells, {len(np.unique(groups))} patients, "
          f"{len(feature_cols)} features, label column {t.LABEL_COL!r}")
    with open(RESULTS_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    heads, call_cols = [], {}
    for arm in arms:
        print(f"\n{'=' * 78}\n=== {arm} ===\n{'=' * 78}")
        metrics, oof = run_logo_cv(arm, X, y, groups)
        oof = px.attach_clonotypes(oof, IN_H5AD, args.clonotype_col)
        clono, per_pt, head = score_arm(arm, oof, args.clonotype_col, fig3d)

        metrics.to_csv(RESULTS_DIR / f"logo_cv_metrics_{arm}.csv", index=False)
        oof.to_csv(RESULTS_DIR / f"oof_predictions_{arm}.csv", index=False)
        clono.to_csv(RESULTS_DIR / f"clonotype_predictions_{arm}.csv", index=False)
        per_pt.to_csv(RESULTS_DIR / f"clonotype_metrics_per_patient_{arm}.csv", index=False)
        if not args.no_xlsx:
            import clono_workbook as cw
            cw.write_workbook(clono, oof, arm, head,
                              RESULTS_DIR / f"per_clonotype_cell_calls_{arm}.xlsx")

        heads.append(head)
        call_cols[arm] = clono.set_index(args.clonotype_col)[["score", "call"]]
        print(f"  -> clonotype pooled AUC {head['pooled_auc']:.3f}  "
              f"accuracy {head['pooled_accuracy']:.3f}  "
              f"macro {head['macro_auc']:.3f}  FJ break {head['fj_threshold']:.3f}")

    summary = pd.DataFrame(heads)
    summary.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)

    # 118 clonotypes x every arm, so the clonotypes that defeat ALL of them are
    # visible in one place -- those are a data/label question, not a model one.
    if len(call_cols) > 1:
        first = next(iter(call_cols))
        wide = clono.set_index(args.clonotype_col)[["patient", "n_cells", "y_true"]].copy()
        wide["true_label"] = np.where(wide.pop("y_true") == 1, "TR", "NTR")
        for arm, cols in call_cols.items():
            wide[f"score_{arm}"] = cols["score"]
            wide[f"call_{arm}"] = cols["call"].str[:4].map({"Reac": "TR", "Non-": "NTR"})
        wide["n_models_correct"] = sum(
            (wide[f"call_{a}"] == wide["true_label"]).astype(int) for a in call_cols)
        wide.sort_values(["n_models_correct", "patient"]).to_csv(
            RESULTS_DIR / "clonotype_calls_all_models.csv")
        del first

    print(f"\n{'=' * 78}\nSUMMARY, clonotype level, n=118\n{'=' * 78}")
    show = ["model", "macro_auc", "pooled_auc", "pooled_accuracy", "pooled_TP",
            "pooled_FP", "pooled_TN", "pooled_FN", "best_accuracy_any_threshold",
            "fj_threshold"]
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  predicTCR, for reference: macro {cm.PREDICTCR_MACRO:.3f}  "
          f"pooled accuracy {px.PREDICTCR_POOLED_ACCURACY:.3f}  "
          f"TP 55 FP 6 TN 49 FN 8  (their break 0.39)")
    print(f"\nDone. Wrote outputs to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
