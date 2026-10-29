"""
ablation_train_vs_predict.py

Three configurations, one LOGO-CV protocol. The question: is it better to TRAIN
with clone_size_norm and simply not have it at prediction time, or to leave it
out of training altogether?

  A  train 12 / predict 12    the original model, on data that has TCR
  B  train 12 / predict 11    trained with the feature, scored with it imputed
                              to 0 -- exactly what inference.py used to do on
                              the five TCR-less datasets
  C  train 11 / predict 11    the current production models

B is the configuration the old external results were actually produced under,
so the A-to-B gap measures what those results were worth, and the B-to-C gap
says whether retraining was worth doing or whether the 12-feature model could
simply have been reused.

Mechanics that matter
---------------------
The imputation is applied to the RAW feature before any scaling, because that
is where inference.py applies it: clone_size_norm is already a within-patient
z-score, so 0 means "average-sized clone", and the pipeline's StandardScaler
then maps that to (0 - train_mean) / train_sd, not to 0. Zeroing after scaling
would be a different -- and wrong -- experiment.

Everything else is copied from model_comparison_clonotype.run_logo_cv: same
folds, same inner GridSearchCV on the training patients only, same scaler
policy, so the three configurations differ in nothing but the feature handling.

Usage:
  python ablation_train_vs_predict.py
  python ablation_train_vs_predict.py --arms elasticnet_lr
"""
import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import bootstrap_ci as bci                       # noqa: E402
import clonotype_metrics as cm                   # noqa: E402
import model_comparison_clonotype as mcc         # noqa: E402
import predictcr_style_training as px            # noqa: E402
import training as t                             # noqa: E402

CLONAL = "clone_size_norm"
CONFIGS = [("A", "train 12 / predict 12"),
           ("B", "train 12 / predict 11 (imputed 0)"),
           ("C", "train 11 / predict 11")]


def logo_cv(arm, X, y, groups, impute_clonal):
    """mcc.run_logo_cv, with one change: when impute_clonal is True the held-out
    fold's clonal feature is set to 0 BEFORE scaling, so the model meets the
    same input inference.py would hand it on a dataset with no TCR."""
    base_model, param_grid = mcc.get_arms()[arm]
    oof_frames, chosen = [], []

    for fold_i, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups)):
        held = np.unique(groups[te])[0]
        X_train, X_test = X.iloc[tr].copy(), X.iloc[te].copy()
        y_train, y_test = y.iloc[tr], y.iloc[te]

        if impute_clonal and CLONAL in X_test.columns:
            X_test[CLONAL] = 0.0           # raw, pre-scaling -- see module docstring

        if arm in mcc.SCALED_ARMS:
            sc = StandardScaler().fit(X_train)
            X_train = pd.DataFrame(sc.transform(X_train), columns=X_train.columns,
                                   index=X_train.index)
            X_test = pd.DataFrame(sc.transform(X_test), columns=X_test.columns,
                                  index=X_test.index)

        spw = px.balanced_spw(y_train) if arm == "xgboost" else np.nan
        est = px.make_xgb(scale_pos_weight=spw) if arm == "xgboost" else base_model
        gs = GridSearchCV(est, param_grid,
                          cv=t.valid_logo_splits(X_train, y_train.values, groups[tr]),
                          scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)

        oof_frames.append(pd.DataFrame({
            "cell_id": X_test.index,
            "P_TR": gs.best_estimator_.predict_proba(X_test)[:, 1],
            "y_true": y_test.values, "held_out_patient": held}))
        chosen.append(json.dumps(gs.best_params_))
        print(f"    fold {fold_i} [{held}] n_test={len(y_test)}", flush=True)

    return pd.concat(oof_frames, ignore_index=True), chosen


def score(oof, h5ad):
    """Clonotype-first scoring (Route 1) plus the cell-level pooled AUC."""
    oof = px.attach_clonotypes(oof, str(h5ad), "clonotype_id")
    oof["y_true"] = oof["y_true"].astype(int)
    clono = (oof.groupby("clonotype_id", observed=True)
                .agg(score=("P_TR", "mean"), y_true=("y_true", "first"),
                     patient=("held_out_patient", "first"))
                .reset_index())
    thr = cm.fj_threshold(clono["score"].values)
    call = (clono["score"] >= thr).astype(int)
    m = bci.block_metrics("clono", clono["y_true"], clono["score"], call)

    aucs = [cm.ranking_metrics(g["y_true"], g["score"])["auc"]
            for _, g in clono.groupby("patient") if g["y_true"].nunique() == 2]
    m["clono_auc_macro"] = float(np.mean(aucs))
    m["cell_auc_pooled"] = cm.ranking_metrics(oof["y_true"], oof["P_TR"])["auc"]
    m["fj_threshold"] = thr
    return oof, m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--arms", nargs="+", default=["elasticnet_lr", "random_forest"])
    ap.add_argument("--out-dir", default=str(HERE / "results" / "train_vs_predict"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(a.input_h5ad)

    rows = []
    for arm in a.arms:
        for cfg, label in CONFIGS:
            t.CLONAL_FEATURE_COL = None if cfg == "C" else CLONAL
            X, y, groups, feat = t.build_dataset(adata)
            print(f"\n=== {arm} / {cfg}: {label}  ({len(feat)} features at fit) ===",
                  flush=True)
            oof, _ = logo_cv(arm, X, y, groups, impute_clonal=(cfg == "B"))
            oof, m = score(oof, a.input_h5ad)
            oof.to_csv(out / f"oof_{arm}_{cfg}.csv", index=False)
            ci = bci.bootstrap(oof, n_boot=a.n_boot) if a.n_boot else {}
            for k in ("clono_auc_pooled", "clono_acc", "clono_gmean", "clono_f1",
                      "clono_sensitivity", "clono_specificity"):
                if k in ci:
                    m[f"{k}_lo"], m[f"{k}_hi"] = ci[k]
            rows.append({"arm": arm, "config": cfg, "label": label,
                         "n_features_fit": len(feat), **m})
            print(f"  -> clono pooled AUC={m['clono_auc_pooled']:.3f} "
                  f"macro={m['clono_auc_macro']:.3f} acc={m['clono_acc']:.3f} "
                  f"gmean={m['clono_gmean']:.3f} | cell AUC={m['cell_auc_pooled']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "train_vs_predict.csv", index=False)
    cols = ["arm", "config", "label", "clono_auc_pooled", "clono_auc_macro",
            "clono_acc", "clono_gmean", "clono_sensitivity", "clono_specificity",
            "cell_auc_pooled", "fj_threshold"]
    print("\n" + res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out / 'train_vs_predict.csv'}")


if __name__ == "__main__":
    main()
