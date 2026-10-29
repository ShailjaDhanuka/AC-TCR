"""
sensitivity_elasticnet.py

Is the 11-gene elastic net result an artefact? Eight tests, one protocol.

Every test re-runs the SAME LOGO-CV as model_comparison_clonotype.run_logo_cv
(patient groups, inner GridSearchCV on training patients only, scaler fit on
train only) and refits the Fisher-Jenks break inside each run. Holding the
threshold fixed across runs would make every accuracy comparison meaningless,
since FJ follows the score distribution.

The tests, and what each one would have to show to sink the result:

  perm      permutation null, 1000x        0.814 must sit outside the null
  jackknife drop each patient entirely     no patient may move AUC by >0.05
  seed      20 saga seeds                  SD must be small (<0.005)
  grid      extend C down to 1e-4          the new floor must not win
  logo      leave-one-gene-out, 11x        signal should be spread, not one gene
  coef      11 coefficients x 9 folds      no gene may flip sign between folds
  labels    n=118 vs n=149                 the 31 exclusions must not carry it
  weight    class_weight balanced vs none  the result must not depend on it

Permutation mechanics that matter
---------------------------------
Labels are permuted at the CLONOTYPE level, within each patient. Permuting
cells would break the clone structure and give a falsely tight null (3,990
apparent units where there are 118). Permuting across patients would destroy
the patient blocking that LOGO depends on, and inflate the null instead.

The permutation runs at FIXED hyperparameters (the production choice) rather
than re-running the inner grid 1000 times -- the null does not need tuning,
and this is the difference between 8 minutes and 7 hours. Reported as such.

Usage:
  python sensitivity_elasticnet.py
  python sensitivity_elasticnet.py --tests perm jackknife --n-perm 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import bootstrap_ci as bci                       # noqa: E402
import clonotype_metrics as cm                   # noqa: E402
import training as t                             # noqa: E402

ARM = "elasticnet_lr"
BASE_GRID = {"C": [0.01, 0.1, 1.0], "l1_ratio": [0.1, 0.5, 0.9]}
WIDE_GRID = {"C": [0.0001, 0.001, 0.01, 0.1, 1.0], "l1_ratio": [0.1, 0.5, 0.9]}
# What production chose, used as the fixed setting for the permutation null.
PROD_C, PROD_L1 = 0.01, 0.1

ALL_TESTS = ["baseline", "perm", "jackknife", "seed", "grid", "logo", "coef",
             "labels", "weight"]


def make_en(C=None, l1=None, seed=0, class_weight="balanced"):
    kw = dict(penalty="elasticnet", solver="saga", class_weight=class_weight,
              max_iter=5000, random_state=seed)
    if C is not None:
        kw.update(C=C, l1_ratio=l1)
    return LogisticRegression(**kw)


def logo_cv(X, y, groups, grid=None, seed=0, class_weight="balanced",
            fixed=None, want_coef=False):
    """One LOGO-CV pass. `fixed` = (C, l1_ratio) skips the inner grid search."""
    oof, chosen, coefs = [], [], []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        held = np.unique(groups[te])[0]
        X_train, X_test = X.iloc[tr], X.iloc[te]
        y_train, y_test = y.iloc[tr], y.iloc[te]

        sc = StandardScaler().fit(X_train)
        X_train = pd.DataFrame(sc.transform(X_train), columns=X_train.columns,
                               index=X_train.index)
        X_test = pd.DataFrame(sc.transform(X_test), columns=X_test.columns,
                              index=X_test.index)

        if fixed is not None:
            est = make_en(*fixed, seed=seed, class_weight=class_weight)
            est.fit(X_train, y_train)
            best = est
            chosen.append(json.dumps({"C": fixed[0], "l1_ratio": fixed[1]}))
        else:
            gs = GridSearchCV(make_en(seed=seed, class_weight=class_weight),
                              grid or BASE_GRID,
                              cv=t.valid_logo_splits(X_train, y_train.values, groups[tr]),
                              scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
            best = gs.best_estimator_
            chosen.append(json.dumps(gs.best_params_))

        oof.append(pd.DataFrame({"cell_id": X_test.index,
                                 "P_TR": best.predict_proba(X_test)[:, 1],
                                 "y_true": y_test.values,
                                 "held_out_patient": held}))
        if want_coef:
            coefs.append(dict(zip(X.columns, best.coef_[0]),
                              held_out_patient=held,
                              intercept=best.intercept_[0]))
    return pd.concat(oof, ignore_index=True), chosen, coefs


def clono_from_oof(oof, clono_map):
    """Clonotype-first (Route 1) aggregation. clono_map is cell_id ->
    clonotype_id, taken straight from adata.obs so the 1000 permutation runs
    never re-open the h5ad."""
    oof = oof.copy()
    oof["clonotype_id"] = oof["cell_id"].map(clono_map)
    if oof["clonotype_id"].isna().any():
        raise ValueError(f"{oof['clonotype_id'].isna().sum()} cells have no clonotype_id")
    oof["y_true"] = oof["y_true"].astype(int)
    return oof, (oof.groupby("clonotype_id", observed=True)
                    .agg(score=("P_TR", "mean"), y_true=("y_true", "first"),
                         patient=("held_out_patient", "first"))
                    .reset_index())


def score_block(clono, oof=None):
    """Pooled + macro clonotype metrics, FJ refit here."""
    thr = cm.fj_threshold(clono["score"].values)
    call = (clono["score"] >= thr).astype(int)
    m = bci.block_metrics("clono", clono["y_true"], clono["score"], call)
    aucs = [cm.ranking_metrics(g["y_true"], g["score"])["auc"]
            for _, g in clono.groupby("patient") if g["y_true"].nunique() == 2]
    m["clono_auc_macro"] = float(np.mean(aucs)) if aucs else np.nan
    m["n_patients_with_auc"] = len(aucs)
    m["fj_threshold"] = thr
    m["n_clonotypes"] = len(clono)
    if oof is not None:
        m["cell_auc_pooled"] = cm.ranking_metrics(oof["y_true"], oof["P_TR"])["auc"]
    return m


KEEP = ["clono_auc_pooled", "clono_auc_macro", "clono_accuracy", "clono_gmean",
        "clono_f1", "clono_mcc", "clono_sensitivity", "clono_specificity",
        "fj_threshold", "n_clonotypes"]


def brief(m):
    return {k: m[k] for k in KEEP if k in m}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"))
    ap.add_argument("--out-dir", default=str(HERE / "results" / "sensitivity_en"))
    ap.add_argument("--tests", nargs="+", default=ALL_TESTS)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=20)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(a.input_h5ad)
    t.CLONAL_FEATURE_COL = None                      # 11 genes only, everywhere
    X, y, groups, feat = t.build_dataset(adata)
    print(f"\n{len(feat)} features: {list(feat)}")

    # cell -> clonotype map, so the 1000 permutation runs never touch the h5ad
    cmap = adata.obs["clonotype_id"].astype(str).to_dict() \
        if "clonotype_id" in adata.obs.columns else None
    _probe, _, _ = None, None, None

    rows = []
    T0 = time.time()

    def record(test, label, m, **extra):
        rows.append({"test": test, "variant": label, **brief(m), **extra})
        print(f"  [{test}/{label}] pooled={m['clono_auc_pooled']:.4f} "
              f"macro={m['clono_auc_macro']:.4f} acc={m['clono_accuracy']:.4f} "
              f"gmean={m['clono_gmean']:.4f}  ({time.time()-T0:.0f}s)", flush=True)

    # ---------------- baseline ------------------------------------------
    print("\n=== baseline: 11-gene elastic net, default grid, seed 0 ===", flush=True)
    oof0, chosen0, coefs0 = logo_cv(X, y, groups, want_coef=True)
    oof0, clono0 = clono_from_oof(oof0, cmap)
    m0 = score_block(clono0, oof0)
    record("baseline", "default", m0)
    oof0.to_csv(out / "oof_baseline.csv", index=False)
    base_auc = m0["clono_auc_pooled"]
    print("  fold hyperparameters:", chosen0)

    # ---------------- coefficient stability ------------------------------
    if "coef" in a.tests:
        print("\n=== coef: 11 coefficients across the 9 folds ===", flush=True)
        cf = pd.DataFrame(coefs0)
        cf.to_csv(out / "coefficients_per_fold.csv", index=False)
        gene_cols = [c for c in cf.columns
                     if c not in ("held_out_patient", "intercept")]
        summ = pd.DataFrame({
            "gene": gene_cols,
            "mean": [cf[g].mean() for g in gene_cols],
            "sd": [cf[g].std() for g in gene_cols],
            "min": [cf[g].min() for g in gene_cols],
            "max": [cf[g].max() for g in gene_cols],
            "n_pos": [(cf[g] > 0).sum() for g in gene_cols],
            "n_neg": [(cf[g] < 0).sum() for g in gene_cols],
            "n_zero": [(cf[g] == 0).sum() for g in gene_cols]})
        summ["sign_stable"] = (summ.n_pos == 0) | (summ.n_neg == 0)
        summ = summ.sort_values("mean", key=abs, ascending=False)
        summ.to_csv(out / "coefficient_summary.csv", index=False)
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------------- permutation null -----------------------------------
    if "perm" in a.tests:
        print(f"\n=== perm: {a.n_perm} clonotype-level permutations within patient "
              f"(fixed C={PROD_C}, l1={PROD_L1}) ===", flush=True)
        cell_clone = pd.Series([cmap[c] for c in X.index], index=X.index)
        clone_tab = (pd.DataFrame({"clone": cell_clone.values,
                                   "pat": groups, "y": y.values})
                     .groupby("clone", observed=True)
                     .agg(pat=("pat", "first"), y=("y", "first")))
        codes, clones = pd.factorize(cell_clone.values)
        by_pat = {p: np.where(clone_tab["pat"].values == p)[0]
                  for p in np.unique(clone_tab["pat"].values)}
        clone_y = clone_tab["y"].values
        clone_order = {c: i for i, c in enumerate(clone_tab.index)}
        cell_clone_idx = np.array([clone_order[c] for c in clones])[codes]

        rng = np.random.default_rng(0)
        null = []
        for i in range(a.n_perm):
            perm_y = clone_y.copy()
            for p, idx in by_pat.items():         # shuffle WITHIN each patient
                perm_y[idx] = rng.permutation(perm_y[idx])
            yp = pd.Series(perm_y[cell_clone_idx], index=X.index)
            o, _, _ = logo_cv(X, yp, groups, fixed=(PROD_C, PROD_L1))
            o, cl = clono_from_oof(o, cmap)
            null.append(bci.fast_auc(cl["y_true"].values, cl["score"].values))
            if (i + 1) % 50 == 0:
                print(f"    {i+1}/{a.n_perm}  null mean so far "
                      f"{np.nanmean(null):.4f}  ({time.time()-T0:.0f}s)", flush=True)
        null = np.array(null, float)
        pd.DataFrame({"perm_auc": null}).to_csv(out / "permutation_null.csv", index=False)
        pval = (np.sum(null >= base_auc) + 1) / (len(null) + 1)
        print(f"  null mean={np.nanmean(null):.4f} sd={np.nanstd(null):.4f} "
              f"max={np.nanmax(null):.4f}")
        print(f"  observed={base_auc:.4f}   p = {pval:.5f}  "
              f"(z = {(base_auc-np.nanmean(null))/np.nanstd(null):.2f})")
        rows.append({"test": "perm", "variant": "null_summary",
                     "clono_auc_pooled": float(np.nanmean(null)),
                     "null_sd": float(np.nanstd(null)),
                     "null_max": float(np.nanmax(null)),
                     "observed": base_auc, "p_value": pval,
                     "n_perm": len(null)})

    # ---------------- patient jackknife ----------------------------------
    if "jackknife" in a.tests:
        print("\n=== jackknife: drop each patient entirely and re-run ===", flush=True)
        for p in np.unique(groups):
            keep = groups != p
            o, _, _ = logo_cv(X[keep], y[keep], groups[keep])
            o, cl = clono_from_oof(o, cmap)
            m = score_block(cl, o)
            record("jackknife", f"drop_{p}", m,
                   delta_vs_base=m["clono_auc_pooled"] - base_auc)

    # ---------------- seed sweep ------------------------------------------
    if "seed" in a.tests:
        print(f"\n=== seed: {a.n_seeds} saga seeds ===", flush=True)
        for s in range(a.n_seeds):
            o, _, _ = logo_cv(X, y, groups, seed=s)
            o, cl = clono_from_oof(o, cmap)
            record("seed", f"seed_{s}", score_block(cl, o))

    # ---------------- wider hyperparameter grid ---------------------------
    if "grid" in a.tests:
        print("\n=== grid: extend C down to 1e-4 ===", flush=True)
        o, chosen, _ = logo_cv(X, y, groups, grid=WIDE_GRID)
        o, cl = clono_from_oof(o, cmap)
        m = score_block(cl, o)
        record("grid", "wide", m, delta_vs_base=m["clono_auc_pooled"] - base_auc)
        print("  fold hyperparameters:", chosen)
        pd.DataFrame({"fold_params_base": chosen0,
                      "fold_params_wide": chosen}).to_csv(
            out / "grid_choices.csv", index=False)

    # ---------------- leave-one-gene-out ----------------------------------
    if "logo" in a.tests:
        print("\n=== logo: leave-one-gene-out ===", flush=True)
        for g in list(X.columns):
            o, _, _ = logo_cv(X.drop(columns=[g]), y, groups)
            o, cl = clono_from_oof(o, cmap)
            m = score_block(cl, o)
            record("leave_one_gene_out", f"drop_{g}", m,
                   auc_lost=base_auc - m["clono_auc_pooled"])

    # ---------------- label set -------------------------------------------
    if "labels" in a.tests:
        print("\n=== labels: n=118 vs n=149 ===", flush=True)
        t.LABEL_COL = "Reactivity (n=149)"
        X2, y2, g2, _ = t.build_dataset(adata)
        o, _, _ = logo_cv(X2, y2, g2)
        o, cl = clono_from_oof(o, cmap)
        record("labels", "n149", score_block(cl, o))
        t.LABEL_COL = "Reactivity (n=118)"

    # ---------------- class weighting -------------------------------------
    if "weight" in a.tests:
        print("\n=== weight: class_weight balanced vs none ===", flush=True)
        o, _, _ = logo_cv(X, y, groups, class_weight=None)
        o, cl = clono_from_oof(o, cmap)
        m = score_block(cl, o)
        record("weight", "none", m, delta_vs_base=m["clono_auc_pooled"] - base_auc)

    res = pd.DataFrame(rows)
    res.to_csv(out / "sensitivity_summary.csv", index=False)
    print(f"\nwrote {out / 'sensitivity_summary.csv'}  ({len(res)} rows, "
          f"{time.time()-T0:.0f}s total)")


if __name__ == "__main__":
    main()
