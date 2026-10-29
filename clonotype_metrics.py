"""
clonotype_metrics.py

Clonotype-level evaluation of the LOGO-CV out-of-fold predictions, computed the
way predicTCR (Hanada/Chen et al., Nat Biotechnol 2025, Table 3 / Fig. 3d)
report theirs, so the two are directly comparable.

Why this exists
---------------
training.py and plots_training.py are entirely CELL-level. predicTCR report
everything per CLONOTYPE. Cell-level pooling is also pseudo-replication: a
108-cell clonotype contributes 108 correlated rows carrying one independent
label, so a handful of large clones dominate. The clonotype is the unit that
carries the functional label, and it is the unit to report.

What predicTCR report (reproduced here)
---------------------------------------
  * clonotype score = mean of its cells' P_TR
  * call = score >= a Fisher-Jenks natural break fitted on THIS dataset's own
    clonotype-score distribution (their per-dataset threshold: 0.39 for PDAC)
  * per patient and overall: TP / FP / TN / FN, accuracy, G-mean, AUC
    (G-mean = sqrt(sensitivity * specificity))

Added here because the data supports them
-----------------------------------------
  * sensitivity, specificity, balanced accuracy, precision, F1, MCC
  * PR-AUC (average precision) -- the clonotype split is 63/55 but the cell
    split is 1608/2382, so PR-AUC is informative at both levels
  * macro / pooled / n-weighted AUC, with BOTH denominators reported:
    the 7 patients predicTCR's Fig. 3d shows (104 clonotypes) and all 9
    (118 clonotypes, which is what their headline 0.88 is computed over)
  * clonotype-size strata (singleton / 2-4 / 5-19 / >=20 cells)
  * the same metrics at cell level, for continuity with plots_training.py

Single-class patients (TIPC249: all TR; TIPC418 under n=118: all NTR) have no
per-patient AUC. They are excluded from every macro average and included in
every pooled one -- the same convention as training.py and predicTCR's Table 3.

Outputs (in --results-dir)
  clonotype_predictions.csv        one row per clonotype: patient, n_cells, label, score, call
  clonotype_metrics_per_patient.csv
  clonotype_metrics_summary.csv    macro / pooled / n-weighted, both denominators
  clonotype_size_strata.csv
  predictcr_comparison.csv         our per-patient AUC beside their published values

Usage
  python clonotype_metrics.py
  python clonotype_metrics.py --results-dir results --input-h5ad final_dataset/...h5ad
"""

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)

HERE = Path(__file__).resolve().parent

# predicTCR's published PDAC per-patient clonotype AUCs (their Fig. 3d) and the
# clonotype counts they scored. TIPC249 and TIPC418 are in their Table 3 with
# AUC = NA because each is single-class; Fig. 3d therefore shows 7 patients.
PREDICTCR_FIG3D = {"TIPC262": 0.89, "TIPC282": 0.98, "TIPC301": 0.61, "TIPC309": 1.00,
                   "TIPC413": 0.67, "TIPC416": 0.53, "TIPC432": 0.89}
PREDICTCR_N = {"TIPC262": 17, "TIPC282": 13, "TIPC301": 15, "TIPC309": 34,
               "TIPC413": 5, "TIPC416": 8, "TIPC432": 12}
PREDICTCR_POOLED = 0.88          # over all 118 clonotypes (TP 55, FP 6, TN 49, FN 8)
PREDICTCR_MACRO = float(np.mean(list(PREDICTCR_FIG3D.values())))   # 0.796
PREDICTCR_THRESHOLD = 0.39       # their Fisher-Jenks break for the PDAC dataset


def fj_threshold(scores) -> float:
    """Fisher-Jenks 2-class natural break, same convention as inference.py:
    the returned value is the TOP of the lower class, and callers use
    `score >= threshold` for the upper class.

    inference.py calls jenkspy. jenkspy is not installed everywhere, and for
    n_classes=2 the optimum is exact and cheap: minimise the total within-class
    sum of squared deviations over every possible split of the sorted values.
    Prefix sums make that a single O(n) scan. jenkspy is used when available so
    the two scripts agree bit for bit; otherwise this computes the same answer.
    """
    vals = np.asarray(scores, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(np.unique(vals)) < 3:
        return float(np.median(vals)) if len(vals) else 0.5
    try:
        import jenkspy
        return float(jenkspy.jenks_breaks(vals, n_classes=2)[1])
    except ImportError:
        pass
    x = np.sort(vals)
    n = len(x)
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    i = np.arange(1, n)                       # size of the lower class
    ss_lo = c2[i] - c1[i] ** 2 / i
    ss_hi = (c2[n] - c2[i]) - (c1[n] - c1[i]) ** 2 / (n - i)
    return float(x[i[np.argmin(ss_lo + ss_hi)] - 1])


def counts_and_rates(y_true, y_pred):
    """TP/FP/TN/FN plus every rate derivable from them."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan          # recall / TPR
    spec = tn / (tn + fp) if (tn + fp) else np.nan          # TNR
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    out = dict(TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn),
               accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
               sensitivity=sens, specificity=spec, precision=prec,
               gmean=np.sqrt(sens * spec) if np.isfinite(sens) and np.isfinite(spec) else np.nan,
               balanced_accuracy=np.nanmean([sens, spec]) if (np.isfinite(sens) or np.isfinite(spec)) else np.nan,
               f1=(2 * prec * sens / (prec + sens)) if np.isfinite(prec) and np.isfinite(sens) and (prec + sens) else np.nan)
    try:
        out["mcc"] = matthews_corrcoef(y_true, y_pred)
    except Exception:
        out["mcc"] = np.nan
    return out


def ranking_metrics(y_true, score):
    """AUC and PR-AUC, NaN when only one class is present."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return dict(auc=np.nan, pr_auc=np.nan)
    return dict(auc=roc_auc_score(y_true, score),
                pr_auc=average_precision_score(y_true, score))


def per_group_table(df, group_col, label_col, score_col, threshold):
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        r = dict(**{group_col: g}, n=len(sub),
                 n_TR=int((sub[label_col] == 1).sum()),
                 n_NTR=int((sub[label_col] == 0).sum()))
        r.update(ranking_metrics(sub[label_col], sub[score_col]))
        r.update(counts_and_rates(sub[label_col], (sub[score_col] >= threshold).astype(int)))
        r["single_class"] = sub[label_col].nunique() < 2
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(df, per_pt, label_col, score_col, threshold, unit, scope):
    """macro (both-class patients only) / pooled (everyone) / n-weighted."""
    ok = per_pt[~per_pt["single_class"]]
    w = ok["n"].to_numpy(dtype=float)
    out = dict(unit=unit, scope=scope, threshold=threshold,
               n_patients=len(per_pt), n_patients_scored=len(ok),
               n_units=len(df), n_TR=int((df[label_col] == 1).sum()),
               n_NTR=int((df[label_col] == 0).sum()),
               macro_auc=ok["auc"].mean(), macro_auc_sd=ok["auc"].std(ddof=1),
               macro_auc_min=ok["auc"].min(), macro_auc_max=ok["auc"].max(),
               n_weighted_auc=(np.average(ok["auc"], weights=w) if len(ok) else np.nan),
               macro_gmean=ok["gmean"].mean(),
               macro_balanced_accuracy=ok["balanced_accuracy"].mean(),
               macro_sensitivity=ok["sensitivity"].mean(),
               macro_specificity=ok["specificity"].mean())
    out.update({"pooled_" + k: v for k, v in ranking_metrics(df[label_col], df[score_col]).items()})
    out.update({"pooled_" + k: v for k, v in
                counts_and_rates(df[label_col], (df[score_col] >= threshold).astype(int)).items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "results"),
                    help="directory holding oof_predictions.csv; outputs are written here")
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                "pdac_training_cd8_final.h5ad"),
                    help="only obs is read, for clonotype_id and clone_size")
    ap.add_argument("--clonotype-col", default="clonotype_id")
    ap.add_argument("--fig3d-patients", default=",".join(sorted(PREDICTCR_FIG3D)),
                    help="the patient subset predicTCR's Fig. 3d scores (104 clonotypes)")
    a = ap.parse_args()

    results = Path(a.results_dir)
    oof_path = results / "oof_predictions.csv"
    if not oof_path.exists():
        sys.exit(f"not found: {oof_path}\nRun training.py (or run_model_training.py) first.")

    oof = pd.read_csv(oof_path)
    obs = ad.read_h5ad(a.input_h5ad, backed="r").obs
    missing = set(oof["cell_id"]) - set(obs.index)
    if missing:
        sys.exit(f"{len(missing)} out-of-fold cell_ids are not in {a.input_h5ad}")

    oof = oof.join(obs[[a.clonotype_col, "clone_size"]], on="cell_id")
    unassigned = oof[a.clonotype_col].isna().sum()
    if unassigned:
        print(f"note: dropping {unassigned} held-out cells with no clonotype assignment")
        oof = oof.dropna(subset=[a.clonotype_col])

    # ---- clonotype aggregation: mean of per-cell P_TR, as predicTCR do -----
    # observed=True matters: clonotype_id is categorical and carries every
    # clonotype in the full object, including those of patients' unlabelled
    # cells. With the pandas default (observed=False) the groupby emits an
    # all-NaN row per unobserved category.
    clono = (oof.groupby(a.clonotype_col, observed=True)
             .agg(patient=("held_out_patient", "first"),
                  n_cells=("P_TR", "size"),
                  score=("P_TR", "mean"),
                  score_sd=("P_TR", "std"),
                  label_frac=("y_true", "mean"))
             .reset_index())
    mixed = ((clono["label_frac"] > 0) & (clono["label_frac"] < 1)).sum()
    clono["y_true"] = (clono["label_frac"] >= 0.5).astype(int)
    if mixed:
        print(f"note: {mixed} clonotype(s) have mixed cell labels; majority vote used")

    fig3d = [p for p in a.fig3d_patients.split(",") if p]
    thr_clono = fj_threshold(clono["score"])
    thr_cell = fj_threshold(oof["P_TR"])
    clono["call"] = np.where(clono["score"] >= thr_clono, "Reactive", "Non-reactive")

    print(f"\nFisher-Jenks threshold, clonotype scores: {thr_clono:.3f} "
          f"(predicTCR's PDAC threshold: {PREDICTCR_THRESHOLD})")
    print(f"Fisher-Jenks threshold, cell scores:      {thr_cell:.3f}")

    # ---- per patient, clonotype and cell level ----------------------------
    pp_clono = per_group_table(clono, "patient", "y_true", "score", thr_clono)
    pp_cell = per_group_table(oof.rename(columns={"held_out_patient": "patient"}),
                              "patient", "y_true", "P_TR", thr_cell)

    summary = pd.DataFrame([
        summarise(clono, pp_clono, "y_true", "score", thr_clono, "clonotype", "all patients"),
        summarise(clono[clono.patient.isin(fig3d)], pp_clono[pp_clono.patient.isin(fig3d)],
                  "y_true", "score", thr_clono, "clonotype", "predicTCR Fig. 3d patients"),
        summarise(oof, pp_cell, "y_true", "P_TR", thr_cell, "cell", "all patients"),
        summarise(oof[oof.held_out_patient.isin(fig3d)], pp_cell[pp_cell.patient.isin(fig3d)],
                  "y_true", "P_TR", thr_cell, "cell", "predicTCR Fig. 3d patients"),
    ])

    # ---- clonotype-size strata -------------------------------------------
    bins = [("singleton", clono.n_cells == 1), ("2-4 cells", clono.n_cells.between(2, 4)),
            ("5-19 cells", clono.n_cells.between(5, 19)), (">=20 cells", clono.n_cells >= 20)]
    strata = []
    for nm, m in bins:
        sub = clono[m]
        pp = per_group_table(sub, "patient", "y_true", "score", thr_clono) if len(sub) else pd.DataFrame()
        ok = pp[~pp["single_class"]] if len(pp) else pp
        strata.append(dict(stratum=nm, n_clonotypes=len(sub), n_TR=int(sub.y_true.sum()) if len(sub) else 0,
                           base_rate=sub.y_true.mean() if len(sub) else np.nan,
                           n_patients_scored=len(ok),
                           macro_auc=ok["auc"].mean() if len(ok) else np.nan,
                           **{("pooled_" + k): v for k, v in
                              (ranking_metrics(sub.y_true, sub.score) if len(sub) else
                               dict(auc=np.nan, pr_auc=np.nan)).items()}))
    strata = pd.DataFrame(strata)

    # ---- predicTCR side by side ------------------------------------------
    cmp_rows = []
    for p in sorted(set(pp_clono.patient) | set(PREDICTCR_FIG3D)):
        r = pp_clono[pp_clono.patient == p]
        cmp_rows.append(dict(patient=p,
                             our_n_clonotypes=int(r["n"].iloc[0]) if len(r) else np.nan,
                             predicTCR_n_clonotypes=PREDICTCR_N.get(p, np.nan),
                             our_auc=(r["auc"].iloc[0] if len(r) else np.nan),
                             predicTCR_auc=PREDICTCR_FIG3D.get(p, np.nan),
                             our_gmean=(r["gmean"].iloc[0] if len(r) else np.nan)))
    cmp = pd.DataFrame(cmp_rows)
    cmp["auc_difference"] = cmp["our_auc"] - cmp["predicTCR_auc"]

    # ---- write ------------------------------------------------------------
    results.mkdir(parents=True, exist_ok=True)
    clono.round(6).to_csv(results / "clonotype_predictions.csv", index=False)
    # both units, so the cell-level per-patient table is not silently dropped
    pd.concat([pp_clono.assign(unit="clonotype", threshold=thr_clono),
               pp_cell.assign(unit="cell", threshold=thr_cell)]).round(6).to_csv(
        results / "clonotype_metrics_per_patient.csv", index=False)
    summary.round(6).to_csv(results / "clonotype_metrics_summary.csv", index=False)
    strata.round(6).to_csv(results / "clonotype_size_strata.csv", index=False)
    cmp.round(6).to_csv(results / "predictcr_comparison.csv", index=False)

    # ---- report -----------------------------------------------------------
    show = ["patient", "n", "n_TR", "n_NTR", "auc", "pr_auc", "accuracy",
            "sensitivity", "specificity", "gmean", "TP", "FP", "TN", "FN"]
    print("\n" + "=" * 100)
    print("PER PATIENT, CLONOTYPE LEVEL")
    print("=" * 100)
    print(pp_clono[show].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("SUMMARY (macro over both-class patients; pooled over all)")
    print("=" * 100)
    cols = ["unit", "scope", "n_units", "n_TR", "n_NTR", "n_patients_scored",
            "macro_auc", "macro_auc_sd", "n_weighted_auc", "pooled_auc",
            "macro_gmean", "pooled_gmean", "pooled_balanced_accuracy"]
    print(summary[cols].round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("vs predicTCR (their Fig. 3d / Table 3)")
    print("=" * 100)
    print(cmp.round(3).to_string(index=False))
    cl_all = summary[(summary.unit == "clonotype") & (summary.scope == "all patients")].iloc[0]
    cl_7 = summary[(summary.unit == "clonotype") & (summary.scope != "all patients")].iloc[0]
    print(f"\n  ours   clonotype macro  {cl_7['macro_auc']:.3f} (7 patients, {int(cl_7['n_units'])} clonotypes)"
          f"   pooled {cl_all['pooled_auc']:.3f} ({int(cl_all['n_units'])} clonotypes)")
    print(f"  theirs clonotype macro  {PREDICTCR_MACRO:.3f} (7 patients, 104 clonotypes)"
          f"   pooled {PREDICTCR_POOLED:.2f} (118 clonotypes)")

    print("\n" + "=" * 100)
    print("CLONOTYPE-SIZE STRATA  (strata with <3 scored patients are not interpretable)")
    print("=" * 100)
    print(strata.round(3).to_string(index=False))

    print(f"\nWrote 5 CSVs to {results}/")


if __name__ == "__main__":
    main()
