"""
threshold_calibration.py

The 11-gene elastic net ranks well and cuts badly: TIPC309 has clonotype AUC
0.989 but a mean score of 0.414, so the global Fisher-Jenks break lands above
most of its clones and 21 correctly-ranked TR clonotypes are called NTR.

This asks whether removing the per-patient score offset fixes that, and what
it costs. Six ways to place the call, all on the SAME out-of-fold scores
(results/sensitivity_en/oof_baseline.csv) -- the model is never refit, only
the threshold rule changes.

  global_fj       one Fisher-Jenks break on the 118 clone scores   (current)
  zscore_fj       z-score within patient, then one break
  rank_fj         percentile within patient, then one break
  center_fj       subtract the patient median only, then one break
  per_patient_fj  a separate Fisher-Jenks break for each patient
  oof_supervised  best-accuracy cut fitted on the OTHER 8 patients

The first five need no labels, so they are deployable on a new dataset. The
sixth needs labels and is fitted strictly out of fold, as the honest ceiling
a supervised threshold could reach.

Why the fraction columns matter more than the accuracy columns
--------------------------------------------------------------
Every within-patient rule pushes each patient toward the same reactive
fraction. The true fractions here run 0% (TIPC418) to 100% (TIPC249), and on
external data the equivalent operation is within-DATASET normalisation, which
would force all eight tumour types to one fraction -- destroying the
cross-tumour comparison the project exists to make. So the table reports
mean absolute error of the per-patient reactive fraction alongside accuracy.
A rule that wins on accuracy and loses on fraction error is not deployable.

Usage:
  python threshold_calibration.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "NEW_MODEL_ANALYSIS"))

import bootstrap_ci as bci                       # noqa: E402
import clonotype_metrics as cm                   # noqa: E402

RATE_KEYS = ("accuracy", "gmean", "sensitivity", "specificity", "f1", "mcc")


def best_acc_threshold(y, s):
    """Threshold maximising accuracy on (y, s). Midpoints between sorted
    unique scores, so the cut never sits exactly on an observation."""
    u = np.unique(s)
    if len(u) < 2:
        return float(u[0]) if len(u) else 0.5
    cands = (u[:-1] + u[1:]) / 2.0
    acc = [(y == (s >= c).astype(int)).mean() for c in cands]
    return float(cands[int(np.argmax(acc))])


# ---- the six rules. Each returns a 0/1 call per clonotype. -----------------
def rule_global_fj(cl):
    thr = cm.fj_threshold(cl["score"].values)
    return (cl["score"].values >= thr).astype(int), {"threshold": thr}


def _within(cl, fn):
    out = np.empty(len(cl), float)
    for _, idx in cl.groupby("pat").indices.items():
        out[idx] = fn(cl["score"].values[idx])
    return out


def rule_zscore_fj(cl):
    def z(v):
        sd = v.std()
        return (v - v.mean()) / sd if sd > 1e-9 else np.zeros_like(v)
    t = _within(cl, z)
    thr = cm.fj_threshold(t)
    return (t >= thr).astype(int), {"threshold": thr}


def rule_rank_fj(cl):
    def r(v):
        return pd.Series(v).rank(pct=True).to_numpy() if len(v) > 1 else np.array([0.5])
    t = _within(cl, r)
    thr = cm.fj_threshold(t)
    return (t >= thr).astype(int), {"threshold": thr}


def rule_center_fj(cl):
    t = _within(cl, lambda v: v - np.median(v))
    thr = cm.fj_threshold(t)
    return (t >= thr).astype(int), {"threshold": thr}


def rule_per_patient_fj(cl):
    call = np.empty(len(cl), int)
    for _, idx in cl.groupby("pat").indices.items():
        v = cl["score"].values[idx]
        thr = cm.fj_threshold(v) if len(np.unique(v)) > 1 else v[0]
        call[idx] = (v >= thr).astype(int)
    return call, {"threshold": np.nan}


def rule_oof_supervised(cl):
    """Best-accuracy cut fitted on the other 8 patients, applied to the held-out
    one. Labels are used, but never the held-out patient's own."""
    call = np.empty(len(cl), int)
    thrs = []
    for p, idx in cl.groupby("pat").indices.items():
        other = cl["pat"].values != p
        thr = best_acc_threshold(cl["y_true"].values[other], cl["score"].values[other])
        call[idx] = (cl["score"].values[idx] >= thr).astype(int)
        thrs.append(thr)
    return call, {"threshold": float(np.mean(thrs))}


RULES = [("global_fj", rule_global_fj, "one FJ break on the 118 (current)"),
         ("zscore_fj", rule_zscore_fj, "z-score within patient, then one break"),
         ("rank_fj", rule_rank_fj, "percentile within patient, then one break"),
         ("center_fj", rule_center_fj, "subtract patient median, then one break"),
         ("per_patient_fj", rule_per_patient_fj, "separate FJ break per patient"),
         ("oof_supervised", rule_oof_supervised, "best-accuracy cut, other 8 patients")]


def fraction_error(cl, call):
    """Per-patient predicted vs true reactive fraction, and the mean absolute
    error over patients. This is the number that says whether a rule could
    ever be used for a cross-dataset comparison."""
    rows = []
    for p, idx in cl.groupby("pat").indices.items():
        rows.append({"patient": p, "n": len(idx),
                     "true_frac": cl["y_true"].values[idx].mean(),
                     "pred_frac": call[idx].mean()})
    d = pd.DataFrame(rows)
    d["abs_err"] = (d.pred_frac - d.true_frac).abs()
    return d, float(d.abs_err.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", default=str(HERE / "results" / "sensitivity_en" /
                                         "oof_baseline.csv"))
    ap.add_argument("--out-dir", default=str(HERE / "results" / "threshold_calibration"))
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    oof = pd.read_csv(a.oof)
    cl = (oof.groupby("clonotype_id", observed=True)
             .agg(score=("P_TR", "mean"), y_true=("y_true", "first"),
                  pat=("held_out_patient", "first"))
             .reset_index().sort_values("clonotype_id").reset_index(drop=True))
    y = cl["y_true"].values
    print(f"{len(cl)} clonotypes, {cl.pat.nunique()} patients, "
          f"AUC = {bci.fast_auc(y, cl['score'].values):.4f} (unchanged by every rule below)\n")

    rows, calls, fracs = [], {}, {}
    for name, fn, desc in RULES:
        call, info = fn(cl)
        calls[name] = call
        c = cm.counts_and_rates(y, call)
        fr, mae = fraction_error(cl, call)
        fracs[name] = fr
        rows.append({"rule": name, "description": desc,
                     **{k: c[k] for k in RATE_KEYS},
                     **{k: c[k] for k in ("TP", "FP", "TN", "FN")},
                     "frac_mae": mae, "threshold": info["threshold"]})

    res = pd.DataFrame(rows)
    res.to_csv(out / "threshold_rules.csv", index=False)
    show = ["rule", "accuracy", "gmean", "sensitivity", "specificity", "f1",
            "mcc", "frac_mae"]
    print(res[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- paired bootstrap of each rule against the current one -------------
    print(f"\nPaired bootstrap vs global_fj ({a.n_boot} draws, clonotypes "
          f"resampled, every rule refit inside each draw):")
    rng = np.random.default_rng(0)
    n = len(cl)
    draws = []
    for _ in range(a.n_boot):
        pick = rng.integers(0, n, n)
        sub = cl.iloc[pick].reset_index(drop=True)
        if sub["y_true"].nunique() < 2:
            continue
        d = {}
        for name, fn, _ in RULES:
            call, _i = fn(sub)
            c = cm.counts_and_rates(sub["y_true"].values, call)
            _fr, mae = fraction_error(sub, call)
            d[f"{name}_accuracy"] = c["accuracy"]
            d[f"{name}_gmean"] = c["gmean"]
            d[f"{name}_frac_mae"] = mae
        draws.append(d)
    db = pd.DataFrame(draws)
    db.to_csv(out / "bootstrap_draws.csv", index=False)

    lines = []
    for name, _fn, _d in RULES:
        if name == "global_fj":
            continue
        for metric in ("accuracy", "gmean", "frac_mae"):
            v = (db[f"{name}_{metric}"] - db[f"global_fj_{metric}"]).dropna()
            lo, hi = np.percentile(v, [2.5, 97.5])
            resolved = lo > 0 or hi < 0
            lines.append({"rule": name, "metric": metric, "mean_diff": v.mean(),
                          "lo": lo, "hi": hi, "resolved": resolved})
            flag = "  RESOLVED" if resolved else ""
            print(f"  {name:16s} {metric:10s} {v.mean():+.4f}  "
                  f"CI [{lo:+.4f}, {hi:+.4f}]{flag}")
    pd.DataFrame(lines).to_csv(out / "paired_differences.csv", index=False)

    # ---- per-patient fractions, the deployability check --------------------
    print("\nPer-patient reactive fraction (true -> predicted):")
    base = fracs["global_fj"][["patient", "n", "true_frac"]].copy()
    for name, _fn, _d in RULES:
        base[name] = fracs[name]["pred_frac"].values
    base.to_csv(out / "per_patient_fractions.csv", index=False)
    print(base.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- what happened to TIPC309 specifically -----------------------------
    print("\nTIPC309 (AUC 0.989, mean score 0.414) -- TR clonotypes recovered:")
    m = cl["pat"].values == "TIPC309"
    tr = m & (y == 1)
    for name, _fn, _d in RULES:
        print(f"  {name:16s} {calls[name][tr].sum():2d} / {tr.sum()} TR called reactive"
              f"   (patient accuracy {(y[m] == calls[name][m]).mean():.3f})")

    print(f"\nwrote {out / 'threshold_rules.csv'}")


if __name__ == "__main__":
    main()
