"""
clone_vote_labels.py

A third way to put a label on a clonotype, and a look at how divided the
clonotypes actually are.

Three routes, all on the SAME out-of-fold cell scores -- no model is refit, so
every difference below is the labelling rule and nothing else.

  mean_fj   clone score = mean of its cells, one Fisher-Jenks break over the
            118 clone means, clone takes that call.          (what we ship)
  cell_fj   one Fisher-Jenks break over the 3,990 raw cell scores; each cell
            keeps its own call and no aggregation happens at all.
  vote      cell_fj first, then a clone is Reactive when MORE THAN HALF of its
            cells were called Reactive. A majority vote.      (new here)

mean_fj averages the scores and then cuts; vote cuts and then averages the
calls. They are not the same operation and they disagree exactly where a
clone straddles the break -- which is what the purity table below counts.

Why the purity table matters
---------------------------
The ground-truth labels are one per clonotype, so a clone is pure by
construction in the truth. The MODEL has no such constraint: it scores each
cell on its own, so a single clone can have cells on both sides of the
threshold. This reports, for every clone, the fraction of its cells that
cell_fj called Reactive, binned -- so you can see how many clones are
genuinely split near 50/50 versus how many are decisive (>=90% one way).
Singletons are separated out, because a clone of one cell is trivially 0% or
100% pure and would otherwise flatter the decisive bins.

Configurations compared: EN 12-feature, EN 11-gene, RF 11-gene.

Usage:
  python clone_vote_labels.py
  python clone_vote_labels.py --vote-cut 0.5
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

ARCH = HERE / "to_delete_later" / "non_elasticnet_2026-10-29" / "results"

# The three configurations, and the out-of-fold score file each one wrote.
# A = train 12 features / predict 12; C = train 11 genes / predict 11.
CONFIGS = [("EN 12-feat", ARCH / "train_vs_predict" / "oof_elasticnet_lr_A.csv"),
           ("EN 11-gene", ARCH / "train_vs_predict" / "oof_elasticnet_lr_C.csv"),
           ("RF 11-gene", ARCH / "train_vs_predict" / "oof_random_forest_C.csv")]

RATE_KEYS = ("accuracy", "gmean", "sensitivity", "specificity", "f1", "mcc")

# Fraction-of-cells-called-Reactive bins. The middle bin is the "similar TR and
# NTR" case the purity question is about; the two outer bins are the decisive
# ones. Edges are left-closed, right-open, except the last.
BINS = [0.0, 0.10, 0.25, 0.40, 0.60, 0.75, 0.90, 1.0001]
BIN_NAMES = ["0-10% (NTR)", "10-25%", "25-40%", "40-60% split",
             "60-75%", "75-90%", "90-100% (TR)"]


def clone_frame(oof):
    """One row per clonotype: truth, patient, size, mean cell score."""
    return (oof.groupby("clonotype_id", observed=True)
               .agg(y_true=("y_true", "first"), pat=("held_out_patient", "first"),
                    n_cells=("P_TR", "size"), mean_score=("P_TR", "mean"))
               .reset_index().sort_values("clonotype_id").reset_index(drop=True))


def routes(oof, vote_cut):
    """Returns (clones, cell_call, info). clones gains one call column per
    route; cell_call is the per-cell cell_fj call, needed for purity."""
    cl = clone_frame(oof)

    # --- mean_fj: average the scores, then cut --------------------------------
    thr_mean = cm.fj_threshold(cl["mean_score"].values)
    cl["mean_fj"] = (cl["mean_score"].values >= thr_mean).astype(int)

    # --- cell_fj: cut the raw cell scores, no aggregation ---------------------
    thr_cell = cm.fj_threshold(oof["P_TR"].values)
    cell_call = (oof["P_TR"].values >= thr_cell).astype(int)

    # --- vote: cut first, then take the majority of the calls ----------------
    votes = (pd.DataFrame({"clonotype_id": oof["clonotype_id"].values,
                           "call": cell_call})
             .groupby("clonotype_id", observed=True)["call"].mean())
    cl["vote_frac"] = cl["clonotype_id"].map(votes).values
    cl["vote"] = (cl["vote_frac"].values > vote_cut).astype(int)

    return cl, cell_call, {"thr_mean": thr_mean, "thr_cell": thr_cell}


def score_routes(cl, cell_call, oof):
    """Metrics for each route, at clonotype level (n=118) and cell level
    (n=3,990, a cell's truth being its clone's label)."""
    rows = []
    y_cl = cl["y_true"].values
    y_cell = oof["y_true"].values


    for route in ("mean_fj", "cell_fj", "vote"):
        if route == "cell_fj":
            # No clone-level call exists for this route by construction; the
            # clone-level row is the broadcast-free comparison, so it is the
            # cell calls scored against cell truth only.
            c_cell = cm.counts_and_rates(y_cell, cell_call)
            rows.append({"route": route, "unit": "cell", **{k: c_cell[k] for k in RATE_KEYS}})
            continue
        call_cl = cl[route].values
        c_cl = cm.counts_and_rates(y_cl, call_cl)
        rows.append({"route": route, "unit": "clonotype", **{k: c_cl[k] for k in RATE_KEYS}})
        # broadcast the clone call back to its cells (by id, not by position --
        # oof is not sorted by clonotype)
        bc = cl.set_index("clonotype_id")[route].reindex(oof["clonotype_id"]).values
        c_ce = cm.counts_and_rates(y_cell, bc.astype(int))
        rows.append({"route": route, "unit": "cell", **{k: c_ce[k] for k in RATE_KEYS}})

    # Ranking: mean score for mean_fj, vote fraction for vote. cell_fj has no
    # clone-level score. AUC is threshold-free, so it says whether the route's
    # ORDERING of clones is any good, separately from where it cuts.
    auc = {"mean_fj": bci.fast_auc(y_cl, cl["mean_score"].values),
           "vote": bci.fast_auc(y_cl, cl["vote_frac"].values),
           "cell_fj": np.nan}
    out = pd.DataFrame(rows)
    out["clono_auc"] = out["route"].map(auc)
    return out


def purity(cl, cell_call, oof):
    """How divided each clone is under the current cell-level calls."""
    cl = cl.copy()
    # distance from a clean 50/50 split; 0 = perfectly divided, 0.5 = pure
    cl["purity"] = (cl["vote_frac"] - 0.5).abs() + 0.5
    cl["bin"] = pd.cut(cl["vote_frac"], bins=BINS, labels=BIN_NAMES,
                       right=False, include_lowest=True)
    cl["singleton"] = cl["n_cells"] == 1
    return cl


def purity_table(cl):
    rows = []
    for grp, sub in [("all clones", cl),
                     (">=2 cells", cl[~cl.singleton]),
                     (">=5 cells", cl[cl.n_cells >= 5]),
                     (">=10 cells", cl[cl.n_cells >= 10])]:
        n = len(sub)
        if not n:
            continue
        d = {"group": grp, "n_clones": n, "n_cells": int(sub.n_cells.sum())}
        for b in BIN_NAMES:
            d[b] = int((sub["bin"] == b).sum())
        d["split_40_60"] = int((sub["bin"] == "40-60% split").sum())
        d["decisive_>=90"] = int(sub["bin"].isin(["0-10% (NTR)", "90-100% (TR)"]).sum())
        d["pct_split"] = d["split_40_60"] / n
        d["pct_decisive"] = d["decisive_>=90"] / n
        rows.append(d)
    return pd.DataFrame(rows)



def paired_bootstrap(oof, vote_cut, n_boot, seed=0):
    """Resample CLONOTYPES, refit both rules inside every draw, and take the
    difference. Resampling clonotypes rather than cells is what keeps the
    interval honest: the 3,990 cells carry only 118 independent labels."""
    cl0 = clone_frame(oof)
    ids = cl0["clonotype_id"].values
    by_clone = {k: v["P_TR"].values for k, v in oof.groupby("clonotype_id", observed=True)}
    truth = dict(zip(cl0["clonotype_id"], cl0["y_true"]))
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        pick = ids[rng.integers(0, len(ids), len(ids))]
        y = np.array([truth[i] for i in pick])
        if len(np.unique(y)) < 2:
            continue
        scores = [by_clone[i] for i in pick]
        means = np.array([v.mean() for v in scores])
        allc = np.concatenate(scores)
        t_mean, t_cell = cm.fj_threshold(means), cm.fj_threshold(allc)
        call_mean = (means >= t_mean).astype(int)
        call_vote = np.array([(v >= t_cell).mean() > vote_cut for v in scores]).astype(int)
        am = cm.counts_and_rates(y, call_mean)
        bv = cm.counts_and_rates(y, call_vote)
        rows.append({"d_accuracy": bv["accuracy"] - am["accuracy"],
                     "d_gmean": bv["gmean"] - am["gmean"],
                     "d_mcc": bv["mcc"] - am["mcc"]})
    return pd.DataFrame(rows)


def plot_purity(clones, out):
    """Top row: how one-sided each clone's cell calls are. Bottom row: whether
    being one-sided has anything to do with being right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = ["EN 12-feat", "EN 11-gene", "RF 11-gene"]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.8),
                             gridspec_kw={"height_ratios": [1.0, 0.85],
                                          "hspace": 0.45, "wspace": 0.2})
    # A diverging ramp: the axis runs from "all cells say NTR" through a
    # genuinely torn middle to "all cells say TR", so it has two poles and a
    # neutral centre. Grey sits at the 40-60% band on purpose.
    ramp = ["#0b3c66", "#2f7cb8", "#8fbfe0", "#b4b4b4",
            "#f0b48a", "#d4692c", "#8f3406"]
    tick = ["0-10\nNTR", "10-25", "25-40", "40-60\nsplit", "60-75", "75-90", "90-100\nTR"]

    for j, cfg in enumerate(cfgs):
        multi = clones[(clones.config == cfg) & (~clones.singleton)]

        ax = axes[0, j]
        counts = [int((multi["bin"] == b).sum()) for b in BIN_NAMES]
        bars = ax.bar(range(len(BIN_NAMES)), counts, color=ramp,
                      edgecolor="white", linewidth=2.0, width=0.8)
        for r, c in zip(bars, counts):
            if c:
                ax.text(r.get_x() + r.get_width() / 2, c + max(counts) * 0.02,
                        str(c), ha="center", va="bottom", fontsize=10.5,
                        color="#333333")
        ax.set_xticks(range(len(BIN_NAMES)))
        ax.set_xticklabels(tick, fontsize=9)
        ax.set_ylim(0, max(counts) * 1.26)
        ax.set_title(cfg, fontsize=13.5, fontweight="bold", pad=12)
        ax.set_xlabel("% of the clone's cells called Reactive", fontsize=10)
        if j == 0:
            ax.set_ylabel("clonotypes (>=2 cells)", fontsize=11)
        n_sp = counts[3]
        n_de = counts[0] + counts[6]
        ax.text(0.5, 0.97, f"torn (40-60%): {n_sp} of {len(multi)}  ({n_sp/len(multi):.0%})"
                           f"\ndecisive (>=90% one way): {n_de} of {len(multi)}  "
                           f"({n_de/len(multi):.0%})",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
                color="#444444", linespacing=1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e9e9e9", linewidth=0.9)
        ax.set_axisbelow(True)

        ax = axes[1, j]
        acc_m, acc_v, ns = [], [], []
        for b in BIN_NAMES:
            sub = multi[multi["bin"] == b]
            ns.append(len(sub))
            acc_m.append((sub.y_true == sub.mean_fj).mean() if len(sub) else np.nan)
            acc_v.append((sub.y_true == sub.vote).mean() if len(sub) else np.nan)
        x = np.arange(len(BIN_NAMES))
        ax.plot(x, acc_m, "-o", color="#1865a0", linewidth=2.0, markersize=8,
                markeredgecolor="white", markeredgewidth=2.0,
                label="average, then cut  (shipped)")
        ax.plot(x, acc_v, "-s", color="#d4692c", linewidth=2.0, markersize=8,
                markeredgecolor="white", markeredgewidth=2.0,
                label="cut, then majority vote")
        ax.axhline(0.5, color="#c4c4c4", linewidth=1.2, linestyle=":")
        ax.text(len(BIN_NAMES) - 0.45, 0.515, "coin flip", fontsize=8.5,
                color="#999999", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels([f"n={n}" for n in ns], fontsize=8.5)
        ax.set_xlim(-0.5, len(BIN_NAMES) - 0.5)
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("same bands as above", fontsize=10)
        if j == 0:
            ax.set_ylabel("clonotypes called correctly", fontsize=11)
            ax.legend(frameon=False, fontsize=9.5, loc="lower left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e9e9e9", linewidth=0.9)
        ax.set_axisbelow(True)

    fig.suptitle("How divided is a clonotype, and does it matter?",
                 fontsize=15.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.932,
             "The model scores every cell on its own, so one clone's cells can land on "
             "both sides of the break. Singletons are excluded -- a clone of one cell is "
             "trivially 0% or 100%.",
             ha="center", fontsize=10, color="#555555")
    path = out / "clone_purity_routes.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vote-cut", type=float, default=0.5,
                    help="a clone is Reactive when MORE THAN this fraction of "
                         "its cells are called Reactive (default 0.5)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(HERE / "results" / "clone_vote"))
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_metrics, all_clones, all_purity = [], [], []

    for name, path in CONFIGS:
        if not path.exists():
            raise SystemExit(f"{path} not found")
        oof = pd.read_csv(path)
        cl, cell_call, info = routes(oof, a.vote_cut)
        cl = purity(cl, cell_call, oof)

        m = score_routes(cl, cell_call, oof)
        m.insert(0, "config", name)
        all_metrics.append(m)

        c = cl.copy()
        c.insert(0, "config", name)
        all_clones.append(c)

        p = purity_table(cl)
        p.insert(0, "config", name)
        all_purity.append(p)

        flip = int((cl["mean_fj"] != cl["vote"]).sum())
        print(f"\n{'='*78}\n{name}   ({len(oof):,} cells, {len(cl)} clonotypes)")
        print(f"  FJ break on clone means {info['thr_mean']:.4f}   "
              f"on raw cell scores {info['thr_cell']:.4f}")
        print(f"  mean_fj vs vote disagree on {flip} / {len(cl)} clonotypes")
        show = ["route", "unit", "accuracy", "gmean", "sensitivity",
                "specificity", "f1", "mcc", "clono_auc"]
        print(m[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    met = pd.concat(all_metrics, ignore_index=True)
    clones = pd.concat(all_clones, ignore_index=True)
    pur = pd.concat(all_purity, ignore_index=True)
    met.to_csv(out / "route_metrics.csv", index=False)
    clones.to_csv(out / "clone_calls.csv", index=False)
    pur.to_csv(out / "purity_table.csv", index=False)

    # ---- the purity question, reported on the shipped configuration --------
    print(f"\n{'='*78}\nHOW DIVIDED ARE THE CLONES?  "
          f"fraction of each clone's cells that cell_fj called Reactive")
    cols = ["config", "group", "n_clones"] + BIN_NAMES + ["pct_split", "pct_decisive"]
    print(pur[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # The split clones, named, for the shipped model.
    en11 = clones[clones.config == "EN 11-gene"]
    sp = en11[(en11["bin"] == "40-60% split")].sort_values("n_cells", ascending=False)
    print(f"\nEN 11-gene: the {len(sp)} clonotypes sitting between 40% and 60% "
          f"(every one of them has >1 cell by definition):")
    if len(sp):
        print(sp[["clonotype_id", "pat", "n_cells", "y_true", "vote_frac",
                  "mean_score", "mean_fj", "vote"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Does being split predict being wrong?
    print("\nEN 11-gene: accuracy of mean_fj by how divided the clone is")
    multi = en11[~en11.singleton]
    for b in BIN_NAMES:
        s = multi[multi["bin"] == b]
        if len(s):
            print(f"  {b:16s} n={len(s):3d}  mean_fj correct "
                  f"{(s.y_true == s.mean_fj).mean():.3f}   vote correct "
                  f"{(s.y_true == s.vote).mean():.3f}")

    # ---- is the vote actually different, or is this noise? -----------------
    print(f"\n{'='*78}\nPaired bootstrap, vote minus average-then-cut "
          f"({a.n_boot} draws, clonotypes resampled, both rules refit inside\n"
          f"every draw).  A negative number means the vote is the worse rule.")
    bs_rows = []
    for name, path in CONFIGS:
        d = paired_bootstrap(pd.read_csv(path), a.vote_cut, a.n_boot)
        for metric in ("accuracy", "gmean", "mcc"):
            v = d[f"d_{metric}"].dropna()
            lo, hi = np.percentile(v, [2.5, 97.5])
            res = lo > 0 or hi < 0
            bs_rows.append({"config": name, "metric": metric,
                            "mean_diff": v.mean(), "lo": lo, "hi": hi,
                            "resolved": res})
            print(f"  {name:12s} {metric:9s} {v.mean():+.4f}  "
                  f"CI [{lo:+.4f}, {hi:+.4f}]{'  RESOLVED' if res else ''}")
    pd.DataFrame(bs_rows).to_csv(out / "vote_vs_mean_bootstrap.csv", index=False)

    fig_path = plot_purity(clones, out)

    print(f"\nwrote {out / 'route_metrics.csv'}")
    print(f"      {out / 'vote_vs_mean_bootstrap.csv'}")
    print(f"      {fig_path}")
    print(f"      {out / 'purity_table.csv'}")
    print(f"      {out / 'clone_calls.csv'}")


if __name__ == "__main__":
    main()
