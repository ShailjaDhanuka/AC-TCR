"""
clone_vote_sweep.py

"What if a clone only needs 20% of its cells to look reactive?"

Sweeps the vote cut from 5% to 95% for EN 12-feature, EN 11-gene and RF
11-gene, on the same out-of-fold cell scores as clone_vote_labels.py. The
model is never refit; only the rule that turns cell calls into a clone call
changes.

One thing to be clear about before reading the numbers
------------------------------------------------------
Moving the cut CANNOT change the AUC. The vote route scores a clone by the
fraction of its cells called Reactive, and the cut only says where to split
that fraction -- AUC integrates over every possible split, so it is identical
at 20%, 50% and 80%. Lowering the cut buys sensitivity and pays for it in
specificity; it does not make the model better at telling clones apart. The
sweep is therefore an operating-point curve, not a performance comparison,
and the column that matters is whichever balance you want.

Usage:
  python clone_vote_sweep.py
  python clone_vote_sweep.py --focus 0.20 --n-boot 2000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bootstrap_ci as bci                       # noqa: E402
import clonotype_metrics as cm                   # noqa: E402
from clone_vote_labels import CONFIGS, clone_frame   # noqa: E402

RATE_KEYS = ("accuracy", "gmean", "sensitivity", "specificity", "f1", "mcc")


def prepare(oof):
    """Per-clone truth, size, mean score and vote fraction (the last computed
    once from the cell-level Fisher-Jenks break, since the break does not move
    when the vote cut does)."""
    cl = clone_frame(oof)
    thr_cell = cm.fj_threshold(oof["P_TR"].values)
    cell_call = (oof["P_TR"].values >= thr_cell).astype(int)
    votes = (pd.DataFrame({"clonotype_id": oof["clonotype_id"].values, "c": cell_call})
             .groupby("clonotype_id", observed=True)["c"].mean())
    cl["vote_frac"] = cl["clonotype_id"].map(votes).values
    thr_mean = cm.fj_threshold(cl["mean_score"].values)
    cl["mean_fj"] = (cl["mean_score"].values >= thr_mean).astype(int)
    return cl, oof, thr_cell, thr_mean


def sweep(cl, oof, cuts):
    y = cl["y_true"].values
    y_cell = oof["y_true"].values
    rows = []
    for c in cuts:
        call = (cl["vote_frac"].values > c).astype(int)
        m = cm.counts_and_rates(y, call)
        bc = pd.Series(call, index=cl["clonotype_id"]).reindex(oof["clonotype_id"]).values
        mc = cm.counts_and_rates(y_cell, bc.astype(int))
        rows.append({"cut": c, "n_called_TR": int(call.sum()),
                     **{k: m[k] for k in RATE_KEYS},
                     "cell_accuracy": mc["accuracy"], "cell_gmean": mc["gmean"]})
    return pd.DataFrame(rows)


def boot_focus(oof, cut, n_boot, seed=0):
    """Paired bootstrap at one cut against the shipped average-then-cut rule.
    Clonotypes are resampled and BOTH Fisher-Jenks breaks are refit inside
    every draw, so the interval carries the threshold's own instability."""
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
        sc = [by_clone[i] for i in pick]
        means = np.array([v.mean() for v in sc])
        t_mean = cm.fj_threshold(means)
        t_cell = cm.fj_threshold(np.concatenate(sc))
        a = cm.counts_and_rates(y, (means >= t_mean).astype(int))
        fr = np.array([(v >= t_cell).mean() for v in sc])
        b = cm.counts_and_rates(y, (fr > cut).astype(int))
        rows.append({f"d_{k}": b[k] - a[k] for k in ("accuracy", "gmean", "mcc",
                                                     "sensitivity", "specificity")})
    return pd.DataFrame(rows)


def plot_sweep(sw, focus, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = [c[0] for c in CONFIGS]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    col = {"sensitivity": "#d4692c", "specificity": "#1865a0",
           "accuracy": "#2f2f2f", "gmean": "#7b4ea8"}

    for j, cfg in enumerate(cfgs):
        ax = axes[j]
        s = sw[sw.config == cfg].sort_values("cut")
        for k, style in (("sensitivity", "-"), ("specificity", "-"),
                         ("accuracy", "-"), ("gmean", "--")):
            ax.plot(s["cut"], s[k], style, color=col[k], linewidth=2.0, label=k)
        for x, c in ((focus, "#d4692c"), (0.5, "#9a9a9a")):
            ax.axvline(x, color=c, linewidth=1.3,
                       linestyle="-" if x == focus else ":", alpha=0.55)
        ax.text(focus, 1.045, f"{focus:.0%}", color="#d4692c", fontsize=10,
                ha="center", fontweight="bold")
        ax.text(0.5, 1.045, "50%", color="#8a8a8a", fontsize=10, ha="center")
        ax.set_title(cfg, fontsize=13, fontweight="bold", pad=16)
        ax.set_xlabel("a clone is Reactive when more than this\n"
                      "fraction of its cells are", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.09)
        if j == 0:
            ax.set_ylabel("clonotype-level metric", fontsize=11)
            ax.legend(frameon=False, fontsize=9.5, loc="lower left", ncol=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color="#ececec", linewidth=0.9)
        ax.set_axisbelow(True)

    fig.suptitle("Lowering the vote cut trades specificity for sensitivity -- "
                 "and nothing else", fontsize=14.5, fontweight="bold", y=1.03)
    fig.text(0.5, 0.965, "AUC is identical at every cut on this axis: the cut moves "
             "the operating point, it does not change how well clones are ranked.",
             ha="center", fontsize=10, color="#555555")
    p = out / "vote_cut_sweep.png"
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--focus", type=float, default=0.20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(HERE / "results" / "clone_vote"))
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cuts = sorted(set(list(np.round(np.arange(0.05, 1.0, 0.05), 2)) + [a.focus]))

    all_sw, focus_rows = [], []
    for name, path in CONFIGS:
        oof = pd.read_csv(path)
        cl, oof, thr_cell, thr_mean = prepare(oof)
        y = cl["y_true"].values
        auc_vote = bci.fast_auc(y, cl["vote_frac"].values)
        auc_mean = bci.fast_auc(y, cl["mean_score"].values)
        base = cm.counts_and_rates(y, cl["mean_fj"].values)

        s = sweep(cl, oof, cuts)
        s.insert(0, "config", name)
        s["clono_auc"] = auc_vote
        all_sw.append(s)

        print(f"\n{'='*86}\n{name}   {len(cl)} clonotypes "
              f"({int(y.sum())} TR / {int((1-y).sum())} NTR), {len(oof):,} cells")
        print(f"  cell-level FJ break {thr_cell:.4f}   clone-mean FJ break {thr_mean:.4f}")
        print(f"  AUC   vote fraction {auc_vote:.4f}   clone mean {auc_mean:.4f}"
              f"   <- neither depends on the cut")
        print(f"  shipped rule (average, then cut): accuracy {base['accuracy']:.3f}  "
              f"gmean {base['gmean']:.3f}  sens {base['sensitivity']:.3f}  "
              f"spec {base['specificity']:.3f}  mcc {base['mcc']:.3f}")
        show = ["cut", "n_called_TR", "accuracy", "gmean", "sensitivity",
                "specificity", "f1", "mcc", "cell_accuracy"]
        print(s[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        f = s[np.isclose(s.cut, a.focus)].iloc[0]
        focus_rows.append({"config": name, **{k: f[k] for k in
                           ["n_called_TR"] + list(RATE_KEYS) + ["cell_accuracy"]}})

    sw = pd.concat(all_sw, ignore_index=True)
    sw.to_csv(out / "vote_cut_sweep.csv", index=False)
    pd.DataFrame(focus_rows).to_csv(out / f"vote_cut_{int(a.focus*100)}pct.csv", index=False)

    print(f"\n{'='*86}\nPaired bootstrap at a {a.focus:.0%} cut, minus the shipped "
          f"average-then-cut rule ({a.n_boot} draws,\nclonotypes resampled, both "
          f"breaks refit inside every draw):")
    rows = []
    for name, path in CONFIGS:
        d = boot_focus(pd.read_csv(path), a.focus, a.n_boot)
        for metric in ("accuracy", "gmean", "mcc", "sensitivity", "specificity"):
            v = d[f"d_{metric}"].dropna()
            lo, hi = np.percentile(v, [2.5, 97.5])
            res = lo > 0 or hi < 0
            rows.append({"config": name, "metric": metric, "mean_diff": v.mean(),
                         "lo": lo, "hi": hi, "resolved": res})
            print(f"  {name:12s} {metric:12s} {v.mean():+.4f}  "
                  f"CI [{lo:+.4f}, {hi:+.4f}]{'  RESOLVED' if res else ''}")
    pd.DataFrame(rows).to_csv(out / f"vote_{int(a.focus*100)}pct_bootstrap.csv", index=False)

    p = plot_sweep(sw, a.focus, out)
    print(f"\nwrote {out / 'vote_cut_sweep.csv'}\n      {p}")


if __name__ == "__main__":
    main()
