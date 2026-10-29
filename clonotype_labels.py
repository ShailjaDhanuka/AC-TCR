"""
clonotype_labels.py

ONE scoring, ONE threshold, for a dataset that has TCR.

Every cell is scored once by the production model. Cells are then grouped into
clones and each clone's score is the mean of its cells. A cell with no TCR is
its own clone of size 1, so its clone score is simply its own score -- it is
not dropped, and it is not labelled by a different rule. A single Fisher-Jenks
break is fitted across ALL clone scores, real clones and singletons together,
and every cell takes its clone's call.

That is the whole point of doing it this way: the alternative -- cutting real
clones one way and TCR-less cells another -- gives one dataset two thresholds
and makes its reactive fraction a mixture of two procedures.

Why clone-first at all
----------------------
On PDAC, labelling clone-first beat labelling cell-first by +0.104 cell AUC
(95% CI +0.057 to +0.153, paired bootstrap over clonotypes) for the elastic
net, and by a similar margin for every other learner. It was the only
comparison in that analysis whose interval excluded zero.

Of the external datasets only pancancer_zheng has TCR, so only it can be
labelled this way; the other five have no clonotypes and keep inference.py's
per-cell Fisher-Jenks. Note the consequence for cross-dataset work: Zheng's
reactive fraction is then produced by a different rule from the other five.
For a cross-tumour comparison use the cell-level fraction, preserved here in
the reactivity_call_celllevel column.

What this rewrites
------------------
With --write-back (the default) the dataset's own *_scored.csv is rewritten so
reactivity_call IS the clone-based call, and *_inference_summary.csv carries
the new threshold and per-patient fractions. That is what makes the activation
and composition plots -- which read those files -- show one consistent
classification. The previous per-cell call is kept alongside, never discarded.

Usage:
  python clonotype_labels.py                       # pancancer_zheng, writes back
  python clonotype_labels.py --no-write-back       # side files only
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jenkspy                                    # noqa: E402

CLONO_COL = "clonotype_id"
PATIENT_COL = "patient"


def fj_threshold(scores):
    """The single Fisher-Jenks break -- same convention as inference.fj_calls."""
    vals = np.asarray(scores, float)
    vals = vals[np.isfinite(vals)]
    if len(np.unique(vals)) < 2:
        return float(vals[0]) if len(vals) else 0.5
    return float(jenkspy.jenks_breaks(vals, n_classes=2)[1])


def label(scored, clono_map):
    """Returns (cells, clones, threshold). Every cell belongs to exactly one
    clone; a cell with no TCR is a clone of one."""
    cells = scored.copy()
    raw = cells["cell_id"].map(clono_map).replace("", np.nan)
    cells["has_tcr"] = raw.notna()

    # A TCR-less cell becomes its own clone. The "notcr:" prefix cannot collide
    # with a real clonotype label, and cell_id is unique, so each such cell is
    # a distinct clone of size 1 whose mean score is its own score.
    cells[CLONO_COL] = raw.where(raw.notna(), "notcr:" + cells["cell_id"].astype(str))

    # Grouped by (patient, clone): a clone lives inside one patient, and two
    # patients may reuse a clonotype label.
    key = [PATIENT_COL, CLONO_COL]
    clones = (cells.groupby(key, observed=True)
                   .agg(clone_P_TR=("P_TR", "mean"), n_cells=("P_TR", "size"),
                        has_tcr=("has_tcr", "first"))
                   .reset_index())

    thr = fj_threshold(clones["clone_P_TR"].values)
    frac = float((clones["clone_P_TR"] >= thr).mean())
    if frac in (0.0, 1.0):
        print(f"WARNING: clone-level FJ degenerate (threshold={thr:.4f} calls "
              f"{frac:.0%} of clones Reactive) -- falling back to fixed 0.5.")
        thr = 0.5
    clones["clone_call"] = np.where(clones["clone_P_TR"] >= thr, "Reactive", "Bystander")

    cells = cells.merge(clones[key + ["clone_P_TR", "n_cells", "clone_call"]],
                        on=key, how="left")
    return cells, clones, thr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pancancer_zheng")
    ap.add_argument("--arm", default="elasticnet_lr")
    ap.add_argument("--results-dir", default=str(HERE / "inference_results_11gene"))
    ap.add_argument("--clonotype-csv", default=None)
    ap.add_argument("--no-write-back", dest="write_back", action="store_false",
                    help="only write side files; leave *_scored.csv alone")
    a = ap.parse_args()

    ddir = Path(a.results_dir) / a.arm / a.dataset
    hits = sorted(ddir.glob("*_scored.csv"))
    if not hits:
        raise SystemExit(f"no *_scored.csv in {ddir} -- run inference first")
    scored_path = hits[0]

    cpath = Path(a.clonotype_csv) if a.clonotype_csv else (
        HERE / "final_dataset" / a.dataset / f"{a.dataset}_clonotypes.csv")
    if not cpath.exists():
        raise SystemExit(f"{cpath} not found -- {a.dataset} has no TCR, so clone-first "
                         f"labelling does not apply; its per-cell calls stand.")

    scored = pd.read_csv(scored_path)
    cl = pd.read_csv(cpath, dtype=str).fillna("")
    clono_map = dict(zip(cl["cell_id"], cl[CLONO_COL]))
    print(f"{scored_path.name}: {len(scored):,} scored cells")

    cells, clones, thr = label(scored, clono_map)

    real = clones["has_tcr"]
    n_tcr = int(cells["has_tcr"].sum())
    print(f"clones: {len(clones):,} total "
          f"= {int(real.sum()):,} real + {int((~real).sum()):,} singleton (no TCR)")
    print(f"cells with TCR: {n_tcr:,} / {len(cells):,} ({n_tcr/len(cells):.1%})")
    print(f"\nSINGLE Fisher-Jenks threshold over all {len(clones):,} clones: {thr:.4f}")

    # Keep the per-cell call for the cross-dataset comparison, which must use
    # one rule for all six datasets and so cannot use this one.
    cells = cells.rename(columns={"reactivity_call": "reactivity_call_celllevel"})
    cells["reactivity_call"] = cells["clone_call"]

    cell_frac = float((cells["reactivity_call_celllevel"] == "Reactive").mean())
    clone_frac = float((cells["reactivity_call"] == "Reactive").mean())
    agree = float((cells["reactivity_call"] == cells["reactivity_call_celllevel"]).mean())
    print(f"reactive fraction: {cell_frac:.1%} per-cell -> {clone_frac:.1%} clone-first "
          f"(agree on {agree:.1%} of cells)")

    stem = scored_path.name.replace("_scored.csv", "")
    clones.to_csv(ddir / f"{stem}_clonotype_calls.csv", index=False)

    per_pat = (cells.groupby(PATIENT_COL, observed=True)
                    .agg(n_cells=("cell_id", "size"),
                         cell_frac=("reactivity_call_celllevel",
                                    lambda s: (s == "Reactive").mean()),
                         clone_frac=("reactivity_call", lambda s: (s == "Reactive").mean()))
                    .reset_index())
    per_pat["delta"] = per_pat.clone_frac - per_pat.cell_frac
    per_pat.to_csv(ddir / f"{stem}_clonotype_per_patient.csv", index=False)

    if a.write_back:
        bak = ddir / f"{stem}_scored_celllevel.csv"
        if not bak.exists():
            shutil.copy2(scored_path, bak)      # keep the pre-relabel file once
        cells.drop(columns=["clone_call"]).to_csv(scored_path, index=False)

        spath = ddir / f"{stem}_inference_summary.csv"
        if spath.exists():
            summ = pd.read_csv(spath)
            summ["fj_threshold"] = thr
            summ["labelling"] = "clone_first_single_threshold"
            m = dict(zip(per_pat[PATIENT_COL], per_pat["clone_frac"]))
            pcol = "Patient" if "Patient" in summ.columns else PATIENT_COL
            summ["reactive_fraction"] = summ[pcol].map(m).fillna(summ["reactive_fraction"])
            summ.to_csv(spath, index=False)
        print(f"\nrewrote {scored_path.name} (reactivity_call is now clone-first)")
        print(f"        {spath.name}")
        print(f"backup  {bak.name}")
    print(f"wrote   {stem}_clonotype_calls.csv, {stem}_clonotype_per_patient.csv")


if __name__ == "__main__":
    main()
