#!/usr/bin/env python
"""
inference_classification.py -- step 3: P_TR in, Reactive / Bystander out.

The rule, with TCR data
-----------------------
  1. Each clonotype is summarised by the MEAN OF ITS TOP QUARTILE of cells by
     score, rounded up, never fewer than one cell. A singleton clonotype is
     scored on its single cell.
  2. A Fisher-Jenks 2-class natural break is fitted to those clonotype scores.
  3. Clonotypes at or above the break are Reactive, and the call is broadcast
     back to every cell of the clonotype.

Reactivity belongs to the TCR, so every cell of a clonotype must get the same
call; the top quartile is used rather than the mean because a reactive clone
is roughly half quiet cells while a bystander clone is almost entirely quiet,
so averaging everything dilutes one class and not the other. See
actcr/thresholds.py for the numbers behind that.

On the training dataset (--known-label-col)
-------------------------------------------
PDAC is the set the model was fitted on, so predicting its 118 labelled
clonotypes would be in-sample. With --known-label-col the labelled
clonotypes are held out of the Fisher-Jenks fit and keep their TRUE call;
the break is fitted on the remaining, never-seen clonotypes alone and
applied only to them. The output carries `call_source`, "true label" or
"predicted", so every downstream table can say which cells are which.

Without TCR data (--no-tcr)
---------------------------
There is no clonotype to aggregate over, so the Fisher-Jenks break is taken on
the CELL scores directly and each cell is called on its own. The scores
themselves are unchanged: the 11-gene model has no clonal feature, so this
flag affects only how scores become calls.

Usage
-----
  # clonotype route (TCR available)
  python inference_classification.py \\
      --scores results/scoring/pancancer_zheng/pancancer_zheng_cell_scores.csv \\
      --output-dir results/classification/pancancer_zheng

  # no TCR
  python inference_classification.py \\
      --scores results/scoring/breast_wu/breast_wu_cell_scores.csv \\
      --output-dir results/classification/breast_wu --no-tcr

  # with ground truth, to get metrics as well
  python inference_classification.py --scores ... --label-col "Reactivity (n=118)"

Output
------
  <name>_cell_calls.csv          every cell: P_TR, clonotype score, call
                                 (+ call_source with --known-label-col)
  <name>_clonotype_calls.csv     every clonotype (clonotype route only)
  <name>_per_patient.csv         reactive fraction per patient
  <name>_classification_summary.json
  <name>_metrics.csv             only when --label-col is given
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from actcr import (CLONOTYPE_COL, SOURCE_COL, SOURCE_SINGLETON, SOURCE_TCR,
                   TOP_FRACTION, UNIT_COL, classify_with_clonotypes,
                   classify_without_clonotypes, clonotype_scores,
                   counts_and_rates, fj_break_raw, per_group_table,
                   ranking_metrics)
from actcr.thresholds import BYSTANDER, REACTIVE


def _truth(series: pd.Series) -> pd.Series:
    """TR/NTR (or 1/0) to an integer label; anything else is unlabelled."""
    s = series.astype(str).str.strip().str.upper()
    return pd.Series(np.where(s.isin(["TR", "1", "TRUE", "REACTIVE"]), 1,
                     np.where(s.isin(["NTR", "0", "FALSE", "BYSTANDER"]), 0, -1)),
                     index=series.index)


def _classify_holding_out_labels(cells: pd.DataFrame, args, extra):
    """Labelled clonotypes keep their true call; the break comes from the rest.

    Returns the same (cells_with_calls, clonotypes, threshold) triple as
    classify_with_clonotypes, with a `call_source` column added to both.
    """
    if args.known_label_col not in cells.columns:
        sys.exit(f"--known-label-col '{args.known_label_col}' is not a column "
                 f"of the scores file; found {list(cells.columns)}")
    ct_col = args.clonotype_col
    truth = _truth(cells[args.known_label_col])
    labelled = cells[(truth >= 0) & cells[ct_col].notna()]
    known = (labelled.assign(_y=truth.loc[labelled.index])
             .groupby(ct_col, observed=True)._y.agg(lambda v: int(v.iloc[0])))
    if known.empty:
        sys.exit(f"no cell has a TR/NTR value in '{args.known_label_col}'")
    is_known = cells[ct_col].isin(set(known.index))

    unseen = cells[~is_known]
    n_unseen_ct = int(unseen[ct_col].nunique())
    print(f"Holding out {len(known):,} labelled clonotypes "
          f"({int(is_known.sum()):,} cells): they keep their true call.\n"
          f"The break is fitted on the {n_unseen_ct:,} unlabelled clonotypes "
          f"({len(unseen):,} cells) and applied only to them.")

    called_u, clono_u, threshold = classify_with_clonotypes(
        unseen, score_col=args.score_col, clonotype_col=ct_col,
        fraction=args.top_fraction, extra=extra)
    clono_u["call_source"] = "predicted"

    # the held-out clonotypes: same top-fraction score, call taken from truth.
    # every labelled cell has a TCR by construction, so these are all real
    # clonotypes and the unit is just the clonotype id.
    clono_k = clonotype_scores(labelled, score_col=args.score_col,
                               clonotype_col=ct_col,
                               fraction=args.top_fraction, extra=extra)
    clono_k["call"] = clono_k[ct_col].map(known).map({1: REACTIVE,
                                                      0: BYSTANDER})
    clono_k[UNIT_COL] = clono_k[ct_col]
    clono_k[SOURCE_COL] = SOURCE_TCR
    clono_k["call_source"] = "true label"
    clono = pd.concat([clono_k, clono_u], ignore_index=True)

    # the unseen rows carry the classifier's own per-cell columns, which
    # already handle the TCR-less cells as one-cell clonotypes; the known
    # rows are filled from the true-label table
    carried = [UNIT_COL, SOURCE_COL, "clonotype_score", "reactivity_call"]
    out = cells.copy()
    for col in carried:
        # object dtype, or the float NaN column refuses the string columns
        out[col] = pd.Series(np.nan, index=out.index, dtype=object)
    out.loc[called_u.index, carried] = called_u[carried]
    kmap = clono_k.set_index(ct_col)
    out.loc[is_known, UNIT_COL] = out.loc[is_known, ct_col]
    out.loc[is_known, SOURCE_COL] = SOURCE_TCR
    out.loc[is_known, "clonotype_score"] = out.loc[is_known, ct_col].map(
        kmap["clonotype_score"])
    out.loc[is_known, "reactivity_call"] = out.loc[is_known, ct_col].map(
        kmap["call"])
    out["call_source"] = np.where(
        is_known, "true label",
        np.where(out[SOURCE_COL] == SOURCE_SINGLETON,
                 "predicted (no TCR, singleton)", "predicted"))
    out["clonotype_score"] = pd.to_numeric(out["clonotype_score"])
    if out["reactivity_call"].isna().any():
        raise AssertionError(
            f"{int(out['reactivity_call'].isna().sum())} cells came out of the "
            f"held-out route with no call; every cell must be called.")
    kr = int((clono_k["call"] == REACTIVE).sum())
    ur = int((clono_u["call"] == REACTIVE).sum())
    print(f"  true labels: {kr:,} Reactive of {len(clono_k):,} clonotypes\n"
          f"  predicted:   {ur:,} Reactive of {len(clono_u):,} clonotypes")
    return out, clono, threshold


def main():
    ap = argparse.ArgumentParser(
        description="Classify scored cells as Reactive or Bystander.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--scores", required=True,
                    help="cell scores CSV from scoring.py")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--no-tcr", action="store_true",
                    help="no clonotype data: take the Fisher-Jenks break on the "
                         "cell scores instead of aggregating by clonotype")
    ap.add_argument("--top-fraction", type=float, default=TOP_FRACTION,
                    help="fraction of each clonotype's cells to average")
    ap.add_argument("--clonotype-col", default=CLONOTYPE_COL)
    ap.add_argument("--patient-col", default="patient")
    ap.add_argument("--score-col", default="P_TR")
    ap.add_argument("--label-col", default=None,
                    help="ground-truth column (TR/NTR), if the data has one; "
                         "adds a metrics table")
    ap.add_argument("--known-label-col", default=None,
                    help="ground-truth column (TR/NTR) whose labelled "
                         "CLONOTYPES are held out of the Fisher-Jenks fit and "
                         "keep their true call; the break is fitted on the "
                         "unlabelled clonotypes alone. For the training "
                         "dataset, where predicting the labelled clonotypes "
                         "would be in-sample. Clonotype route only.")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if not 0 < args.top_fraction <= 1:
        sys.exit(f"--top-fraction must be in (0, 1], got {args.top_fraction}")

    scores_path = Path(args.scores)
    if not scores_path.exists():
        sys.exit(f"scores file not found: {scores_path}\nRun scoring.py first.")
    cells = pd.read_csv(scores_path)
    if args.score_col not in cells.columns:
        sys.exit(f"'{args.score_col}' is not a column of {scores_path.name}; "
                 f"found {list(cells.columns)}")

    name = args.name or scores_path.stem.replace("_cell_scores", "")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    has_ct = (args.clonotype_col in cells.columns
              and cells[args.clonotype_col].notna().any())
    if not args.no_tcr and not has_ct:
        sys.exit(
            f"{scores_path.name} has no usable '{args.clonotype_col}' column, so the "
            f"clonotype route cannot run. Pass --no-tcr to classify on cell scores.")
    if args.no_tcr and has_ct:
        print(f"NOTE: --no-tcr given although '{args.clonotype_col}' is present. "
              f"Classifying on cell scores and ignoring the clonotype data.")

    print(f"\n{'=' * 78}\n{name}: {len(cells):,} cells")

    clono = None
    if args.no_tcr:
        print(f"Route: NO TCR -- Fisher-Jenks on cell scores")
        called, threshold = classify_without_clonotypes(cells, args.score_col)
        unit = "cell"
    else:
        pct = int(round(args.top_fraction * 100))
        print(f"Route: clonotype -- top {pct}% of each clone, then Fisher-Jenks")
        extra = {args.patient_col: args.patient_col} if args.patient_col in cells.columns else None
        if args.known_label_col:
            called, clono, threshold = _classify_holding_out_labels(
                cells, args, extra)
        else:
            called, clono, threshold = classify_with_clonotypes(
                cells, score_col=args.score_col, clonotype_col=args.clonotype_col,
                fraction=args.top_fraction, extra=extra)
        unit = "clonotype"

    n_react = int((called["reactivity_call"] == "Reactive").sum())
    n_byst = int((called["reactivity_call"] == "Bystander").sum())
    n_called = n_react + n_byst
    print(f"\nFisher-Jenks threshold ({unit} level): {threshold:.4f}")
    print(f"  (jenkspy's own break value, the max of the lower class, is "
          f"{fj_break_raw(clono['clonotype_score'] if clono is not None else cells[args.score_col]):.4f}; "
          f"this package classifies with >= the min of the UPPER class so the "
          f"split matches the Jenks optimum exactly)")
    print(f"Cells: {n_react:,} Reactive ({n_react / max(n_called, 1):.1%}), "
          f"{n_byst:,} Bystander")
    if clono is not None:
        cr = int((clono["call"] == "Reactive").sum())
        print(f"Clonotypes: {cr:,} Reactive of {len(clono):,} ({cr / len(clono):.1%})")

    called.to_csv(out_dir / f"{name}_cell_calls.csv", index=False)
    if clono is not None:
        clono.to_csv(out_dir / f"{name}_clonotype_calls.csv", index=False)

    per_patient = None
    if args.patient_col in called.columns:
        per_patient = (called.dropna(subset=["reactivity_call"])
                       .groupby(args.patient_col, observed=True)["reactivity_call"]
                       .agg(n_cells="size",
                            reactive_fraction=lambda s: (s == "Reactive").mean())
                       .reset_index())
        per_patient.to_csv(out_dir / f"{name}_per_patient.csv", index=False)
        print(f"\nPer-patient reactive fraction "
              f"({len(per_patient)} patients, median "
              f"{per_patient.reactive_fraction.median():.3f}):")
        print(per_patient.round(3).to_string(index=False))

    summary = {
        "dataset": name, "route": "no_tcr" if args.no_tcr else "clonotype",
        "top_fraction": None if args.no_tcr else args.top_fraction,
        "threshold": float(threshold), "threshold_unit": unit,
        "n_cells": int(len(cells)), "n_cells_called": n_called,
        "n_cells_reactive": n_react,
        "cell_reactive_fraction": n_react / max(n_called, 1),
        "n_clonotypes": int(len(clono)) if clono is not None else 0,
        "n_clonotypes_reactive": int((clono["call"] == "Reactive").sum()) if clono is not None else 0,
    }

    # ---- metrics, when the data carries ground truth ---------------------
    if args.label_col:
        if args.label_col not in cells.columns:
            sys.exit(f"--label-col '{args.label_col}' is not in {scores_path.name}")
        called["y_true"] = _truth(called[args.label_col])
        lab = called[called.y_true >= 0]
        if lab.empty:
            sys.exit(f"no cell has a TR/NTR value in '{args.label_col}'")
        rows = []
        cell_pred = (lab["reactivity_call"] == "Reactive").astype(int)
        m = counts_and_rates(lab.y_true, cell_pred)
        m.update(ranking_metrics(lab.y_true, lab[args.score_col]))
        rows.append({"unit": "cell", **m})
        if clono is not None:
            ct = (lab.groupby(args.clonotype_col, observed=True)
                  .agg(y_true=("y_true", "first"),
                       call=("reactivity_call", "first"),
                       score=("clonotype_score", "first")).reset_index())
            mc = counts_and_rates(ct.y_true, (ct.call == "Reactive").astype(int))
            mc.update(ranking_metrics(ct.y_true, ct.score))
            rows.append({"unit": "clonotype", **mc})
            if args.patient_col in lab.columns:
                ct[args.patient_col] = (lab.groupby(args.clonotype_col, observed=True)
                                        [args.patient_col].first().values)
                ct["call_int"] = (ct.call == "Reactive").astype(int)
                per_group_table(ct, args.patient_col, "y_true", "score", "call_int") \
                    .to_csv(out_dir / f"{name}_per_patient_metrics.csv", index=False)
        mt = pd.DataFrame(rows)
        mt.to_csv(out_dir / f"{name}_metrics.csv", index=False)
        print(f"\nMetrics against '{args.label_col}':")
        print(mt[["unit", "n", "accuracy", "sensitivity", "specificity",
                  "gmean", "mcc", "auc"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        summary["metrics"] = {r["unit"]: {k: (None if pd.isna(v) else float(v))
                                          for k, v in r.items() if k != "unit"}
                              for r in rows}

    (out_dir / f"{name}_classification_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
