#!/usr/bin/env python
"""
scoring.py -- step 2 of the pipeline: model in, P_TR per cell out.

This script only SCORES. It never decides who is reactive: that is
inference_classification.py's job, and keeping them apart means you can
re-classify under a different rule without paying to re-score a 844 MB file.

Usage
-----
  # a dataset with no TCR data
  python scoring.py --input final_dataset/breast_wu/breast_wu_allcells_final.h5ad \\
                    --output-dir results/scoring/breast_wu \\
                    --patient-col Patient

  # a dataset whose clonotypes live in a side-car CSV
  python scoring.py --input final_dataset/pancancer_zheng/pancancer_zheng_allcells_final.h5ad \\
                    --clonotype-csv final_dataset/pancancer_zheng/pancancer_zheng_clonotypes.csv \\
                    --output-dir results/scoring/pancancer_zheng \\
                    --patient-col Patient

  # several at once
  python scoring.py --input a.h5ad b.h5ad --output-dir results/scoring

Input requirements
------------------
  .X            log-normalised expression (normalize_total + log1p)
  .var_names    all 11 panel genes present
  .obs          a patient column; a CD8 subset column unless --no-subset;
                optionally `clonotype_id`, the RAW per-cell clonotype
                assignment (e.g. "clonotype3", NaN where no TCR was
                recovered) -- NOT a clone size.

Output
------
  <output-dir>/<name>_cell_scores.csv   cell_id, P_TR, patient, clonotype_id
                                        (when present) and any carried
                                        metadata columns
  <output-dir>/<name>_scoring_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from actcr import (CLONOTYPE_COL, InputError, attach_clonotypes,
                   describe_bundle, load_cells, score_cells)
from actcr.panel import SUBSET_COL, SUBSET_VALUE

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models" / "random_forest_11gene.joblib"

# Carried into the scores CSV when present, so the plotting scripts have what
# they need without re-opening the .h5ad.
CARRY = ["Dataset", "Sample", "Sample_original", "Tissue", "Treatment",
         "Cell_subtype", "celltype", "Reactivity (n=118)"]


def score_one(path: Path, args) -> dict:
    print(f"\n{'=' * 78}\n{path.name}")
    adata, _ = load_cells(path,
                          subset_col=None if args.no_subset else args.subset_col,
                          subset_value=args.subset_value)
    if adata.n_obs == 0:
        raise InputError(f"{path.name}: no cells selected. Check --subset-col / "
                         f"--subset-value, or pass --no-subset.")
    if args.clonotype_csv:
        adata = attach_clonotypes(adata, args.clonotype_csv)

    p_tr, bundle = score_cells(adata, args.model_path)

    out = pd.DataFrame({"cell_id": adata.obs_names, "P_TR": p_tr.values})
    if args.patient_col in adata.obs.columns:
        out["patient"] = adata.obs[args.patient_col].astype(str).values
    else:
        print(f"NOTE: no '{args.patient_col}' column; per-patient summaries will "
              f"be unavailable downstream.")
        out["patient"] = "all"
    if CLONOTYPE_COL in adata.obs.columns:
        out[CLONOTYPE_COL] = adata.obs[CLONOTYPE_COL].values
    for col in CARRY:
        if col in adata.obs.columns:
            out[col] = adata.obs[col].astype(str).values

    name = args.name or path.stem.replace("_allcells_final", "").replace("_final", "")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}_cell_scores.csv"
    out.to_csv(csv_path, index=False)

    has_tcr = CLONOTYPE_COL in out.columns and out[CLONOTYPE_COL].notna().any()
    summary = {
        "dataset": name,
        "input": str(path),
        "n_cells": int(len(out)),
        "n_patients": int(out["patient"].nunique()),
        "has_clonotypes": bool(has_tcr),
        "n_clonotypes": int(out[CLONOTYPE_COL].nunique()) if has_tcr else 0,
        "n_cells_with_clonotype": int(out[CLONOTYPE_COL].notna().sum()) if has_tcr else 0,
        "model": str(args.model_path),
        "model_description": describe_bundle(bundle),
        "P_TR_mean": float(out.P_TR.mean()),
        "P_TR_min": float(out.P_TR.min()),
        "P_TR_max": float(out.P_TR.max()),
        "scores_csv": str(csv_path),
    }
    (out_dir / f"{name}_scoring_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}")
    if has_tcr:
        print(f"  {summary['n_clonotypes']:,} clonotypes over "
              f"{summary['n_cells_with_clonotype']:,} cells -- "
              f"inference_classification.py can use the clonotype route")
    else:
        print(f"  no clonotype data -- classify with --no-tcr")
    return summary


def main():
    ap = argparse.ArgumentParser(
        description="Score cells with the 11-gene random forest. .X must be "
                    "LOG-NORMALISED (normalize_total + log1p) -- the scale the "
                    "model was fitted on.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+",
                    help=".h5ad file(s) to score. .X must be log-normalised "
                         "(%s), with all 11 panel genes in .var_names" % "normalize_total + log1p")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL))
    ap.add_argument("--patient-col", default="Patient")
    ap.add_argument("--clonotype-csv", default=None,
                    help="side-car table of cell_id,clonotype_id for data whose "
                         "TCR calls are not in the .h5ad. Only valid with a "
                         "single --input.")
    ap.add_argument("--subset-col", default=SUBSET_COL)
    ap.add_argument("--subset-value", default=SUBSET_VALUE)
    ap.add_argument("--no-subset", action="store_true",
                    help="input is already CD8-only")
    ap.add_argument("--name", default=None,
                    help="output basename (default: derived from the filename)")
    args = ap.parse_args()

    if args.clonotype_csv and len(args.input) > 1:
        sys.exit("--clonotype-csv applies to one dataset; pass a single --input.")

    summaries, failed = [], []
    for raw in args.input:
        try:
            summaries.append(score_one(Path(raw), args))
        except InputError as e:
            print(f"\nINPUT ERROR ({raw}):\n  {e}", file=sys.stderr)
            failed.append(raw)

    print(f"\n{'=' * 78}\nScored {len(summaries)} of {len(args.input)} input(s)")
    for s in summaries:
        print(f"  {s['dataset']:<22} {s['n_cells']:>8,} cells  "
              f"P_TR mean {s['P_TR_mean']:.4f}  "
              f"{'clonotypes: ' + format(s['n_clonotypes'], ',') if s['has_clonotypes'] else 'no TCR'}")
    if failed:
        # A non-zero exit so a runner script cannot mistake total failure for
        # success -- the old run_external_inference.py exited 0 either way.
        print(f"\nFAILED: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
