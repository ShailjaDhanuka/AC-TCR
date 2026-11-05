#!/usr/bin/env python
"""
plotting_results.py -- step 5: composition and activation figures.

Takes the classification output and produces the two figure families:

  composition  CD8 as a share of immune and of all cells, per sample, against
               the reactive fraction -- per dataset and as overlays, with and
               without normalisation, under each dataset's own Fisher-Jenks
               threshold and under one shared threshold.

  activation   what the Reactive cells actually look like: gene dot plots,
               reactive-vs-bystander violins overall and by tissue, UCell
               activation distributions, quartile and dose-response views,
               per-unit KDEs and ridgelines, and the Wasserstein / median
               shift heatmaps and trends.

Both figure sets are unchanged from the previous pipeline; only where their
input comes from has changed.

The assembly step
-----------------
The plotting modules expect one table per dataset,
`<dataset>_cd8_scored_activation.csv`, holding the call, the score and the
UCell activation score side by side. This script builds it by joining:

    classification/<ds>/<ds>_cell_calls.csv      P_TR + reactivity_call
  + <activation-dir>/<ds>_cd8_ucell_activation.csv   ActivationScore_UCell

The UCell activation score is a signature score over the activation genes.
It does not involve the classifier at all, so it is computed once and reused
rather than recomputed per model. A dataset with no UCell file still gets its
composition figures; only its activation figures are skipped, and the script
says so rather than failing silently.

Usage
-----
  python plotting_results.py --classification-dir results/classification \\
                             --activation-dir results/activation_ucell \\
                             --final-dir final_dataset \\
                             --output-dir figures

  python plotting_results.py ... --skip-activation
  python plotting_results.py ... --datasets breast_wu hcc_sharma
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# Composition needs the whole-tissue .h5ad to count non-CD8 cells, so the
# pan-cancer set (CD8-only delivery) appears in activation but not composition.
COMPOSITION_DATASETS = ["colorectal_pelka", "breast_wu", "breast_bassez",
                        "kidney_krishna", "hcc_sharma"]
ACTIVATION_DATASETS = ["pancancer_zheng"] + COMPOSITION_DATASETS

NEEDED = ["cell_id", "patient", "P_TR", "reactivity_call", "Dataset", "Sample",
          "Sample_original", "Tissue", "Treatment"]


def assemble(ds: str, class_dir: Path, act_dir: Path, out_dir: Path) -> Path | None:
    """Join calls to UCell scores and write what the plotting modules read."""
    calls_path = class_dir / ds / f"{ds}_cell_calls.csv"
    if not calls_path.exists():
        print(f"  {ds:<20} SKIP -- no {calls_path.name}; run "
              f"inference_classification.py first")
        return None
    calls = pd.read_csv(calls_path, low_memory=False)

    missing = [c for c in NEEDED if c not in calls.columns]
    if missing:
        print(f"  {ds:<20} SKIP -- cell calls lack {missing}. scoring.py carries "
              f"these through when the .h5ad has them.")
        return None

    ucell_path = act_dir / f"{ds}_cd8_ucell_activation.csv"
    if not ucell_path.exists():
        ucell_path = act_dir / ds / f"{ds}_cd8_ucell_activation.csv"
    if not ucell_path.exists():
        print(f"  {ds:<20} no UCell activation score -- composition only")
        return None

    ucell = pd.read_csv(ucell_path)
    merged = calls.merge(ucell, on="cell_id", how="left")
    n_missing = int(merged["ActivationScore_UCell"].isna().sum())
    if n_missing:
        print(f"  {ds:<20} WARNING: {n_missing:,} of {len(merged):,} cells have no "
              f"UCell score and will drop out of the activation figures")

    dest = out_dir / ds
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{ds}_cd8_scored_activation.csv"
    merged.to_csv(path, index=False)
    print(f"  {ds:<20} {len(merged):>8,} cells  "
          f"{(merged.reactivity_call == 'Reactive').mean():.1%} Reactive  -> {path.name}")
    return path


def run_module(module, argv, title):
    """Call a plotting module's main() with a constructed argv."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    saved = sys.argv
    try:
        sys.argv = [module.__name__] + argv
        module.main()
    finally:
        sys.argv = saved


def main():
    ap = argparse.ArgumentParser(
        description="Composition and activation figures from classified cells.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--classification-dir", default=str(HERE / "results" / "classification"))
    ap.add_argument("--activation-dir", default=str(HERE / "results" / "activation_ucell"),
                    help="directory of <dataset>_cd8_ucell_activation.csv files")
    ap.add_argument("--final-dir", default=str(HERE / "final_dataset"))
    ap.add_argument("--output-dir", default=str(HERE / "figures"))
    ap.add_argument("--assembled-dir", default=None,
                    help="where the joined tables go (default: <output-dir>/scored)")
    ap.add_argument("--datasets", nargs="+", default=ACTIVATION_DATASETS)
    ap.add_argument("--skip-composition", action="store_true")
    ap.add_argument("--skip-activation", action="store_true")
    args = ap.parse_args()

    out = Path(args.output_dir)
    assembled = Path(args.assembled_dir) if args.assembled_dir else out / "scored"
    assembled.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 78}\nASSEMBLING INPUT TABLES\n{'=' * 78}")
    ready = []
    for ds in args.datasets:
        if assemble(ds, Path(args.classification_dir), Path(args.activation_dir), assembled):
            ready.append(ds)
    if not ready:
        sys.exit("\nNothing to plot: no dataset produced a joined table.")

    # Imported here so --help works without matplotlib or h5py present.
    from actcr import plots_activation, plots_composition

    if not args.skip_composition:
        comp = [d for d in COMPOSITION_DATASETS if d in ready]
        if comp:
            run_module(plots_composition,
                       ["--final-dir", args.final_dir,
                        "--results-dir", str(assembled),
                        "--output-dir", str(out / "composition")],
                       f"COMPOSITION -- {len(comp)} datasets")
        else:
            print("\nNo dataset has composition input; skipping composition.")

    if not args.skip_activation:
        act = [d for d in ACTIVATION_DATASETS if d in ready]
        if act:
            run_module(plots_activation,
                       ["--datasets", *act,
                        "--final-dir", args.final_dir,
                        "--results-dir", str(assembled),
                        "--output-dir", str(out / "activation")],
                       f"ACTIVATION -- {len(act)} datasets")
        else:
            print("\nNo dataset has a UCell score; skipping activation.")

    print(f"\n{'=' * 78}\nwrote {out}")


if __name__ == "__main__":
    main()
