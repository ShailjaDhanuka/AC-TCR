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

from actcr import config

HERE = Path(__file__).resolve().parent

# Composition needs the whole-tissue .h5ad to count non-CD8 cells, so the
# pan-cancer set (CD8-only delivery) appears in activation but not composition.
# Which cohorts exist, and which figures each can support, live in
# actcr/config.py (the `composition` and `activation` flags). Override with
# --config. The published defaults are unchanged.


def final_h5ad(final_dir, ds):
    """The dataset's .h5ad, whichever delivery it came in."""
    from pathlib import Path as _P
    for stem in (f"{ds}_allcells_final.h5ad", f"{ds}_cd8_final.h5ad"):
        p = _P(final_dir) / ds / stem
        if p.exists():
            return p
    return _P(final_dir) / ds / f"{ds}_allcells_final.h5ad"

NEEDED = ["cell_id", "patient", "P_TR", "reactivity_call", "Dataset", "Sample",
          "Sample_original", "Tissue", "Treatment"]

# The seven published cohorts above have a fixed routing, and it stays fixed:
# pan-cancer has an all-cells file WITH a Celltype column but is still excluded
# from composition on purpose (it is a CD8-only delivery, so its CD8/immune
# ratio is meaningless). Deciding routing by inspecting the file would wrongly
# pull it into the composition overlays. So a dataset in that set keeps its
# listed routing, and only a dataset OUTSIDE it -- examples/, or a new cohort
# you add -- is routed by what its files can actually support. Before this,
# such a dataset was scored, classified and UCell'd and then silently produced
# no figures at all.
def has_composition_input(final_dir, ds, celltype_col="Celltype") -> bool:
    """Whole-tissue cells: an all-cells .h5ad with more than one cell type."""
    import h5py
    p = Path(final_dir) / ds / f"{ds}_allcells_final.h5ad"
    if not p.exists():
        return False
    try:
        with h5py.File(p, "r") as f:
            g = f["obs"].get(celltype_col)
            if g is None:
                return False
            cats = g["categories"] if hasattr(g, "keys") and "categories" in g else g
            return len(cats) > 1
    except Exception:
        return False


def has_activation_input(act_dir, ds) -> bool:
    return (Path(act_dir) / f"{ds}_cd8_ucell_activation.csv").exists()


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
        print(f"  {ds:<20} no UCell activation score -- composition only "
              f"(pass --compute-ucell to generate it)")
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
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="dataset keys. Default: every config dataset "
                         "flagged for activation.")
    config.add_arg(ap)
    ap.add_argument("--skip-composition", action="store_true")
    ap.add_argument("--skip-activation", action="store_true")
    ap.add_argument("--compute-ucell", action="store_true",
                    help="compute any missing UCell activation score "
                         "first (needs R with UCell; see README)")
    ap.add_argument("--recompute-ucell", action="store_true",
                    help="with --compute-ucell, redo scores that exist")
    ap.add_argument("--rscript", default=None,
                    help="path to Rscript; found via $RSCRIPT, $R_HOME "
                         "or PATH when not given")
    ap.add_argument("--ucell-chunk", type=int, default=20000,
                    help="cells per UCell chunk; lower if memory is tight")
    ap.add_argument("--min-gene-background", type=int, default=None,
                    help="refuse to compute a UCell score when the file has "
                         "fewer than this many genes (default: UCell's maxRank, "
                         "1500). 0 disables the check. A small background "
                         "compresses the score distribution.")
    args = ap.parse_args()

    cfg = config.load(args.config)
    COMPOSITION_DATASETS = [d["key"] for d in config.datasets(cfg, need="composition")]
    ACTIVATION_DATASETS = [d["key"] for d in config.datasets(cfg, need="activation")]
    celltype_col = cfg["columns"]["celltype"]
    cfg_args = ["--config", args.config] if args.config else []
    if args.datasets is None:
        args.datasets = list(ACTIVATION_DATASETS)

    out = Path(args.output_dir)
    assembled = Path(args.assembled_dir) if args.assembled_dir else out / "scored"
    assembled.mkdir(parents=True, exist_ok=True)

    if args.compute_ucell:
        print(f"{'=' * 78}\nUCELL ACTIVATION SCORE\n{'=' * 78}")
        from actcr.activation import score_activation
        act_dir = Path(args.activation_dir)
        for ds in args.datasets:
            h5 = final_h5ad(args.final_dir, ds)
            if not h5.exists():
                print(f"  {ds:<20} SKIP -- no {h5.name}")
                continue
            print(f"\n{ds}")
            kw = {} if args.min_gene_background is None else                 {"min_background": args.min_gene_background}
            score_activation(h5,
                             act_dir / f"{ds}_cd8_ucell_activation.csv",
                             chunk=args.ucell_chunk,
                             rscript=args.rscript,
                             overwrite=args.recompute_ucell, **kw)
        print()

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
        known = set(d["key"] for d in cfg["datasets"])
        comp = [d for d in args.datasets
                if d in ready and (d in COMPOSITION_DATASETS
                                   or (d not in known
                                       and has_composition_input(
                                           args.final_dir, d, celltype_col)))]
        if comp:
            run_module(plots_composition,
                       ["--datasets", *comp,
                        "--final-dir", args.final_dir,
                        "--results-dir", str(assembled),
                        "--output-dir", str(out / "composition"), *cfg_args],
                       f"COMPOSITION -- {len(comp)} datasets")
        else:
            print("\nNo dataset has composition input; skipping composition.")

    if not args.skip_activation:
        known = set(d["key"] for d in cfg["datasets"])
        act = [d for d in args.datasets
               if d in ready and (d in ACTIVATION_DATASETS
                                  or (d not in known
                                      and has_activation_input(args.activation_dir, d)))]
        if act:
            run_module(plots_activation,
                       ["--datasets", *act,
                        "--final-dir", args.final_dir,
                        "--results-dir", str(assembled),
                        "--output-dir", str(out / "activation"), *cfg_args],
                       f"ACTIVATION -- {len(act)} datasets")
        else:
            print("\nNo dataset has a UCell score; skipping activation.")

    print(f"\n{'=' * 78}\nwrote {out}")


if __name__ == "__main__":
    main()
