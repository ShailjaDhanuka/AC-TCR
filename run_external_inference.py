"""
run_external_inference.py

Runs the full external-dataset pipeline for the three 11-gene production arms
(elastic net, Random Forest, XGBoost) across all six test datasets, then
rebuilds the activation and CD8-composition figures once per arm.

Pipeline per (arm, dataset)
---------------------------
  1. inference.py  -> <dataset>_allcells_final_scored.csv  (per-cell P_TR,
     Fisher-Jenks call, clone_size_norm as a diagnostic) and
     <dataset>_allcells_final_inference_summary.csv
  2. join the UCell activation score -> <dataset>_cd8_scored_activation.csv
  3. (after all datasets) plots_activation.py and plots_cd8_composition.py,
     pointed at that arm's results directory

Why UCell is NOT recomputed
---------------------------
UCell's activation score is a rank-based signature score computed from the
expression matrix alone -- the 12 signature genes ranked against the full
transcriptome, per cell. It never sees P_TR, the model, or the Reactive call.
So the same per-cell score is valid for all three arms, and the existing
ucell_activation/<dataset>/<dataset>_cd8_ucell_activation.csv files are
reused verbatim. What changes per arm is only which cells are called Reactive
-- i.e. how those identical activation scores get GROUPED. Recomputing UCell
three times (205,271 cells through R) would produce byte-identical output.

If the UCell CSVs are missing, run activation_ucell.py once first; this script
says so rather than silently writing a join with an empty column.

The 11-gene panel
-----------------
Five of the six datasets have no TCR/VDJ data, so clone_size_norm cannot be
computed; only pancancer_zheng has it (92,883 of 101,692 cells, 91.3%). Rather
than impute a constant into a feature that carries 41.9% of the 12-feature
Random Forest's importance, every arm here is the 11-gene model from
production_models_11gene.py, applied uniformly to all six datasets so the
numbers are comparable across datasets as well as across arms. For
pancancer_zheng the clonotype CSV is still passed, so clone_size_norm appears
in the output as a diagnostic -- reported, never scored on.

Output
------
  inference_results_11gene/<arm>/<dataset>/...   per-cell scores + summaries
  figures_11gene/<arm>/activation/...            plots_activation.py output
  figures_11gene/<arm>/composition/...           plots_cd8_composition.py output
  inference_results_11gene/inference_index.csv   one row per (arm, dataset):
                                                 threshold, counts, reactive fraction

Usage (from MANUSCRIPT/):
  python run_external_inference.py
  python run_external_inference.py --arms random_forest --datasets hcc_sharma
  python run_external_inference.py --skip-plots

Requires: everything inference.py needs, plus the plot scripts' dependencies.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# The shipped model. The other two 11-gene arms are the sensitivity
# analysis and live in results/production_11gene -- run them with
#   --model-dir results/production_11gene --arms random_forest xgboost
ARMS = ["elasticnet_lr"]
DATASETS = ["pancancer_zheng", "colorectal_pelka", "breast_wu", "breast_bassez",
            "kidney_krishna", "hcc_sharma"]

# Only this dataset has TCR data, and it lives in a side-car CSV rather than
# the .h5ad's own obs. Passed so clone_size_norm is populated as a diagnostic.
CLONOTYPE_CSV = {"pancancer_zheng": "pancancer_zheng_clonotypes.csv"}


def run(cmd, label):
    """Run a child script, streaming nothing but reporting failure loudly.
    Returns the completed process; the caller decides whether to abort."""
    print(f"  $ {' '.join(str(c) for c in cmd[1:])}", flush=True)
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode != 0:
        print(f"  FAILED ({label}), exit {p.returncode}")
        tail = (p.stdout or "").strip().splitlines()[-25:]
        print("\n".join(f"    {ln}" for ln in tail))
        print("\n".join(f"    {ln}" for ln in (p.stderr or "").strip().splitlines()[-25:]))
    return p


def score_dataset(arm, dataset, a):
    """inference.py for one (arm, dataset), then the UCell join."""
    h5ad = Path(a.final_dir) / dataset / f"{dataset}_allcells_final.h5ad"
    if not h5ad.exists():
        print(f"  SKIP {dataset}: {h5ad} not found")
        return None

    out_dir = Path(a.output_dir) / arm / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    model = Path(a.model_dir) / f"{arm}_production_11gene.joblib"

    cmd = [a.python, HERE / "inference.py", "--input", h5ad,
           "--model-path", model, "--output-dir", out_dir,
           "--patient-col", a.patient_col,
           # Harmless for an 11-gene bundle -- it never builds the feature --
           # but still required for the five datasets with no clonotype column,
           # because the validator checks the column before the bundle does.
           "--no_clonal_expansion"]
    if dataset in CLONOTYPE_CSV:
        cmd += ["--clonotype-csv", Path(a.final_dir) / dataset / CLONOTYPE_CSV[dataset]]
    if run(cmd, f"{arm}/{dataset} inference").returncode != 0:
        return None

    scored = out_dir / f"{dataset}_allcells_final_scored.csv"
    if not scored.exists():
        print(f"  FAILED {arm}/{dataset}: inference wrote no {scored.name}")
        return None

    return join_activation(arm, dataset, a, scored, out_dir)


def join_activation(arm, dataset, a, scored, out_dir):
    """Attach the model-independent UCell activation score to this arm's
    per-cell scores, producing the one file both plot scripts read."""
    uc_path = Path(a.ucell_dir) / dataset / f"{dataset}_cd8_ucell_activation.csv"
    if not uc_path.exists():
        print(f"  FAILED {arm}/{dataset}: no UCell scores at {uc_path}\n"
              f"    run `python activation_ucell.py --datasets {dataset}` once first "
              f"(they are model-independent, so once is enough for all arms)")
        return None

    s = pd.read_csv(scored)
    uc = pd.read_csv(uc_path)
    j = s.merge(uc, on="cell_id", how="left")
    n_miss = int(j["ActivationScore_UCell"].isna().sum())
    if n_miss:
        print(f"  WARNING {arm}/{dataset}: {n_miss:,} of {len(j):,} scored cells have no UCell "
              f"score -- the UCell CSV and this inference run disagree on which cells are CD8")
    out = out_dir / f"{dataset}_cd8_scored_activation.csv"
    j.to_csv(out, index=False)

    summ = pd.read_csv(out_dir / f"{dataset}_allcells_final_inference_summary.csv")
    thr = float(summ["fj_threshold"].iloc[0])
    frac = float((j["reactivity_call"] == "Reactive").mean())
    print(f"  {arm}/{dataset}: {len(j):,} cells, FJ={thr:.4f}, "
          f"{frac:.1%} Reactive, UCell joined ({len(j) - n_miss:,}/{len(j):,})")
    return {"arm": arm, "dataset": dataset, "n_cells": len(j), "fj_threshold": thr,
            "reactive_fraction": frac,
            "n_reactive": int((j["reactivity_call"] == "Reactive").sum()),
            "n_patients": int(j["patient"].nunique()),
            "ucell_joined": len(j) - n_miss,
            "median_P_TR": float(j["P_TR"].median()),
            "clonal_coverage": float(j["clone_size_norm"].notna().mean())}


def make_plots(arm, a):
    """Both figure scripts, pointed at this arm's results. Neither needed any
    modification: each already takes --results-dir and --output-dir, and the
    per-arm tree uses the same <results>/<dataset>/<dataset>_cd8_scored_activation.csv
    layout they expect."""
    res = Path(a.output_dir) / arm
    for script, sub in (("plots_activation.py", "activation"),
                        ("plots_cd8_composition.py", "composition")):
        out = Path(a.figure_dir) / arm / sub
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n--- {arm}: {script}")
        run([a.python, HERE / script, "--results-dir", res,
             "--final-dir", a.final_dir, "--output-dir", out], f"{arm}/{script}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--final-dir", default=str(HERE / "final_dataset"))
    ap.add_argument("--model-dir", default=str(HERE / "results" / "production_final"))
    ap.add_argument("--output-dir", default=str(HERE / "inference_results_11gene"))
    ap.add_argument("--figure-dir", default=str(HERE / "figures_11gene"))
    ap.add_argument("--ucell-dir", default=str(HERE / "ucell_activation"),
                    help="where the existing model-independent UCell CSVs live")
    ap.add_argument("--patient-col", default="Patient")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--skip-inference", action="store_true",
                    help="only redraw the figures from scores already written")
    a = ap.parse_args()

    missing = [arm for arm in a.arms
               if not (Path(a.model_dir) / f"{arm}_production_11gene.joblib").exists()]
    if missing:
        sys.exit(f"no 11-gene bundle for {missing} in {a.model_dir}\n"
                 f"run `python production_models_11gene.py` first")

    rows = []
    for arm in a.arms:
        print(f"\n{'=' * 74}\n{arm}\n{'=' * 74}", flush=True)
        if not a.skip_inference:
            for dataset in a.datasets:
                r = score_dataset(arm, dataset, a)
                if r:
                    rows.append(r)
        if not a.skip_plots:
            make_plots(arm, a)

    if rows:
        idx = pd.DataFrame(rows)
        out = Path(a.output_dir) / "inference_index.csv"
        idx.to_csv(out, index=False)
        print(f"\n{'=' * 74}")
        print(idx.pivot(index="dataset", columns="arm", values="reactive_fraction")
              .to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
