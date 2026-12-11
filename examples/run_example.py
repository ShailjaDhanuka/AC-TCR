#!/usr/bin/env python
"""
examples/run_example.py -- take the synthetic dataset through all five stages.

    1  training.py                  fit a model on the example's TR/NTR labels
    2  scoring.py                   P_TR per CD8 cell, with the SHIPPED model
    3  inference_classification.py  Reactive / Bystander calls
    4  UCell activation             the 12-gene signature score (needs R)
    5  plotting_results.py          composition + activation figures

Everything is written under --work-dir (default `examples/_run`). Nothing
touches `models/`, `results/` or `figures/`.

That matters more than it sounds: `training.py --model-out` defaults to
`models/random_forest_11gene.joblib` and `--results-dir` to `results/training`,
so running stage 1 with its own defaults would overwrite the shipped
production model and the real training results. This script always redirects
both, and stage 2 scores with the shipped model rather than the one stage 1
just fit, so a failure in training cannot quietly change what gets scored.

Usage
-----
  python examples/run_example.py
  python examples/run_example.py --skip-training --skip-activation
  python examples/run_example.py --stages 2 3
  python examples/run_example.py --rscript "C:/Program Files/R/R-4.3.3/bin/Rscript.exe"
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DS = "example"
CONFIG = HERE.parent / "config" / "example.json"
H5AD = HERE / "final_dataset" / DS / f"{DS}_allcells_final.h5ad"


def run(label: str, argv: list[str]) -> float:
    """Run one stage, echoing the exact command so it can be re-run by hand."""
    print(f"\n{'=' * 78}\n{label}\n{'=' * 78}")
    print("$ " + " ".join(f'"{a}"' if " " in str(a) else str(a) for a in argv))
    t0 = time.time()
    p = subprocess.run([str(a) for a in argv], cwd=str(REPO))
    dt = time.time() - t0
    if p.returncode != 0:
        sys.exit(f"\nFAILED at: {label} (exit {p.returncode}). "
                 f"The command above is the one to debug.")
    print(f"-- {label}: ok in {dt:.1f}s")
    return dt


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run the example dataset through the whole pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--work-dir", default=str(HERE / "_run"))
    ap.add_argument("--stages", nargs="+", type=int, choices=[1, 2, 3, 4, 5],
                    default=[1, 2, 3, 4, 5])
    ap.add_argument("--skip-training", action="store_true",
                    help="same as leaving 1 out of --stages")
    ap.add_argument("--skip-activation", action="store_true",
                    help="skip the UCell stage, which is the only one needing R")
    ap.add_argument("--rscript", default=None,
                    help="path to Rscript; auto-detected when omitted")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--config", default=str(CONFIG),
                    help="JSON config describing the cohort (see actcr/config.py)")
    args = ap.parse_args()

    # Column names come from the config, not from literals in this script.
    sys.path.insert(0, str(REPO))
    from actcr import config as _config
    cfg = _config.load(args.config)
    patient_col = cfg["columns"]["patient"]

    stages = set(args.stages)
    if args.skip_training:
        stages.discard(1)
    if args.skip_activation:
        stages.discard(4)
    # Stage 4 is the only one needing R. Drop it with a clear note instead of
    # failing the run, so someone without R still gets everything else.
    if 4 in stages:
        from actcr.activation import InputError, resolve_rscript
        try:
            resolve_rscript(args.rscript)
        except InputError as e:
            print("NOTE: skipping the UCell activation stage.")
            print("      " + str(e).replace(chr(10), chr(10) + "      "))
            print("      Stages 1-3 and the composition figures do not need R.")
            stages.discard(4)

    if not H5AD.exists():
        sys.exit(f"{H5AD} not found. Build it first:\n"
                 f"  python examples/make_example_dataset.py")

    W = Path(args.work_dir)
    train_dir = W / "training"
    score_dir = W / "scoring" / DS
    class_dir = W / "classification" / DS
    act_dir = W / "activation_ucell"
    fig_dir = W / "figures"
    for d in (train_dir, score_dir, class_dir, act_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    py = args.python
    timings: dict[str, float] = {}

    # 1 -- training. --model-out and --results-dir are redirected on purpose;
    # see the module docstring.
    if 1 in stages:
        timings["1 training"] = run(
            "STAGE 1/5  training.py -- fit on the example's TR/NTR labels",
            [py, REPO / "training.py",
             "--input-h5ad", H5AD,
             "--results-dir", train_dir,
             "--model-out", train_dir / "example_model.joblib",
             "--patient-col", patient_col,
             "--skip-seed-sensitivity"])

    # 2 -- scoring, with the SHIPPED model. Default subsetting applies, so only
    # the CD8 T cells are scored, which is what the real runs do.
    if 2 in stages:
        timings["2 scoring"] = run(
            "STAGE 2/5  scoring.py -- P_TR per CD8 cell (shipped 11-gene model)",
            [py, REPO / "scoring.py",
             "--input", H5AD,
             "--output-dir", score_dir,
             "--patient-col", patient_col,
             "--name", DS])

    # 3 -- classification. The clonotype route, including the cells with no TCR
    # that become one-cell clonotypes.
    if 3 in stages:
        timings["3 classification"] = run(
            "STAGE 3/5  inference_classification.py -- Reactive / Bystander",
            [py, REPO / "inference_classification.py",
             "--scores", score_dir / f"{DS}_cell_scores.csv",
             "--output-dir", class_dir,
             "--name", DS])

    # 4 + 5 -- UCell and the figures. plotting_results.py does both, so the
    # UCell stage is requested through --compute-ucell rather than separately.
    if 5 in stages:
        argv = [py, REPO / "plotting_results.py",
                "--datasets", DS,
                "--final-dir", HERE / "final_dataset",
                "--classification-dir", W / "classification",
                "--activation-dir", act_dir,
                "--output-dir", fig_dir,
                "--config", args.config]
        if 4 in stages:
            argv += ["--compute-ucell"]
            if args.rscript:
                argv += ["--rscript", args.rscript]
        else:
            argv += ["--skip-activation"]
        timings["4+5 ucell + figures"] = run(
            "STAGE 4+5/5  plotting_results.py -- UCell activation, then figures",
            argv)
    elif 4 in stages:
        print(f"\n{'=' * 78}\nSTAGE 4/5  UCell activation only\n{'=' * 78}")
        sys.path.insert(0, str(REPO))
        from actcr.activation import score_activation
        t0 = time.time()
        score_activation(H5AD, act_dir / f"{DS}_cd8_ucell_activation.csv",
                         rscript=args.rscript, overwrite=True)
        timings["4 ucell"] = time.time() - t0

    print(f"\n{'=' * 78}\nDONE\n{'=' * 78}")
    for k, v in timings.items():
        print(f"  {k:<24} {v:6.1f}s")
    print(f"\n  outputs under {W}")
    for sub, what in [("training", "model + CV metrics"),
                      (f"scoring/{DS}", "P_TR per cell"),
                      (f"classification/{DS}", "Reactive / Bystander calls"),
                      ("activation_ucell", "UCell activation score"),
                      ("figures", "composition + activation figures")]:
        d = W / sub
        n = len(list(d.rglob("*"))) if d.exists() else 0
        print(f"    {sub:<22} {n:>4} files   {what}")
    print("\n  Remember: this dataset is synthetic. Nothing computed from it "
          "means anything biologically -- see examples/README.md.")


if __name__ == "__main__":
    main()
