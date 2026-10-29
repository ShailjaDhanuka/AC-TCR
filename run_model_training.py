"""
SUPERSEDED for production -- run_model_training.py drives the 12-FEATURE
pipeline (training.py keeps clone_size_norm by default).

For the shipped model use production_models_11gene.py; for the 11-gene LOGO-CV
comparison use model_comparison_clonotype.py. Kept so the 12-feature run stays
reproducible.

run_model_training.py

One command for the whole model-production step on the PDAC training set
(CD8 T cells only), in the order the three scripts were designed to run:

  1. training.py          patient-level LOGO cross-validation + seed sensitivity
                          -> <results-dir>/logo_cv_metrics.csv, oof_predictions.csv,
                             seed_sensitivity_*.csv, feature_cols.json, fold_models/
  2. production_model.py  final Random Forest on ALL labelled patients
                          -> <results-dir>/production/random_forest_production.joblib,
                             production_summary.csv, in_sample_predictions.csv
  3. plots_training.py    ROC / confusion-matrix / per-patient / fit-check figures
                          -> <figures-dir>/*.png + *.pdf

Before anything runs, an existing <results-dir> and <figures-dir> are MOVED
(never deleted) to <archive-dir>/<timestamp>/ so the new model never mixes
with the old one. Pass --no-archive to skip that.

Usage (from MANUSCRIPT/; every path can be changed on the command line):
  python run_model_training.py
  python run_model_training.py \\
      --input-h5ad final_dataset/pdac_training/pdac_training_cd8_final.h5ad \\
      --results-dir results --figures-dir figures/training \\
      --archive-dir to_delete_later/old_model_results
  python run_model_training.py --skip-cv          # production model + figures only
  python run_model_training.py --dry-run          # show what would run, do nothing

Column options (passed through to training.py / production_model.py):
  --label-col "Reactivity (n=118)"  --patient-col orig.ident  --clonal-col clone_size_norm
  --subset-col Cell_subtype  --subset-value "CD8 T cell"
  --cv-exclude-patients ""        (none by default; single-class patients are held out
                                   but get auc=NaN, see training.py CV_EXCLUDE_PATIENTS)
"""

import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd, dry):
    print("\n$ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd), flush=True)
    if dry:
        return
    r = subprocess.run([str(c) for c in cmd], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"FAILED: {cmd[1]} (exit {r.returncode})")


def archive(paths, archive_dir, dry):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_root = archive_dir / stamp
    for p in paths:
        if p.exists() and any(p.iterdir()):
            dest = dest_root / p.name
            print(f"archive: {p} -> {dest}")
            if not dry:
                dest_root.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dest))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-h5ad", default=str(HERE / "final_dataset" / "pdac_training" /
                                                  "pdac_training_cd8_final.h5ad"),
                    help="training AnnData: log-normalised CD8 T cells with TR/NTR labels")
    ap.add_argument("--results-dir", default=str(HERE / "results"),
                    help="where CV results go; the model goes to <results-dir>/production")
    ap.add_argument("--figures-dir", default=str(HERE / "figures_11gene" / "training"))
    ap.add_argument("--archive-dir", default=str(HERE / "to_delete_later" / "old_model_results"),
                    help="existing results/figures are moved here first (timestamped)")
    ap.add_argument("--no-archive", action="store_true", help="do not move existing results first")
    ap.add_argument("--skip-cv", action="store_true",
                    help="skip training.py (LOGO-CV); only fit the production model and plot "
                         "(plots then need CV results already in --results-dir)")
    ap.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    ap.add_argument("--label-col", default="Reactivity (n=118)")
    ap.add_argument("--patient-col", default="orig.ident")
    ap.add_argument("--clonal-col", default="clone_size_norm")
    ap.add_argument("--subset-col", default="Cell_subtype")
    ap.add_argument("--subset-value", default="CD8 T cell")
    ap.add_argument("--cv-exclude-patients", default="",
                    help="patients left out of LOGO-CV entirely (production uses all); '' for none")
    a = ap.parse_args()

    inp = Path(a.input_h5ad)
    if not inp.exists():
        sys.exit(f"input not found: {inp}")
    results, figures = Path(a.results_dir), Path(a.figures_dir)
    production = results / "production"
    cols = ["--label-col", a.label_col, "--patient-col", a.patient_col, "--clonal-col", a.clonal_col,
            "--subset-col", a.subset_col, "--subset-value", a.subset_value,
            "--cv-exclude-patients", a.cv_exclude_patients]
    py = sys.executable

    if not a.no_archive and not a.skip_cv:
        archive([results, figures], Path(a.archive_dir), a.dry_run)

    if not a.skip_cv:
        run([py, "training.py", "--input-h5ad", inp, "--results-dir", results] + cols, a.dry_run)
    run([py, "production_model.py", "--input-h5ad", inp, "--output-dir", production] + cols, a.dry_run)
    run([py, "plots_training.py", "--results-dir", results, "--production-dir", production,
         "--figures-dir", figures], a.dry_run)

    print(f"\nModel:   {production / 'random_forest_production.joblib'}")
    print(f"Results: {results}\nFigures: {figures}")
    print("Next: python inference.py --input final_dataset/<name>/<name>_allcells_final.h5ad ... "
          f"--model-path {production / 'random_forest_production.joblib'}")


if __name__ == "__main__":
    main()
