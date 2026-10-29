"""
activation_ucell.py

UCell activation score (12-gene activation signature, full-transcriptome
ranking background) for the CD8 T cells of each final dataset, then joined to
that dataset's inference output.

CD8 T CELLS ONLY: rows with Cell_subtype == "CD8 T cell" are read from the
.h5ad on disk (log-normalised .X, all genes); no other cell type is scored.
The cells are exported in chunks (--chunk cells) as MatrixMarket files to a
temporary folder, each chunk is scored by activation_ucell.R, and the chunk
files are deleted afterwards. UCell ranks genes within each cell, so the
chunking does not change any score.

Signature: HAVCR2, CTLA4, CXCR6, VCAM1, ACP5, IGFLR1, GEM, KRT86, IFNG,
GZMB, LAG3, ENTPD1.

Usage (from MANUSCRIPT/):
  python activation_ucell.py                       # the 6 test datasets
  python activation_ucell.py --datasets hcc_sharma breast_wu

Output, per dataset, in inference_results/<dataset>/:
  <dataset>_cd8_ucell_activation.csv   cell_id, ActivationScore_UCell
  <dataset>_cd8_scored_activation.csv  inference.py's <stem>_scored.csv + the
                                       activation score (written only when
                                       inference has already been run)
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
# anndata moved these from .experimental to .io in 0.11; this project runs
# against both, so import from whichever this environment provides.
try:
    from anndata.io import read_elem
except ImportError:                      # anndata < 0.11
    from anndata.experimental import read_elem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inference import _read_rows        # noqa: E402  (row-subset reader for on-disk h5ad)

RSCRIPT = r"C:\Program Files\R\R-4.3.3\bin\Rscript.exe"
DATASETS = ["pancancer_zheng", "colorectal_pelka", "breast_wu", "breast_bassez",
            "kidney_krishna", "hcc_sharma"]


def score_dataset(name, a):
    h5 = Path(a.final_dir) / name / f"{name}_allcells_final.h5ad"
    out_dir = Path(a.output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"ucell_{name}_", dir=a.tmp_dir))
    print(f"\n==================== {name}", flush=True)
    try:
        with h5py.File(h5, "r") as f:
            obs = read_elem(f["obs"])
            var = read_elem(f["var"])
            rows = np.flatnonzero(obs[a.subset_col].astype(str).eq(a.subset_value).to_numpy())
            print(f"CD8 selection: {len(rows):,} of {len(obs):,} cells", flush=True)
            genes_txt = tmp / "genes.txt"
            genes_txt.write_text("\n".join(var.index.astype(str)) + "\n")
            parts = []
            for i, s0 in enumerate(range(0, len(rows), a.chunk)):
                r = rows[s0:s0 + a.chunk]
                X = _read_rows(f["X"], r)                       # cells x genes, CSR
                mtx, bc = tmp / f"chunk{i}.mtx", tmp / f"chunk{i}_barcodes.txt"
                scipy.io.mmwrite(str(mtx), X.T.tocoo(), precision=6)
                bc.write_text("\n".join(obs.index[r].astype(str)) + "\n")
                res = tmp / f"chunk{i}_ucell.csv"
                p = subprocess.run([RSCRIPT, str(HERE / "activation_ucell.R"), "--mtx", str(mtx),
                                    "--genes", str(genes_txt), "--barcodes", str(bc),
                                    "--output", str(res)], capture_output=True, text=True)
                if p.returncode != 0:
                    raise RuntimeError(f"UCell failed on chunk {i}:\n{p.stdout}\n{p.stderr}")
                print(f"  chunk {i}: {p.stdout.strip().splitlines()[-1]}", flush=True)
                parts.append(pd.read_csv(res))
                mtx.unlink()
        uc = pd.concat(parts, ignore_index=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    uc_path = out_dir / f"{name}_cd8_ucell_activation.csv"
    uc.to_csv(uc_path, index=False)
    print(f"saved {uc_path} ({len(uc):,} cells; median score {uc.ActivationScore_UCell.median():.3f})")

    scored = out_dir / f"{name}_allcells_final_scored.csv"
    if scored.exists():
        s = pd.read_csv(scored)
        j = s.merge(uc, on="cell_id", how="left")
        n_miss = int(j["ActivationScore_UCell"].isna().sum())
        if n_miss:
            print(f"WARNING: {n_miss} scored cells have no UCell score")
        j.to_csv(out_dir / f"{name}_cd8_scored_activation.csv", index=False)
        print(f"saved {out_dir / f'{name}_cd8_scored_activation.csv'} (inference + activation)")
    else:
        print(f"(no inference output at {scored} yet; join skipped)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--final-dir", default=str(HERE / "final_dataset"))
    ap.add_argument("--output-dir", default=str(HERE / "ucell_activation"))
    ap.add_argument("--subset-col", default="Cell_subtype")
    ap.add_argument("--subset-value", default="CD8 T cell")
    ap.add_argument("--chunk", type=int, default=20000, help="cells per UCell chunk")
    ap.add_argument("--tmp-dir", default=None, help="folder for the temporary chunk files")
    a = ap.parse_args()
    for name in a.datasets:
        score_dataset(name, a)


if __name__ == "__main__":
    main()
