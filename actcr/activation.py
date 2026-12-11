"""
actcr.activation -- UCell activation score for the CD8 cells of a dataset.

This is NOT part of the classifier. It is an independent readout used to
describe what the cells the classifier calls Reactive actually look like, and
it shares no genes with the 11-gene panel:

    classifier (11)  GAPDH CD74 NKG7 DUSP4 GZMH GZMK CD27 IL7R CXCL13 ITGAE LAYN
    signature  (12)  HAVCR2 CTLA4 CXCR6 VCAM1 ACP5 IGFLR1 GEM KRT86 IFNG GZMB
                     LAG3 ENTPD1
    overlap          none

That matters: because the model is never told about CTLA4, LAG3, HAVCR2, IFNG
or ENTPD1, the fact that its Reactive calls are high for them is independent
support rather than a restatement of its own input.

How it runs
-----------
UCell lives in R, so the scoring is done by activation_ucell.R in this same
directory. Cells are read from the .h5ad with ALL genes (UCell ranks each cell
against the full transcriptome), written out in chunks as MatrixMarket files,
scored chunk by chunk, and the chunk files are deleted afterwards. UCell ranks
genes WITHIN each cell, so chunking changes no score -- it only bounds peak
memory, which matters on a 100k-cell dataset with 20k+ genes.

Requires R with UCell, Matrix and BiocParallel. That is an optional dependency
of this project: without it, scoring and classification work normally and only
the activation figures are unavailable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io

from .data import _read_rows, InputError, read_elem
from .panel import SUBSET_COL, SUBSET_VALUE

__all__ = ["ACTIVATION_GENES", "resolve_rscript", "check_r_packages",
           "score_activation"]

HERE = Path(__file__).resolve().parent
R_SCRIPT = HERE / "activation_ucell.R"

# Kept here only so the Python side can report it. The R script holds the
# authoritative copy -- it is what actually scores.
# UCell's default maxRank. It ranks each gene within each cell against the
# whole transcriptome and takes the top maxRank, so a file with fewer genes
# than this is not the quantity UCell is defined to compute: the ranks are
# drawn from a different, much smaller pool and the score distribution is
# compressed. Measured on the example cohort, cutting the background from
# 1,659 genes to 53 left the mean almost unchanged (0.686 -> 0.691) but shrank
# the standard deviation by 38% (0.181 -> 0.113), which is exactly the
# quantity the activation figures compare.
UCELL_MAXRANK = 1500

ACTIVATION_GENES = ["HAVCR2", "CTLA4", "CXCR6", "VCAM1", "ACP5", "IGFLR1",
                    "GEM", "KRT86", "IFNG", "GZMB", "LAG3", "ENTPD1"]

R_PACKAGES = ["UCell", "Matrix", "BiocParallel"]


INSTALL_HINT = ("In R:  install.packages('BiocManager'); "
                "BiocManager::install(c('UCell', 'BiocParallel'))")


def _rscript_candidates() -> list[str]:
    """Every Rscript worth trying, best guess first, de-duplicated.

    More than one R is normal: a conda environment usually ships its own,
    which is rarely the one with Bioconductor packages installed. So the
    candidates are ranked and then filtered by whether UCell is actually
    there, rather than taking the first Rscript on PATH and failing.
    """
    out = []
    env = os.environ.get("RSCRIPT")
    if env:
        out.append(env)
    r_home = os.environ.get("R_HOME")
    if r_home:
        out += [str(Path(r_home) / "bin" / "Rscript.exe"),
                str(Path(r_home) / "bin" / "Rscript")]
    on_path = shutil.which("Rscript")
    if on_path:
        out.append(on_path)
    # Standard install locations, newest version first.
    for base in (Path("C:/Program Files/R"), Path("C:/Program Files/Microsoft/R Open"),
                 Path("/usr/lib/R"), Path("/usr/local/lib/R"),
                 Path("/Library/Frameworks/R.framework/Resources")):
        if not base.exists():
            continue
        if (base / "bin").is_dir():
            out += [str(base / "bin" / "Rscript.exe"), str(base / "bin" / "Rscript")]
        for child in sorted(base.glob("R-*"), reverse=True):
            out += [str(child / "bin" / "Rscript.exe"), str(child / "bin" / "Rscript")]

    seen, uniq = set(), []
    for c in out:
        if c not in seen and (Path(c).exists() or shutil.which(c)):
            seen.add(c)
            uniq.append(c)
    return uniq


def missing_r_packages(rscript: str) -> list[str] | None:
    """Which of UCell/Matrix/BiocParallel this R lacks; None if it won't run."""
    expr = ("cat(paste(rownames(installed.packages())[rownames("
            "installed.packages()) %in% c('UCell','Matrix','BiocParallel')], "
            "collapse=' '))")
    try:
        p = subprocess.run([rscript, "-e", expr], capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    have = set(p.stdout.split())
    return [pkg for pkg in R_PACKAGES if pkg not in have]


def resolve_rscript(explicit: str | None = None) -> str:
    """An Rscript that has UCell installed, or a message saying what to do.

    The previous version of this code hardcoded
    C:/Program Files/R/R-4.3.3/bin/Rscript.exe, which worked on exactly one
    machine; everyone else got a FileNotFoundError with no hint of what was
    wanted.
    """
    if explicit:
        if not Path(explicit).exists() and shutil.which(explicit) is None:
            raise InputError(f"--rscript {explicit} does not exist.")
        missing = missing_r_packages(explicit)
        if missing is None:
            raise InputError(f"could not run {explicit}.")
        if missing:
            raise InputError(f"{explicit} is missing {missing}.\n{INSTALL_HINT}")
        return explicit

    candidates = _rscript_candidates()
    if not candidates:
        raise InputError(
            "Rscript not found. The activation score is computed by UCell, an "
            "R package, so this step needs R.\n"
            f"  - install R, then: {INSTALL_HINT}\n"
            "  - or point at it directly with --rscript /path/to/Rscript\n"
            "Scoring and classification need no R; only the activation "
            "figures are affected.")

    incomplete = []
    for cand in candidates:
        missing = missing_r_packages(cand)
        if missing is None:
            continue
        if not missing:
            return cand
        incomplete.append((cand, missing))

    detail = "\n".join(f"    {c}  missing {m}" for c, m in incomplete) \
        or "    (none of them would run)"
    raise InputError(
        "Found R, but no installation has the packages the activation score "
        f"needs:\n{detail}\n{INSTALL_HINT}\n"
        "Then re-run, or pass --rscript to pick one explicitly. Scoring and "
        "classification need no R.")


def check_r_packages(rscript: str) -> None:
    """Fail early and legibly, rather than inside the first chunk.

    Without this the first failure arrives as an R traceback from a subprocess
    after a chunk has already been exported, which is slow and reads like a
    bug in this code rather than a missing dependency.
    """
    missing = missing_r_packages(rscript)
    if missing is None:
        raise InputError(f"could not run {rscript}.")
    if missing:
        raise InputError(
            f"R is present at {rscript} but these packages are missing: "
            f"{missing}.\n{INSTALL_HINT}")


def score_activation(h5ad_path, out_csv, subset_col: str | None = SUBSET_COL,
                     subset_value: str = SUBSET_VALUE, chunk: int = 20000,
                     rscript: str | None = None, tmp_dir: str | None = None,
                     overwrite: bool = False,
                     min_background: int = UCELL_MAXRANK) -> Path:
    """UCell activation score per CD8 cell -> cell_id, ActivationScore_UCell.

    Returns the path written. An existing file is kept unless `overwrite`,
    because this is the slowest step in the project and nothing about it
    depends on the classifier, so there is rarely a reason to redo it.
    """
    h5ad_path, out_csv = Path(h5ad_path), Path(out_csv)
    if out_csv.exists() and not overwrite:
        print(f"  {out_csv.name} exists -- keeping it (pass overwrite=True to "
              f"recompute)")
        return out_csv
    if not h5ad_path.exists():
        raise InputError(f"input file not found: {h5ad_path}")
    if not R_SCRIPT.exists():
        raise InputError(f"missing {R_SCRIPT}; it ships beside this module.")

    rscript = resolve_rscript(rscript)
    check_r_packages(rscript)
    print(f"  Rscript: {rscript}")

    tmp = Path(tempfile.mkdtemp(prefix="ucell_", dir=tmp_dir))
    parts = []
    try:
        with h5py.File(h5ad_path, "r") as f:
            obs = read_elem(f["obs"])
            var = read_elem(f["var"])
            if subset_col:
                if subset_col not in obs.columns:
                    raise InputError(
                        f"'{subset_col}' is not a column of .obs in "
                        f"{h5ad_path.name}. Pass subset_col=None to score "
                        f"every cell.")
                rows = np.flatnonzero(
                    obs[subset_col].astype(str).eq(subset_value).to_numpy())
            else:
                rows = np.arange(len(obs))
            if rows.size == 0:
                raise InputError(
                    f"{h5ad_path.name}: no cell has {subset_col} == "
                    f"'{subset_value}'.")
            print(f"  {len(rows):,} of {len(obs):,} cells selected; "
                  f"{len(var):,} genes as ranking background")

            present = [g for g in ACTIVATION_GENES if g in set(var.index.astype(str))]
            if not present:
                raise InputError(
                    f"{h5ad_path.name} has none of the {len(ACTIVATION_GENES)} "
                    f"activation-signature genes, so there is nothing to score. "
                    f"The signature is {ACTIVATION_GENES}. A file carrying only "
                    f"the 11 scoring-panel genes cannot produce an activation "
                    f"score -- the two gene sets are different.")
            if len(present) < len(ACTIVATION_GENES):
                print(f"  NOTE: {len(ACTIVATION_GENES) - len(present)} of "
                      f"{len(ACTIVATION_GENES)} signature genes are absent and "
                      f"will be dropped: "
                      f"{[g for g in ACTIVATION_GENES if g not in present]}")

            if len(var) < min_background:
                raise InputError(
                    f"{h5ad_path.name} has only {len(var):,} genes, but UCell "
                    f"ranks each cell against the whole transcriptome and takes "
                    f"the top {UCELL_MAXRANK:,} (its default maxRank). With a "
                    f"background this small the scores are still produced and are "
                    f"NOT comparable to any published value -- the distribution "
                    f"is compressed. This is the usual consequence of scoring a "
                    f"file filtered to highly-variable genes; use the unfiltered "
                    f"matrix. To override, pass min_background=0 "
                    f"(plotting_results.py: --min-gene-background 0).")

            genes_txt = tmp / "genes.txt"
            genes_txt.write_text("\n".join(var.index.astype(str)) + "\n",
                                 encoding="utf-8")

            # Hand the signature to R rather than letting it keep its own
            # copy: ACTIVATION_GENES above is the only definition.
            sig_txt = tmp / "signature.txt"
            sig_txt.write_text(chr(10).join(ACTIVATION_GENES) + chr(10),
                               encoding="utf-8")

            n_chunks = int(np.ceil(len(rows) / chunk))
            for i, start in enumerate(range(0, len(rows), chunk)):
                r = rows[start:start + chunk]
                X = _read_rows(f["X"], r)                  # cells x genes, CSR
                mtx = tmp / f"chunk{i}.mtx"
                bc = tmp / f"chunk{i}_barcodes.txt"
                # UCell wants genes x cells, so transpose on the way out.
                scipy.io.mmwrite(str(mtx), X.T.tocoo(), precision=6)
                bc.write_text("\n".join(obs.index[r].astype(str)) + "\n",
                              encoding="utf-8")
                res = tmp / f"chunk{i}_ucell.csv"
                p = subprocess.run(
                    [rscript, str(R_SCRIPT), "--mtx", str(mtx),
                     "--genes", str(genes_txt), "--barcodes", str(bc),
                     "--signature", str(sig_txt), "--output", str(res)],
                    capture_output=True, text=True)
                if p.returncode != 0:
                    raise InputError(
                        f"UCell failed on chunk {i + 1}/{n_chunks}:\n"
                        f"{p.stdout}\n{p.stderr}")
                last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
                print(f"  chunk {i + 1}/{n_chunks}: {last}", flush=True)
                parts.append(pd.read_csv(res))
                mtx.unlink()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    uc = pd.concat(parts, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    uc.to_csv(out_csv, index=False)
    print(f"  wrote {out_csv} ({len(uc):,} cells; median score "
          f"{uc.ActivationScore_UCell.median():.4f})")
    return out_csv
