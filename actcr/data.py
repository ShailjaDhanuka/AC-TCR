"""
actcr.data -- getting cells out of an .h5ad without loading the whole matrix.

The external datasets run to hundreds of megabytes each and only eleven genes
of a CD8 subset are ever needed, so the loader reads just those rows and
columns straight from the HDF5 file. A 844 MB file costs a few seconds and a
few tens of megabytes of RAM this way.

Input contract
--------------
  adata.X          log-normalised expression (normalize_total + log1p), CSR
  adata.var_names  must contain all 11 panel genes
  adata.obs        a patient column, optionally a CD8 subset column, and
                   optionally `clonotype_id` -- the RAW per-cell clonotype
                   assignment from your TCR/VDJ pipeline (a string such as
                   "clonotype3"; NaN where no TCR was recovered). NOT a clone
                   size: this package derives anything it needs from the raw
                   assignment.

Clonotypes may instead live in a side-car CSV with columns cell_id and
clonotype_id; see `attach_clonotypes`.

Subsetting
----------
By default only `Cell_subtype == "CD8 T cell"` is read. With `subset_col=None`
(scoring.py's --no-subset) every cell is read instead, which is what the
composition and infiltration figures need, and `warn_if_not_all_cd8` then
reports any non-CD8 cells in the file -- only the CD8 T cells are meant to be
classified. Nothing is filtered on that basis; it warns.

`examples/` holds two tiny synthetic .h5ad files that satisfy this contract,
with the script that built them.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .panel import CLONOTYPE_COL, GENE_PANEL, SUBSET_COL, SUBSET_VALUE

# anndata moved these from .experimental to .io in 0.11; support both.
try:
    from anndata.io import read_elem, write_elem
except ImportError:                      # anndata < 0.11
    from anndata.experimental import read_elem, write_elem

__all__ = ["InputError", "load_cells", "attach_clonotypes", "validate_genes",
           "check_expression_scale", "warn_if_not_all_cd8", "write_back"]

# Columns that might carry a cell-type label, most trusted first. Checked only
# to WARN: nothing here filters, because a no-subset run is scoring every cell
# on purpose.
# log1p(normalize_total(1e4)) cannot exceed ~9.2; allow generous headroom
LOGNORM_MAX_PLAUSIBLE = 20.0

CELLTYPE_CANDIDATES = (SUBSET_COL, "celltype", "cell_type", "Cell_type",
                       "Celltype", "cell_subtype", "CellType")


class InputError(Exception):
    """A problem with the user's data, not a bug in this code. Callers print
    it as a clean message instead of a traceback."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _read_rows(g, rows, cols=None):
    """Selected rows of an on-disk CSR group or dense dataset."""
    if isinstance(g, h5py.Dataset):
        m = g[rows, :] if len(rows) else np.zeros((0, g.shape[1]), g.dtype)
        m = m if cols is None else m[:, cols]
        return sparse.csr_matrix(m)
    if g.attrs.get("encoding-type", "") == "csc_matrix":
        raise InputError("matrix is stored as CSC; re-save the .h5ad with a CSR .X")
    shape = tuple(int(v) for v in g.attrs["shape"])
    indptr = g["indptr"]
    out, block = [], 50_000
    for s0 in range(0, shape[0], block):
        e0 = min(s0 + block, shape[0])
        sel = rows[(rows >= s0) & (rows < e0)]
        if not len(sel):
            continue
        ip = indptr[s0:e0 + 1]
        lo, hi = int(ip[0]), int(ip[-1])
        blk = sparse.csr_matrix((g["data"][lo:hi], g["indices"][lo:hi], ip - lo),
                                shape=(e0 - s0, shape[1]))
        blk = blk[sel - s0]
        out.append(blk if cols is None else blk[:, cols])
    ncol = shape[1] if cols is None else len(cols)
    return sparse.vstack(out, format="csr") if out else sparse.csr_matrix((0, ncol))


def warn_if_not_all_cd8(obs: pd.DataFrame, subset_value: str = SUBSET_VALUE,
                        candidates=CELLTYPE_CANDIDATES):
    """Warn about non-CD8 cells in a run that is deliberately not subsetting.

    Scoring every cell is the right thing for the composition and infiltration
    figures, which need every cell type present. But the model was fitted on
    CD8 T cells and only CD8 T cells are meant to be classified, so a caller
    who passed --no-subset has to be told what is actually in the file rather
    than discovering it from a reactive fraction computed over B cells.

    This only reports. Returns the boolean CD8 mask when a cell-type column
    was found, else None.
    """
    col = next((c for c in candidates if c in obs.columns), None)
    n = len(obs)
    tail = (f"All {n:,} cells are being scored, so the composition and "
            f"infiltration figures can use every cell type, but ONLY THE CD8 T "
            f"CELLS WILL BE USED FOR CLASSIFICATION.")

    if col is None:
        print(f"WARNING: no cell-type column found in .obs -- looked for "
              f"{', '.join(candidates)} -- so the cell identities in this file "
              f"cannot be checked. {tail} Confirm the file is already CD8-only, "
              f"or add a cell-type column and drop --no-subset.")
        return None

    labels = obs[col].astype(str)
    is_cd8 = labels.eq(subset_value)
    n_cd8 = int(is_cd8.sum())

    if n_cd8 == n:
        print(f"Cell types: all {n:,} cells are '{subset_value}' in '{col}'.")
        return is_cd8.to_numpy()

    if n_cd8 == 0:
        loose = labels.str.contains("cd8", case=False, na=False)
        if loose.any():
            found = ", ".join(repr(v) for v in
                              labels[loose].value_counts().head(4).index)
            print(f"WARNING: no cell is labelled exactly '{subset_value}' in "
                  f"'{col}', but {int(loose.sum()):,} look like CD8 cells under "
                  f"another name ({found}). Pass --subset-value with the name "
                  f"this file uses, or the CD8 cells cannot be identified. "
                  f"{tail}")
        else:
            print(f"WARNING: not one of the {n:,} cells is labelled "
                  f"'{subset_value}' in '{col}', and none looks like a CD8 "
                  f"cell. The 11-gene model was fitted on CD8 T cells and its "
                  f"scores are not meaningful for other cell types. {tail}")
        return is_cd8.to_numpy()

    other = labels[~is_cd8].value_counts()
    shown = ", ".join(f"{v} ({c:,})" for v, c in other.head(4).items())
    if len(other) > 4:
        shown += f", +{len(other) - 4} more"
    print(f"WARNING: {n - n_cd8:,} of {n:,} cells ({(n - n_cd8) / n:.1%}) are "
          f"NOT '{subset_value}' in '{col}': {shown}. {tail}")
    return is_cd8.to_numpy()


def load_cells(path, subset_col: str | None = SUBSET_COL,
               subset_value: str = SUBSET_VALUE, all_genes: bool = False):
    """AnnData of the selected cells, plus the boolean mask into the original
    file so scores can be written back in the right places.

    `subset_col=None` takes every cell, for a file that is already CD8-only.
    `all_genes=True` also reads every gene and the counts layer, which is only
    needed when re-emitting a subset .h5ad.
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"input file not found: {path}")
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        if subset_col:
            if subset_col not in obs.columns:
                raise InputError(
                    f"'{subset_col}' is not a column of .obs in {path.name}. Run the "
                    f"QC step that adds it, or pass --no-subset if the file is "
                    f"already CD8-only.")
            mask = obs[subset_col].astype(str).eq(subset_value).to_numpy()
            print(f"CD8 selection: {mask.sum():,} of {len(obs):,} cells have "
                  f"{subset_col} == '{subset_value}'")
        else:
            mask = np.ones(len(obs), bool)
            print(f"No subset column requested: taking all {len(obs):,} cells")
            # Nothing is filtered here on purpose -- see warn_if_not_all_cd8.
            warn_if_not_all_cd8(obs, subset_value)
        if not mask.any():
            detail = (f"no cell has {subset_col} == '{subset_value}'. Present "
                      f"values: {sorted(obs[subset_col].astype(str).unique())[:12]}"
                      ) if subset_col else "the file has no cells."
            raise InputError(f"{path.name}: no cells selected -- {detail}")

        rows = np.flatnonzero(mask)
        if all_genes:
            cols, vnames = None, var.index
        else:
            pos = pd.Series(np.arange(len(var)), index=var.index.astype(str))
            present = [g for g in GENE_PANEL if g in pos.index]
            cols = pos[present].to_numpy() if present else np.array([], int)
            vnames = pd.Index(present)
        X = _read_rows(f["X"], rows, cols)
        layers = {}
        if all_genes and "layers" in f and "counts" in f["layers"]:
            layers["counts"] = _read_rows(f["layers"]["counts"], rows)
    adata = ad.AnnData(X=X, obs=obs.iloc[rows].copy(),
                       var=var if all_genes else pd.DataFrame(index=vnames),
                       layers=layers or None)
    return adata, mask


def attach_clonotypes(adata: ad.AnnData, csv_path) -> ad.AnnData:
    """Merge a side-car clonotype table (columns: cell_id, clonotype_id).

    Used where the TCR data was not written into the .h5ad -- the pan-cancer
    dataset is the one in this project that works this way.
    """
    ct = pd.read_csv(csv_path, dtype=str)
    for col in ("cell_id", CLONOTYPE_COL):
        if col not in ct.columns:
            raise InputError(
                f"{Path(csv_path).name} must have columns 'cell_id' and "
                f"'{CLONOTYPE_COL}'; found {list(ct.columns)}")
    adata.obs[CLONOTYPE_COL] = ct.set_index("cell_id")[CLONOTYPE_COL] \
                                 .reindex(adata.obs_names).values
    n = int(adata.obs[CLONOTYPE_COL].notna().sum())
    print(f"Clonotypes from {Path(csv_path).name}: {n:,} of {adata.n_obs:,} cells "
          f"have one ({n / max(adata.n_obs, 1):.1%})")
    if n == 0:
        raise InputError(
            f"none of the {adata.n_obs:,} cell IDs matched a row in "
            f"{Path(csv_path).name}. The cell_id column has to use the same "
            f"naming as adata.obs_names.")
    return adata


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def validate_genes(adata: ad.AnnData) -> list:
    """All 11 panel genes must be present. A missing gene is fatal: there is
    no reliable way to impute one, and a silently-dropped feature shifts every
    score."""
    # Duplicated names make adata[:, GENE_PANEL] ambiguous; pandas then raises
    # InvalidIndexError from inside the reindex, which tells the user nothing.
    vn = pd.Index(adata.var_names)
    dup = sorted({g for g in GENE_PANEL if int((vn == g).sum()) > 1})
    if dup:
        raise InputError(
            f"these panel genes appear more than once in .var_names: {dup}. "
            f"Which column to score would be ambiguous. De-duplicate first "
            f"(adata.var_names_make_unique() renames the copies, so decide "
            f"which one is the real measurement).")

    missing = [g for g in GENE_PANEL if g not in adata.var_names]
    if missing:
        present = [g for g in GENE_PANEL if g in adata.var_names]
        raise InputError(
            f"Input is missing {len(missing)} of the {len(GENE_PANEL)} panel genes: "
            f"{missing}. Found {len(present)}/{len(GENE_PANEL)}: {present}. All 11 "
            f"must be present, log-normalised, in adata.var_names.")
    extra = adata.n_vars - len(GENE_PANEL)
    if extra > 0:
        print(f"NOTE: input has {adata.n_vars:,} genes; only the {len(GENE_PANEL)} "
              f"panel genes are used for scoring. The rest are ignored, not deleted.")
    return list(GENE_PANEL)


def check_expression_scale(X) -> None:
    """Sanity-check the panel-gene values before they reach the model.

    NaN is FATAL. sklearn's trees accept NaN since 1.4, so a matrix with holes
    in it scores without complaint -- and the model was fitted without any, so
    those predictions are not meaningful. Everything else only warns, because
    it cannot be proven wrong from the data alone.

    The model was trained on normalize_total(1e4) + log1p, whose values cannot
    exceed about log1p(1e4) = 9.2, cannot be negative, and are not integers.
    Each of those three is checked.
    """
    vals = np.asarray(X.todense()).ravel() if sparse.issparse(X) else np.asarray(X).ravel()

    n_nan = int(np.isnan(vals).sum())
    if n_nan:
        raise InputError(
            f"panel-gene expression contains {n_nan:,} NaN value(s). The model "
            f"was fitted on complete data, and scikit-learn's trees accept NaN "
            f"silently, so this would produce predictions that look fine and "
            f"are not. Fill or drop those cells/genes before scoring.")
    n_inf = int(np.isinf(vals).sum())
    if n_inf:
        raise InputError(
            f"panel-gene expression contains {n_inf:,} infinite value(s).")

    n_neg = int((vals < 0).sum())
    if n_neg:
        print(f"WARNING: {n_neg:,} panel-gene values are NEGATIVE. log1p output "
              f"never is, so this looks like scaled or centred data (e.g. "
              f"scanpy's scale()). The model expects normalize_total + log1p; "
              f"proceeding, but the scores will not be trustworthy.")

    nz = vals[vals > 0]
    if nz.size == 0:
        return
    mx = float(nz.max())
    frac_int = float(np.mean(np.isclose(nz, np.round(nz))))
    if mx > LOGNORM_MAX_PLAUSIBLE:
        if frac_int > 0.95:
            print(f"WARNING: panel-gene values look like RAW counts -- "
                  f"{frac_int:.0%} of nonzero values are integers and the maximum "
                  f"is {mx:.1f}. The model expects log-normalised expression "
                  f"(normalize_total + log1p). Proceeding, but the scores will "
                  f"not be trustworthy.")
        else:
            print(f"WARNING: panel-gene values reach {mx:.1f}, which "
                  f"log1p-normalised data cannot (its ceiling is about "
                  f"log1p(1e4) = 9.2). This usually means normalize_total was "
                  f"applied WITHOUT log1p. Proceeding, but the scores will not "
                  f"be trustworthy.")


def write_back(path, mask, obs_out: pd.DataFrame, columns) -> None:
    """Write scores back into the input file's .obs. Cells outside the mask
    get NaN (numeric) or 'NA' (string)."""
    with h5py.File(path, "r+") as f:
        obs = read_elem(f["obs"])
        for col in columns:
            vals = obs_out[col]
            if pd.api.types.is_numeric_dtype(vals):
                obs[col] = np.nan
                obs.loc[mask, col] = vals.values
            else:
                obs[col] = "NA"
                obs.loc[mask, col] = vals.astype(str).values
                obs[col] = obs[col].astype("category")
        del f["obs"]
        write_elem(f, "obs", obs)
    print(f"Wrote {', '.join(columns)} into {Path(path).name} (.obs)")
