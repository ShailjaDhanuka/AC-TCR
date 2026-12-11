"""
test_input_contract.py -- what the pipeline must do with malformed input.

Every case here is a mistake a user can plausibly make. The requirement is
never "it works", it is "it either works correctly or says why not" -- a bad
input must not produce a plausible-looking number.

Needs the example dataset. Build it first:
    python examples/make_example_dataset.py
Skipped (not failed) when it is absent, so a fresh clone can run the suite.
"""
from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from actcr.activation import ACTIVATION_GENES
from actcr.data import InputError
from actcr.model import score_cells
from actcr.panel import GENE_PANEL

MODEL = REPO / "models" / "random_forest_11gene.joblib"
EXAMPLE = REPO / "examples" / "final_dataset" / "example" / "example_allcells_final.h5ad"

failures: list[str] = []


def _run(fn):
    """(status, stdout). status is 'scored', 'InputError' or another exception."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = fn()
        return "scored", buf.getvalue(), out
    except InputError as e:
        return "InputError", buf.getvalue(), str(e)
    except Exception as e:                       # noqa: BLE001
        return type(e).__name__, buf.getvalue(), str(e)


def expect(name, kind, fn):
    """kind: 'ok' must score, 'error' must raise, 'warn' must score AND warn."""
    status, out, payload = _run(fn)
    if kind == "ok":
        good = status == "scored"
    elif kind == "error":
        good = status != "scored"
    else:
        good = status == "scored" and "WARNING" in out
    print(f"  {'ok  ' if good else 'FAIL'}  {name}")
    if not good:
        failures.append(f"{name}: expected {kind}, got {status} ({str(payload)[:90]})")
    return payload


def main() -> int:
    if not EXAMPLE.exists():
        print(f"SKIP -- {EXAMPLE.relative_to(REPO)} not built.")
        print("       python examples/make_example_dataset.py")
        return 0

    base = ad.read_h5ad(EXAMPLE)
    A = base[:300].copy()
    panel = lambda: A[:, list(GENE_PANEL)].copy()       # noqa: E731
    sc = lambda a: score_cells(a, MODEL)[0]             # noqa: E731

    print("\nGENE ORDER -- the model indexes features positionally, so a")
    print("reordered matrix must give identical scores, never silent drift.")
    ref = sc(A.copy())

    def same_as_ref(a):
        s = sc(a)
        common = ref.index.intersection(s.index)
        d = float(np.max(np.abs(ref.loc[common].values - s.loc[common].values)))
        assert d == 0.0, f"scores drifted by {d:g}"
        return s

    rng = np.random.default_rng(0)
    expect("all gene columns shuffled", "ok",
           lambda: same_as_ref(A[:, rng.permutation(A.n_vars)].copy()))
    expect("panel genes reversed", "ok", lambda: same_as_ref(
        A[:, list(reversed(GENE_PANEL))
          + [g for g in A.var_names if g not in GENE_PANEL]].copy()))
    expect("only the 11 panel genes", "ok", lambda: same_as_ref(panel()))
    expect("dense X instead of sparse", "ok",
           lambda: same_as_ref(_with_X(panel(), _dense)))
    expect("CSC instead of CSR", "ok",
           lambda: same_as_ref(_with_X(panel(), sparse.csc_matrix)))

    print("\nMISSING OR AMBIGUOUS GENES -- must be fatal, never imputed.")
    expect("one panel gene missing", "error", lambda: sc(
        A[:, [g for g in A.var_names if g != "CXCL13"]].copy()))
    expect("gene names lowercased", "error", lambda: sc(_renamed(panel(), str.lower)))
    expect("gene names with trailing space", "error",
           lambda: sc(_renamed(panel(), lambda g: g + " ")))
    expect("a panel gene duplicated", "error", lambda: sc(_duplicate_cd74()))

    print("\nWRONG SCALE -- cannot be proven from the data, so these warn.")
    expect("raw counts", "warn", lambda: sc(
        _with_X(panel(), lambda X: sparse.csr_matrix(np.round(np.expm1(_dense(X)) * 30)))))
    expect("normalised but not log1p'd", "warn", lambda: sc(
        _with_X(panel(), lambda X: sparse.csr_matrix(_dense(X) * 1000))))
    expect("negative (scaled/centred) values", "warn", lambda: sc(
        _with_X(panel(), lambda X: _poke(_dense(X), -5.0))))

    print("\nUNUSABLE NUMBERS -- scikit-learn's trees accept NaN, so we must not.")
    expect("NaN in a panel gene", "error",
           lambda: sc(_with_X(panel(), lambda X: _poke(_dense(X), np.nan))))
    expect("Inf in a panel gene", "error",
           lambda: sc(_with_X(panel(), lambda X: _poke(_dense(X), np.inf))))

    print("\nACTIVATION SCORING -- a different gene set and a ranking background.")
    from actcr.activation import UCELL_MAXRANK
    print(f"  (UCell maxRank = {UCELL_MAXRANK}; a smaller background compresses "
          f"the score distribution)")
    sig_absent = [g for g in ACTIVATION_GENES if g not in set(A.var_names)]
    print(f"  ok    example carries all 12 signature genes: {not sig_absent}")
    if sig_absent:
        failures.append(f"example lacks signature genes {sig_absent}")
    n_genes = base.n_vars
    good = n_genes >= UCELL_MAXRANK
    print(f"  {'ok  ' if good else 'FAIL'}  example background {n_genes:,} genes "
          f">= maxRank {UCELL_MAXRANK:,}")
    if not good:
        failures.append(f"example background {n_genes} < maxRank {UCELL_MAXRANK}")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("input contract: all cases behave as required")
    return 0


# -- small helpers kept at the bottom so the cases above read as a list ------
def _dense(X):
    return np.asarray(X.todense()) if sparse.issparse(X) else np.asarray(X, dtype=float)


def _with_X(a, fn):
    a.X = fn(a.X)
    return a


def _poke(X, value, i=0, j=0):
    X = X.copy()
    X[i, j] = value
    return X


def _renamed(a, fn):
    a.var_names = pd.Index([fn(g) for g in a.var_names], dtype=object)
    return a


def _duplicate_cd74():
    a = ad.read_h5ad(EXAMPLE)[:300, list(GENE_PANEL)].copy()
    X = _dense(a.X)
    k = list(a.var_names).index("CD74")
    b = ad.AnnData(X=sparse.csr_matrix(np.hstack([X, X[:, [k]]])), obs=a.obs.copy())
    b.var_names = pd.Index(list(a.var_names) + ["CD74"], dtype=object)
    return b


if __name__ == "__main__":
    raise SystemExit(main())
