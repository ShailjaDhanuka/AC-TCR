"""
clono_workbook.py

Writes the per-clonotype cell-call workbook for one learner, in the same
layout as to_delete_later/per_clonotype_cell_calls.xlsx (the Random Forest
original): a "per clonotype" sheet of 118 rows x 15 columns and a "summary"
sheet. model_comparison_clonotype.py calls write_workbook() once per arm.

Static values throughout, no formulas. Every number here comes out of
scikit-learn and is already final; a spreadsheet formula could not recompute a
cross-validated probability, so a formula would only restate a constant and
invite someone to edit an input cell that does not exist. LibreOffice is not
installed on this machine either, so a formula could not be verified before
shipping.
"""

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ARIAL = "Arial"
HEADER_FILL = "31506E"
MISS_FILL = "FCE4E4"     # a clonotype the model called wrongly
SPLIT_FILL = "FFF4D6"    # a clonotype whose own cells disagree with each other
HROW = 4                 # the header row; data starts at HROW + 1

HEAD = ["clonotype_id", "patient", "n_cells", "true label", "cells called TR (0.5)",
        "cells called NTR (0.5)", "% cells TR (0.5)", "clonotype score (mean P_TR)",
        "SD", "min P_TR", "max P_TR", "clonotype call", "clonotype correct?",
        "all cells agree?", "clone_size"]
WIDTHS = [24, 11, 9, 10, 12, 12, 11, 14, 8, 9, 9, 12, 12, 11, 10]

ARM_LABEL = {
    "random_forest": "Random Forest",
    "gbt": "Gradient-boosted trees (sklearn)",
    "xgboost": "XGBoost",
    "elasticnet_lr": "Elastic-net logistic regression",
    "logistic": "Logistic regression (unpenalised)",
}


def write_workbook(clono, oof, arm, head, out_path, clonotype_col="clonotype_id"):
    """clono: one row per clonotype from score_arm(). oof: the per-cell
    out-of-fold predictions behind it. head: score_arm()'s headline dict."""
    t = clono.copy()
    t["true_label"] = t["y_true"].map({1: "TR", 0: "NTR"})
    t["call_short"] = t["call"].str[:4].map({"Reac": "TR", "Non-": "NTR"})
    t = t.sort_values(["patient", "n_cells"], ascending=[True, False])
    label = ARM_LABEL.get(arm, arm)

    wb = Workbook()
    ws = wb.active
    ws.title = "per clonotype"

    ws["A1"] = (f"Per-clonotype breakdown of cell-level predictions -- {label} -- "
                f"LOGO-CV out-of-fold (n=118 clonotype label set, "
                f"{len(oof):,} clonotype-assigned held-out cells)")
    ws["A1"].font = Font(name=ARIAL, size=11, bold=True)
    ws["A2"] = ("Ground-truth label is carried by the clonotype, so every cell in a clonotype "
                "shares it. Cell calls in this sheet use P_TR >= 0.5. The clonotype call uses "
                f"the mean of its cells' P_TR against {head['fj_threshold']:.3f}, this model's "
                "own Fisher-Jenks break on the clonotype-score distribution -- which is how "
                "predicTCR report theirs.")
    ws["A2"].font = Font(name=ARIAL, size=9, italic=True, color="595959")

    thin = Side(style="thin", color="D9D9D9")
    for j, h in enumerate(HEAD, start=1):
        c = ws.cell(row=HROW, column=j, value=h)
        c.font = Font(name=ARIAL, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=HEADER_FILL)
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    ws.row_dimensions[HROW].height = 42

    miss_fill = PatternFill("solid", fgColor=MISS_FILL)
    split_fill = PatternFill("solid", fgColor=SPLIT_FILL)

    for i, r in enumerate(t.itertuples(index=False), start=HROW + 1):
        n, tr = int(r.n_cells), int(r.cells_ge_half)
        correct = r.call_short == r.true_label
        vals = [getattr(r, clonotype_col), r.patient, n, r.true_label, tr, n - tr,
                tr / n, round(float(r.score), 4),
                None if pd.isna(r.score_sd) else round(float(r.score_sd), 4),
                round(float(r.score_min), 4), round(float(r.score_max), 4),
                r.call_short, "ok" if correct else "MISS",
                "yes" if tr in (0, n) else "split",
                None if pd.isna(r.clone_size) else int(r.clone_size)]
        for j, v in enumerate(vals, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=ARIAL, size=10)
            c.border = Border(bottom=thin)
            if j >= 3:
                c.alignment = Alignment(horizontal="center")
        ws.cell(row=i, column=7).number_format = "0%"
        for j in (8, 9, 10, 11):
            ws.cell(row=i, column=j).number_format = "0.000"
        if not correct:
            for j in range(1, len(HEAD) + 1):
                ws.cell(row=i, column=j).fill = miss_fill
        elif 0 < tr < n:
            ws.cell(row=i, column=7).fill = split_fill

    ws.freeze_panes = f"A{HROW + 1}"
    ws.auto_filter.ref = f"A{HROW}:{get_column_letter(len(HEAD))}{HROW + len(t)}"
    for j, w in enumerate(WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w

    _summary_sheet(wb, t, oof, label, head)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def _summary_sheet(wb, t, oof, label, head):
    s = wb.create_sheet("summary")
    s["A1"] = f"Summary -- {label}"
    s["A1"].font = Font(name=ARIAL, size=12, bold=True)

    hit = t["call_short"] == t["true_label"]
    multi = t[t["n_cells"] > 1]
    split = multi[(multi["cells_ge_half"] > 0) & (multi["cells_ge_half"] < multi["n_cells"])]
    rows = [
        ("clonotypes", len(t)),
        ("  labelled TR", int((t["true_label"] == "TR").sum())),
        ("  labelled NTR", int((t["true_label"] == "NTR").sum())),
        ("cells with a clonotype", int(t["n_cells"].sum())),
        ("", ""),
        ("clonotypes called correctly", int(hit.sum())),
        ("clonotypes called wrongly", int((~hit).sum())),
        ("clonotype accuracy", float(hit.mean())),
        ("", ""),
        ("clonotype AUC (pooled, 118)", float(head["pooled_auc"])),
        ("clonotype AUC (macro, 7 patients)", float(head["macro_auc"])),
        ("Fisher-Jenks break", float(head["fj_threshold"])),
        ("best accuracy at any threshold", float(head["best_accuracy_any_threshold"])),
        ("", ""),
        ("multi-cell clonotypes", len(multi)),
        ("  all their cells agree", len(multi) - len(split)),
        ("  cells split across the 0.5 cut", len(split)),
        ("  share split", len(split) / len(multi) if len(multi) else float("nan")),
        ("", ""),
        ("false positives (NTR called TR)", int(((t["true_label"] == "NTR") & ~hit).sum())),
        ("false negatives (TR called NTR)", int(((t["true_label"] == "TR") & ~hit).sum())),
        ("", ""),
        ("predicTCR, same unit: accuracy", 0.8814),
        ("predicTCR, same unit: macro AUC", 0.796),
    ]
    for i, (lab, v) in enumerate(rows, start=3):
        s.cell(row=i, column=1, value=lab).font = Font(
            name=ARIAL, size=10, bold=bool(lab) and not lab.startswith(" "))
        if v != "":
            c = s.cell(row=i, column=2, value=v)
            c.font = Font(name=ARIAL, size=10)
            c.alignment = Alignment(horizontal="center")
            if "accuracy" in lab or "share" in lab:
                c.number_format = "0.0%"
            elif "AUC" in lab or "break" in lab:
                c.number_format = "0.000"
    s.column_dimensions["A"].width = 34
    s.column_dimensions["B"].width = 12

    note = s.cell(row=len(rows) + 5, column=1)
    note.value = ("Source: model_comparison_clonotype.py, patient-level LOGO-CV on "
                  "final_dataset/pdac_training/pdac_training_cd8_final.h5ad, label column "
                  "'Reactivity (n=118)'. Clonotype score = mean of its cells' out-of-fold "
                  "P_TR; the break is Fisher-Jenks on that score distribution, refit per "
                  "model. 'best accuracy at any threshold' is an optimistic in-sample bound "
                  "(chosen with labels in hand) and bounds what thresholding costs -- it is "
                  "not a headline number.")
    note.font = Font(name=ARIAL, size=9, italic=True, color="595959")
    note.alignment = Alignment(wrap_text=True, vertical="top")
