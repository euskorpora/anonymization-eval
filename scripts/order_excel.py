"""
Write the tagged Excel of a batch with its rows in the order of the synthetic Excel,
so the people correcting it see both files row by row.

The order is computed exactly as in excel_batch.py (realign on the Spanish column, which
must match the synthetic text). Cell formatting is kept (e.g. colours marking corrections).
Two columns are added: `fila_original` (row number in the tagged file as it came) and
`revisar` (why a row still does not match the synthetic file). A `pendientes` sheet lists
those rows, and `sin_colocar` the tagged rows that fit nowhere.

Usage (from the repo root):
  python scripts/order_excel.py --synthetic "Lote_03_sintetico.xlsx" \\
      --gold "Lote_03_etiqueta.xlsx" --out "Lote_03_etiqueta_ordenado.xlsx"
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from copy import copy
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parent))

from excel_batch import matches, read_columns, realign, resolve_suffixes  # noqa: E402

YELLOW = PatternFill("solid", start_color="FFF2CC")
NO_PAIR = "no hay fila etiquetada que encaje"


def problem(syn: dict[str, list[str]], gold: dict[str, list[str]], j: int, i: int) -> str:
    """Why gold row i does not match synthetic row j ('' if it does)."""
    reasons = []
    for lang, name in (("es", "castellano"), ("eu", "euskera")):
        s, g = syn[lang][j], gold[lang][i]
        if not (matches(s, g) or resolve_suffixes(s, g) is not None):
            reasons.append(f"el {name} no coincide con el sintético")
    return "; ".join(reasons)


def copy_cell(src, dst) -> None:
    dst.value = src.value
    if src.has_style:
        dst.font = copy(src.font)
        dst.fill = copy(src.fill)
        dst.border = copy(src.border)
        dst.alignment = copy(src.alignment)
        dst.number_format = src.number_format
        dst.protection = copy(src.protection)


def write_ordered(synthetic_xlsx: Path, gold_xlsx: Path, out: Path) -> dict:
    syn, gold = read_columns(synthetic_xlsx), read_columns(gold_xlsx)
    order = realign(syn["es"], gold["es"])

    ws_in = load_workbook(gold_xlsx).worksheets[0]
    ncol = ws_in.max_column
    wb = Workbook()
    ws = wb.active
    ws.title = ws_in.title
    for col, dim in ws_in.column_dimensions.items():
        ws.column_dimensions[col].width = dim.width
    ws.column_dimensions[ws.cell(row=1, column=ncol + 2).column_letter].width = 45

    # header
    for k in range(1, ncol + 1):
        copy_cell(ws_in.cell(row=1, column=k), ws.cell(row=1, column=k))
    for k, title in ((ncol + 1, "fila_original"), (ncol + 2, "revisar")):
        ws.cell(row=1, column=k, value=title).font = Font(bold=True)
    ws.freeze_panes = "A2"

    pending, moved = [], 0
    for j, i in enumerate(order):
        row = j + 2  # Excel row in the ordered file (1 = header)
        if i is None:
            reason = NO_PAIR
        else:
            for k in range(1, ncol + 1):
                copy_cell(ws_in.cell(row=i + 2, column=k), ws.cell(row=row, column=k))
            ws.cell(row=row, column=ncol + 1, value=i + 2)
            moved += i != j
            reason = problem(syn, gold, j, i)
        if reason:
            cell = ws.cell(row=row, column=ncol + 2, value=reason)
            cell.fill = YELLOW
            pending.append((row, None if i is None else i + 2, reason))

    p = wb.create_sheet("pendientes")
    p.append(["fila", "fila_original", "motivo"])
    for r in pending:
        p.append(list(r))

    unplaced = sorted(set(range(len(gold["es"]))) - {i for i in order if i is not None})
    if unplaced:
        u = wb.create_sheet("sin_colocar")
        u.append(["fila_original"] + [ws_in.cell(row=1, column=k).value for k in range(1, ncol + 1)])
        for i in unplaced:
            u.append([i + 2] + [ws_in.cell(row=i + 2, column=k).value for k in range(1, ncol + 1)])

    wb.save(out)
    return {"rows": len(order), "moved": moved, "pending": Counter(r[2] for r in pending),
            "unplaced": len(unplaced)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    st = write_ordered(a.synthetic, a.gold, a.out)
    print(f"Filas: {st['rows']} | cambiadas de sitio: {st['moved']} | "
          f"pendientes de revisar: {sum(st['pending'].values())} | sin colocar: {st['unplaced']}")
    for reason, n in st["pending"].most_common():
        print(f"   {n:>4}  {reason}")
    print(f"Escrito: {a.out}")


if __name__ == "__main__":
    main()