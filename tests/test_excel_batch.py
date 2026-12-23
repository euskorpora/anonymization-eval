"""scripts/excel_batch.py: batches delivered as two Excel files (synthetic and tagged)."""

import csv
import importlib.util
from pathlib import Path

from openpyxl import Workbook

spec = importlib.util.spec_from_file_location(
    "excel_batch", Path(__file__).resolve().parents[1] / "scripts" / "excel_batch.py"
)
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)

# Invented conversations. In the gold, rows 5-6 are swapped (a moved conversation), the
# Basque suffixes use optional letters and hyphens, and the last Basque line lost text in
# translation ("eta piko"), so it cannot be fixed.
SYN = [
    ("AGENT-1: Hola Mikel.", "AGENT-1: Kaixo Mikel."),
    ("CLIENT-1: Soy Ane, de Movistar.", "CLIENT-1: Ane naiz, Movistarreko."),
    ("AGENT-1: Un momento.", "AGENT-1: Itxaron pixka bat."),
    ("AGENT-1: Hablo con Juan.", "AGENT-1: Juanekin ari naiz."),
    ("CLIENT-1: Es Sonia Muro.", "CLIENT-1: Sonia Muro da."),
    ("CLIENT-1: Dimas Asensio.", "CLIENT-1: Dimas Asensio."),
    ("CLIENT-1: Empieza por 4383.", "CLIENT-1: 4383z hasten da."),
    ("AGENT-1: Son 30 euros y pico.", "AGENT-1: Hogeita hamar euro eta piko dira."),
]
GOLD = [
    ("AGENT-1: Hola [PER].", "AGENT-1: Kaixo [PER]."),
    ("CLIENT-1: Soy [PER], de [ORG].", "CLIENT-1: [PER] naiz, [ORG]-(e)ko."),
    ("AGENT-1: Un momento.", "AGENT-1: Itxaron pixka bat."),
    ("AGENT-1: Hablo con [PER].", "AGENT-1: [PER](e)kin ari naiz."),
    ("CLIENT-1: [PER].", "CLIENT-1: [PER]."),
    ("CLIENT-1: Es [PER].", "CLIENT-1: [PER] da."),
    ("CLIENT-1: Empieza por [CARD_PARTIAL].", "CLIENT-1: [CARD_PARTIAL]-(r)(e)z hasten da."),
    ("AGENT-1: Son [QUANTITY] euros y pico.", "AGENT-1: [QUANTITY] euro dira."),
]


def _xlsx(path, rows):
    wb = Workbook()
    ws = wb.active
    ws.append(["Fuente", "Traducción"])
    for r in rows:
        ws.append(list(r))
    wb.save(path)
    return path


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_matches_is_a_whole_line_check():
    assert eb.matches("AGENT-1: Hola Mikel.", "AGENT-1: Hola [PER].")
    assert eb.matches("AGENT-1: B Juanekin.", "AGENT-1: B [PER]ekin.")
    # extra text at the end, or a label swallowing words that the gold keeps outside
    assert not eb.matches("CLIENT-1: F da, Frantzia bezala.", "CLIENT-1: [ID] da.")
    assert not eb.matches("CLIENT-1: Bai.", "")
    # a space next to a label in the gold must be in the synthetic line too
    assert not eb.matches(
        "mezu elektronikoakisidora@example.com helbidean", "mezu elektronikoak [EMAIL] helbidean"
    )
    assert eb.matches(
        "mezu elektronikoak isidora@example.com helbidean", "mezu elektronikoak [EMAIL] helbidean"
    )


def test_resolve_suffixes():
    assert (
        eb.resolve_suffixes("Ane naiz, Movistarreko.", "[PER] naiz, [ORG]-(e)ko.")
        == "[PER] naiz, [ORG]eko."
    )
    assert (
        eb.resolve_suffixes("4383z hasten da.", "[CARD_PARTIAL]-(r)(e)z hasten da.")
        == "[CARD_PARTIAL]z hasten da."
    )
    assert (
        eb.resolve_suffixes("example puntu com-ekin", "[EMAIL_PARTIAL]-(r)ekin")
        == "[EMAIL_PARTIAL]-ekin"
    )
    assert eb.resolve_suffixes("Hogeita hamar euro eta piko.", "[QUANTITY] euro.") is None


def test_generic_lines():
    assert eb.generic("CLIENT-1: [PER].")
    assert eb.generic("CLIENT-1: Es [PER].")  # two letters: still fits many lines
    assert not eb.generic("CLIENT-1: Soy [PER], de [ORG].")


def test_prepare_fixes_order_and_suffixes_and_excludes_the_rest(tmp_path):
    syn = _xlsx(tmp_path / "s.xlsx", SYN)
    gold = _xlsx(tmp_path / "g.xlsx", GOLD)
    out = tmp_path / "prepared"
    r = eb.prepare(syn, gold, "Lote_X", out)

    assert r["rows"] == 8 and r["moved"] == 2
    es_s, es_g = _lines(out / "synthetic_es/Lote_X.txt"), _lines(out / "gold_es/Lote_X.txt")
    assert len(es_s) == len(es_g) == 8
    assert all(eb.matches(s, g) for s, g in zip(es_s, es_g))
    assert es_g[4] == "CLIENT-1: Es [PER]." and es_g[5] == "CLIENT-1: [PER]."  # back in order

    eu_s, eu_g = _lines(out / "synthetic_eu/Lote_X.txt"), _lines(out / "gold_eu/Lote_X.txt")
    assert len(eu_s) == len(eu_g) == 7  # the "eta piko" line is left out of both
    assert all(eb.matches(s, g) for s, g in zip(eu_s, eu_g))
    assert "CLIENT-1: [PER] naiz, [ORG]eko." in eu_g
    assert r["eu"]["suffixes_fixed"] == 3

    with open(out / "excluded_eu_Lote_X.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"synthetic_row": "9", "gold_row": "9", "reason": "text differs"}]
    assert (out / "excluded_es_Lote_X.csv").read_text(encoding="utf-8").count("\n") == 1


def test_different_row_counts_or_missing_column_stop(tmp_path):
    import pytest

    syn = _xlsx(tmp_path / "s.xlsx", SYN)
    with pytest.raises(SystemExit):
        eb.prepare(syn, _xlsx(tmp_path / "g.xlsx", GOLD[:-1]), "X", tmp_path / "o")
    wb = Workbook()
    wb.active.append(["Fuente"])
    wb.save(tmp_path / "bad.xlsx")
    with pytest.raises(SystemExit):
        eb.prepare(tmp_path / "bad.xlsx", syn, "X", tmp_path / "o")
