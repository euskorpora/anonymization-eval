"""Tests for scripts/perturb_gold.py: the broken predictions and their expected values."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("perturb_gold", ROOT / "scripts" / "perturb_gold.py")
pg = importlib.util.module_from_spec(spec)
sys.modules["perturb_gold"] = pg
spec.loader.exec_module(pg)

Span = pg.Span
# Two personal-data labels from the real label list
L1, L2 = [label for label in pg.BASE_LABELS if pg.label_category(label) == "pii"][:2]
TEXT = "A: Kaixo, Mikel naiz eta Bilboko etxetik deitzen dut.\nB: Zure telefonoa 600111222 da?\n"


def gold():
    m, p = TEXT.index("Mikel"), TEXT.index("600111222")
    return [Span(m, m + 5, L1, line_no=1), Span(p, p + 9, L2, line_no=2)]


def stats_for(text, spans, st):
    st.docs, st.total = 1, len(spans)
    st.pii_total = sum(pg.label_category(s.label) == "pii" for s in spans)
    st.gold_chars = sum(pg.chars(text[s.start:s.end]) for s in spans)
    st.docs_with_leak = int(st.pii_exposed > 0)
    return st


def test_extra_tags_free_words_only():
    for seed in range(20):
        pred, st = pg.perturb_extra(TEXT, gold(), random.Random(seed), 1.0)
        assert f"[{L1}]" in pred and f"[{L2}]" in pred        # gold tags kept
        assert "Mikel" not in pred and "600111222" not in pred
        assert "] [" not in pred and "]ko" not in pred         # never next to another tag
        assert st.changed == 0 and st.extra >= 1


def test_extra_expected_values():
    _pred, st = pg.perturb_extra(TEXT, gold(), random.Random(1), 1.0)
    st = stats_for(TEXT, gold(), st)
    e = pg.expected("extra", st)
    assert e["Menciones totalmente tapadas"] == 1.0 and e["Conversaciones con fuga"] == 0.0
    p = 2 / (2 + st.extra)
    assert e["F1 estricto (detección)"] == pytest.approx(2 * p / (p + 1))
    assert e["F1 estricto micro"] == pytest.approx(e["F1 estricto (detección)"])
    assert e["F2 por carácter (detección)"] < 1.0


def test_boundary_extends_to_the_next_word():
    pred, st = pg.perturb_boundary(TEXT, gold(), random.Random(1), 1.0)
    assert pred == f"A: Kaixo, [{L1}] eta Bilboko etxetik deitzen dut.\nB: Zure telefonoa [{L2}]?\n"
    assert st.changed == 2 and st.added_chars == len("naiz") + len("da")


def test_boundary_falls_back_to_the_previous_word():
    text = "A: Deitu Mikel.\n"
    pred, st = pg.perturb_boundary(text, [Span(9, 14, L1)], random.Random(1), 1.0)
    assert pred == f"A: [{L1}].\n" and st.changed == 1


def test_boundary_skips_spans_it_cannot_extend():
    text = "A: Mikel Etxeberria naiz.\n"   # two tags separated only by a space
    spans = [Span(3, 8, L1), Span(9, 19, L1)]
    pred, st = pg.perturb_boundary(text, spans, random.Random(1), 1.0)
    assert pred == f"A: [{L1}] [{L1}] naiz.\n" and st.changed == 0


def test_boundary_expected_values():
    _pred, st = pg.perturb_boundary(TEXT, gold(), random.Random(1), 0.5)
    st = stats_for(TEXT, gold(), st)
    e = pg.expected("boundary", st)
    assert e["Menciones totalmente tapadas"] == 1.0       # still fully masked
    assert e["F1 estricto (detección)"] == pytest.approx((2 - st.changed) / 2)


def test_drop_expected_values_unchanged():
    _pred, st = pg.perturb_drop(TEXT, gold(), random.Random(3), 0.5)
    st = stats_for(TEXT, gold(), st)
    r = (2 - st.changed) / 2
    assert pg.expected("drop", st)["F1 estricto (detección)"] == pytest.approx(pg.f_beta(1.0, r))