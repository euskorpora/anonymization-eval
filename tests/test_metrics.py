"""Tests de las métricas, con valores calculados a mano sobre ejemplos INVENTADOS."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import Span  # noqa: E402
from anon_eval.metrics import EvalDoc, evaluate_docs, span_metrics  # noqa: E402

TEXT = "CLIENT-1: Kaixo, Ane Agirre da, DNI 72451983K.\n"


def span(value: str, label: str, occurrence=0) -> Span:
    start = -1
    for _ in range(occurrence + 1):
        start = TEXT.index(value, start + 1)
    return Span(start, start + len(value), label)


def doc(gold, pred, source="real", doc_id="d1", text=TEXT):
    return EvalDoc(doc_id=doc_id, source=source, text=text, gold=gold, pred=pred)


# gold: "Ane Agirre" (PER) y "72451983K" (ID)
# pred: solo "Agirre" (PER), el DNI bien y "Kaixo" (ORG) de más
GOLD = [span("Ane Agirre", "PER"), span("72451983K", "ID")]
PRED = [span("Agirre", "PER"), span("72451983K", "ID"), span("Kaixo", "ORG")]


def test_detection_strict():
    m = span_metrics([doc(GOLD, PRED)])["detection"]["strict"]
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(1 / 2)


def test_detection_overlap():
    m = span_metrics([doc(GOLD, PRED)])["detection"]["overlap"]
    assert m["recall"] == pytest.approx(1.0)       # las dos menciones se pisan
    assert m["precision"] == pytest.approx(2 / 3)  # "Kaixo" no pisa nada


def test_detection_char_ignores_spaces():
    # gold: "AneAgirre" (9) + "72451983K" (9) = 18
    # pred: "Agirre" (6) + "72451983K" (9) + "Kaixo" (5) = 20; aciertos: 15
    m = span_metrics([doc(GOLD, PRED)])["detection"]["char"]
    assert m["precision"] == pytest.approx(15 / 20)
    assert m["recall"] == pytest.approx(15 / 18)


def test_char_with_spaces():
    m = span_metrics([doc(GOLD, PRED)], ignore_space=False)["detection"]["char"]
    assert m["recall"] == pytest.approx(15 / 19)  # el espacio de "Ane Agirre" cuenta


def test_classification_micro_macro_per_label():
    c = span_metrics([doc(GOLD, PRED)])["classification"]["strict"]
    assert c["micro"]["precision"] == pytest.approx(1 / 3)
    assert c["micro"]["recall"] == pytest.approx(1 / 2)
    assert c["per_label"]["ID"]["f1"] == 1.0
    assert c["per_label"]["PER"]["f1"] == 0.0
    assert c["per_label"]["ORG"]["f1"] == 0.0
    assert c["macro"]["f1"] == pytest.approx(1 / 3)


def test_wrong_type_counts_for_detection_not_classification():
    pred = [span("Ane Agirre", "ORG"), span("72451983K", "ID")]
    m = span_metrics([doc(GOLD, pred)])
    assert m["detection"]["strict"]["f1"] == 1.0
    assert m["classification"]["strict"]["micro"]["f1"] == pytest.approx(0.5)
    assert m["privacy"]["mention_coverage"] == 1.0  # tapado, aunque con tipo mal


def test_base_labels_merge_partials():
    gold = [span("72451983K", "PHONE")]
    pred = [span("72451983K", "PHONE_PARTIAL")]
    m = span_metrics([doc(gold, pred)])
    assert m["classification"]["strict"]["micro"]["f1"] == 0.0
    assert m["classification_base_labels"]["strict"]["micro"]["f1"] == 1.0


def test_privacy_coverage_and_leak():
    p = span_metrics([doc(GOLD, PRED)])["privacy"]
    assert p["mention_coverage"] == pytest.approx(1 / 2)  # "Ane" se escapa
    assert p["leaked_conversations"] == 1.0


def test_partial_mentions():
    gold = [span("72451983K", "ID_PARTIAL"), span("Ane Agirre", "PER")]
    pred = [span("Ane Agirre", "PER")]
    p = span_metrics([doc(gold, pred)])["privacy"]
    assert p["partial_mention_coverage"] == 0.0
    assert p["partial_mentions"] == 1


def test_categories_pii_and_content():
    text = "A: Ane paga 30 euros.\n"
    gold = [Span(3, 6, "PER"), Span(12, 14, "QUANTITY")]
    pred = [Span(3, 6, "PER")]
    d = doc(gold, pred, text=text)
    assert span_metrics([d], "pii")["privacy"]["mention_coverage"] == 1.0
    assert span_metrics([d], "content")["privacy"]["mention_coverage"] == 0.0


def test_perfect_and_empty_predictions():
    perfect = span_metrics([doc(GOLD, list(GOLD))])
    assert perfect["detection"]["char"]["f1"] == 1.0
    assert perfect["privacy"]["leaked_conversations"] == 0.0
    empty = span_metrics([doc(GOLD, [])])
    assert empty["detection"]["strict"]["recall"] == 0.0
    assert empty["privacy"]["mention_coverage"] == 0.0


def test_corpus_level_aggregation():
    # Se suman conteos: 2 menciones en d1 (1 tapada) + 1 en d2 (tapada) = 2/3
    d1 = doc(GOLD, [span("72451983K", "ID")], doc_id="d1")
    d2 = doc([span("Ane Agirre", "PER")], [span("Ane Agirre", "PER")], doc_id="d2")
    assert span_metrics([d1, d2])["privacy"]["mention_coverage"] == pytest.approx(2 / 3)


def test_evaluate_docs_by_source():
    results = evaluate_docs([
        doc(GOLD, list(GOLD), source="real", doc_id="a"),
        doc(GOLD, [], source="generated", doc_id="b"),
    ])
    assert results["by_source"]["real"]["summary"]["pii_mention_coverage"] == 1.0
    assert results["by_source"]["generated"]["summary"]["pii_mention_coverage"] == 0.0
    assert results["summary"]["pii_mention_coverage"] == pytest.approx(0.5)
