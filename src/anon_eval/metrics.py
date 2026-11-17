from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable

from .align import Span
from .config import base_label, is_partial, label_category


# ============================================================
# MÉTRICAS
# ============================================================
#
# Subtareas A y B (spans):
#   - Criterios de acierto: estricto (mismos límites), solapamiento (los
#     spans se pisan) y carácter (posición a posición).
#   - Sin tipo (detección) y con tipo (clasificación): micro, macro y por
#     etiqueta. "typed_base" une cada etiqueta con su parcial
#     (PHONE_PARTIAL -> PHONE).
#   - Privacidad: cobertura completa de menciones y de menciones parciales,
#     y % de conversaciones con alguna fuga. Para estas métricas cualquier
#     etiqueta tapa, aunque su tipo sea incorrecto.
#
# Todas las métricas se agregan sobre el corpus (sumando conteos), no
# promediando por documento.


@dataclass
class EvalDoc:
    doc_id: str
    source: str
    text: str          # sintético: lo que recibió el modelo
    gold: list[Span]
    pred: list[Span]


# ============================================================
# CONTEOS
# ============================================================

@dataclass
class Counts:
    n_gold: int = 0
    n_pred: int = 0
    tp_gold: int = 0  # elementos del gold acertados (para recall)
    tp_pred: int = 0  # elementos predichos acertados (para precisión)

    def add(self, other: "Counts") -> None:
        self.n_gold += other.n_gold
        self.n_pred += other.n_pred
        self.tp_gold += other.tp_gold
        self.tp_pred += other.tp_pred

    def scores(self) -> dict | None:
        if self.n_gold == 0 and self.n_pred == 0:
            return None
        precision = self.tp_pred / self.n_pred if self.n_pred else 0.0
        recall = self.tp_gold / self.n_gold if self.n_gold else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f_beta(precision, recall, 1.0),
            "f2": f_beta(precision, recall, 2.0),
            "support": self.n_gold,
            "predicted": self.n_pred,
        }


def f_beta(precision: float, recall: float, beta: float) -> float:
    if precision == 0 and recall == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


# ============================================================
# CRITERIOS DE ACIERTO (un documento)
# ============================================================

LabelFn = Callable[[str], str]


def _strict(gold: list[Span], pred: list[Span], label_fn: LabelFn | None) -> Counts:
    def key(s: Span):
        return (s.start, s.end, label_fn(s.label)) if label_fn else (s.start, s.end)

    gold_keys, pred_keys = Counter(map(key, gold)), Counter(map(key, pred))
    tp = sum((gold_keys & pred_keys).values())
    return Counts(len(gold), len(pred), tp, tp)


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _count_overlapping(spans: list[Span], others: list[Span], label_fn: LabelFn | None) -> int:
    """Cuántos de `spans` se pisan con algún span de `others` (compatible)."""
    if not spans or not others:
        return 0

    others = sorted(others, key=lambda s: s.start)
    starts = [s.start for s in others]
    max_length = max(s.end - s.start for s in others)
    count = 0

    for span in spans:
        # Candidatos: empiezan antes de que acabe `span` y no tan atrás como
        # para no llegar a él.
        index = bisect_left(starts, span.end) - 1
        while index >= 0 and starts[index] > span.start - max_length:
            other = others[index]
            if _overlaps(span, other) and (
                label_fn is None or label_fn(span.label) == label_fn(other.label)
            ):
                count += 1
                break
            index -= 1

    return count


def _overlap(gold: list[Span], pred: list[Span], label_fn: LabelFn | None) -> Counts:
    return Counts(
        n_gold=len(gold),
        n_pred=len(pred),
        tp_gold=_count_overlapping(gold, pred, label_fn),
        tp_pred=_count_overlapping(pred, gold, label_fn),
    )


def _positions(text: str, span: Span, ignore_space: bool) -> range | list[int]:
    if not ignore_space:
        return range(span.start, span.end)
    return [i for i in range(span.start, span.end) if not text[i].isspace()]


def _position_labels(text: str, spans: list[Span], ignore_space: bool, label_fn: LabelFn) -> dict[int, str]:
    labels = {}
    for span in spans:
        for i in _positions(text, span, ignore_space):
            labels[i] = label_fn(span.label)
    return labels


def _char(text: str, gold: list[Span], pred: list[Span], label_fn: LabelFn | None, ignore_space: bool) -> Counts:
    fn = label_fn or (lambda _: "")
    gold_pos = _position_labels(text, gold, ignore_space, fn)
    pred_pos = _position_labels(text, pred, ignore_space, fn)
    tp = sum(1 for i, label in gold_pos.items() if pred_pos.get(i) == label)
    return Counts(len(gold_pos), len(pred_pos), tp, tp)


def _char_by_label(text: str, gold: list[Span], pred: list[Span], label_fn: LabelFn, ignore_space: bool) -> dict[str, Counts]:
    gold_pos = _position_labels(text, gold, ignore_space, label_fn)
    pred_pos = _position_labels(text, pred, ignore_space, label_fn)
    n_gold, n_pred = Counter(gold_pos.values()), Counter(pred_pos.values())
    tp = Counter(label for i, label in gold_pos.items() if pred_pos.get(i) == label)
    return {
        label: Counts(n_gold[label], n_pred[label], tp[label], tp[label])
        for label in set(n_gold) | set(n_pred)
    }


def _by_label(gold: list[Span], pred: list[Span], label_fn: LabelFn, matcher) -> dict[str, Counts]:
    labels = {label_fn(s.label) for s in gold} | {label_fn(s.label) for s in pred}
    return {
        label: matcher(
            [s for s in gold if label_fn(s.label) == label],
            [s for s in pred if label_fn(s.label) == label],
            label_fn,
        )
        for label in labels
    }


# ============================================================
# AGREGACIÓN SOBRE EL CORPUS
# ============================================================

def _filter(spans: list[Span], category: str) -> list[Span]:
    if category == "all":
        return spans
    return [s for s in spans if label_category(s.label) == category]


def _typed_block(per_label: dict[str, Counts]) -> dict:
    micro = Counts()
    for counts in per_label.values():
        micro.add(counts)
    scores = {label: c.scores() for label, c in sorted(per_label.items())}
    valid = [s for s in scores.values() if s is not None]
    macro = None
    if valid:
        macro = {k: sum(s[k] for s in valid) / len(valid) for k in ("precision", "recall", "f1")}
        macro["labels"] = len(valid)
    return {"micro": micro.scores(), "macro": macro, "per_label": scores}


def span_metrics(docs: list[EvalDoc], category: str = "all", ignore_space: bool = True) -> dict | None:
    """Métricas de spans (subtareas A y B) para una categoría de etiquetas.

    category: "all", "pii" o "content". Gold y predicción se filtran por
    la categoría de su etiqueta.
    """
    identity: LabelFn = lambda label: label  # noqa: E731

    untyped = {"strict": Counts(), "overlap": Counts(), "char": Counts()}
    typed = {name: defaultdict(Counts) for name in ("strict", "overlap", "char")}
    typed_base = {name: defaultdict(Counts) for name in ("strict", "overlap", "char")}

    mentions = covered = 0
    partial_mentions = partial_covered = 0
    docs_with_gold = leaked_docs = 0

    for doc in docs:
        gold = _filter(doc.gold, category)
        pred = _filter(doc.pred, category)

        untyped["strict"].add(_strict(gold, pred, None))
        untyped["overlap"].add(_overlap(gold, pred, None))
        untyped["char"].add(_char(doc.text, gold, pred, None, ignore_space))

        for label_fn, target in ((identity, typed), (base_label, typed_base)):
            for name, matcher in (("strict", _strict), ("overlap", _overlap)):
                for label, counts in _by_label(gold, pred, label_fn, matcher).items():
                    target[name][label].add(counts)
            for label, counts in _char_by_label(doc.text, gold, pred, label_fn, ignore_space).items():
                target["char"][label].add(counts)

        # Privacidad: cualquier etiqueta del modelo tapa, sea del tipo que sea.
        masked = {i for s in doc.pred for i in range(s.start, s.end)}
        doc_leaked = False

        for span in gold:
            positions = _positions(doc.text, span, ignore_space) or range(span.start, span.end)
            is_covered = all(i in masked for i in positions)

            mentions += 1
            covered += is_covered
            if is_partial(span.label):
                partial_mentions += 1
                partial_covered += is_covered

            doc_leaked = doc_leaked or not is_covered

        if gold:
            docs_with_gold += 1
            leaked_docs += doc_leaked

    if mentions == 0 and untyped["strict"].n_pred == 0:
        return None

    return {
        "detection": {name: c.scores() for name, c in untyped.items()},
        "classification": {name: _typed_block(per_label) for name, per_label in typed.items()},
        "classification_base_labels": {name: _typed_block(per_label) for name, per_label in typed_base.items()},
        "privacy": {
            "mention_coverage": ratio(covered, mentions),
            "partial_mention_coverage": ratio(partial_covered, partial_mentions),
            "leaked_conversations": ratio(leaked_docs, docs_with_gold),
            "mentions": mentions,
            "partial_mentions": partial_mentions,
            "conversations_with_entities": docs_with_gold,
            "conversations_leaked": leaked_docs,
        },
    }


# ============================================================
# INFORME COMPLETO
# ============================================================

CATEGORIES = ("all", "pii", "content")


def evaluate_docs(docs: list[EvalDoc], ignore_space: bool = True) -> dict:
    """Todas las métricas: global, por categoría y por origen."""

    def block(subset: list[EvalDoc]) -> dict:
        result = {
            "spans": {c: span_metrics(subset, c, ignore_space) for c in CATEGORIES},
            "documents": len(subset),
        }
        result["summary"] = summarize(result)
        return result

    sources = sorted({doc.source for doc in docs})
    overall = block(docs)

    return {
        "summary": overall["summary"],
        "overall": overall,
        "by_source": {source: block([d for d in docs if d.source == source]) for source in sources},
    }


def _get(data: dict | None, *keys):
    for key in keys:
        if data is None:
            return None
        data = data.get(key)
    return data


def summarize(block: dict) -> dict:
    """Métricas principales del benchmark."""
    spans_all, spans_pii = block["spans"]["all"], block["spans"]["pii"]
    return {
        # Privacidad (PII): menciones totalmente tapadas y fugas.
        "pii_mention_coverage": _get(spans_pii, "privacy", "mention_coverage"),
        "pii_leaked_conversations": _get(spans_pii, "privacy", "leaked_conversations"),
        # Detección (sin tipo).
        "detection_strict_f1": _get(spans_all, "detection", "strict", "f1"),
        "detection_char_f2": _get(spans_all, "detection", "char", "f2"),
        # Clasificación (con tipo).
        "classification_strict_micro_f1": _get(spans_all, "classification", "strict", "micro", "f1"),
        "classification_strict_macro_f1": _get(spans_all, "classification", "strict", "macro", "f1"),
    }
