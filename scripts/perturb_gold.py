"""
Controles intermedios: genera predicciones "estropeadas a propósito" a partir
del gold y calcula qué resultados debería dar el evaluador con ellas.

Modos:
  drop      quita la etiqueta a una fracción de las menciones (el valor queda a la vista)
  swap      cambia la etiqueta de una fracción de las menciones por otra de distinto tipo
  edit      cambia el texto fuera de las etiquetas en una fracción de las líneas
  extra     etiqueta palabras que no son menciones (anonimizar de más): por cada mención,
            con probabilidad --rate, se añade una etiqueta sobre una palabra sin etiquetar
  boundary  alarga una fracción de las menciones una palabra (la siguiente o, si no se
            puede, la anterior): mismos datos tapados, pero bordes distintos

Cada conjunto (--set o "sets" de la configuración) se guarda en su propia subcarpeta
de --out, porque los nombres de archivo se repiten entre conjuntos (p. ej. es y eu).

Uso (desde la raíz del repo):
  python scripts/perturb_gold.py --config eval_config.json --mode drop --rate 0.1 --out data/pert_drop10
  python run.py evaluate --set eu data/.../synthetic_eu data/.../gold_eu --pred data/pert_drop10/eu

El script imprime el comando de evaluación de cada conjunto y los valores "esperados",
por conjunto y en total. Si no coinciden con el resumen del evaluador, hay un fallo
en el evaluador (o en el script).
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import Span, rebuild_tagged, split_lines, strip_newline  # noqa: E402
from anon_eval.cli import load_gold, sets_from_args  # noqa: E402
from anon_eval.config import LABELS, base_label, label_category  # noqa: E402

BASE_LABELS = sorted({base_label(label) for label in LABELS})
MODES = ["drop", "swap", "edit", "extra", "boundary"]

# Palabra candidata para "extra" (3 letras o más) y palabra vecina para "boundary"
WORD = re.compile(r"\w{3,}")
NEXT_WORD = re.compile(r"[ \t]+(\w[\w'-]*)")
PREV_WORD = re.compile(r"(\w[\w'-]*)[ \t]+$")


@dataclass
class Stats:
    """Lo que hace falta para calcular los valores esperados."""

    docs: int = 0
    total: int = 0          # menciones del gold
    changed: int = 0        # menciones que ya no coinciden con el gold (estricto)
    extra: int = 0          # etiquetas añadidas que no son menciones
    pii_total: int = 0
    pii_exposed: int = 0    # menciones PII que quedan (algo) a la vista
    docs_with_leak: int = 0
    gold_chars: int = 0     # caracteres del gold (sin espacios)
    lost_chars: int = 0     # caracteres del gold que dejan de estar tapados
    added_chars: int = 0    # caracteres tapados de más (sin espacios)
    edited_lines: int = 0
    docs_with_edits: int = 0
    notes: list[str] = field(default_factory=list)

    def add(self, other: "Stats") -> None:
        for name in self.__dataclass_fields__:
            if name != "notes":
                setattr(self, name, getattr(self, name) + getattr(other, name))


def chars(text: str) -> int:
    """Caracteres sin espacios (el evaluador ignora los espacios por defecto)."""
    return sum(not c.isspace() for c in text)


def f_beta(precision: float, recall: float, beta: float = 1.0) -> float:
    b2 = beta * beta
    den = b2 * precision + recall
    return 0.0 if den == 0 else (1 + b2) * precision * recall / den


# ---------------------------------------------------------------------------
# Modos: cada uno devuelve la predicción y sus Stats
# ---------------------------------------------------------------------------


def perturb_drop(text, spans, rng, rate):
    st = Stats()
    kept = [s for s in spans if rng.random() >= rate]
    dropped = [s for s in spans if s not in kept]
    st.changed = len(dropped)
    st.lost_chars = sum(chars(text[s.start:s.end]) for s in dropped)
    st.pii_exposed = sum(label_category(s.label) == "pii" for s in dropped)
    return rebuild_tagged(text, kept), st


def perturb_swap(text, spans, rng, rate):
    st = Stats()
    new_spans = []
    for s in spans:
        if rng.random() < rate:
            other = rng.choice([b for b in BASE_LABELS if b != base_label(s.label)])
            new_spans.append(Span(s.start, s.end, other))
            st.changed += 1
        else:
            new_spans.append(s)
    return rebuild_tagged(text, new_spans), st


def perturb_edit(text, spans, rng, rate):
    st = Stats()
    lines = split_lines(rebuild_tagged(text, spans))
    edited = set()
    for line_no, line in enumerate(lines, start=1):
        if rng.random() < rate:
            content, newline = strip_newline(line)
            lines[line_no - 1] = content + " eh" + newline
            edited.add(line_no)
    st.edited_lines = len(edited)
    st.docs_with_edits = int(bool(edited))
    lost = [s for s in spans if s.line_no in edited]
    st.changed = len(lost)
    st.lost_chars = sum(chars(text[s.start:s.end]) for s in lost)
    st.pii_exposed = sum(label_category(s.label) == "pii" for s in lost)
    return "".join(lines), st


def _free(text: str, start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    """[start, end) does not touch any taken span: between them there must be at least
    one character that is not a space. Two tags separated only by spaces (or glued, as
    in "[LOC]ko") would make the alignment ambiguous."""
    for a, b in taken:
        if end <= a:
            if not text[end:a].strip():
                return False
        elif start >= b:
            if not text[b:start].strip():
                return False
        else:  # overlap
            return False
    return True


def perturb_extra(text, spans, rng, rate):
    st = Stats()
    n_extra = sum(rng.random() < rate for _ in spans)
    taken = [(s.start, s.end) for s in spans]
    candidates = [m for m in WORD.finditer(text) if _free(text, m.start(), m.end(), taken)]
    rng.shuffle(candidates)
    added = []
    for m in candidates:
        if len(added) == n_extra:
            break
        if _free(text, m.start(), m.end(), taken):  # also away from the ones just added
            added.append(Span(m.start(), m.end(), rng.choice(BASE_LABELS)))
            taken.append((m.start(), m.end()))
    st.extra = len(added)
    st.added_chars = sum(chars(text[s.start:s.end]) for s in added)
    if len(added) < n_extra:
        st.notes.append(f"{n_extra - len(added)} etiquetas de más sin sitio libre")
    return rebuild_tagged(text, list(spans) + added), st


def perturb_boundary(text, spans, rng, rate):
    st = Stats()
    ordered = sorted(spans, key=lambda s: s.start)
    taken = [(s.start, s.end) for s in ordered]
    new_spans = []
    for i, s in enumerate(ordered):
        if rng.random() >= rate:
            new_spans.append(s)
            continue
        others = taken[:i] + taken[i + 1:]
        new = None
        m = NEXT_WORD.match(text, s.end)
        if m and _free(text, s.start, m.end(1), others):
            new = Span(s.start, m.end(1), s.label, s.tag_id, s.line_no)
        else:
            line_start = text.rfind("\n", 0, s.start) + 1
            m = PREV_WORD.search(text, line_start, s.start)
            if m and _free(text, m.start(1), s.end, others):
                new = Span(m.start(1), s.end, s.label, s.tag_id, s.line_no)
        if new is None:
            new_spans.append(s)
            continue
        new_spans.append(new)
        taken[i] = (new.start, new.end)
        st.changed += 1
        st.added_chars += chars(text[new.start:new.end]) - chars(text[s.start:s.end])
    return rebuild_tagged(text, new_spans), st


PERTURB = {"drop": perturb_drop, "swap": perturb_swap, "edit": perturb_edit,
           "extra": perturb_extra, "boundary": perturb_boundary}


# ---------------------------------------------------------------------------
# Valores esperados
# ---------------------------------------------------------------------------


def expected(mode: str, st: Stats) -> dict[str, float]:
    """Valores del resumen del evaluador que deberían salir con estas predicciones."""
    t = st.total
    coverage = 1 - st.pii_exposed / st.pii_total if st.pii_total else 1.0
    leaks = st.docs_with_leak / st.docs if st.docs else 0.0
    # Detección estricta (sin tipo): aciertos = menciones con los mismos bordes
    if mode == "swap":
        p_det = r_det = 1.0
    elif mode == "boundary":
        p_det = r_det = (t - st.changed) / t if t else 1.0
    else:  # drop, edit, extra
        p_det = t / (t + st.extra) if t + st.extra else 1.0
        r_det = (t - st.changed) / t if t else 1.0
    # Clasificación estricta micro: además, la misma etiqueta
    if mode == "swap":
        p_cls = r_cls = (t - st.changed) / t if t else 1.0
    else:
        p_cls, r_cls = p_det, r_det
    # Por carácter (sin espacios): lo tapado de más baja la precisión, lo destapado el recall
    g = st.gold_chars
    den = g - st.lost_chars + st.added_chars
    p_chr = (g - st.lost_chars) / den if den else (1.0 if not g else 0.0)
    r_chr = (g - st.lost_chars) / g if g else 1.0
    return {
        "Menciones totalmente tapadas": coverage,
        "Conversaciones con fuga": leaks,
        "F1 estricto (detección)": f_beta(p_det, r_det),
        "F2 por carácter (detección)": f_beta(p_chr, r_chr, 2.0),
        "F1 estricto micro": f_beta(p_cls, r_cls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", dest="sets", action="append", nargs="+", default=None, metavar="ARG")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--rate", type=float, default=0.1, help="Fracción a estropear (0.1 = 10 %%)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True,
                        help="Carpeta donde guardar las predicciones (una subcarpeta por conjunto)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    per_set: dict[str, Stats] = {}
    commands = []

    for data_set in sets_from_args(args.sets, args.config):
        docs, _ = load_gold(data_set)
        out_dir = args.out / data_set.name
        out_dir.mkdir(parents=True, exist_ok=True)
        st_set = Stats()
        for doc in docs:
            prediction, st = PERTURB[args.mode](doc.text, doc.gold, rng, args.rate)
            st.docs = 1
            st.total = len(doc.gold)
            st.pii_total = sum(label_category(s.label) == "pii" for s in doc.gold)
            st.gold_chars = sum(chars(doc.text[s.start:s.end]) for s in doc.gold)
            st.docs_with_leak = int(st.pii_exposed > 0)
            st_set.add(st)
            st_set.notes += st.notes
            with open(out_dir / doc.doc_id, "w", encoding="utf-8", newline="") as f:
                f.write(prediction)
        per_set[data_set.name] = st_set
        commands.append(f"python run.py evaluate --set {data_set.name} {data_set.synthetic} "
                        f"{data_set.gold} --pred {out_dir}")

    total = Stats()
    for st in per_set.values():
        total.add(st)

    print()
    print("=" * 80)
    print(f"PREDICCIONES ESTROPEADAS: modo '{args.mode}', {args.rate:.0%}")
    print("=" * 80)
    for name, st in per_set.items():
        line = f"[{name}] menciones: {st.total} | modificadas: {st.changed}"
        if args.mode == "extra":
            line += f" | etiquetas de más: {st.extra}"
        if args.mode == "edit":
            line += f" | líneas cambiadas: {st.edited_lines} en {st.docs_with_edits} documentos"
        print(line)
        for note in sorted(set(st.notes)):
            print(f"   aviso: {note}")
    print()
    print("Comandos para evaluar cada conjunto:")
    for c in commands:
        print(f"  {c}")
    print()
    print("Valores ESPERADOS en el resumen del evaluador (columna global):")
    names = list(per_set) + (["TOTAL"] if len(per_set) > 1 else [])
    stats = list(per_set.values()) + ([total] if len(per_set) > 1 else [])
    table = [expected(args.mode, st) for st in stats]
    print("  " + " " * 32 + "".join(f"{n:>10}" for n in names))
    for metric in table[0]:
        print(f"  {metric:<32}" + "".join(f"{row[metric]:>10.3f}" for row in table))
    if args.mode == "boundary":
        print("  (En el JSON de --out, la detección por solapamiento debe dar 1.000)")
    print()
    print("Puede haber diferencias mínimas en el tercer decimal por las líneas ambiguas.")
    print("=" * 80)


if __name__ == "__main__":
    main()