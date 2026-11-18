"""
Controles intermedios: genera predicciones "estropeadas a propósito" a partir
del gold y calcula qué resultados debería dar el evaluador con ellas.

Modos:
  drop   quita la etiqueta a una fracción de las menciones (el valor queda a la vista)
  swap   cambia la etiqueta de una fracción de las menciones por otra de distinto tipo
  edit   cambia el texto fuera de las etiquetas en una fracción de las líneas

Uso (desde la raíz del repo):
  python scripts/perturb_gold.py --config eval_config.json --mode drop --rate 0.1 --out data/pred_drop10
  python run.py evaluate --config eval_config.json --pred data/pred_drop10

Y se comparan los valores "esperados" que imprime este script con el resumen
del evaluador. Si no coinciden, hay un fallo en el evaluador (o en el script).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import Span, rebuild_tagged, split_lines, strip_newline  # noqa: E402
from anon_eval.cli import load_gold, sets_from_args  # noqa: E402
from anon_eval.config import LABELS, base_label, label_category  # noqa: E402

BASE_LABELS = sorted({base_label(label) for label in LABELS})


def f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", dest="sets", action="append", nargs="+", default=None, metavar="ARG")
    parser.add_argument("--mode", choices=["drop", "swap", "edit"], required=True)
    parser.add_argument("--rate", type=float, default=0.1, help="Fracción a estropear (0.1 = 10 %%)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="Carpeta donde guardar las predicciones")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    total = changed = 0          # todas las menciones
    pii_total = pii_exposed = 0  # menciones PII y cuántas quedan a la vista
    edited_lines = docs_with_edits = 0

    for data_set in sets_from_args(args.sets, args.config):
        docs, _ = load_gold(data_set)

        for doc in docs:
            spans = doc.gold

            if args.mode == "drop":
                kept = [s for s in spans if rng.random() >= args.rate]
                dropped = [s for s in spans if s not in kept]
                prediction = rebuild_tagged(doc.text, kept)
                changed += len(dropped)
                pii_exposed += sum(label_category(s.label) == "pii" for s in dropped)

            elif args.mode == "swap":
                new_spans = []
                for s in spans:
                    if rng.random() < args.rate:
                        other = rng.choice([b for b in BASE_LABELS if b != base_label(s.label)])
                        new_spans.append(Span(s.start, s.end, other))
                        changed += 1
                    else:
                        new_spans.append(s)
                prediction = rebuild_tagged(doc.text, new_spans)

            else:  # edit
                lines = split_lines(rebuild_tagged(doc.text, spans))
                edited = set()
                for line_no, line in enumerate(lines, start=1):
                    if rng.random() < args.rate:
                        content, newline = strip_newline(line)
                        lines[line_no - 1] = content + " eh" + newline
                        edited.add(line_no)
                prediction = "".join(lines)
                edited_lines += len(edited)
                docs_with_edits += bool(edited)
                lost = [s for s in spans if s.line_no in edited]
                changed += len(lost)
                pii_exposed += sum(label_category(s.label) == "pii" for s in lost)

            total += len(spans)
            pii_total += sum(label_category(s.label) == "pii" for s in spans)

            with open(args.out / doc.doc_id, "w", encoding="utf-8", newline="") as f:
                f.write(prediction)

    print()
    print("=" * 80)
    print(f"PREDICCIONES ESTROPEADAS: modo '{args.mode}', {args.rate:.0%}")
    print("=" * 80)
    print(f"Guardadas en: {args.out}")
    print(f"Menciones: {total} | modificadas: {changed}")
    if args.mode == "edit":
        print(f"Líneas cambiadas: {edited_lines} en {docs_with_edits} documentos")
    print()
    print("Valores ESPERADOS en el resumen del evaluador (columna global):")

    coverage = 1 - pii_exposed / pii_total if pii_total else 1.0
    if args.mode == "swap":
        print(f"  Menciones totalmente tapadas   {1:.3f}")
        print(f"  F1 estricto (detección)        {1:.3f}")
        print(f"  F1 estricto micro              {f1((total - changed) / total, (total - changed) / total):.3f}")
    else:
        recall = (total - changed) / total
        print(f"  Menciones totalmente tapadas   {coverage:.3f}")
        print(f"  F1 estricto (detección)        {f1(1.0, recall):.3f}")
        print(f"  F1 estricto micro              {f1(1.0, recall):.3f}")
    if args.mode == "edit":
        print(f"  Aviso: {docs_with_edits} predicciones cambian texto en {edited_lines} líneas")
    print()
    print("Puede haber diferencias mínimas en el tercer decimal por las líneas ambiguas.")
    print("=" * 80)


if __name__ == "__main__":
    main()