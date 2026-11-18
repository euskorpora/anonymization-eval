"""
Muestra las líneas ambiguas del gold y los dos cortes posibles de cada una.

Uso (desde la raíz del repo):
  python scripts/show_ambiguous.py --config eval_config.json

Para cada línea ambigua imprime la línea etiquetada y qué valor se lleva cada
etiqueta con el corte corto (el que usa el evaluador) y con el corte largo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import (  # noqa: E402
    _line_regex, align, find_tags, read_text, split_lines, strip_newline,
)
from anon_eval.cli import list_files, sets_from_args  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", dest="sets", action="append", nargs="+", default=None, metavar="ARG")
    args = parser.parse_args()

    count = 0
    for data_set in sets_from_args(args.sets, args.config):
        for gold_path in list_files(data_set.gold):
            synthetic_path = data_set.synthetic / gold_path.name
            if not synthetic_path.exists():
                continue

            gold_text, synthetic_text = read_text(gold_path), read_text(synthetic_path)
            alignment = align(gold_text, synthetic_text)
            gold_lines, synthetic_lines = split_lines(gold_text), split_lines(synthetic_text)

            for line_no in alignment.ambiguous_lines:
                gold_line, _ = strip_newline(gold_lines[line_no - 1])
                synthetic_line, _ = strip_newline(synthetic_lines[line_no - 1])
                tags = find_tags(gold_line)
                count += 1

                print("=" * 80)
                print(f"[{count}] {data_set.name} | {gold_path.name} | línea {line_no}")
                print(f"  gold: {gold_line}")
                for name, greedy in (("corto (el que usa el evaluador)", False), ("largo", True)):
                    match = _line_regex(gold_line, tags, greedy).fullmatch(synthetic_line)
                    print(f"  Corte {name}:")
                    for i, tag in enumerate(tags):
                        print(f"    [{tag.label}] = {match.group(i + 1)!r}")

    print("=" * 80)
    print(f"Líneas ambiguas: {count}")


if __name__ == "__main__":
    main()