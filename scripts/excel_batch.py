"""Prepare a batch delivered as two Excel files (synthetic text and tagged gold) for
anonymization-eval: one .txt per batch and language, line-aligned, as run.py expects.

    python scripts/excel_batch.py \
        --synthetic "Lote_03_sintetico 2.xlsx" --gold "Lote_03_etiqueta 1.xlsx" \
        --name Lote_03 --out data/comprobacion/prepared

Each Excel has one row per line and one column per language (Fuente = es, Traducción = eu).
Three fixes are applied to the gold, and every change is reported:

1. Row order: if the gold rows are in another order (whole conversations moved), they are
   put back in the order of the synthetic file, using the Spanish column, which must match
   exactly. Rows are matched by block: neighbouring rows must move by the same amount.
2. Basque suffixes: the gold was translated from tagged text, so suffixes after a label are
   written with optional letters and an optional hyphen ([ORG]-(e)ko, [PER](r)engan). For
   each line the variant that matches the synthetic text is kept ([ORG]eko, [PER]engan).
3. Lines that still do not match (text outside the labels differs) are left out of both
   files, so the rest stays aligned, and listed in excluded_<lang>.csv with their Excel row
   numbers, to send back to whoever made the batch.

Prints only counts; the CSV of excluded rows holds row numbers, not text.
"""

import argparse
import csv
import itertools
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from openpyxl import load_workbook

TAG = re.compile(r"\[[A-Z_]+(?::[^\]]*)?\]")
OPT = re.compile(r"\(([a-z]{1,2})\)")
HYPHEN = re.compile(r"(\[[A-Z_]+(?::[^\]]*)?\])-(?=\(|[a-z])")
COLUMNS = {"es": "Fuente", "eu": "Traducción"}
WINDOW = 10


@lru_cache(maxsize=200_000)
def _pattern(gold: str) -> re.Pattern:
    """The gold line as a regex: text outside the labels literal (any run of spaces equal,
    but a space next to a label must be there), each label any non-empty text. The whole
    synthetic line must match, as in run.py check-gold."""
    parts = TAG.split(gold)
    lit = [r"\s+".join(map(re.escape, p.split())) if p.strip() else "" for p in parts]
    body = ""
    for k, piece in enumerate(lit):
        if k:  # a space next to a label in the gold must also be in the synthetic line
            before = r"\s+" if parts[k - 1].endswith(" ") and lit[k - 1] else ""
            after = r"\s+" if parts[k].startswith(" ") and piece else ""
            body += before + "(.+?)" + after
        body += piece
    return re.compile(r"\s*" + body + r"\s*", re.S)


def matches(synthetic: str, gold: str) -> bool:
    """The synthetic line is the gold line with each label replaced by some text."""
    if not gold.strip():
        return False
    return _pattern(gold).fullmatch(synthetic) is not None


def resolve_suffixes(synthetic: str, gold: str) -> str | None:
    """Gold line with optional suffix letters and hyphens resolved, or None if no variant fits."""
    if matches(synthetic, gold):
        return gold
    hyphens = len(HYPHEN.findall(gold))
    groups = len(OPT.findall(gold))
    if hyphens + groups == 0 or hyphens + groups > 12:
        return None
    for keep_h in itertools.product((True, False), repeat=hyphens):
        it_h = iter(keep_h)
        g = HYPHEN.sub(lambda m: m.group(1) + ("-" if next(it_h) else ""), gold)
        for keep in itertools.product((True, False), repeat=groups):
            it = iter(keep)
            v = OPT.sub(lambda m: m.group(1) if next(it) else "", g)
            if matches(synthetic, v):
                return v
    return None


SPEAKER = re.compile(r"^\s*[A-Z]+-\d+:")


def generic(gold: str) -> bool:
    """A gold line with almost no text of its own ("CLIENT-1: [PER].") fits many lines."""
    rest = re.sub(r"[\W\d_]+", "", TAG.sub("", SPEAKER.sub("", gold)))
    return len(rest) < 3


def realign(syn: list[str], gold: list[str]) -> list[int | None]:
    """order[j] = gold row that goes with synthetic row j (None if none fits).

    Rows that already match stay. For the others, each gold row gets the shift (j - i) that
    most of its neighbours can also take, so moved conversations stay together; the rows
    with the clearest shift are placed first, and generic lines that fit anywhere
    ("CLIENT-1: [PER].") go last, so they do not take the place of another row.
    """
    n = len(syn)
    # rows that match in place stay, except generic ones: those are placed at the end
    order: list[int | None] = [
        i if matches(syn[i], gold[i]) and not generic(gold[i]) else None for i in range(n)
    ]
    free = {j for j in range(n) if order[j] is None}
    todo = [i for i in range(n) if order[i] is None]
    cands = {i: {j - i for j in free if matches(syn[j], gold[i])} for i in todo}
    choice = []
    for i in todo:
        votes = Counter(
            d for k in range(i - WINDOW, i + WINDOW + 1) if k in cands for d in cands[k]
        )
        ranked = [(v, d) for d, v in votes.items() if d in cands[i]]
        ranked.sort(reverse=True)
        strength = ranked[0][0] / len(cands[i]) if ranked else 0
        if generic(gold[i]):
            ranked.sort(key=lambda vd: (vd[1] != 0, -vd[0]))  # its own place first
        choice.append((not generic(gold[i]), strength, i, [d for _, d in ranked]))
    for *_, i, shifts in sorted(choice, key=lambda c: (c[0], c[1]), reverse=True):
        for d in shifts:
            if i + d in free:
                order[i + d] = i
                free.discard(i + d)
                break
    return order


def read_columns(path: Path) -> dict[str, list[str]]:
    """{lang: lines} from the first sheet; one line per row, inner line breaks joined."""
    ws = load_workbook(path, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    out = {}
    for lang, name in COLUMNS.items():
        if name not in header:
            raise SystemExit(f"{path.name}: no column {name!r} (columns: {header})")
        k = header.index(name)
        out[lang] = [
            re.sub(r"\s*[\r\n]+\s*", " ", "" if r[k] is None else str(r[k])).strip()
            for r in rows[1:]
        ]
    return out


def prepare(synthetic_xlsx: Path, gold_xlsx: Path, name: str, out: Path) -> dict:
    syn_cols, gold_cols = read_columns(synthetic_xlsx), read_columns(gold_xlsx)
    n_syn, n_gold = len(syn_cols["es"]), len(gold_cols["es"])
    if n_syn != n_gold:
        raise SystemExit(f"{name}: different number of rows ({n_syn} vs {n_gold})")

    order = realign(syn_cols["es"], gold_cols["es"])
    moved = sum(1 for j, i in enumerate(order) if i is not None and i != j)
    report = {"rows": n_syn, "moved": moved}
    for lang in COLUMNS:
        syn, gold = syn_cols[lang], gold_cols[lang]
        keep_s, keep_g, excluded, fixed = [], [], [], 0
        for j, i in enumerate(order):
            g = resolve_suffixes(syn[j], gold[i]) if i is not None else None
            if g is None:
                reason = "no gold row" if i is None else "text differs"
                excluded.append(
                    {
                        "synthetic_row": j + 2,
                        "gold_row": "" if i is None else i + 2,
                        "reason": reason,
                    }
                )
                continue
            fixed += g != gold[i]
            keep_s.append(syn[j])
            keep_g.append(g)
        for kind, lines in (("synthetic", keep_s), ("gold", keep_g)):
            d = out / f"{kind}_{lang}"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with open(out / f"excluded_{lang}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["synthetic_row", "gold_row", "reason"])
            w.writeheader()
            w.writerows(excluded)
        report[lang] = {
            "kept": len(keep_s),
            "suffixes_fixed": fixed,
            "excluded": dict(Counter(e["reason"] for e in excluded)),
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--synthetic", required=True, type=Path)
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    r = prepare(a.synthetic, a.gold, a.name, a.out)
    print(f"{a.name}: {r['rows']} rows, {r['moved']} gold rows put back in order")
    for lang in COLUMNS:
        x = r[lang]
        print(
            f"  {lang}: {x['kept']} lines kept, {x['suffixes_fixed']} suffixes resolved, "
            f"excluded: {x['excluded'] or 0} (rows in excluded_{lang}_{a.name}.csv)"
        )


if __name__ == "__main__":
    main()
