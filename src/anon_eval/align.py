from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import LABELS


# ============================================================
# ALINEAMIENTO
# ============================================================
#
# Convierte un texto etiquetado (ground truth o resultado de un modelo) en
# spans sobre el texto sintético que recibió el modelo:
#
#   sintético:  AGENT-1: Gracias, Marta Etxeberria, buen día.
#   etiquetado: AGENT-1: Gracias, [PER], buen día.
#                                 ^^^^^^^^^^^^^^^^ -> span PER
#
# Offsets: sobre el texto sintético completo, tal cual (prefijos de hablante
# y saltos de línea incluidos), base 0, inicio inclusivo, fin exclusivo, en
# code points de Unicode.
#
# El alineamiento es exacto y línea a línea: el texto fuera de las etiquetas
# tiene que ser idéntico al sintético. Se usa igual para el ground truth y
# para las predicciones; las líneas que no cuadran se devuelven en
# mismatched_lines y quien llama decide qué hacer con ellas.


# ============================================================
# REGEX DE ETIQUETAS
# ============================================================

# Etiquetas válidas, con identificador opcional: [PER], [PER:CLIENTE]...
KNOWN_TAG_RE = re.compile(
    r"\[("
    + "|".join(sorted(LABELS, key=len, reverse=True))
    + r")(?::([^\[\]]+))?\]"
)


# ============================================================
# ESTRUCTURAS
# ============================================================

@dataclass
class Span:
    start: int
    end: int
    label: str
    tag_id: str | None = None
    line_no: int | None = None


@dataclass
class Alignment:
    spans: list[Span] = field(default_factory=list)
    # "exact": todo cuadra; "ambiguous": cuadra pero alguna línea admite
    # varios repartos; "failed": alguna línea no cuadra o el número de
    # líneas es distinto.
    status: str = "exact"
    ambiguous_lines: list[int] = field(default_factory=list)
    mismatched_lines: list[int] = field(default_factory=list)
    line_count_mismatch: bool = False


@dataclass
class _Tag:
    label: str
    tag_id: str | None
    start: int  # posición en el texto etiquetado
    end: int


# ============================================================
# LECTURA
# ============================================================

def read_text(path: Path) -> str:
    # newline="" mantiene \r\n tal cual; utf-8-sig quita el BOM si lo hay.
    with open(path, encoding="utf-8-sig", newline="") as f:
        return f.read()


def split_lines(text: str) -> list[str]:
    # Conserva el salto de cada línea para que los offsets sumen exactos.
    return text.splitlines(keepends=True) if text else []


def strip_newline(line: str) -> tuple[str, str]:
    for newline in ("\r\n", "\n", "\r"):
        if line.endswith(newline):
            return line[: -len(newline)], newline
    return line, ""


def drop_trailing_blank_lines(lines: list[str]) -> list[str]:
    """Quita las líneas vacías del final (solo salto de línea, sin espacios).

    Una línea en blanco de más al final no desplaza ninguna otra, así que no
    se tiene en cuenta al comparar el número de líneas. Las del medio sí
    cuentan: desplazan todas las siguientes.
    """
    end = len(lines)
    while end and strip_newline(lines[end - 1])[0] == "":
        end -= 1
    return lines[:end]


# ============================================================
# ETIQUETAS DE UNA LÍNEA
# ============================================================

def find_tags(tagged: str) -> list[_Tag]:
    """Localiza las etiquetas (solo las de config.LABELS) de una línea."""
    return [
        _Tag(label=m.group(1), tag_id=m.group(2), start=m.start(), end=m.end())
        for m in KNOWN_TAG_RE.finditer(tagged)
    ]


def _line_regex(tagged: str, tags: list[_Tag], greedy: bool) -> re.Pattern:
    parts, position = [], 0
    group = "(.+)" if greedy else "(.+?)"
    for tag in tags:
        parts.append(re.escape(tagged[position:tag.start]))
        parts.append(group)
        position = tag.end
    parts.append(re.escape(tagged[position:]))
    return re.compile("".join(parts), re.DOTALL)


def align_line_exact(
    tagged: str,
    synthetic: str,
    tags: list[_Tag],
) -> tuple[list[tuple[int, int, _Tag]] | None, bool]:
    """Alineamiento exacto. Devuelve (spans, ambiguous) o (None, False).

    Si un valor contiene el mismo texto que separa dos etiquetas
    ("Bai, [ADDRESS], [LOC] da." vs "Bai, Madril kalea, 43, Bilbo da.")
    hay varios repartos posibles. Se comparan el más corto (lazy) y el más
    largo (greedy): si coinciden, es único. Si no, se usa siempre el lazy,
    de forma que dos textos etiquetados idénticos dan spans idénticos.
    """
    if not tags:
        return ([], False) if tagged == synthetic else (None, False)

    lazy = _line_regex(tagged, tags, greedy=False).fullmatch(synthetic)
    if lazy is None:
        return None, False
    greedy = _line_regex(tagged, tags, greedy=True).fullmatch(synthetic)

    lazy_spans = [(lazy.start(i + 1), lazy.end(i + 1)) for i in range(len(tags))]
    greedy_spans = [(greedy.start(i + 1), greedy.end(i + 1)) for i in range(len(tags))]

    return (
        [(start, end, tag) for (start, end), tag in zip(lazy_spans, tags)],
        lazy_spans != greedy_spans,
    )


# ============================================================
# ALINEAMIENTO DE UN DOCUMENTO
# ============================================================

def _to_spans(raw: list[tuple[int, int, _Tag]], offset: int, line_no: int | None) -> list[Span]:
    return [
        Span(start=offset + start, end=offset + end, label=tag.label,
             tag_id=tag.tag_id, line_no=line_no)
        for start, end, tag in raw
    ]


def align(tagged_text: str, synthetic_text: str) -> Alignment:
    """Alinea un documento etiquetado con su sintético, línea a línea."""
    result = Alignment()

    # Las líneas vacías del final se ignoran en ambos lados: no contienen
    # datos y no desplazan los offsets de las anteriores.
    tagged_lines = drop_trailing_blank_lines(split_lines(tagged_text))
    synthetic_lines = drop_trailing_blank_lines(split_lines(synthetic_text))

    if len(tagged_lines) != len(synthetic_lines):
        result.status = "failed"
        result.line_count_mismatch = True
        return result

    offset = 0
    for line_no, (tagged_raw, synthetic_raw) in enumerate(
        zip(tagged_lines, synthetic_lines), start=1,
    ):
        tagged_line, _ = strip_newline(tagged_raw)
        synthetic_line, _ = strip_newline(synthetic_raw)

        tags = find_tags(tagged_line)
        raw, ambiguous = align_line_exact(tagged_line, synthetic_line, tags)

        if raw is None:
            result.mismatched_lines.append(line_no)
        else:
            if ambiguous:
                result.ambiguous_lines.append(line_no)
            result.spans.extend(_to_spans(raw, offset, line_no))

        offset += len(synthetic_raw)

    if result.mismatched_lines:
        result.status = "failed"
    elif result.ambiguous_lines:
        result.status = "ambiguous"

    return result


def rebuild_tagged(text: str, spans: list[Span]) -> str:
    """Pone las etiquetas en lugar de los spans (comprobación del gold)."""
    parts, position = [], 0
    for span in sorted(spans, key=lambda s: s.start):
        parts.append(text[position:span.start])
        parts.append(f"[{span.label}:{span.tag_id}]" if span.tag_id else f"[{span.label}]")
        position = span.end
    parts.append(text[position:])
    return "".join(parts)
