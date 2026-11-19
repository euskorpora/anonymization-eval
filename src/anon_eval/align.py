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
#
# Con lenient_whitespace=True (solo para predicciones) se toleran diferencias
# de espaciado: un tramo de espacios o tabuladores equivale a cualquier otro,
# y los del principio y el final de la línea se ignoran. Un espacio que no
# está en el sintético ("Holaque" / "Hola que") sigue siendo un cambio.


# ============================================================
# REGEX DE ETIQUETAS
# ============================================================

# Etiquetas válidas, con identificador opcional: [PER], [PER:CLIENTE]...
KNOWN_TAG_RE = re.compile(
    r"\[("
    + "|".join(sorted(LABELS, key=len, reverse=True))
    + r")(?::([^\[\]]+))?\]"
)


# Espaciado que se tolera con lenient_whitespace (nunca saltos de línea).
SPACES = " \t"
SPACE_RUN_RE = re.compile(r"[ \t]+")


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


def drop_trailing_blank_lines(lines: list[str], lenient_whitespace: bool = False) -> list[str]:
    """Quita las líneas vacías del final (con lenient_whitespace, también las
    que solo tienen espacios).

    Una línea en blanco de más al final no desplaza ninguna otra, así que no
    se tiene en cuenta al comparar el número de líneas. Las del medio sí
    cuentan: desplazan todas las siguientes.
    """
    end = len(lines)
    while end and _is_blank(strip_newline(lines[end - 1])[0], lenient_whitespace):
        end -= 1
    return lines[:end]


def _is_blank(line: str, lenient_whitespace: bool) -> bool:
    return (line.strip(SPACES) if lenient_whitespace else line) == ""


# ============================================================
# ETIQUETAS DE UNA LÍNEA
# ============================================================

def find_tags(tagged: str) -> list[_Tag]:
    """Localiza las etiquetas (solo las de config.LABELS) de una línea."""
    return [
        _Tag(label=m.group(1), tag_id=m.group(2), start=m.start(), end=m.end())
        for m in KNOWN_TAG_RE.finditer(tagged)
    ]


def _literal(text: str, lenient_whitespace: bool) -> str:
    if not lenient_whitespace:
        return re.escape(text)
    return "[ \t]+".join(re.escape(piece) for piece in SPACE_RUN_RE.split(text))


def _line_regex(tagged: str, tags: list[_Tag], greedy: bool,
                lenient_whitespace: bool = False) -> re.Pattern:
    literals, position = [], 0
    for tag in tags:
        literals.append(tagged[position:tag.start])
        position = tag.end
    literals.append(tagged[position:])

    if lenient_whitespace:
        # Los espacios de los extremos de la línea no cuentan.
        literals[0] = literals[0].lstrip(SPACES)
        literals[-1] = literals[-1].rstrip(SPACES)

    group = "(.+)" if greedy else "(.+?)"
    pattern = group.join(_literal(text, lenient_whitespace) for text in literals)
    if lenient_whitespace:
        pattern = f"[ \t]*{pattern}[ \t]*"
    return re.compile(pattern, re.DOTALL)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Recorta los espacios de los bordes de un span (solo para comparar)."""
    while start < end and text[start] in SPACES:
        start += 1
    while end > start and text[end - 1] in SPACES:
        end -= 1
    return start, end


def align_line_exact(
    tagged: str,
    synthetic: str,
    tags: list[_Tag],
    lenient_whitespace: bool = False,
) -> tuple[list[tuple[int, int, _Tag]] | None, bool]:
    """Alineamiento exacto. Devuelve (spans, ambiguous) o (None, False).

    Si un valor contiene el mismo texto que separa dos etiquetas
    ("Bai, [ADDRESS], [LOC] da." vs "Bai, Madril kalea, 43, Bilbo da.")
    hay varios repartos posibles. Se comparan el más corto (lazy) y el más
    largo (greedy): si coinciden, es único. Si no, se usa siempre el lazy,
    de forma que dos textos etiquetados idénticos dan spans idénticos.

    Con lenient_whitespace, el reparto greedy puede comerse espacios de más
    junto a una etiqueta; por eso se comparan los dos sin los espacios de los
    bordes.
    """
    if not tags and not lenient_whitespace:
        return ([], False) if tagged == synthetic else (None, False)

    lazy = _line_regex(tagged, tags, False, lenient_whitespace).fullmatch(synthetic)
    if lazy is None:
        return None, False
    if not tags:
        return [], False
    greedy = _line_regex(tagged, tags, True, lenient_whitespace).fullmatch(synthetic)

    lazy_spans = [(lazy.start(i + 1), lazy.end(i + 1)) for i in range(len(tags))]
    greedy_spans = [(greedy.start(i + 1), greedy.end(i + 1)) for i in range(len(tags))]
    if lenient_whitespace:
        ambiguous = [_trim(synthetic, *s) for s in lazy_spans] != [_trim(synthetic, *s) for s in greedy_spans]
    else:
        ambiguous = lazy_spans != greedy_spans

    return (
        [(start, end, tag) for (start, end), tag in zip(lazy_spans, tags)],
        ambiguous,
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


def align(tagged_text: str, synthetic_text: str, lenient_whitespace: bool = False) -> Alignment:
    """Alinea un documento etiquetado con su sintético, línea a línea.

    lenient_whitespace=True para predicciones (ver la cabecera del módulo);
    el ground truth se alinea siempre en modo estricto.
    """
    result = Alignment()

    # Las líneas vacías del final se ignoran en ambos lados: no contienen
    # datos y no desplazan los offsets de las anteriores.
    tagged_lines = drop_trailing_blank_lines(split_lines(tagged_text), lenient_whitespace)
    synthetic_lines = drop_trailing_blank_lines(split_lines(synthetic_text), lenient_whitespace)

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
        raw, ambiguous = align_line_exact(tagged_line, synthetic_line, tags, lenient_whitespace)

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
