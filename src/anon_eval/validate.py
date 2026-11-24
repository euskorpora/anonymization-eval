from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .align import (
    KNOWN_TAG_RE,
    SPACE_RUN_RE,
    SPACES,
    align_line_exact,
    drop_trailing_blank_lines,
    find_tags,
    split_lines,
    strip_newline,
)
from .config import LABELS


# ============================================================
# VALIDADOR DE FORMATO
# ============================================================
#
# Explica por qué la salida de un modelo no cuadra con el sintético. No
# cambia ninguna nota: la evaluación sigue tratando igual esas líneas (como
# no anonimizadas); esto solo dice el motivo de cada una.
#
# Motivos por línea:
#   lowercase_label    etiqueta válida mal escrita de mayúsculas: [phone]
#   unknown_label      etiqueta que no existe en config.LABELS: [NAME]
#   value_next_to_tag  el valor original sigue junto a la etiqueta:
#                      [PHONE] 612 345 678
#   text_changed       texto distinto fuera de las etiquetas
#
# Motivos por archivo: missing, extra, encoding, line_count.

REASONS = {
    "missing": "falta el archivo",
    "extra": "archivo que sobra (no hay ninguna llamada con ese nombre)",
    "encoding": "no está en UTF-8",
    "line_count": "distinto número de líneas",
    "lowercase_label": "etiqueta en minúsculas",
    "unknown_label": "etiqueta que no existe",
    "value_next_to_tag": "valor original junto a la etiqueta",
    "text_changed": "texto cambiado fuera de las etiquetas",
}

# Cualquier cosa con forma de etiqueta: [PER], [phone], [NAME:X]...
TAG_LIKE_RE = re.compile(r"\[([A-Za-z][A-Za-z_]*)(:[^\[\]]+)?\]")

_LABELS_BY_UPPER = {label.upper(): label for label in LABELS}

# Etiqueta que se pone en lugar de una desconocida para ver si el resto de
# la línea cuadra (cualquiera de LABELS sirve).
_PLACEHOLDER = f"[{LABELS[0]}]"

# Para comparar palabra a palabra.
TOKEN_RE = re.compile(r"\w+|\s+|[^\w\s]")

# Tokens de contexto que se muestran a cada lado de una etiqueta (palabras y
# espacios) y número máximo de cambios que se enseñan por línea.
CONTEXT = 4
MAX_CHANGES = 3


@dataclass
class Problem:
    reason: str
    detail: str
    line_no: int | None = None


# ============================================================
# UNA LÍNEA
# ============================================================

def _quote(text: str) -> str:
    return f"«{text}»"


def _fix_labels(pred: str, synthetic: str) -> tuple[str, list[Problem]]:
    """Corrige mayúsculas y cambia etiquetas desconocidas por una válida."""
    problems: list[Problem] = []

    def replace(match: re.Match) -> str:
        tag, name, suffix = match.group(0), match.group(1), match.group(2) or ""
        if name in LABELS:
            return tag
        if name.upper() in _LABELS_BY_UPPER:
            fixed = f"[{_LABELS_BY_UPPER[name.upper()]}{suffix}]"
            problems.append(Problem("lowercase_label", f"{tag} (debe ser {fixed})"))
            return fixed
        if tag in synthetic:
            # Ya estaba en el texto ([INAUDIBLE]...): no es una etiqueta.
            return tag
        problems.append(Problem("unknown_label", f"{tag} (no está en config.LABELS)"))
        return _PLACEHOLDER

    return TAG_LIKE_RE.sub(replace, pred), problems


def _aligns(pred: str, synthetic: str) -> bool:
    # Igual que la evaluación: las diferencias de espaciado no cuentan.
    return align_line_exact(pred, synthetic, find_tags(pred), lenient_whitespace=True)[0] is not None


def _tokens(text: str) -> list[str]:
    """Palabras, espacios y signos sueltos; cada etiqueta es un token."""
    tokens, position = [], 0
    for tag in find_tags(text):
        tokens.extend(TOKEN_RE.findall(text[position:tag.start]))
        tokens.append(text[tag.start:tag.end])
        position = tag.end
    tokens.extend(TOKEN_RE.findall(text[position:]))
    return tokens


def _is_tag(token: str) -> bool:
    return KNOWN_TAG_RE.fullmatch(token) is not None


def _only_tags(tokens: list[str]) -> bool:
    return any(map(_is_tag, tokens)) and all(_is_tag(t) or t.isspace() for t in tokens)


def _normalize_spaces(line: str) -> str:
    return SPACE_RUN_RE.sub(" ", line.strip(SPACES))


def _same_edges(before: list[str], after: list[str]) -> bool:
    """Al sustituir el valor no se quita ni se añade espacio en los extremos."""
    def edges(tokens):
        first = tokens[0] if tokens[0].isspace() else ""
        last = tokens[-1] if len(tokens) > 1 and tokens[-1].isspace() else ""
        return first, last
    return edges(before) == edges(after)


def _replaced_by_tags(before: list[str], after: list[str]) -> bool:
    """El valor se ha sustituido por etiquetas. Puede quedar texto pegado a la
    etiqueta si también estaba en el sintético: en euskera los sufijos quedan
    fuera de la etiqueta (Etxeberriarekin -> [PER]rekin)."""
    if not any(map(_is_tag, after)) or not _same_edges(before, after):
        return False
    after_text = "".join(after)
    tags = find_tags(after_text)
    return align_line_exact(after_text, "".join(before), tags, lenient_whitespace=False)[0] is not None


def _diff(pred: str, synthetic: str) -> list[Problem]:
    """Compara palabra a palabra y explica lo que no es valor -> etiqueta.

    - Valor sustituido por etiquetas: es lo esperado, no se dice nada.
    - Etiqueta añadida sin quitar nada: el valor sigue junto a la etiqueta.
    - Cualquier otra diferencia: texto cambiado fuera de las etiquetas.
    """
    # El espaciado no cuenta (como en la evaluación): se normaliza antes.
    pred_tokens = _tokens(_normalize_spaces(pred))
    synthetic_tokens = _tokens(_normalize_spaces(synthetic))
    matcher = SequenceMatcher(None, synthetic_tokens, pred_tokens, autojunk=False)
    values, changes = [], []

    for op, s1, s2, p1, p2 in matcher.get_opcodes():
        before, after = synthetic_tokens[s1:s2], pred_tokens[p1:p2]
        if op == "equal" or (op == "replace" and _replaced_by_tags(before, after)):
            continue
        if op == "insert" and _only_tags(after):
            context = "".join(pred_tokens[max(0, p1 - CONTEXT):p2 + CONTEXT]).strip()
            tag = next(t for t in after if _is_tag(t))
            values.append(Problem("value_next_to_tag",
                                  f"{_quote(context)}: el valor sigue a la vista junto a {tag}"))
        else:
            changes.append(f"{_quote(''.join(before))} → {_quote(''.join(after))}")

    if changes:
        shown = ", ".join(changes[:MAX_CHANGES]) + (" …" if len(changes) > MAX_CHANGES else "")
        values.append(Problem("text_changed", shown))
    return values or [Problem("text_changed", "diferencias de texto")]


def explain_line(pred: str, synthetic: str) -> list[Problem]:
    """Motivos por los que una línea de la predicción no cuadra (sin saltos)."""
    if _aligns(pred, synthetic):
        return []

    fixed, problems = _fix_labels(pred, synthetic)
    if problems and _aligns(fixed, synthetic):
        return problems

    return problems + _diff(fixed, synthetic)


# ============================================================
# UN ARCHIVO
# ============================================================

def _line_count_detail(pred_lines: list[str], synthetic_lines: list[str]) -> str:
    detail = f"la predicción tiene {len(pred_lines)} y el sintético {len(synthetic_lines)}"

    for line_no, (pred_raw, synthetic_raw) in enumerate(zip(pred_lines, synthetic_lines), start=1):
        pred, _ = strip_newline(pred_raw)
        synthetic, _ = strip_newline(synthetic_raw)
        fixed, _ = _fix_labels(pred, synthetic)
        if _aligns(fixed, synthetic):
            continue
        if pred.strip() == "" and synthetic.strip() != "":
            return f"{detail}; línea en blanco de más en la línea {line_no}"
        how = "unidas" if len(pred_lines) < len(synthetic_lines) else "partidas"
        return f"{detail}; deja de cuadrar en la línea {line_no} (¿líneas {how}?)"

    return f"{detail}; sobran o faltan líneas al final"


def validate_text(pred_text: str, synthetic_text: str) -> list[Problem]:
    """Problemas de formato de una predicción frente a su sintético."""
    pred_lines = drop_trailing_blank_lines(split_lines(pred_text), lenient_whitespace=True)
    synthetic_lines = drop_trailing_blank_lines(split_lines(synthetic_text), lenient_whitespace=True)

    if len(pred_lines) != len(synthetic_lines):
        return [Problem("line_count", _line_count_detail(pred_lines, synthetic_lines))]

    problems = []
    for line_no, (pred_raw, synthetic_raw) in enumerate(zip(pred_lines, synthetic_lines), start=1):
        pred, _ = strip_newline(pred_raw)
        synthetic, _ = strip_newline(synthetic_raw)
        for problem in explain_line(pred, synthetic):
            problem.line_no = line_no
            problems.append(problem)
    return problems
