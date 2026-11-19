"""Tests del alineamiento con ejemplos INVENTADOS."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import align, rebuild_tagged  # noqa: E402


def values(text, alignment):
    return [(text[s.start:s.end], s.label) for s in alignment.spans]


# ---------------------------------------------------------------- gold

def test_gold_exact():
    synthetic = "AGENT-1: Gracias, Marta Etxeberria, buen día.\nCLIENT-1: Mi DNI es 72451983K.\n"
    gold = "AGENT-1: Gracias, [PER], buen día.\nCLIENT-1: Mi DNI es [ID].\n"
    result = align(gold, synthetic)
    assert result.status == "exact"
    assert values(synthetic, result) == [("Marta Etxeberria", "PER"), ("72451983K", "ID")]
    assert rebuild_tagged(synthetic, result.spans) == gold


def test_gold_partial_label_and_identifier():
    synthetic = "AGENT-1: Hola Ane, termina en 4455.\n"
    gold = "AGENT-1: Hola [PER:CLIENTE], termina en [PHONE_PARTIAL].\n"
    result = align(gold, synthetic)
    assert values(synthetic, result) == [("Ane", "PER"), ("4455", "PHONE_PARTIAL")]
    assert result.spans[0].tag_id == "CLIENTE"
    assert rebuild_tagged(synthetic, result.spans) == gold


def test_gold_basque_suffix():
    synthetic = "AGENT: Eskerrik asko TelefoniaSAra deitzeagatik.\n"
    result = align("AGENT: Eskerrik asko [ORG]ra deitzeagatik.\n", synthetic)
    assert values(synthetic, result) == [("TelefoniaSA", "ORG")]


def test_gold_windows_newlines():
    synthetic = "A: Hola, Ane.\r\nB: Soy Iker.\r\n"
    gold = "A: Hola, [PER].\r\nB: Soy [PER].\r\n"
    result = align(gold, synthetic)
    assert values(synthetic, result) == [("Ane", "PER"), ("Iker", "PER")]


def test_gold_ambiguous_line_is_flagged():
    result = align("C: Bai, [ADDRESS], [LOC] da.\n", "C: Bai, Madril kalea, 43, Bilbo da.\n")
    assert result.status == "ambiguous"
    assert result.ambiguous_lines == [1]


def test_gold_mismatch_fails():
    result = align("A: Gracias, [PER].\n", "A: Muchas gracias, Ane.\n")
    assert result.status == "failed"


# ---------------------------------------------------------- predicciones

def test_prediction_identical_to_gold_gives_same_spans():
    synthetic = "C: Bai, Madril kalea, 43, Bilbo da.\n"
    tagged = "C: Bai, [ADDRESS], [LOC] da.\n"
    gold = align(tagged, synthetic)
    pred = align(tagged, synthetic)
    assert [(s.start, s.end) for s in gold.spans] == [(s.start, s.end) for s in pred.spans]


def test_bracket_text_in_transcript_is_not_a_tag():
    synthetic = "A: [INAUDIBLE] soy Ane.\n"
    result = align("A: [INAUDIBLE] soy [PER].\n", synthetic)
    assert values(synthetic, result) == [("Ane", "PER")]


def test_prediction_without_tags():
    synthetic = "A: Soy Ane.\n"
    result = align(synthetic, synthetic)
    assert result.status == "exact" and result.spans == []


def test_prediction_that_changes_text_marks_line_as_mismatched():
    synthetic = "A: Hola eh, soy Ane.\nB: Soy Iker.\n"
    pred = "A: Hola, soy [PER].\nB: Soy [PER].\n"  # quita "eh" en la línea 1
    result = align(pred, synthetic)
    assert result.status == "failed"
    assert result.mismatched_lines == [1]
    assert values(synthetic, result) == [("Iker", "PER")]  # la línea 2 sí cuenta


def test_prediction_with_different_number_of_lines():
    result = align("A: Soy [PER]. B: Vale.\n", "A: Soy Ane.\nB: Vale.\n")
    assert result.line_count_mismatch and result.spans == []


def test_extra_blank_lines_at_the_end_are_ignored():
    synthetic = "A: Soy Ane.\nB: Vale.\n"
    for pred in ("A: Soy [PER].\nB: Vale.\n\n",
                 "A: Soy [PER].\nB: Vale.\n\n\r\n\n",
                 "A: Soy [PER].\nB: Vale."):
        result = align(pred, synthetic)
        assert result.status == "exact", repr(pred)
        assert values(synthetic, result) == [("Ane", "PER")]


def test_missing_blank_line_at_the_end_is_ignored():
    synthetic = "A: Soy Ane.\nB: Vale.\n\n"
    result = align("A: Soy [PER].\nB: Vale.\n", synthetic)
    assert result.status == "exact"
    assert values(synthetic, result) == [("Ane", "PER")]


def test_extra_blank_line_in_the_middle_still_fails():
    result = align("A: Soy [PER].\n\nB: Vale.\n", "A: Soy Ane.\nB: Vale.\n")
    assert result.line_count_mismatch and result.spans == []


def test_trailing_line_with_spaces_is_not_blank():
    result = align("A: Soy [PER].\n   \n", "A: Soy Ane.\n")
    assert result.line_count_mismatch


# ------------------------------------------------- espaciado (predicciones)

def test_spacing_differences_fail_in_strict_mode():
    # El gold se alinea en modo estricto: un espacio de más es un error.
    assert align("A: Soy  [PER].\n", "A: Soy Ane.\n").status == "failed"


def test_lenient_spacing_gives_the_same_spans():
    synthetic = "A: Hola, soy Ane de Kalea.\n"
    expected = align("A: Hola, soy [PER] de [ORG].\n", synthetic).spans
    for pred in ("A: Hola,  soy [PER]  de [ORG].\n",
                 "A: Hola,\tsoy [PER] de\t[ORG].\n",
                 "   A: Hola, soy [PER] de [ORG].   \n"):
        result = align(pred, synthetic, lenient_whitespace=True)
        assert result.status == "exact", repr(pred)
        assert [(s.start, s.end, s.label) for s in result.spans] == \
               [(s.start, s.end, s.label) for s in expected]


def test_lenient_spacing_with_double_space_in_synthetic():
    # Un tramo de espacios del modelo equivale a uno más largo del sintético,
    # y los espacios no acaban dentro del span.
    synthetic = "A: Soy  Ane  de Kalea.\n"
    result = align("A: Soy [PER] de [ORG].\n", synthetic, lenient_whitespace=True)
    assert result.status == "exact"
    assert values(synthetic, result) == [("Ane", "PER"), ("Kalea", "ORG")]


def test_lenient_spacing_does_not_accept_missing_or_new_spaces():
    synthetic = "A: Hola que tal, Ane.\n"
    assert align("A: Holaque tal, [PER].\n", synthetic, lenient_whitespace=True).mismatched_lines == [1]
    assert align("A: Hola que tal , [PER].\n", synthetic, lenient_whitespace=True).mismatched_lines == [1]


def test_lenient_spacing_line_without_tags():
    assert align("A:  Vale. \n", "A: Vale.\n", lenient_whitespace=True).status == "exact"
    assert align("A: Vale!\n", "A: Vale.\n", lenient_whitespace=True).status == "failed"


def test_lenient_trailing_line_with_spaces_is_blank():
    result = align("A: Soy [PER].\n   \n", "A: Soy Ane.\n", lenient_whitespace=True)
    assert result.status == "exact"


def test_unknown_label_is_not_a_tag():
    # [NAME] no está en config.LABELS: se trata como texto y la línea no cuadra.
    result = align("A: Soy [NAME].\n", "A: Soy Ane.\n")
    assert result.mismatched_lines == [1]
