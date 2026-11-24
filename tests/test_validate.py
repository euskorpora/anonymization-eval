"""Tests del validador de formato con ejemplos INVENTADOS."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.cli import main  # noqa: E402
from anon_eval.validate import explain_line, validate_text  # noqa: E402


def reasons(pred, synthetic):
    return [(p.reason, p.line_no) for p in validate_text(pred, synthetic)]


def details(pred, synthetic):
    return [p.detail for p in validate_text(pred, synthetic)]


# ---------------------------------------------------------------- líneas

def test_correct_prediction_has_no_problems():
    assert validate_text("A: Soy [PER] de [ORG].\n", "A: Soy Ane de Kalea.\n") == []


def test_prediction_without_tags_is_valid_format():
    # No tapar nada es un fallo de anonimización, no de formato.
    assert validate_text("A: Soy Ane.\n", "A: Soy Ane.\n") == []


def test_mixed_case_label():
    assert details("A: Soy [Per].\n", "A: Soy Ane.\n") == ["[Per] (debe ser [PER])"]


def test_lowercase_label_with_identifier():
    assert details("A: Soy [per:CLIENTE].\n", "A: Soy Ane.\n") == ["[per:CLIENTE] (debe ser [PER:CLIENTE])"]


def test_bracket_text_already_in_transcript_is_not_unknown_label():
    assert validate_text("A: [INAUDIBLE] soy [PER].\n", "A: [INAUDIBLE] soy Ane.\n") == []


def test_value_before_the_tag():
    assert reasons("A: 600 [PHONE] vale.\n", "A: 600 vale.\n") == [("value_next_to_tag", 1)]


def test_several_problems_on_one_line():
    pred = "A: [INAUDIBLE] soy [per] y [PHONE] 600, eh, [NAME].\n"
    synthetic = "A: [INAUDIBLE] soy Ane y 600, ah, Iker.\n"
    assert reasons(pred, synthetic) == [
        ("lowercase_label", 1), ("unknown_label", 1),
        ("value_next_to_tag", 1), ("text_changed", 1),
    ]
    assert "«ah» → «eh»" in details(pred, synthetic)[-1]


def test_changed_case_outside_tags():
    assert details("A: soy [PER].\n", "A: Soy Ane.\n") == ["«Soy» → «soy»"]


def test_spacing_differences_are_not_a_problem():
    for pred in ("A: Soy  [PER].\n", "A:\tSoy [PER].\n", "  A: Soy [PER].  \n"):
        assert validate_text(pred, "A: Soy Ane.\n") == [], repr(pred)


def test_missing_space_is_text_changed():
    assert details("A: Soy [PER] yque tal.\n", "A: Soy Ane y que tal.\n") == ["«y que» → «yque»"]


def test_spacing_is_not_reported_next_to_a_real_change():
    assert details("A:  soy [PER].\n", "A: Soy Ane.\n") == ["«Soy» → «soy»"]


def test_only_bad_lines_are_reported():
    pred = "A: Soy [PER].\nB: Hola [phone].\nA: Vale.\n"
    synthetic = "A: Soy Ane.\nB: Hola 600.\nA: Vale.\n"
    assert reasons(pred, synthetic) == [("lowercase_label", 2)]


# ------------------------------------------------------ número de líneas

def test_blank_line_in_the_middle():
    assert details("A: Hola [PER].\n\nB: Vale.\n", "A: Hola Ane.\nB: Vale.\n") == [
        "la predicción tiene 3 y el sintético 2; línea en blanco de más en la línea 2"]


def test_split_line():
    assert "deja de cuadrar en la línea 2 (¿líneas partidas?)" in details(
        "A: Hola.\nB: Soy\n[PER].\n", "A: Hola.\nB: Soy Ane.\n")[0]


def test_blank_lines_at_the_end_are_not_a_problem():
    assert validate_text("A: Hola [PER].\n\n\n", "A: Hola Ane.\n") == []


# ------------------------------------------------------------------ CLI

@pytest.fixture
def data(tmp_path):
    for folder, text in (("synthetic", "A: Soy Ane.\n"), ("gold", "A: Soy [PER].\n")):
        (tmp_path / folder).mkdir()
        for name in ("uno.txt", "dos.txt"):
            (tmp_path / folder / name).write_text(text, encoding="utf-8")
    (tmp_path / "pred").mkdir()
    return tmp_path


def run_validate(tmp_path):
    return main(["validate", "--set", "real", str(tmp_path / "synthetic"),
                 str(tmp_path / "gold"), "--pred", str(tmp_path / "pred")])


def test_cli_all_correct(data, capsys):
    for name in ("uno.txt", "dos.txt"):
        (data / "pred" / name).write_text("A: Soy [PER].\n", encoding="utf-8")
    run_validate(data)  # sin SystemExit: código 0
    assert "Formato correcto." in capsys.readouterr().out


def test_cli_subfolder_per_set_is_accepted(data, capsys):
    (data / "pred" / "real").mkdir()
    for name in ("uno.txt", "dos.txt"):
        (data / "pred" / "real" / name).write_text("A: Soy [PER].\n", encoding="utf-8")
    run_validate(data)
    assert "Formato correcto." in capsys.readouterr().out


def test_cli_reports_each_problem(data, capsys):
    (data / "pred" / "uno.txt").write_bytes("A: Soy [PER] ñ.\n".encode("latin-1"))
    (data / "pred" / "notas.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        run_validate(data)
    assert exit_info.value.code == 1
    output = capsys.readouterr().out
    assert "uno.txt: no está en UTF-8" in output
    assert "dos.txt: falta el archivo" in output
    assert "notas.json" in output
    assert "Correctos: 0 de 2" in output


# ---------------------------------------------------------
# Euskera: los sufijos quedan fuera de la etiqueta
# ---------------------------------------------------------


def test_basque_suffix_after_a_tag_is_fine():
    assert explain_line("[PER]rekin hitz egin dut gaur.", "Ane Etxeberriarekin hitz egin dut gaur.") == []
    assert explain_line("[ORG]en kontua itxi dut.", "Kutxabanken kontua itxi dut.") == []


def test_basque_suffix_is_not_reported_as_a_text_change():
    problems = explain_line("[PER]rekin hitz egin dugu gaur.", "Ane Etxeberriarekin hitz egin dut gaur.")

    assert [p.reason for p in problems] == ["text_changed"]
    assert problems[0].detail == "«dut» → «dugu»"


def test_changing_the_suffix_is_a_text_change():
    problems = explain_line("[PER]rentzat hitz egin dut gaur.", "Ane Etxeberriarekin hitz egin dut gaur.")

    assert [p.reason for p in problems] == ["text_changed"]
    assert problems[0].detail == "«Ane Etxeberriarekin» → «[PER]rentzat»"