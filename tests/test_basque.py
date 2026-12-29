"""Euskera: una llamada INVENTADA con sufijos de caso.

En euskera los sufijos quedan fuera de la etiqueta: «Mikel Arenarekin» se
anonimiza como «[PER]rekin», y [PER] tapa solo «Mikel Arena». Estos tests
comprueban que el alineamiento, la evaluación y el validador lo tratan bien,
con casos de un solo fallo como los del catálogo (test_error_catalog.py).

La llamada tiene 11 menciones en el gold: 10 de PII y 1 de contenido
(SERVICE). Por etiqueta: ORG 3, PER 3, PHONE 2, ADDRESS, ID y SERVICE 1 cada una.
"""

import contextlib
import io
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.align import align  # noqa: E402
from anon_eval.cli import main  # noqa: E402
from anon_eval.validate import explain_line, validate_text  # noqa: E402

NAME = "deia_euskaraz.txt"

# (sintético, gold), línea a línea. Los números son los de la línea.
CALL = [
    ("AGENT-1: Egun on.",                                                           # 1
     "AGENT-1: Egun on."),
    ("AGENT-1: Eskerrik asko Kalea Telecomera deitzeagatik, Iker Zubirik hartzen zaitu.",  # 2
     "AGENT-1: Eskerrik asko [ORG]era deitzeagatik, [PER]k hartzen zaitu."),
    ("CLIENT-1: Kaixo, faktura bati buruz galdetu nahi nuen.",                      # 3
     "CLIENT-1: Kaixo, faktura bati buruz galdetu nahi nuen."),
    ("AGENT-1: Zure izena, mesedez?",                                               # 4
     "AGENT-1: Zure izena, mesedez?"),
    ("CLIENT-1: Bai, Maite Goikoetxea naiz.",                                       # 5
     "CLIENT-1: Bai, [PER] naiz."),
    ("AGENT-1: Eta zure helbidea?",                                                 # 6
     "AGENT-1: Eta zure helbidea?"),
    ("CLIENT-1: Askatasunaren hiribidea 12an bizi naiz.",                           # 7
     "CLIENT-1: [ADDRESS]an bizi naiz."),
    ("AGENT-1: Ados. Zure telefonoa 612 345 678 da?",                               # 8
     "AGENT-1: Ados. Zure telefonoa [PHONE] da?"),
    ("CLIENT-1: Ez, 699 112 233ra deitu iezadazu, Mikel Arenarekin partekatzen dut.",  # 9
     "CLIENT-1: Ez, [PHONE]ra deitu iezadazu, [PER]rekin partekatzen dut."),
    ("AGENT-1: Itsasbanken kontua duzula ikusten dut, eta zure NANa 12345678Z dela.",  # 10
     "AGENT-1: [ORG]en kontua duzula ikusten dut, eta zure NANa [ID] dela."),
    ("CLIENT-1: Bai. Fibra Plusari buruz ere galdetu nahi nuen.",                   # 11
     "CLIENT-1: Bai. [SERVICE]ari buruz ere galdetu nahi nuen."),
    ("AGENT-1: Noski, ZTK-k kudeatzen du zerbitzu hori.",                           # 12
     "AGENT-1: Noski, [ORG]-k kudeatzen du zerbitzu hori."),
    ("CLIENT-1: Ez, eskerrik asko.",                                                # 13
     "CLIENT-1: Ez, eskerrik asko."),
]

SYNTHETIC = "".join(synthetic + "\n" for synthetic, _ in CALL)
GOLD = "".join(gold + "\n" for _, gold in CALL)

# Lo que tapa cada etiqueta del gold, en orden: el nombre, sin el sufijo
EXPECTED_SPANS = [
    ("Kalea Telecom", "ORG"), ("Iker Zubiri", "PER"),                    # 2
    ("Maite Goikoetxea", "PER"),                                         # 5
    ("Askatasunaren hiribidea 12", "ADDRESS"),                           # 7
    ("612 345 678", "PHONE"),                                            # 8
    ("699 112 233", "PHONE"), ("Mikel Arena", "PER"),                    # 9
    ("Itsasbank", "ORG"), ("12345678Z", "ID"),                           # 10
    ("Fibra Plus", "SERVICE"),                                           # 11
    ("ZTK", "ORG"),                                                      # 12
]


def edit_line(line_no: int, old: str, new: str) -> str:
    """Gold con un único cambio en una línea."""
    lines = GOLD.splitlines(keepends=True)
    assert lines[line_no - 1].count(old) == 1, (line_no, old)
    lines[line_no - 1] = lines[line_no - 1].replace(old, new)
    return "".join(lines)


# ============================================================
# ALINEAMIENTO Y VALIDADOR
# ============================================================

def test_each_tag_covers_the_name_without_the_suffix():
    alignment = align(GOLD, SYNTHETIC)

    assert alignment.status == "exact"
    assert alignment.ambiguous_lines == []
    assert [(SYNTHETIC[s.start:s.end], s.label) for s in alignment.spans] == EXPECTED_SPANS


def test_gold_as_prediction_has_no_format_problems():
    assert validate_text(GOLD, SYNTHETIC) == []


def test_validator_explains_a_changed_suffix():
    synthetic_line, gold_line = CALL[8]
    problems = explain_line(gold_line.replace("[PER]rekin", "[PER]rentzat"), synthetic_line)

    assert [p.reason for p in problems] == ["text_changed"]
    assert problems[0].detail == "«Mikel Arenarekin» → «[PER]rentzat»"


# ============================================================
# EVALUACIÓN: casos de un solo fallo
# ============================================================

def f1(tp: int, n_gold: int, n_pred: int) -> F:
    return F(2 * tp, n_gold + n_pred)


MISMATCH = "cambian texto fuera de las etiquetas en 1 líneas"

# Cada caso: (predicción, resultados esperados). Claves como en el catálogo:
#   cov  = menciones de PII totalmente tapadas      (de 10)
#   leak = conversaciones con fuga                  (de 1)
#   det  = F1 estricto sin tipo                     (gold: 11 spans)
#   cls  = F1 estricto micro con tipo
#   warn = texto del aviso esperado (None: ningún aviso)
CASES = {
    # El gold como predicción: todo perfecto.
    "00_base": (
        GOLD,
        dict(cov=F(1), leak=F(0), det=F(1), cls=F(1), warn=None)),
    # El sintético sin etiquetas: no tapa nada.
    "01_sin_etiquetas": (
        SYNTHETIC,
        dict(cov=F(0), leak=F(1), det=F(0), cls=F(0), warn=None)),
    # El sufijo dentro de la etiqueta: [PER] tapa «Mikel Arenarekin». El nombre
    # queda tapado (sin fuga), pero el span no es el del gold.
    "02_sufijo_dentro": (
        edit_line(9, "[PER]rekin", "[PER]"),
        dict(cov=F(1), leak=F(0), det=f1(10, 11, 11), cls=f1(10, 11, 11), warn=None)),
    # Sufijo cambiado: la línea 9 no cuadra y sus dos menciones cuentan como
    # no tapadas.
    "03_sufijo_cambiado": (
        edit_line(9, "[PER]rekin", "[PER]rentzat"),
        dict(cov=F(8, 10), leak=F(1), det=f1(9, 11, 9), cls=f1(9, 11, 9), warn=MISMATCH)),
    # Parte del nombre a la vista: [PER] tapa solo «Arena».
    "04_nombre_a_la_vista": (
        edit_line(9, "[PER]rekin", "Mikel [PER]rekin"),
        dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 11), cls=f1(10, 11, 11), warn=None)),
    # Sin el guion tras la sigla («[ORG]k» en vez de «[ORG]-k»): la línea sigue
    # cuadrando, porque [ORG] se queda con «ZTK-». Sin fuga, pero el span no es
    # el del gold (como el 02).
    "05_sin_guion": (
        edit_line(12, "[ORG]-k", "[ORG]k"),
        dict(cov=F(1), leak=F(0), det=f1(10, 11, 11), cls=f1(10, 11, 11), warn=None)),
}


def write(directory: Path, files: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8", newline="")
    return directory


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Evalúa los casos una vez y devuelve {caso: (resultados, salida)}."""
    base = tmp_path_factory.mktemp("euskera")
    synthetic = write(base / "synthetic", {NAME: SYNTHETIC})
    gold = write(base / "gold", {NAME: GOLD})

    out = {}
    for case, (prediction, _) in CASES.items():
        pred = write(base / case, {NAME: prediction})
        json_out = base / f"{case}.json"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(["evaluate", "--set", "eu", str(synthetic), str(gold),
                  "--pred", str(pred), "--out", str(json_out)])
        out[case] = (json.loads(json_out.read_text(encoding="utf-8")), buffer.getvalue())
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_case(results, case):
    data, output = results[case]
    summary = data["summary"]
    expected = CASES[case][1]

    assert summary["pii_mention_coverage"] == pytest.approx(float(expected["cov"]))
    assert summary["pii_leaked_conversations"] == pytest.approx(float(expected["leak"]))
    assert summary["detection_strict_f1"] == pytest.approx(float(expected["det"]))
    assert summary["classification_strict_micro_f1"] == pytest.approx(float(expected["cls"]))

    warnings = [line for line in output.splitlines() if line.startswith("AVISO")]
    if expected["warn"] is None:
        assert warnings == []
    else:
        assert len(warnings) == 1 and expected["warn"] in warnings[0]


@pytest.mark.parametrize(("synthetic", "gold", "value"), [
    ("Mikelekin hitz egin dut.", "[PER]ekin hitz egin dut.", "Mikel"),
    ("Mikel Arenarekin hitz egin dut.", "[PER]rekin hitz egin dut.", "Mikel Arena"),
    ("Itsasbanketik deitu dute.", "[ORG]etik deitu dute.", "Itsasbank"),
    ("Donostian bizi naiz.", "[ADDRESS]n bizi naiz.", "Donostia"),
])
def test_suffix_after_consonant_and_after_vowel(synthetic, gold, value):
    # La vocal de enlace (-ekin, -etik) queda fuera de la etiqueta, como el sufijo.
    alignment = align(gold + "\n", synthetic + "\n")

    assert alignment.status == "exact"
    assert [synthetic[s.start:s.end] for s in alignment.spans] == [value]