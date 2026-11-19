"""Catálogo de fallos hechos a mano, con una llamada INVENTADA.

Se parte de una llamada con su gold y se crean 15 predicciones, cada una con
UN solo fallo del tipo que cometería un modelo. Como solo cambia una cosa, se
sabe exactamente qué métricas deben moverse y cuánto. Los valores esperados
están escritos como fracciones para que se vea de dónde sale cada número.

La llamada tiene 11 menciones en el gold: 10 de PII y 1 de contenido
(SERVICE). Por etiqueta: ORG 4, PER 2, ADDRESS, ID_PARTIAL, SERVICE, PHONE y
PHONE_PARTIAL 1 cada una (7 etiquetas).
"""

import contextlib
import io
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.cli import main  # noqa: E402

NAME = "llamada_catalogo.txt"

# (sintético, gold), línea a línea. Los números son los de la línea.
CALL = [
    ("AGENT-1: Buenos días.",                                                   # 1
     "AGENT-1: Buenos días."),
    ("AGENT-1: Gracias por llamar a Kalea Telecom, le atiende Iker Zubiri de Soporte Kalea.",  # 2
     "AGENT-1: Gracias por llamar a [ORG], le atiende [PER] de [ORG]."),
    ("CLIENT-1: Hola, quería consultar una factura.",                           # 3
     "CLIENT-1: Hola, quería consultar una factura."),
    ("AGENT-1: ¿Me dice su nombre, por favor?",                                 # 4
     "AGENT-1: ¿Me dice su nombre, por favor?"),
    ("CLIENT-1: Sí, soy Maite Goikoetxea.",                                     # 5
     "CLIENT-1: Sí, soy [PER]."),
    ("AGENT-1: ¿Y su dirección?",                                               # 6
     "AGENT-1: ¿Y su dirección?"),
    ("CLIENT-1: Calle Mayor 12, 3º izquierda.",                                 # 7
     "CLIENT-1: [ADDRESS]."),
    ("AGENT-1: Para verificar, ¿los últimos dígitos de su DNI?",               # 8
     "AGENT-1: Para verificar, ¿los últimos dígitos de su DNI?"),
    ("CLIENT-1: Termina en 456K.",                                              # 9
     "CLIENT-1: Termina en [ID_PARTIAL]."),
    ("AGENT-1: ¿Qué servicio tiene contratado?",                                # 10
     "AGENT-1: ¿Qué servicio tiene contratado?"),
    ("CLIENT-1: La fibra de 600 megas.",                                        # 11
     "CLIENT-1: La [SERVICE]."),
    ("AGENT-1: ¿Un teléfono de contacto?",                                      # 12
     "AGENT-1: ¿Un teléfono de contacto?"),
    ("CLIENT-1: Sí, el 612 345 678.",                                           # 13
     "CLIENT-1: Sí, el [PHONE]."),
    ("AGENT-1: ¿Y el fijo?",                                                    # 14
     "AGENT-1: ¿Y el fijo?"),
    ("CLIENT-1: Acaba en 21 43.",                                               # 15
     "CLIENT-1: Acaba en [PHONE_PARTIAL]."),
    ("AGENT-1: Perfecto, le paso con Facturación Kalea y le llaman desde Kalea Telecom.",  # 16
     "AGENT-1: Perfecto, le paso con [ORG] y le llaman desde [ORG]."),
    ("CLIENT-1: Muchas gracias.",                                               # 17
     "CLIENT-1: Muchas gracias."),
    ("AGENT-1: A usted, que tenga buen día.",                                   # 18
     "AGENT-1: A usted, que tenga buen día."),
]

SYNTHETIC = "".join(s + "\n" for s, _ in CALL)
GOLD = "".join(g + "\n" for _, g in CALL)


def edit_line(line_no: int, old: str, new: str) -> str:
    """Gold con un único cambio en una línea."""
    lines = GOLD.splitlines(keepends=True)
    assert lines[line_no - 1].count(old) == 1, (line_no, old)
    lines[line_no - 1] = lines[line_no - 1].replace(old, new)
    return "".join(lines)


def merge_lines_1_2() -> str:
    lines = GOLD.splitlines(keepends=True)
    merged = lines[0].rstrip("\n") + " " + lines[1].removeprefix("AGENT-1: ")
    return merged + "".join(lines[2:])


# Cada caso: nombre de archivo -> contenido de la predicción.
CASES = {
    "00_base":                {NAME: GOLD},
    "01_tipo_incorrecto":     {NAME: edit_line(5, "[PER]", "[ORG]")},
    "02_completa_parcial":    {NAME: edit_line(13, "[PHONE]", "[PHONE_PARTIAL]")},
    "03_span_corto":          {NAME: edit_line(5, "[PER]", "[PER] Goikoetxea")},
    "04_span_largo":          {NAME: edit_line(5, "soy [PER]", "[PER]")},
    "05_sin_tapar":           {NAME: edit_line(13, "[PHONE]", "612 345 678")},
    "06_etiqueta_de_mas":     {NAME: edit_line(3, "factura", "[ORG]")},
    "07_mencion_partida":     {NAME: edit_line(7, "[ADDRESS]", "[ADDRESS] [ADDRESS]")},
    "08_menciones_unidas":    {NAME: edit_line(2, "[PER] de [ORG]", "[ORG]")},
    "09_minusculas":          {NAME: edit_line(13, "[PHONE]", "[phone]")},
    "10_etiqueta_inventada":  {NAME: edit_line(5, "[PER]", "[NAME]")},
    "11_marca_sin_sustituir": {NAME: edit_line(13, "[PHONE]", "[PHONE] 612 345 678")},
    "12_texto_cambiado":      {NAME: edit_line(16, "Perfecto", "Vale")},
    "13_linea_en_blanco":     {NAME: GOLD + "\n"},
    "14_lineas_unidas":       {NAME: merge_lines_1_2()},
    "15_archivo_renombrado":  {"llamada_renombrada.txt": GOLD},
}


def f1(tp: int, n_gold: int, n_pred: int) -> F:
    return F(2 * tp, n_gold + n_pred)


# Resultados esperados (resumen global). Claves:
#   cov  = menciones de PII totalmente tapadas      (de 10)
#   leak = conversaciones con fuga                  (de 1)
#   det  = F1 estricto sin tipo                     (gold: 11 spans)
#   cls  = F1 estricto micro con tipo
#   warn = texto del aviso esperado (None: ningún aviso)
PERFECT = dict(cov=F(1), leak=F(0), det=F(1), cls=F(1), warn=None)
ZERO = dict(cov=F(0), leak=F(1), det=F(0), cls=F(0))

MISMATCH = "cambian texto fuera de las etiquetas en 1 líneas"

EXPECTED = {
    "00_base":                PERFECT,
    # Detecta el nombre pero lo llama ORG: solo baja la clasificación.
    "01_tipo_incorrecto":     dict(cov=F(1), leak=F(0), det=F(1), cls=f1(10, 11, 11), warn=None),
    # PHONE como PHONE_PARTIAL: igual que el 01 (y bien con base labels).
    "02_completa_parcial":    dict(cov=F(1), leak=F(0), det=F(1), cls=f1(10, 11, 11), warn=None),
    # Tapa "Maite" pero no "Goikoetxea": fuga.
    "03_span_corto":          dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 11), cls=f1(10, 11, 11), warn=None),
    # Tapa "soy Maite Goikoetxea": sin fuga, pero mismos F1 estrictos que el 03.
    "04_span_largo":          dict(cov=F(1), leak=F(0), det=f1(10, 11, 11), cls=f1(10, 11, 11), warn=None),
    # Deja el teléfono a la vista: falta 1 span.
    "05_sin_tapar":           dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 10), cls=f1(10, 11, 10), warn=None),
    # Etiqueta "factura" como ORG: sobra 1 span.
    "06_etiqueta_de_mas":     dict(cov=F(1), leak=F(0), det=f1(11, 11, 12), cls=f1(11, 11, 12), warn=None),
    # Parte la dirección en dos: 2 spans predichos, ninguno exacto.
    "07_mencion_partida":     dict(cov=F(1), leak=F(0), det=f1(10, 11, 12), cls=f1(10, 11, 12), warn=None),
    # Une "[PER] de [ORG]" en un solo [ORG]: se pierden 2 spans y sobra 1.
    "08_menciones_unidas":    dict(cov=F(1), leak=F(0), det=f1(9, 11, 10), cls=f1(9, 11, 10), warn=None),
    # Fallos de formato: la línea no cuadra y cuenta como no tapada.
    "09_minusculas":          dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 10), cls=f1(10, 11, 10), warn=MISMATCH),
    "10_etiqueta_inventada":  dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 10), cls=f1(10, 11, 10), warn=MISMATCH),
    "11_marca_sin_sustituir": dict(cov=F(9, 10), leak=F(1), det=f1(10, 11, 10), cls=f1(10, 11, 10), warn=MISMATCH),
    # La línea 16 tiene dos ORG: se pierden las dos.
    "12_texto_cambiado":      dict(cov=F(8, 10), leak=F(1), det=f1(9, 11, 9), cls=f1(9, 11, 9), warn=MISMATCH),
    # Línea en blanco de más al final: se ignora.
    "13_linea_en_blanco":     PERFECT,
    "14_lineas_unidas":       dict(ZERO, warn="distinto número de líneas"),
    "15_archivo_renombrado":  dict(ZERO, warn="faltan 1 predicciones"),
}


# ============================================================
# EJECUCIÓN
# ============================================================

def write(directory: Path, files: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8", newline="")
    return directory


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Evalúa los 16 casos una vez y devuelve {caso: (resultados, salida)}."""
    base = tmp_path_factory.mktemp("catalogo")
    synthetic = write(base / "synthetic", {NAME: SYNTHETIC})
    gold = write(base / "gold", {NAME: GOLD})

    out = {}
    for case, files in CASES.items():
        pred = write(base / case, files)
        json_out = base / f"{case}.json"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(["evaluate", "--set", "caso", str(synthetic), str(gold),
                  "--pred", str(pred), "--out", str(json_out)])
        out[case] = (json.loads(json_out.read_text(encoding="utf-8")), buffer.getvalue())
    return out


def test_catalog_has_15_cases_plus_base():
    assert len(CASES) == 16 and set(CASES) == set(EXPECTED)


def test_gold_is_consistent():
    # El gold se alinea exacto con el sintético y tiene 11 menciones.
    from anon_eval.align import align
    alignment = align(GOLD, SYNTHETIC)
    assert alignment.status == "exact"
    assert len(alignment.spans) == 11


@pytest.mark.parametrize("case", list(EXPECTED))
def test_case(results, case):
    data, output = results[case]
    summary = data["summary"]
    expected = EXPECTED[case]

    assert summary["pii_mention_coverage"] == pytest.approx(float(expected["cov"]))
    assert summary["pii_leaked_conversations"] == pytest.approx(float(expected["leak"]))
    assert summary["detection_strict_f1"] == pytest.approx(float(expected["det"]))
    assert summary["classification_strict_micro_f1"] == pytest.approx(float(expected["cls"]))

    warnings = [line for line in output.splitlines() if line.startswith("AVISO")]
    if expected["warn"] is None:
        assert warnings == []
    else:
        assert len(warnings) == 1 and expected["warn"] in warnings[0]


# ============================================================
# LO QUE ENSEÑA EL CATÁLOGO
# ============================================================

def spans_all(data):
    return data["overall"]["spans"]["all"]


def test_02_partial_is_correct_with_base_labels(results):
    data, _ = results["02_completa_parcial"]
    base = spans_all(data)["classification_base_labels"]["strict"]["micro"]["f1"]
    assert base == pytest.approx(1.0)


def test_03_and_04_same_strict_but_only_03_leaks(results):
    short, _ = results["03_span_corto"]
    long, _ = results["04_span_largo"]
    assert short["summary"]["detection_strict_f1"] == long["summary"]["detection_strict_f1"]
    assert short["summary"]["pii_leaked_conversations"] == 1.0
    assert long["summary"]["pii_leaked_conversations"] == 0.0
    # Overlap sí cuenta como acierto el span corto.
    assert spans_all(short)["detection"]["overlap"]["recall"] == pytest.approx(1.0)


def test_04_extra_word_lowers_char_precision_only(results):
    data, _ = results["04_span_largo"]
    char = spans_all(data)["detection"]["char"]
    gold_chars = char["support"]
    assert char["recall"] == pytest.approx(1.0)
    assert char["precision"] == pytest.approx(gold_chars / (gold_chars + len("soy")))


def test_07_split_mention_keeps_all_characters(results):
    # El espacio entre las dos etiquetas no cuenta en las métricas por carácter.
    data, _ = results["07_mencion_partida"]
    assert data["summary"]["detection_char_f2"] == pytest.approx(1.0)


def test_09_and_11_score_like_leaving_the_data_unmasked(results):
    # Un despiste de mayúsculas (09) y dejar el valor junto a la etiqueta (11)
    # dan exactamente lo mismo que no tapar el teléfono (05).
    unmasked = results["05_sin_tapar"][0]["summary"]
    assert results["09_minusculas"][0]["summary"] == unmasked
    assert results["11_marca_sin_sustituir"][0]["summary"] == unmasked


def test_09_to_12_give_the_same_warning(results):
    # Hoy el aviso no distingue el tipo de fallo de formato.
    warnings = {
        case: [l for l in results[case][1].splitlines() if l.startswith("AVISO")]
        for case in ("09_minusculas", "10_etiqueta_inventada",
                     "11_marca_sin_sustituir", "12_texto_cambiado")
    }
    assert len({tuple(w) for w in warnings.values()}) == 1


def test_char_f2_weights_by_length(results):
    # Perder un nombre (10) pesa distinto que perder un teléfono (09) por
    # carácter, aunque por mención cuenten igual.
    name = results["10_etiqueta_inventada"][0]["summary"]
    phone = results["09_minusculas"][0]["summary"]
    assert name["pii_mention_coverage"] == phone["pii_mention_coverage"]
    assert name["detection_char_f2"] != phone["detection_char_f2"]


# ============================================================
# VALIDADOR: EL MOTIVO DE CADA FALLO DE FORMATO
# ============================================================
#
# Los casos 09 a 12 dan el mismo aviso al evaluar; el validador tiene que
# distinguirlos. Los demás (fallos de anonimización, no de formato) tienen que
# pasar la validación sin ningún problema.

VALIDATION = {
    "09_minusculas":          [("lowercase_label", 13, "[phone] (debe ser [PHONE])")],
    "10_etiqueta_inventada":  [("unknown_label", 5, "[NAME]")],
    "11_marca_sin_sustituir": [("value_next_to_tag", 13, "[PHONE] 612 345")],
    "12_texto_cambiado":      [("text_changed", 16, "«Perfecto» → «Vale»")],
    "14_lineas_unidas":       [("line_count", None, "17 y el sintético 18; deja de cuadrar en la línea 1")],
}


@pytest.mark.parametrize("case", [c for c in CASES if NAME in CASES[c]])
def test_validator_explains_each_case(case):
    from anon_eval.validate import validate_text
    problems = validate_text(CASES[case][NAME], SYNTHETIC)
    expected = VALIDATION.get(case, [])
    assert len(problems) == len(expected)
    for problem, (reason, line_no, detail) in zip(problems, expected):
        assert problem.reason == reason
        assert problem.line_no == line_no
        assert detail in problem.detail


def test_validator_renamed_file(tmp_path, capsys):
    synthetic = write(tmp_path / "synthetic", {NAME: SYNTHETIC})
    gold = write(tmp_path / "gold", {NAME: GOLD})
    pred = write(tmp_path / "pred", CASES["15_archivo_renombrado"])
    with pytest.raises(SystemExit) as exit_info:
        main(["validate", "--set", "caso", str(synthetic), str(gold), "--pred", str(pred)])
    assert exit_info.value.code == 1
    output = capsys.readouterr().out
    assert f"{NAME}: falta el archivo" in output
    assert "llamada_renombrada.txt" in output
    assert "¿se han guardado con otro nombre?" in output
