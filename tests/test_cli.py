"""Test de extremo a extremo del CLI con archivos INVENTADOS."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anon_eval.cli import main  # noqa: E402

SYNTHETIC = {
    "llamada_1.json.txt": "AGENT-1: Hola, soy Iker de TelefoniaSA.\nCLIENT-1: Soy Ane Agirre, DNI 72451983K.\n",
    "llamada_2.json.txt": "AGENT-1: ¿Su teléfono?\nCLIENT-1: 600111222, eh, el 600111222.\n",
}
GOLD = {
    "llamada_1.json.txt": "AGENT-1: Hola, soy [PER] de [ORG].\nCLIENT-1: Soy [PER], DNI [ID].\n",
    "llamada_2.json.txt": "AGENT-1: ¿Su teléfono?\nCLIENT-1: [PHONE], eh, el [PHONE].\n",
}


def write(directory: Path, files: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8", newline="")
    return directory


@pytest.fixture
def data(tmp_path):
    synthetic = write(tmp_path / "synthetic", SYNTHETIC)
    gold = write(tmp_path / "gold", GOLD)
    config = tmp_path / "eval_config.json"
    config.write_text(json.dumps({"sets": [
        {"name": "real", "synthetic": "synthetic", "gold": "gold"},
    ]}), encoding="utf-8")
    return tmp_path, config


def run_eval(tmp_path, config, predictions: dict) -> dict:
    pred = write(tmp_path / "pred", predictions)
    out = tmp_path / "results.json"
    main(["evaluate", "--config", str(config), "--pred", str(pred), "--out", str(out)])
    return json.loads(out.read_text(encoding="utf-8"))


def test_perfect_model(data):
    tmp_path, config = data
    summary = run_eval(tmp_path, config, GOLD)["summary"]
    assert summary["pii_mention_coverage"] == 1.0
    assert summary["pii_leaked_conversations"] == 0.0
    assert summary["classification_strict_macro_f1"] == 1.0


def test_imperfect_model(data):
    tmp_path, config = data
    results = run_eval(tmp_path, config, {
        # Línea 1: cambia "Hola" por "Buenas" -> la línea no cuadra y cuenta
        # como no tapada (Iker y TelefoniaSA se escapan).
        # Línea 2: deja "Agirre" sin tapar.
        "llamada_1.json.txt": "AGENT-1: Buenas, soy [PER] de [ORG].\nCLIENT-1: Soy [PER] Agirre, DNI [ID].\n",
        "llamada_2.json.txt": GOLD["llamada_2.json.txt"],
    })
    summary = results["summary"]
    # 6 menciones: tapadas el DNI y los dos teléfonos
    assert summary["pii_mention_coverage"] == pytest.approx(3 / 6)
    assert summary["pii_leaked_conversations"] == pytest.approx(1 / 2)
    stats = results["meta"]["prediction_alignment"]
    assert stats["with_mismatched_lines"] == 1 and stats["mismatched_lines"] == 1
    assert stats["exact"] == 1


def test_prediction_with_different_number_of_lines(data):
    tmp_path, config = data
    results = run_eval(tmp_path, config, {
        "llamada_1.json.txt": "AGENT-1: Hola, soy [PER] de [ORG]. CLIENT-1: Soy [PER], DNI [ID].\n",
        "llamada_2.json.txt": GOLD["llamada_2.json.txt"],
    })
    assert results["meta"]["prediction_alignment"]["line_count_mismatch"] == 1
    assert results["summary"]["pii_mention_coverage"] == pytest.approx(2 / 6)


def test_extra_blank_line_at_the_end_does_not_count(data, capsys):
    # Caso 13 del catálogo: una línea en blanco de más al final no debe
    # hacer que la llamada cuente como no anonimizada.
    tmp_path, config = data
    results = run_eval(tmp_path, config, {
        "llamada_1.json.txt": GOLD["llamada_1.json.txt"] + "\n",
        "llamada_2.json.txt": GOLD["llamada_2.json.txt"],
    })
    assert "AVISO" not in capsys.readouterr().out
    assert results["meta"]["prediction_alignment"]["exact"] == 2
    summary = results["summary"]
    assert summary["pii_mention_coverage"] == 1.0
    assert summary["pii_leaked_conversations"] == 0.0
    assert summary["detection_strict_f1"] == 1.0
    assert summary["classification_strict_macro_f1"] == 1.0


def test_spacing_differences_in_predictions_are_ignored(data, capsys):
    tmp_path, config = data
    results = run_eval(tmp_path, config, {
        "llamada_1.json.txt": GOLD["llamada_1.json.txt"].replace(" de ", "  de ").replace("DNI ", "DNI\t"),
        "llamada_2.json.txt": GOLD["llamada_2.json.txt"].replace("\n", "  \n"),
    })
    assert "AVISO" not in capsys.readouterr().out
    assert results["summary"]["detection_strict_f1"] == 1.0
    assert results["summary"]["pii_mention_coverage"] == 1.0


def test_check_gold_does_not_ignore_spacing(data, capsys):
    tmp_path, config = data
    (tmp_path / "gold" / "llamada_1.json.txt").write_text(
        GOLD["llamada_1.json.txt"].replace(" de ", "  de "), encoding="utf-8")
    main(["check-gold", "--config", str(config)])
    assert "Hay archivos que revisar." in capsys.readouterr().out


def test_prediction_not_in_utf8_counts_as_not_anonymized(data, capsys):
    tmp_path, config = data
    pred = write(tmp_path / "pred", GOLD)
    (pred / "llamada_2.json.txt").write_bytes("AGENT-1: ¿Su teléfono?\n".encode("latin-1"))
    out = tmp_path / "results.json"
    main(["evaluate", "--config", str(config), "--pred", str(pred), "--out", str(out)])
    assert "no están en UTF-8" in capsys.readouterr().out
    results = json.loads(out.read_text(encoding="utf-8"))
    assert results["meta"]["prediction_alignment"]["not_utf8"] == 1
    assert results["summary"]["pii_leaked_conversations"] == pytest.approx(1 / 2)


def test_missing_prediction_counts_as_not_anonymized(data):
    tmp_path, config = data
    results = run_eval(tmp_path, config, {"llamada_1.json.txt": GOLD["llamada_1.json.txt"]})
    assert results["meta"]["prediction_alignment"]["missing"] == 1
    assert results["summary"]["pii_leaked_conversations"] == pytest.approx(1 / 2)


def test_check_gold_export(data, capsys):
    tmp_path, config = data
    export = tmp_path / "gold_spans.jsonl"
    main(["check-gold", "--config", str(config), "--export", str(export)])
    assert "Todo correcto." in capsys.readouterr().out
    docs = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines()]
    assert sum(len(d["entities"]) for d in docs) == 6


def test_set_arguments_instead_of_config(data):
    tmp_path, _ = data
    pred = write(tmp_path / "pred", GOLD)
    main(["evaluate", "--set", "real", str(tmp_path / "synthetic"), str(tmp_path / "gold"),
          "--pred", str(pred)])


def test_check_gold_ignores_newline_differences(data, capsys):
    # Gold con saltos de Windows y sin salto final; el sintético usa \n.
    tmp_path, config = data
    (tmp_path / "gold" / "llamada_1.json.txt").write_text(
        GOLD["llamada_1.json.txt"].replace("\n", "\r\n"), encoding="utf-8", newline="")
    (tmp_path / "gold" / "llamada_2.json.txt").write_text(
        GOLD["llamada_2.json.txt"].rstrip("\n"), encoding="utf-8", newline="")
    export = tmp_path / "gold_spans.jsonl"
    main(["check-gold", "--config", str(config), "--export", str(export)])
    assert "Todo correcto." in capsys.readouterr().out
    docs = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines()]
    assert sum(len(d["entities"]) for d in docs) == 6
