from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from .align import align, read_text, rebuild_tagged
from .metrics import EvalDoc, evaluate_docs
from .validate import REASONS, validate_text


# ============================================================
# CONJUNTOS DE DATOS
# ============================================================
#
# Cada conjunto es una pareja de carpetas con los mismos nombres de archivo:
#   - synthetic: lo que recibe el modelo (texto con valores falsos)
#   - gold:      ground truth (texto con etiquetas, revisado a mano)

@dataclass
class DataSet:
    name: str
    synthetic: Path
    gold: Path


def sets_from_args(raw_sets: list[list[str]] | None, config_path: Path | None) -> list[DataSet]:
    sets: list[DataSet] = []

    if config_path is not None:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        base = config_path.parent

        def resolve(value: str) -> Path:
            path = Path(value)
            return path if path.is_absolute() else (base / path)

        for item in config["sets"]:
            sets.append(DataSet(
                name=item["name"],
                synthetic=resolve(item["synthetic"]),
                gold=resolve(item["gold"]),
            ))

    for raw in raw_sets or []:
        if len(raw) != 3:
            sys.exit("Cada --set necesita: NOMBRE CARPETA_SINTETICA CARPETA_GOLD")
        sets.append(DataSet(raw[0], Path(raw[1]), Path(raw[2])))

    if not sets:
        sys.exit("Indica los datos con --config o con --set.")

    return sets


def list_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        sys.exit(f"ERROR: no existe la carpeta {directory}")

    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix == ".txt" and not path.name.startswith(".")
    )

    if not files:
        others = [p.name for p in directory.iterdir() if p.is_file()][:5]
        hint = f" Archivos encontrados sin .txt: {', '.join(others)}" if others else ""
        print(f"AVISO: no hay archivos .txt en {directory}.{hint}")

    return files


# ============================================================
# CARGA DEL GOLD
# ============================================================

def normalize_newlines(text: str) -> str:
    """Unifica los saltos de línea (\\r\\n, \\r -> \\n) y quita los del final.

    Así un gold guardado con saltos de Windows o sin salto final no se da por
    fallido si el contenido coincide. Los offsets no cambian: siempre se
    calculan sobre el sintético tal cual.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


def load_gold(data_set: DataSet) -> tuple[list[EvalDoc], dict]:
    """Alinea el ground truth con el sintético. Devuelve (docs, informe)."""
    docs, report = [], {"files": 0, "exact": 0, "ambiguous": 0, "failed": 0,
                        "missing_synthetic": 0, "problems": {}}

    for gold_path in list_files(data_set.gold):
        report["files"] += 1
        synthetic_path = data_set.synthetic / gold_path.name

        if not synthetic_path.exists():
            report["missing_synthetic"] += 1
            report["problems"][gold_path.name] = {"type": "missing_synthetic"}
            continue

        text = read_text(synthetic_path)
        gold_tagged = read_text(gold_path)
        alignment = align(gold_tagged, text)

        rebuilt = rebuild_tagged(text, alignment.spans)
        if alignment.status == "failed" or normalize_newlines(rebuilt) != normalize_newlines(gold_tagged):
            report["failed"] += 1
            report["problems"][gold_path.name] = {
                "type": "gold_alignment_failed",
                "mismatched_lines": alignment.mismatched_lines,
                "line_count_mismatch": alignment.line_count_mismatch,
            }
            continue

        report[alignment.status] += 1
        if alignment.ambiguous_lines:
            report["problems"][gold_path.name] = {
                "type": "ambiguous", "lines": alignment.ambiguous_lines,
            }

        docs.append(EvalDoc(
            doc_id=gold_path.name, source=data_set.name, text=text,
            gold=alignment.spans, pred=[],
        ))

    return docs, report


def find_prediction(pred_dir: Path, source: str, doc_id: str) -> Path | None:
    """La predicción puede estar en la carpeta o en una subcarpeta del conjunto."""
    candidates = [pred_dir / doc_id, pred_dir / source / doc_id]
    return next((p for p in candidates if p.exists()), None)


def attach_predictions(docs: list[EvalDoc], pred_dir: Path) -> dict:
    """Añade el resultado del modelo a cada documento.

    El modelo tiene que devolver el texto igual que lo recibió, cambiando
    solo los datos por etiquetas. Si no lo hace:
      - Una línea que no cuadra con el sintético se evalúa como si el modelo
        no hubiera tapado nada en esa línea.
      - Si falta el archivo, no está en UTF-8 o tiene distinto número de
        líneas, se evalúa el documento entero como no anonimizado.

    Devuelve un recuento de cómo fue el alineamiento de las predicciones.
    """
    stats = {"exact": 0, "ambiguous": 0, "with_mismatched_lines": 0,
             "mismatched_lines": 0, "line_count_mismatch": 0, "missing": 0,
             "not_utf8": 0}

    for doc in docs:
        pred_path = find_prediction(pred_dir, doc.source, doc.doc_id)

        if pred_path is None:
            stats["missing"] += 1
            continue

        try:
            pred_text = read_text(pred_path)
        except UnicodeDecodeError:
            stats["not_utf8"] += 1
            continue

        alignment = align(pred_text, doc.text, lenient_whitespace=True)
        doc.pred = alignment.spans

        if alignment.line_count_mismatch:
            stats["line_count_mismatch"] += 1
        elif alignment.mismatched_lines:
            stats["with_mismatched_lines"] += 1
            stats["mismatched_lines"] += len(alignment.mismatched_lines)
        else:
            stats[alignment.status] += 1

    return stats


# ============================================================
# COMANDOS
# ============================================================

def check_gold(sets: list[DataSet], export: Path | None) -> None:
    print()
    print("=" * 80)
    print("COMPROBACIÓN DEL GROUND TRUTH")
    print("=" * 80)

    all_docs, ok = [], True

    for data_set in sets:
        docs, report = load_gold(data_set)
        all_docs.extend(docs)

        print()
        print(f"--- {data_set.name} ---")
        print(f"Archivos: {report['files']}")
        print(f"Exactos: {report['exact']} | Ambiguos: {report['ambiguous']} | "
              f"Fallidos: {report['failed']} | Sin sintético: {report['missing_synthetic']}")
        print(f"Entidades: {sum(len(d.gold) for d in docs)}")

        for name, problem in report["problems"].items():
            if problem.get("line_count_mismatch"):
                detail = "distinto número de líneas"
            else:
                detail = f"líneas {problem.get('lines') or problem.get('mismatched_lines') or ''}"
            print(f"  {problem['type']}: {name} ({detail})")

        ok = ok and report["failed"] == 0 and report["missing_synthetic"] == 0

    if export is not None:
        export.parent.mkdir(parents=True, exist_ok=True)
        with open(export, "w", encoding="utf-8", newline="\n") as f:
            for doc in all_docs:
                f.write(json.dumps({
                    "id": doc.doc_id,
                    "source": doc.source,
                    "text": doc.text,
                    "entities": [{
                        "start": s.start, "end": s.end, "label": s.label,
                        "tag_id": s.tag_id,
                    } for s in doc.gold],
                }, ensure_ascii=False) + "\n")
        print()
        print(f"Spans exportados: {export}")

    print()
    print("=" * 80)
    print("Todo correcto." if ok else "Hay archivos que revisar.")
    print("=" * 80)


def fmt(value) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def print_summary(results: dict) -> None:
    rows = [
        ("Privacidad (PII)", None),
        ("  Menciones totalmente tapadas", "pii_mention_coverage"),
        ("  Conversaciones con fuga", "pii_leaked_conversations"),
        ("Detección (sin tipo)", None),
        ("  F1 estricto", "detection_strict_f1"),
        ("  F2 por carácter", "detection_char_f2"),
        ("Clasificación (con tipo)", None),
        ("  F1 estricto micro", "classification_strict_micro_f1"),
        ("  F1 estricto macro", "classification_strict_macro_f1"),
    ]

    sources = list(results["by_source"])
    header = f"{'':36}{'global':>10}" + "".join(f"{s:>12}" for s in sources)
    print(header)

    for title, key in rows:
        if key is None:
            print(title)
            continue
        values = [results["summary"][key]] + [results["by_source"][s]["summary"][key] for s in sources]
        print(f"{title:36}{fmt(values[0]):>10}" + "".join(f"{fmt(v):>12}" for v in values[1:]))


def evaluate(sets: list[DataSet], pred_dir: Path, out: Path | None,
             model_name: str | None, keep_whitespace: bool) -> dict:
    print()
    print("=" * 80)
    print("EVALUACIÓN")
    print("=" * 80)
    print(f"Modelo: {model_name or pred_dir.name}")
    print(f"Predicciones: {pred_dir}")

    docs, gold_reports = [], {}
    for data_set in sets:
        set_docs, report = load_gold(data_set)
        docs.extend(set_docs)
        gold_reports[data_set.name] = {k: v for k, v in report.items() if k != "problems"}
        if report["failed"] or report["missing_synthetic"]:
            print(f"AVISO: {data_set.name}: {report['failed']} gold sin alinear y "
                  f"{report['missing_synthetic']} sin sintético quedan fuera "
                  f"(detalle con 'python run.py check-gold').")

    if not docs:
        sys.exit("ERROR: no hay ningún documento del gold que evaluar. Revisa las rutas "
                 "y ejecuta 'python run.py check-gold' para ver el detalle.")

    if not pred_dir.is_dir():
        sys.exit(f"ERROR: no existe la carpeta de predicciones {pred_dir}")

    pred_stats = attach_predictions(docs, pred_dir)
    print(f"Documentos evaluados: {len(docs)}")
    if pred_stats["missing"]:
        print(f"AVISO: faltan {pred_stats['missing']} predicciones "
              f"(se evalúan como sin anonimizar).")
    if pred_stats["not_utf8"]:
        print(f"AVISO: {pred_stats['not_utf8']} predicciones no están en UTF-8 "
              f"(se evalúan como sin anonimizar).")
    if pred_stats["line_count_mismatch"]:
        print(f"AVISO: {pred_stats['line_count_mismatch']} predicciones tienen distinto número "
              f"de líneas que el sintético (se evalúan como sin anonimizar).")
    if pred_stats["with_mismatched_lines"]:
        print(f"AVISO: {pred_stats['with_mismatched_lines']} predicciones cambian texto fuera de "
              f"las etiquetas en {pred_stats['mismatched_lines']} líneas "
              f"(esas líneas se evalúan como sin anonimizar).")
    if any(pred_stats[k] for k in ("missing", "not_utf8", "line_count_mismatch", "with_mismatched_lines")):
        print("       Motivo de cada caso: python run.py validate con los mismos datos y --pred.")

    results = evaluate_docs(docs, ignore_space=not keep_whitespace)

    results["meta"] = {
        "model": model_name or pred_dir.name,
        "predictions": str(pred_dir),
        "documents": len(docs),
        "prediction_alignment": pred_stats,
        "char_metrics_ignore_whitespace": not keep_whitespace,
        "gold": gold_reports,
    }

    print()
    print_summary(results)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print()
        print(f"Resultados completos: {out}")

    print("=" * 80)
    return results


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def validate(sets: list[DataSet], pred_dir: Path, max_lines: int) -> bool:
    """Explica los problemas de formato de las predicciones. No puntúa nada."""
    print()
    print("=" * 80)
    print("VALIDACIÓN DE FORMATO")
    print("=" * 80)
    print(f"Predicciones: {pred_dir}")

    if not pred_dir.is_dir():
        sys.exit(f"ERROR: no existe la carpeta de predicciones {pred_dir}")

    used: set[Path] = set()
    # motivo -> [nº de casos, archivos afectados]
    totals: dict[str, list] = {reason: [0, set()] for reason in REASONS}

    def count(reason: str, name: str) -> None:
        totals[reason][0] += 1
        totals[reason][1].add(name)

    for data_set in sets:
        expected = list_files(data_set.gold)
        ok = 0
        print()
        print(f"--- {data_set.name} ---")

        for gold_path in expected:
            name = gold_path.name
            synthetic_path = data_set.synthetic / name
            pred_path = find_prediction(pred_dir, data_set.name, name)

            if not synthetic_path.exists():
                continue  # problema del gold, lo explica check-gold
            if pred_path is None:
                print(f"{name}: {REASONS['missing']}")
                count("missing", name)
                continue

            used.add(pred_path.resolve())
            try:
                pred_text = read_text(pred_path)
            except UnicodeDecodeError as error:
                print(f"{name}: {REASONS['encoding']} (byte {error.start})")
                count("encoding", name)
                continue

            problems = validate_text(pred_text, read_text(synthetic_path))
            if not problems:
                ok += 1
                continue

            print(f"{name}:")
            for problem in problems[:max_lines]:
                where = f"línea {problem.line_no}: " if problem.line_no else ""
                print(f"  {where}{REASONS[problem.reason]}: {problem.detail}")
                count(problem.reason, name)
            for problem in problems[max_lines:]:
                count(problem.reason, name)
            if len(problems) > max_lines:
                print(f"  ... y {len(problems) - max_lines} más")

        print(f"Correctos: {ok} de {len(expected)}")

    # Archivos de la carpeta de predicciones que no corresponden a ninguna llamada.
    folders = [pred_dir] + [pred_dir / s.name for s in sets if (pred_dir / s.name).is_dir()]
    extra = sorted(
        path for folder in folders for path in folder.iterdir()
        if path.is_file() and not path.name.startswith(".") and path.resolve() not in used
    )
    if extra:
        print()
        print("Archivos que sobran:")
        for path in extra:
            print(f"  {path.relative_to(pred_dir)}")
            count("extra", path.name)
        if totals["missing"][0]:
            print("  (también faltan archivos: ¿se han guardado con otro nombre?)")

    problems_found = any(n for n, _ in totals.values())

    print()
    print("=" * 80)
    if not problems_found:
        print("Formato correcto.")
    else:
        print("Problemas de formato (no cambian la nota; en la evaluación, una línea con")
        print("problemas cuenta como no anonimizada y un archivo que falta, que no está en UTF-8")
        print("o con distinto número de líneas cuenta entero como no anonimizado):")
        for reason, (n, files) in totals.items():
            if n:
                unit = ("archivo", "archivos") if reason in ("missing", "extra", "encoding", "line_count") \
                    else ("línea", "líneas")
                print(f"  {REASONS[reason]}: {_plural(n, *unit)}"
                      + (f" en {_plural(len(files), 'archivo', 'archivos')}" if unit[0] == "línea" else ""))
    print("=" * 80)
    return not problems_found


# ============================================================
# CLI
# ============================================================

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluación de sistemas de anonimización contra el ground truth",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_data_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", type=Path, default=None,
                         help="JSON con los conjuntos de datos (ver eval_config.example.json)")
        sub.add_argument("--set", dest="sets", action="append", nargs="+", default=None,
                         metavar="ARG",
                         help="NOMBRE CARPETA_SINTETICA CARPETA_GOLD")

    check_parser = subparsers.add_parser(
        "check-gold",
        help="Comprobar que el ground truth se alinea con los sintéticos",
    )
    add_data_args(check_parser)
    check_parser.add_argument("--export", type=Path, default=None,
                              help="Guardar los spans del gold en un JSONL")

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluar las predicciones de un modelo",
    )
    add_data_args(eval_parser)
    eval_parser.add_argument("--pred", type=Path, required=True,
                             help="Carpeta con las salidas del modelo (mismos nombres de archivo)")
    eval_parser.add_argument("--out", type=Path, default=None,
                             help="JSON donde guardar todas las métricas")
    eval_parser.add_argument("--name", default=None, help="Nombre del modelo")
    eval_parser.add_argument("--keep-whitespace", action="store_true",
                             help="Contar los espacios en las métricas por carácter")

    validate_parser = subparsers.add_parser(
        "validate",
        help="Explicar los problemas de formato de las salidas de un modelo (no puntúa)",
    )
    add_data_args(validate_parser)
    validate_parser.add_argument("--pred", type=Path, required=True,
                                 help="Carpeta con las salidas del modelo (mismos nombres de archivo)")
    validate_parser.add_argument("--max-lines", type=int, default=10,
                                 help="Máximo de líneas con problemas que se muestran por archivo")

    args = parser.parse_args(argv)
    sets = sets_from_args(args.sets, args.config)

    if args.command == "check-gold":
        check_gold(sets, args.export)

    elif args.command == "evaluate":
        evaluate(sets, args.pred, args.out, args.name, args.keep_whitespace)

    elif args.command == "validate":
        if not validate(sets, args.pred, args.max_lines):
            sys.exit(1)


if __name__ == "__main__":
    main()
