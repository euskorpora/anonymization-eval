# anonymization-eval

Repositorio de evaluación de sistemas de anonimización de transcripciones
telefónicas. Compara el resultado de un modelo con el ground truth anotado a
mano y calcula métricas de privacidad, detección y clasificación.

## Qué se compara

Para cada llamada hay tres archivos **con el mismo nombre**:

| | Qué es | Ejemplo |
|---|---|---|
| **synthetic** | Lo que recibe el modelo: la llamada con valores falsos | `AGENT-1: Gracias, Marta Etxeberria, buen día.` |
| **gold** | Ground truth: la llamada anonimizada a mano y revisada | `AGENT-1: Gracias, [PER], buen día.` |
| **pred** | Resultado del modelo: su versión anonimizada | `AGENT-1: Gracias, [PER], buen día.` |

El modelo tiene que devolver el texto **igual que lo recibió**, sustituyendo
cada dato por su etiqueta (`[PER]`, `[PHONE]`, `[EMAIL_PARTIAL]`…). Las
etiquetas válidas están en `src/anon_eval/config.py` y deben coincidir con las
del repo de preparación de datos.

Para comparar gold y predicción carácter a carácter, los dos se alinean con el
texto sintético: cada etiqueta pasa a ser un *span* (posición de inicio y fin en
el sintético).

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuración de los datos

**Los datos no van en el repo.** Copia `eval_config.example.json` como
`eval_config.json` (está en `.gitignore`) y pon tus rutas:

```json
{
  "sets": [
    {"name": "real",      "synthetic": ".../synthetic",           "gold": ".../input"},
    {"name": "generated", "synthetic": ".../synthetic_generated", "gold": ".../tagged_generated"}
  ]
}
```

Cada conjunto (`real`, `generated`…) se evalúa junto con los demás y también
por separado.

También se pueden pasar las carpetas sin archivo de configuración:
`--set NOMBRE CARPETA_SINTETICA CARPETA_GOLD` (repetible).

## Uso

### 1. Comprobar el ground truth

```bash
python run.py check-gold --config eval_config.json
```

Verifica que cada archivo del gold se alinea con su sintético (el texto fuera de
las etiquetas tiene que ser idéntico). Muestra los archivos con problemas:

- **Fallidos**: el gold y el sintético no cuadran. Quedan fuera de la
  evaluación hasta que se corrijan.
- **Ambiguos**: líneas donde el valor sintético contiene el mismo texto que
  separa dos etiquetas (`Bai, [ADDRESS], [LOC] da.` frente a
  `Bai, Madril kalea, 43, Bilbo da.`). Se alinean, pero conviene revisarlas.

Con `--export gold_spans.jsonl` guarda los spans del gold.

### 2. Evaluar un modelo

```bash
python run.py evaluate --config eval_config.json --pred /ruta/salidas_modelo --name modelo_x --out results/modelo_x.json
```

- `--pred`: carpeta con las salidas del modelo, con los mismos nombres de
  archivo que el gold (también se aceptan en subcarpetas con el nombre del
  conjunto, p. ej. `pred/real/...`).
- `--out`: JSON con todas las métricas. En pantalla se muestra el resumen.
- `--keep-whitespace`: contar los espacios en las métricas por carácter (por
  defecto se ignoran).

## Métricas

### Resumen (lo que se muestra en pantalla)

| Métrica | Qué mide |
|---|---|
| Menciones totalmente tapadas (PII) | % de menciones de datos personales con **todos** sus caracteres tapados |
| Conversaciones con fuga (PII) | % de llamadas con al menos un dato personal sin tapar del todo |
| F1 estricto (detección) | Spans con los mismos límites exactos, sin mirar el tipo |
| F2 por carácter (detección) | Caracteres sensibles tapados, dando el doble de peso al recall |
| F1 estricto micro / macro (clasificación) | Mismos límites **y** misma etiqueta; macro = media por etiqueta |

### Resultados completos (`--out`)

Para el conjunto completo (`overall`) y para cada origen (`by_source`), y en
cada caso para todas las etiquetas (`all`), solo PII (`pii`) y solo contenido
comercial (`content`: `QUANTITY`, `SERVICE`):

- **detection** (sin tipo): precisión, recall, F1 y F2 con tres criterios:
  - `strict`: mismo inicio y mismo fin.
  - `overlap`: los spans se pisan.
  - `char`: posición a posición.
- **classification** (con tipo): los mismos tres criterios exigiendo la misma
  etiqueta, con `micro`, `macro` y `per_label`.
- **classification_base_labels**: igual, pero uniendo cada etiqueta con su
  parcial (`PHONE_PARTIAL` cuenta como `PHONE`).
- **privacy**: cobertura de menciones y de menciones parciales, y
  conversaciones con fuga.

En `meta.prediction_alignment` se indica cuántas predicciones cuadraron con el
sintético y cuántas no (ver *Convenciones*).

Todas las métricas se calculan sobre el corpus completo (sumando aciertos y
errores de todas las llamadas), no como media de cada llamada.

## Convenciones

- **Offsets**: sobre el texto sintético completo (prefijos de hablante y saltos
  de línea incluidos), base 0, inicio inclusivo y fin exclusivo, en code points
  de Unicode.
- **Privacidad**: cualquier etiqueta tapa, aunque su tipo sea incorrecto. Tapar
  `Ane` con `[ORG]` no es una fuga (sí un error de clasificación).
- **El modelo no puede cambiar el texto**: fuera de las etiquetas, la salida
  tiene que ser idéntica al sintético. Una línea que no cuadra (texto cambiado,
  etiqueta que no está en `config.py`…) se evalúa como si el modelo no hubiera
  tapado nada en esa línea. Si cambia el número de líneas, todo el documento
  se evalúa como no anonimizado. En los dos casos se avisa por pantalla.
- **Predicción ausente**: si falta la salida de una llamada, se evalúa como si
  el modelo no hubiera anonimizado nada.
- **Líneas ambiguas**: si el valor de una etiqueta contiene el mismo texto que
  la separa de la siguiente (p. ej. `[PER] de [ORG]` con un nombre que contiene
  "de"), hay varios cortes posibles y se usa siempre el más corto. Gold y
  predicción se alinean con la misma regla, así que una predicción idéntica al
  gold puntúa igual que el gold. En el dataset actual hay 4 líneas así;
  revisadas a mano, en 1 el corte no es el correcto. No afecta a las métricas
  de privacidad. Se pueden revisar con `scripts/show_ambiguous.py`.
- **Saltos de línea**: al comprobar el gold no se tienen en cuenta las
  diferencias de saltos de línea (`\r\n` frente a `\n`, o la falta de salto
  final) entre el gold y el sintético.
- **Macro F1**: es la media sobre las etiquetas que aparecen en el gold **o**
  en la predicción. Una etiqueta que el modelo predice pero que no está en el
  gold entra en la media con F1 = 0, así que inventarse etiquetas penaliza.
  Con pocos datos, esto puede bajar mucho la macro respecto a la micro.

## Scripts de apoyo

En `scripts/` hay dos herramientas para comprobar el evaluador y el gold:

- **`perturb_gold.py`**: genera predicciones estropeadas a propósito a partir
  del gold y calcula qué resultados debería dar el evaluador con ellas. Sirve
  para comprobar que las métricas se comportan bien con modelos imperfectos.
  Tiene tres modos: `drop` (quita etiquetas), `swap` (cambia etiquetas) y
  `edit` (cambia texto fuera de las etiquetas).

  ```bash
  python scripts/perturb_gold.py --config eval_config.json --mode drop --rate 0.1 --out data/pred_drop10
  python run.py evaluate --config eval_config.json --pred data/pred_drop10
  ```

  Los valores esperados que imprime el script tienen que coincidir con la
  columna `global` del evaluador.

- **`show_ambiguous.py`**: muestra las líneas ambiguas del gold con los dos
  cortes posibles, para revisarlas a mano.

  ```bash
  python scripts/show_ambiguous.py --config eval_config.json
  ```

## Catálogo de fallos

Además de los tests y los scripts de apoyo, el evaluador se ha comprobado con
un catálogo de fallos hechos a mano: se toma **una llamada real** del gold y se
crean 15 copias, cada una con **un solo fallo** del tipo que cometería un
modelo. Al cambiar una sola cosa cada vez, se sabe exactamente qué métricas
deberían moverse y cuánto. En la última comprobación (19/11/2026), los 15
casos dieron exactamente el resultado esperado.

| # | Fallo | Qué simula | Qué debe pasar |
|---|---|---|---|
| 1 | `[PER]` → `[ORG]` | Detecta el dato, tipo incorrecto | Privacidad y detección intactas; baja la clasificación |
| 2 | `[PHONE]` → `[PHONE_PARTIAL]` | Confunde completa con parcial | Baja la clasificación, pero no la versión que une parciales |
| 3 | `[PER]` → `[PER] Apellido` | Tapa solo parte del dato | Fuga; falla el estricto, acierta el solapamiento |
| 4 | La etiqueta tapa una palabra de más | Tapa más de la cuenta | Sin fuga; falla el estricto; baja un poco la precisión por carácter |
| 5 | `[PHONE]` → el número | No detecta el dato | Baja la cobertura; la llamada tiene fuga |
| 6 | Una palabra normal → `[ORG]` | Detecta algo que no es PII | Sin fuga; baja la precisión |
| 7 | `[ADDRESS]` → `[ADDRESS] [ADDRESS]` | Parte una mención en dos | Sin fuga (el espacio no cuenta); falla el estricto |
| 8 | `[PER] de [ORG]` → `[ORG]` | Une dos menciones en una | Sin fuga; falla el estricto |
| 9 | `[PHONE]` → `[phone]` | Etiqueta en minúsculas | Aviso; la línea cuenta como sin tapar |
| 10 | `[PER]` → `[NAME]` | Etiqueta que no existe | Aviso; la línea cuenta como sin tapar |
| 11 | `[PHONE]` → `[PHONE] número` | Marca en vez de sustituir | Aviso; la línea cuenta como sin tapar |
| 12 | Una palabra cambiada fuera de las etiquetas | Reescribe el texto | Aviso; se pierden todas las menciones de esa línea |
| 13 | Línea en blanco de más al final | Despiste de formato | Aviso; toda la llamada cuenta como no anonimizada |
| 14 | Dos líneas unidas en una | Cambia la estructura | Aviso; toda la llamada cuenta como no anonimizada |
| 15 | Archivo con otro nombre | Error al guardar | Aviso de predicción ausente; toda la llamada sin anonimizar |

Lo que muestran los resultados:

- **Estricto y privacidad miden cosas distintas**: los casos 3 y 4 dan el
  mismo F1 estricto, pero el 3 tiene una fuga y el 4 no.
- **Los fallos de formato pesan mucho**: una etiqueta en minúsculas (9)
  puntúa igual que dejar el dato sin tapar (5), y una línea en blanco de más
  (13) deja la llamada entera a cero.
- **El aviso no distingue el tipo de fallo**: los casos 9 a 12 dan el mismo
  aviso, aunque en el 11 el dato está a la vista y en el 9 solo hay un
  despiste de formato.
- **El F2 por carácter pesa por longitud**: perder un nombre de empresa largo
  cuenta más que perder un trozo de teléfono.

### Cómo repetirlo

El catálogo vive en `data/error_cases/` (fuera de git, porque usa una llamada
real): `synthetic/` y `gold/` con la llamada, `00_base/` con el gold sin
cambios (debe dar todo a 1) y una carpeta por caso. Para evaluarlos todos:

```bash
for caso in data/error_cases/[0-9][0-9]_*/; do
    echo "=================== $(basename $caso)"
    python run.py evaluate --set caso data/error_cases/synthetic data/error_cases/gold --pred $caso \
        | grep -E "AVISO|tapadas|fuga|F1 estricto|F2"
done
```

## Referencias

- MEDDOCAN (Marimon et al., 2019): evaluación separada de detección de spans
  sensibles y de clasificación por tipo; el recall como métrica crítica.
- i2b2/UTHealth 2014 (Stubbs y Uzuner, 2015): micro F1 con criterios estricto y
  relajado.
- SemEval-2013 Task 9.1: esquemas estricto / parcial, con y sin tipo.
- SemEval-2021 Task 5, Toxic Spans (Pavlopoulos et al., 2021): F1 por carácter.
- TAB (Pilán et al., 2022): recall como medida de protección de la privacidad.

## Tests

```bash
python -m pytest tests -v
```

Todos los tests usan ejemplos inventados.
