# anonymization-eval

Evaluation repository for anonymization systems applied to phone call
transcripts. It compares a model's output against hand-annotated ground truth
and computes privacy, detection and classification metrics.

## What is compared

For each call there are three files **with the same name**:

| | What it is | Example |
|---|---|---|
| **synthetic** | What the model receives: the call with fake values | `AGENT-1: Gracias, Marta Etxeberria, buen día.` |
| **gold** | Ground truth: the call anonymized by hand and reviewed | `AGENT-1: Gracias, [PER], buen día.` |
| **pred** | The model's output: its anonymized version | `AGENT-1: Gracias, [PER], buen día.` |

The model must return the text **exactly as it received it**, replacing each
piece of data with its label (`[PER]`, `[PHONE]`, `[EMAIL_PARTIAL]`…). The
exact rules are in *Output format*.

To compare gold and prediction character by character, both are aligned with
the synthetic text: each label becomes a *span* (start and end position in the
synthetic text).

## Output format

This is what a model must return for its output to be evaluated. A model
whose output does not follow it is still evaluated, but the parts that do not
follow it count as not anonymized (see *What happens if it is not followed*).

### Files

- **One `.txt` file per call**, with **the same name** as the synthetic file
  it received (e.g. `call_0001.json.txt`).
- All files in one folder (the one passed with `--pred`), or in one subfolder
  per set named after the set (`pred/real/`, `pred/generated/`).
- Encoding **UTF-8** (with or without BOM).
- Line breaks `\n` or `\r\n`.

### Lines

- **The same number of lines as the synthetic file, in the same order**: line
  *n* of the output is the anonymized version of line *n* of the input. Lines
  must not be merged, split, added or removed.
- Exception: blank lines at the **end** of the file (empty or only spaces) are
  ignored. A blank line anywhere else counts as an extra line.

### Text

- Outside the labels, each line must be **identical to the synthetic line**:
  same words, same punctuation, same capitalization, same speaker prefix
  (`AGENT-1:`, `CLIENT-1:`…).
- Exception: the amount of spacing does not matter. A run of spaces or tabs is
  equivalent to any other run, and spaces at the start or end of a line are
  ignored. A space that is not in the input, or a missing one, is a change
  (`Holaque` vs. `Hola que`).
- Each piece of data is **replaced** by its label: the original value must not
  remain in the text, neither before nor after the label.
- Text in brackets that is already in the input (`[INAUDIBLE]`…) is left as
  it is.

### Labels

- Only the labels below (defined in `src/anon_eval/config.py`, which must match
  the data preparation repo), **in uppercase and in square brackets**, e.g.
  `[PER]` or `[PHONE_PARTIAL]`.
- The `_PARTIAL` variant is for a fragment of the data instead of the whole
  value (e.g. only the last digits of a phone number).
- An identifier may be added after a colon (`[PER:CLIENTE]`). It is accepted
  but not used in any metric.
- One label per mention; two consecutive mentions get two labels
  (`[PER] de [ORG]`).
- **Basque case suffixes stay outside the label.** The label covers only the
  name, as written without the suffix: `Mikel Arenarekin` → `[PER]rekin`,
  `Mikelekin` → `[PER]ekin`, `ZTK-k` → `[ORG]-k`. A linking vowel (`-ekin`,
  `-etik`) also stays outside. A suffix inside the label (`[PER]` for
  `Mikel Arenarekin`) is not a leak, but the span does not match the gold and
  counts as an error in the strict metrics.

| Label | Partial | Kind |
|---|---|---|
| `PER` | `PER_PARTIAL` | PII: person name |
| `ORG` | `ORG_PARTIAL` | PII: organization |
| `LOC` | `LOC_PARTIAL` | PII: place |
| `ADDRESS` | `ADDRESS_PARTIAL` | PII: postal address |
| `PHONE` | `PHONE_PARTIAL` | PII: phone number |
| `EMAIL` | `EMAIL_PARTIAL` | PII: e-mail address |
| `ID` | `ID_PARTIAL` | PII: identity document number |
| `IBAN` | `IBAN_PARTIAL` | PII: bank account |
| `CARD` | `CARD_PARTIAL` | PII: card number |
| `TIME` | `TIME_PARTIAL` | PII: date or time |
| `AGE` | `AGE_PARTIAL` | PII: age |
| `USERNAME` | `USERNAME_PARTIAL` | PII: user name |
| `PASSWORD` | `PASSWORD_PARTIAL` | PII: password |
| `URL` | `URL_PARTIAL` | PII: web address |
| `QUANTITY` | `QUANTITY_PARTIAL` | Business content: amount |
| `SERVICE` | `SERVICE_PARTIAL` | Business content: contracted service |

Example:

```text
input:  CLIENT-1: Soy Maite Goikoetxea, mi móvil es el 612 345 678.
output: CLIENT-1: Soy [PER], mi móvil es el [PHONE].
```

### What happens if it is not followed

The rules above are about format. Which text a label covers, and whether its
type is right, is not a format question: that is what the metrics measure.

| Problem | Effect on the evaluation |
|---|---|
| Missing file (or saved under another name) | The whole call counts as not anonymized |
| File not in UTF-8 | The whole call counts as not anonymized |
| Different number of lines | The whole call counts as not anonymized |
| A line with changed text, a lowercase label (`[phone]`), a label that does not exist (`[NAME]`) or the original value next to the label (`[PHONE] 612 345 678`) | That line counts as not anonymized; the rest of the call is evaluated normally |
| Extra files | Ignored |

Except for extra files, `evaluate` prints a warning with the number of
affected files or lines. `python run.py validate` (see *Usage*) explains the
reason for each one, extra files included. Run it before evaluating a new
model.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data configuration

**The data is not stored in the repo.** Copy `eval_config.example.json` to
`eval_config.json` (it is in `.gitignore`) and set your paths:

```json
{
  "sets": [
    {"name": "real",      "synthetic": ".../synthetic",           "gold": ".../input"},
    {"name": "generated", "synthetic": ".../synthetic_generated", "gold": ".../tagged_generated"}
  ]
}
```

Each set (`real`, `generated`…) is evaluated together with the others and also
on its own.

The folders can also be passed without a config file:
`--set NAME SYNTHETIC_DIR GOLD_DIR` (repeatable).

## Usage

### 1. Check the ground truth

```bash
python run.py check-gold --config eval_config.json
```

Verifies that each gold file aligns with its synthetic file (the text outside
the labels must be identical). It lists the files with problems:

- **Failed**: the gold and the synthetic file do not match. They are excluded
  from the evaluation until fixed.
- **Ambiguous**: lines where the synthetic value contains the same text that
  separates two labels (`Bai, [ADDRESS], [LOC] da.` vs.
  `Bai, Madril kalea, 43, Bilbo da.`). They are aligned, but should be
  reviewed.

With `--export gold_spans.jsonl` the gold spans are saved to a file.

### 2. Evaluate a model

```bash
python run.py evaluate --config eval_config.json --pred /path/to/model_outputs --name model_x --out results/model_x.json
```

- `--pred`: folder with the model outputs, using the same file names as the
  gold (subfolders named after the set are also accepted, e.g.
  `pred/real/...`).
- `--out`: JSON file with all the metrics. A summary is printed on screen.
- `--keep-whitespace`: count whitespace in the character-level metrics
  (ignored by default).

### 3. Validate the output format

```bash
python run.py validate --config eval_config.json --pred /path/to/model_outputs
```

Checks the model outputs before (or after) evaluating them and explains every
format problem, so a low score can be traced to bad anonymization or to bad
formatting. It does not change any score. For each file and line it reports:

| Problem | Example |
|---|---|
| Missing file / extra file | the output was saved under another name |
| Not UTF-8 | the file was saved as Latin-1 |
| Different number of lines | points to the first line that stops matching: an extra blank line in the middle, or lines merged or split |
| Lowercase label | `[phone]` (should be `[PHONE]`) |
| Label that does not exist | `[NAME]` (not in `config.py`) |
| Original value next to the label | `[PHONE] 612 345 678`: the data is still visible |
| Text changed outside the labels | `«Perfecto» → «Vale»` |

A line can have several problems at once; all of them are listed. Text in
brackets that is already in the synthetic text (e.g. `[INAUDIBLE]`) is not
treated as a label. Spacing differences are not reported, since the
evaluation ignores them (see *Output format*). Text glued to a label that is
also in the synthetic text, such as a Basque case suffix (`[PER]rekin`), is
not reported as a change either. `--max-lines` limits how many problem lines
are shown per file (10 by default). The command exits with code 1 if there is
any problem. When `evaluate` prints a format warning, it points to this
command.

## Batches delivered as Excel files

Some batches arrive as two Excel files, the synthetic text and the tagged gold, with one
row per line and two columns: `Fuente` (Spanish) and `Traducción` (Basque).
`scripts/excel_batch.py` turns them into the folders that `run.py` expects (one `.txt` per
batch and language):

```bash
python scripts/excel_batch.py --synthetic "Lote_03_sintetico.xlsx" \
    --gold "Lote_03_etiqueta.xlsx" --name Lote_03 --out data/batches/prepared
python run.py check-gold --set lote_eu data/batches/prepared/synthetic_eu data/batches/prepared/gold_eu
```

It fixes three things in the gold and reports each change:

- **Row order:** if whole conversations are in another order, they are put back in the
  order of the synthetic file (matched on the Spanish column, which must match exactly).
- **Basque suffixes:** the Basque gold is translated from tagged text, so suffixes after a
  label are written with optional letters and hyphens (`[ORG]-(e)ko`). The variant that
  matches the synthetic text is kept (`[ORG]eko`).
- **Lines that still differ** (text lost in translation, a missing space) are left out of
  both files, so the rest stays aligned, and listed with their Excel row numbers in
  `excluded_<lang>_<name>.csv`, to send back to whoever made the batch.

To send a batch back for correction, `scripts/order_excel.py` writes the tagged Excel with
its rows in the order of the synthetic file (keeping the cell formatting). It adds
`fila_original` (the row number in the file as it came) and `revisar` (why a row still does
not match), and a `pendientes` sheet with those rows:

```bash
python scripts/order_excel.py --synthetic "Lote_03_sintetico.xlsx" \
    --gold "Lote_03_etiqueta.xlsx" --out "Lote_03_etiqueta_ordenado.xlsx"
```

## Metrics

### Summary (printed on screen)

The tool prints its output in Spanish; the on-screen label is shown in
brackets.

The main benchmark figure is the strict micro F1 (classification), computed
over all labels (PII and business content). The other figures help to
interpret it.

| Metric | What it measures |
|---|---|
| Fully masked mentions (PII) [*Menciones totalmente tapadas*] | % of personal data mentions with **all** their characters masked |
| Conversations with leaks (PII) [*Conversaciones con fuga*] | % of calls with at least one personal data item not fully masked |
| Strict F1 (detection) [*F1 estricto*] | Spans with exactly the same boundaries, ignoring the type |
| Character F2 (detection) [*F2 por carácter*] | Sensitive characters masked, weighting recall twice as much |
| Strict micro / macro F1 (classification) [*F1 estricto micro / macro*] | Same boundaries **and** same label; macro = mean over labels |

### Full results (`--out`)

For the whole corpus (`overall`) and for each source (`by_source`), and in each
case for all labels (`all`), PII only (`pii`) and business content only
(`content`: `QUANTITY`, `SERVICE`):

- **detection** (type-agnostic): precision, recall, F1 and F2 under three
  criteria:
  - `strict`: same start and same end.
  - `overlap`: the spans overlap.
  - `char`: position by position.
- **classification** (type-aware): the same three criteria, requiring the same
  label, with `micro`, `macro` and `per_label`.
- **classification_base_labels**: the same, but merging each label with its
  partial variant (`PHONE_PARTIAL` counts as `PHONE`).
- **privacy**: coverage of mentions and of partial mentions, and conversations
  with leaks.

`meta.prediction_alignment` reports how many predictions matched the synthetic
text and how many did not (see *Output format*).

All metrics are computed over the whole corpus (summing hits and errors across
all calls), not as an average of per-call scores.

## Conventions

- **Offsets**: over the full synthetic text (speaker prefixes and line breaks
  included), 0-based, start inclusive and end exclusive, in Unicode code
  points.
- **Privacy**: any label counts as masking, even if its type is wrong. Masking
  `Ane` with `[ORG]` is not a leak (it is a classification error).
- **Predictions that do not follow the format**: see *Output format*. The
  spacing and trailing blank line tolerances apply only to predictions; the
  gold must match the synthetic text exactly (apart from line breaks, below).
- **Ambiguous lines**: if a label's value contains the same text that separates
  it from the next label (e.g. `[PER] de [ORG]` with a name containing "de"),
  there are several possible splits and the shortest one is always used. Gold
  and prediction are aligned with the same rule, so a prediction identical to
  the gold scores the same as the gold. The current dataset has 4 such lines;
  after manual review, the split is wrong in 1 of them. Privacy metrics are not
  affected. They can be reviewed with `scripts/show_ambiguous.py`.
- **Line breaks**: when checking the gold, line break differences (`\r\n` vs.
  `\n`, or a missing final newline) between the gold and the synthetic text
  are ignored.
- **Macro F1**: the mean over the labels that appear in the gold **or** in the
  prediction. A label the model predicts but that is not in the gold enters the
  mean with F1 = 0, so inventing labels is penalized. With little data, this
  can pull the macro score well below the micro score.

## Helper scripts

`scripts/` contains two tools for checking the evaluator and the gold:

- **`perturb_gold.py`**: generates deliberately broken predictions from the
  gold and prints the results the evaluator should give for them, per set and
  in total. Useful to check that the metrics behave correctly with imperfect
  models. Modes: `drop` (removes labels), `swap` (changes labels), `edit`
  (changes text outside the labels), `extra` (labels words that are not
  mentions: over-masking) and `boundary` (extends a mention by one word: the
  same data masked, different boundaries). Each set is written to its own
  subfolder of `--out`, because file names repeat across sets.

  ```bash
  python scripts/perturb_gold.py --config eval_config.json --mode extra --rate 0.1 --out data/pred_extra10
  python run.py evaluate --config eval_config.json --pred data/pred_extra10
  ```

  The expected values printed by the script must match the evaluator's
  `global` column.

- **`show_ambiguous.py`**: shows the ambiguous gold lines with both possible
  splits, for manual review.

  ```bash
  python scripts/show_ambiguous.py --config eval_config.json
  ```

## Error catalog

The evaluator is checked against a hand-made error catalog: **one call** with
its gold and 15 copies of the gold, each with **a single error** of the kind a
model would make. Since only one thing changes each time, we know exactly
which metrics should move and by how much.

The catalog is part of the tests (`tests/test_error_catalog.py`), built on a
**made-up call** of the same style as the real ones (several label types, a
partial label, lines with two and three labels). The expected results are
written as fractions (e.g. 9 of 10 mentions masked) and checked
automatically, so any code change that alters them makes the tests fail.

| # | Error | What it simulates | What should happen |
|---|---|---|---|
| 1 | `[PER]` → `[ORG]` | Detects the data, wrong type | Privacy and detection unaffected; classification drops |
| 2 | `[PHONE]` → `[PHONE_PARTIAL]` | Confuses full with partial | Classification drops, but not the version that merges partials |
| 3 | `[PER]` → `[PER] Surname` | Masks only part of the data | Leak; strict fails, overlap matches |
| 4 | The label covers one extra word | Masks too much | No leak; strict fails; character precision drops slightly |
| 5 | `[PHONE]` → the number | Misses the data | Coverage drops; the call has a leak |
| 6 | A regular word → `[ORG]` | Detects something that is not PII | No leak; precision drops |
| 7 | `[ADDRESS]` → `[ADDRESS] [ADDRESS]` | Splits one mention in two | No leak (the space does not count); strict fails |
| 8 | `[PER] de [ORG]` → `[ORG]` | Merges two mentions into one | No leak; strict fails |
| 9 | `[PHONE]` → `[phone]` | Lowercase label | Warning; the line counts as unmasked |
| 10 | `[PER]` → `[NAME]` | Label that does not exist | Warning; the line counts as unmasked |
| 11 | `[PHONE]` → `[PHONE] number` | Tags instead of replacing | Warning; the line counts as unmasked |
| 12 | A word changed outside the labels | Rewrites the text | Warning; all mentions on that line are lost |
| 13 | Extra blank line at the end | Formatting slip | Ignored: no warning, everything at 1 (until 2026-11-19 the whole call counted as not anonymized) |
| 14 | Two lines merged into one | Changes the structure | Warning; the whole call counts as not anonymized |
| 15 | File with a different name | Saving error | Missing prediction warning; the whole call is not anonymized |

What the results show:

- **Strict and privacy measure different things**: cases 3 and 4 give the
  same strict F1, but case 3 has a leak and case 4 does not.
- **Formatting errors weigh heavily**: a lowercase label (9) scores the same
  as leaving the data unmasked (5), and merging two lines (14) drops the
  whole call to zero. An extra blank line at the end (13) used to do the same;
  trailing blank lines are now ignored (see *Output format*).
- **The warning does not distinguish the kind of error**: cases 9 to 12 give
  the same warning, even though in 11 the data is exposed and in 9 it is just
  a formatting slip. `python run.py validate` gives the reason for each one
  (lowercase label, unknown label, value next to the label, changed text).
- **Character F2 is weighted by length**: missing a long company name counts
  more than missing part of a phone number.

### Basque case suffixes

`tests/test_basque.py` does the same with an invented Basque call (11 mentions,
with suffixes such as `-k`, `-en`, `-ari`, `-rekin`, `-ra` and `-era`). Each case
changes a single thing in line 9 or 12 of the gold:

| Case | Error | What should happen |
|---|---|---|
| Suffix inside the label | `[PER]rekin` → `[PER]` (covers `Mikel Arenarekin`) | No leak; strict fails |
| Suffix changed | `[PER]rekin` → `[PER]rentzat` | Warning; the line counts as unmasked |
| Part of the name visible | `[PER]rekin` → `Mikel [PER]rekin` | Leak; strict fails |
| Hyphen dropped | `[ORG]-k` → `[ORG]k` | The line still aligns (`[ORG]` covers `ZTK-`): no leak, strict fails |

The tests also check that each label of the gold covers only the name, after a
vowel and after a consonant (`Mikel Arenarekin`, `Mikelekin`, `Itsasbanketik`),
and that `validate` does not report a suffix as changed text.

### How to reproduce it

```bash
python -m pytest tests/test_error_catalog.py tests/test_basque.py -v
```

The catalog was first built with a real call, which is kept outside git in
`data/error_cases/`: `synthetic/` and `gold/` with the call, `00_base/` with
the unchanged gold (should score 1 on everything) and one folder per case. In
the latest check (2026-11-19) all cases gave the expected result. To evaluate
all of them (the `grep` pattern matches the tool's Spanish output):

```bash
for caso in data/error_cases/[0-9][0-9]_*/; do
    echo "=================== $(basename $caso)"
    python run.py evaluate --set caso data/error_cases/synthetic data/error_cases/gold --pred $caso \
        | grep -E "AVISO|tapadas|fuga|F1 estricto|F2"
done
```

## References

- MEDDOCAN (Marimon et al., 2019): separate evaluation of sensitive span
  detection and type classification; recall as the critical metric.
- i2b2/UTHealth 2014 (Stubbs and Uzuner, 2015): micro F1 with strict and
  relaxed criteria.
- SemEval-2013 Task 9.1: strict / partial schemes, with and without type.
- SemEval-2021 Task 5, Toxic Spans (Pavlopoulos et al., 2021): character-level
  F1.
- TAB (Pilán et al., 2022): recall as a measure of privacy protection.

## Tests

```bash
python -m pytest tests -v
```

All tests use made-up examples, including the error catalog
(`tests/test_error_catalog.py`). `tests/test_basque.py` checks Basque case
suffixes with an invented call: alignment, validator and single-error cases,
as in the error catalog.
