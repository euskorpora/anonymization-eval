"""El README documenta las etiquetas válidas: tienen que coincidir con config.py."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anon_eval.config import LABELS  # noqa: E402


def test_readme_label_table_matches_config():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Output format", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([A-Z_]+)` \| `([A-Z_]+)` \|", section, flags=re.MULTILINE)
    documented = {label for row in rows for label in row}
    assert documented == set(LABELS)
    assert all(partial == f"{full}_PARTIAL" for full, partial in rows)
