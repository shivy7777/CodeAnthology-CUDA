"""CPU-only checks. These do not establish GPU numerical correctness."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = sorted((ROOT / "programs").glob("*/main.py"))
SOURCES = sorted(ROOT.glob("programs/**/*.py")) + sorted(ROOT.glob("tests/*.py"))


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_compiles(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_all_days_are_present():
    names = {p.parent.name.split("_", 1)[0] for p in PROGRAMS}
    assert {f"{day:03d}" for day in range(1, 25)} <= names
    assert any(p.parent.name.startswith("008_5_") for p in PROGRAMS)


@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.parent.name)
def test_program_has_numerical_assertions_and_readme_link(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    checks = [node for node in ast.walk(tree)
              if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and node.func.attr in {"assert_allclose", "assert_array_equal"}]
    assert checks, "Program needs a numerical assertion, not only printed output"
    assert path.relative_to(ROOT).as_posix() in (ROOT / "README.md").read_text()
