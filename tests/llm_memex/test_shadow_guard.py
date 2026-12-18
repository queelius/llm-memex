"""Guard for contract C10: this test directory is itself a package named
``llm_memex`` (``tests/llm_memex/__init__.py``), and under pytest's default
import mode it replaces the real package in ``sys.modules``.

The real package's submodules still resolve (through the editable install's
finder), but the real ``llm_memex/__init__.py`` never runs, so code must
read its version with ``importlib.metadata.version("llm-memex")``, and a
helper module added here under a package module's name (``models.py``,
``db.py``) would silently replace the real one in every test.
"""
import importlib
import pkgutil
from importlib.metadata import version
from pathlib import Path

import llm_memex.db

TESTS = Path(__file__).resolve().parent
REAL = Path(llm_memex.db.__file__).resolve().parent


def test_submodules_resolve_to_the_real_package():
    assert REAL != TESTS and (REAL / "db.py").is_file()
    for name in ("db", "models", "mcp", "read", "marginalia", "cli",
                 "exporters", "exporters.html", "importers"):
        module = importlib.import_module(f"llm_memex.{name}")
        assert Path(module.__file__).resolve().is_relative_to(REAL), name


def test_no_test_module_shadows_a_package_module():
    real = {m.name for m in pkgutil.iter_modules([str(REAL)])}
    local = {p.stem for p in TESTS.glob("*.py")} | {
        p.name for p in TESTS.iterdir() if (p / "__init__.py").is_file()}
    assert not (real & local), sorted(real & local)


def test_version_is_read_from_package_metadata():
    from llm_memex.cli import _get_version

    assert version("llm-memex") and _get_version() == version("llm-memex")
