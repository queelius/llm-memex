"""Guards for what the tests exercise (contract C10).

This test directory used to be a package named ``llm_memex``
(``tests/llm_memex/__init__.py``). Under pytest's default import mode it
then replaced the real package in ``sys.modules``, the real package's
submodules were found only through the editable install's finder, and a
copy of this checkout (``git archive``, a mutation-test tree) silently ran
its tests against the installed checkout's code instead of its own.

The directory is no longer a package, so ``python -m pytest`` from the
repository root imports this checkout's own ``llm_memex``. The tests below
fail loudly if either property is lost.
"""
import importlib
import pkgutil
from importlib.metadata import version
from pathlib import Path

import llm_memex.db

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent.parent
REAL = Path(llm_memex.db.__file__).resolve().parent


def test_the_tests_directory_is_not_a_package_named_llm_memex():
    assert not (TESTS / "__init__.py").exists(), (
        "tests/llm_memex/__init__.py makes the tests a package named "
        "llm_memex that shadows the real one")


def test_the_code_under_test_is_this_checkout():
    """A checkout that holds the source must test that source, not whatever
    llm_memex the venv's editable install points at."""
    own = ROOT / "llm_memex"
    if not (own / "__init__.py").is_file():  # tests shipped without source
        return
    assert REAL == own.resolve(), (
        f"these tests run against {REAL}, not {own}: run `python -m pytest` "
        "from the repository root of the checkout under test")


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
