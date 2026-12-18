"""Shared fixtures for memex tests."""
import logging
import sys

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """Point HOME and MEMEX_CONFIG at an empty scratch directory.

    Without this, CLI code under test reads the developer's live
    ``~/.memex/config.yaml`` (a bare ``--db claude_code`` would resolve to
    the real archive) and executes user plugins from ``~/.memex/importers``.
    Subprocess CLI calls inherit the patched environment too.

    ``cli.main()`` installs process-wide guards (``sys.excepthook``,
    ``logging.lastResort``; D15); an in-process run gets them undone here.
    """
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(logging, "lastResort", logging.lastResort)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MEMEX_CONFIG", str(home / ".memex" / "config.yaml"))
    monkeypatch.delenv("MEMEX_DATABASE_PATH", raising=False)
    monkeypatch.delenv("MEMEX_SQL_WRITE", raising=False)
    from llm_memex import cli
    if hasattr(cli._load_cli_config, "_cache"):
        monkeypatch.delattr(cli._load_cli_config, "_cache")
    return home


@pytest.fixture
def tmp_db_path(tmp_path):
    """Path for a temporary database directory."""
    db_dir = tmp_path / "test-db"
    db_dir.mkdir()
    return str(db_dir)
