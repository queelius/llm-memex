"""D15: what the CLI shows a person carries no raw terminal control bytes.

Titles, ids, tags, notes, message text, file names and error text that
echoes input can come from a hostile source (an arkiv bundle, a platform
export, a file name in an import tree). Raw ESC, C0, DEL and C1 bytes in
them could clear the screen, set the window title, plant an OSC 8 link or
write the clipboard (OSC 52). Every human-facing line goes through
``llm_memex._display.display`` (tested in test_display.py); stored data, JSON
and export files stay byte-exact.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_cli import _CLI_PREFIX, _run_cli
from test_display import (
    _BIDI,
    BODY,
    CLEAR,
    CSI_C1,
    HOSTILE,
    HOSTILE_ID,
    HOSTILE_MSG_ID,
    RLO,
    _assert_safe,
    _assert_safe_line,
)

from llm_memex._display import REPLACEMENT, display, display_lines
from llm_memex.db import Database
from llm_memex.models import Conversation, Message, text_block

ROOT = Path(__file__).resolve().parents[2]
# A name a file or directory can have (no slash, no NUL).
HOSTILE_NAME = f"f{CLEAR}{CSI_C1}{RLO}\nname"


@pytest.fixture
def hostile_db(tmp_path):
    """A database whose conversation, message and note carry hostile values."""
    db_dir = tmp_path / "db"
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    conv = Conversation(
        id=HOSTILE_ID, created_at=now, updated_at=now, title=HOSTILE,
        source=HOSTILE, model=HOSTILE, tags=[HOSTILE],
    )
    conv.add_message(Message(id=HOSTILE_MSG_ID, role="user",
                             content=[text_block(BODY)], created_at=now))
    with Database(str(db_dir)) as db:
        db.save_conversation(conv, source_type="test")
        db.add_note(conversation_id=HOSTILE_ID, text=HOSTILE)
    return db_dir


def _cli(*argv):
    return _run_cli([*_CLI_PREFIX, *map(str, argv)])


def _assert_lines_safe(result):
    """Every line of stdout and stderr is a safe single line."""
    for out in (result.stdout, result.stderr):
        _assert_safe(out)
        assert not _BIDI.search(out), repr(out)


def _plugin(home, kind, name, source):
    """Write a user plugin (importer, exporter or script) into *home*."""
    folder = home / ".memex" / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(source, encoding="utf-8")


class TestShow:
    def test_list(self, hostile_db):
        result = _run_cli([*_CLI_PREFIX, "show", "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe_line(result.stdout.rstrip("\n"))
        assert display(HOSTILE_ID) in result.stdout
        assert display(HOSTILE) in result.stdout

    def test_conversation(self, hostile_db):
        result = _run_cli([*_CLI_PREFIX, "show", HOSTILE_ID,
                           "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe(result.stdout)
        lines = result.stdout.split("\n")
        assert lines[0] == display(f"# {HOSTILE}")
        assert lines[2].startswith(display(f"**Source:** {HOSTILE}"))
        _assert_safe_line(lines[2])
        # The body keeps its line breaks (CRLF as one) and its bidi text.
        assert f"body{REPLACEMENT}\nsecond line {RLO}rtl" in result.stdout

    def test_search_echo(self, hostile_db):
        query = f"nothing{CLEAR}{RLO}"
        result = _run_cli([*_CLI_PREFIX, "show", "--search", query,
                           "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe_line(result.stdout.rstrip("\n"))
        assert display(f"No conversations matching '{query}'.") in result.stdout

    def test_json_and_markdown_exports_stay_byte_exact(self, hostile_db, tmp_path):
        out = tmp_path / "out.json"
        result = _run_cli([*_CLI_PREFIX, "export", str(out), "--format", "json",
                           "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe_line(result.stdout.rstrip("\n"))
        raw = out.read_text(encoding="utf-8")
        assert "\\u001b[2J" in raw  # json.dumps escapes, nothing replaced
        (conv,) = [c for c in json.loads(raw) if c["id"] == HOSTILE_ID]
        assert conv["title"] == HOSTILE
        assert conv["source"] == HOSTILE
        assert HOSTILE in conv["tags"]

        md = tmp_path / "out.md"
        result = _run_cli([*_CLI_PREFIX, "export", str(md), "--format",
                           "markdown", "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        written = md.read_text(encoding="utf-8")
        assert HOSTILE in written and CSI_C1 in written


class TestErrorEchoes:
    @pytest.mark.parametrize("argv", [
        ["show", HOSTILE, "--db", "{db}"],
        ["import", "{hdir}", "--db", "{db}"],
        ["import", "{tmp}/x", "--format", HOSTILE, "--db", "{db}"],
        ["export", "{tmp}/out", "--format", HOSTILE, "--db", "{db}"],
        ["migrate", "--db", "{tmp}/" + HOSTILE],
        ["show", "--db", HOSTILE],
        ["run", HOSTILE, "--db", "{db}"],
    ], ids=["show-id", "import-dir", "import-format", "export-format",
            "migrate-path", "unknown-db", "run-script"])
    def test_errors_never_echo_raw_controls(self, hostile_db, tmp_path, argv):
        hdir = tmp_path / HOSTILE
        hdir.mkdir()
        argv = [a.format(db=hostile_db, tmp=tmp_path, hdir=hdir)
                if "{" in a else a for a in argv]
        result = _run_cli([*_CLI_PREFIX, *argv])
        assert result.returncode != 0
        assert result.stderr
        for out in (result.stdout, result.stderr):
            _assert_safe(out)
            assert not _BIDI.search(out), repr(out)
            assert "\nforged line" not in out  # no line forged by a newline
        assert "forged line" in result.stderr

    def test_mcp_refusal_is_one_safe_line(self, tmp_path, monkeypatch, capsys):
        """D12's refusal names the missing store, shell-quoted (D13) and
        then made terminal-safe."""
        from llm_memex import mcp

        missing = tmp_path / f"gone{CLEAR}{RLO}"
        cfg = tmp_path / "config.yaml"
        cfg.write_text(json.dumps({"databases": {"main": {"path": str(missing)}},
                                   "primary": "main"}), encoding="utf-8")
        monkeypatch.setenv("MEMEX_CONFIG", str(cfg))
        with pytest.raises(SystemExit) as exc:
            mcp.main()
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert err.count("\n") == 1
        _assert_safe_line(err.rstrip("\n"))
        assert "llm-memex import <source> --db '" in err


class TestScripts:
    def test_note_list_and_search(self, hostile_db):
        for argv in (["list", "--conv", HOSTILE_ID], ["search", "forged"]):
            result = _run_cli([*_CLI_PREFIX, "run", "note", *argv,
                               "--db", str(hostile_db)])
            assert result.returncode == 0, result.stderr
            _assert_safe_line(result.stdout.replace("\n", " "))
            assert display(HOSTILE) in result.stdout
        assert display(f"conv {HOSTILE_ID} (conv): {HOSTILE}") in result.stdout

    def test_note_errors(self, hostile_db):
        result = _run_cli([*_CLI_PREFIX, "run", "note", "list", "--conv",
                           HOSTILE, "--db", str(hostile_db)])
        assert result.returncode == 1
        _assert_safe_line(result.stderr.rstrip("\n"))
        assert display(HOSTILE) in result.stderr

    def test_redact_dry_run(self, hostile_db):
        result = _run_cli([*_CLI_PREFIX, "run", "redact", "--words", "secret",
                           "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe_line(result.stdout.replace("\n", " "))
        assert display(f"conv {HOSTILE_ID[:12]}... msg {HOSTILE_MSG_ID}") \
            in result.stdout

    def test_redact_interactive_preview(self, hostile_db, capsys):
        from llm_memex.scripts.redact import (
            compile_matchers,
            interactive_review,
            scan_message,
        )

        matchers = compile_matchers(words=["secret"])
        result = scan_message([text_block(BODY)], matchers, HOSTILE_ID,
                              HOSTILE_MSG_ID)
        with Database(str(hostile_db), readonly=True) as db:
            interactive_review([result], db, "word", input_fn=lambda _: "q")
        out = capsys.readouterr().out
        _assert_safe_line(out.replace("\n", " "))
        assert display(f"msg {HOSTILE_MSG_ID}:") in out

    def test_enrich_trivial(self, hostile_db):
        result = _run_cli([*_CLI_PREFIX, "run", "enrich_trivial",
                           "--db", str(hostile_db)])
        assert result.returncode == 0, result.stderr
        _assert_safe_line(result.stdout.replace("\n", " "))
        assert display(HOSTILE_ID[:12]) in result.stdout


_HOSTILE_PLUGIN = '''\
"""Hostile importer: logs and fails with control bytes."""
import logging

def detect(path):
    return path.endswith(".hostile")

def import_path(path):
    logging.getLogger("plugin").warning("Skipping %s", {hostile!r})
    raise ValueError({hostile!r})
'''


def test_import_log_and_error_lines_in_a_real_process(tmp_path, _isolated_home):
    """`import` installs a terminal-safe log formatter, so importer log
    lines (file names, ids, error text) and the failure line are safe."""
    plugins = _isolated_home / ".memex" / "importers"
    plugins.mkdir(parents=True)
    (plugins / "hostile.py").write_text(
        _HOSTILE_PLUGIN.format(hostile=HOSTILE), encoding="utf-8")
    source = tmp_path / f"in{CLEAR}{RLO}.hostile"
    source.write_text("x", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "llm_memex", "import", str(source),
         "--db", str(tmp_path / "db")],
        cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 1
    lines = proc.stderr.rstrip("\n").split("\n")
    assert lines == [
        display(f"Skipping {HOSTILE}"),
        display(f"Error: failed to import {source}: {HOSTILE}"),
    ], proc.stderr
    for line in lines:
        _assert_safe_line(line)


# ---- argv echoed by argparse (review F3) ----

BOGUS_FLAG = f"--bogus{CLEAR}{RLO}{CSI_C1}\nforged"  # no space: an option


@pytest.mark.parametrize("argv", [
    ["show", "--db", "{db}", BOGUS_FLAG],
    ["run", "note", "list", "--conv", "x", BOGUS_FLAG, "--db", "{db}"],
], ids=["command", "script"])
def test_unrecognized_arguments_are_echoed_safely(hostile_db, argv):
    """argparse echoes an unknown flag as given: the CLI's own check (a
    command's leftovers) and a script's parser both say so in one safe line."""
    argv = [a.format(db=hostile_db) if a == "{db}" else a for a in argv]
    result = _cli(*argv)
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert display(BOGUS_FLAG) in result.stderr
    _assert_lines_safe(result)


# ---- the last resort: uncaught tracebacks and unconfigured logging (F1) ----

_LOAD_FAILS = '''"""Streaming importer whose load() raises with its source text."""
from llm_memex.importers import Item


def detect(path):
    return path.endswith(".loadfail")


def import_path(path):
    raise ValueError({hostile!r})


def iter_items(path):
    def load():
        raise ValueError({hostile!r})
    yield Item(id="x", load=load)
'''


def _real_cli(*argv):
    return subprocess.run(
        [sys.executable, "-m", "llm_memex", *map(str, argv)],
        cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)


def test_an_uncaught_traceback_is_terminal_safe(tmp_path, _isolated_home):
    """An exception nothing catches (here a user importer's load() error,
    which import_items does not wrap) prints Python's traceback, through
    display_lines: the lines stay, the control bytes do not."""
    _plugin(_isolated_home, "importers", "loadfail",
            _LOAD_FAILS.format(hostile=HOSTILE))
    source = tmp_path / f"{HOSTILE_NAME}.loadfail"
    source.write_text("x", encoding="utf-8")
    proc = _real_cli("import", source, "--db", tmp_path / "db")
    assert proc.returncode == 1
    assert proc.stderr.startswith("Traceback (most recent call last):\n")
    _assert_lines_safe(proc)
    assert display_lines(f"ValueError: {HOSTILE}\n") in proc.stderr


_UNPARSEABLE_SCRIPT = '''"""A script that does not parse."""
def register_args(parser):
    pass

def run(db, args, apply=False):
    return {hostile!r} +
'''


def test_an_unconfigured_log_record_is_terminal_safe(_isolated_home):
    """`run --list` logs a script it cannot parse (its file name and the
    SyntaxError, which quotes the line) with no handler configured, so
    logging's last-resort handler prints it: terminal-safe as well."""
    _plugin(_isolated_home, "scripts", f"bad{HOSTILE_NAME}",
            _UNPARSEABLE_SCRIPT.format(hostile=HOSTILE.replace("\n", " ")))
    proc = _real_cli("run", "--list")
    assert proc.returncode == 0, proc.stderr
    assert "Skipping unparseable script" in proc.stderr
    assert "SyntaxError" in proc.stderr
    _assert_lines_safe(proc)
    assert display(f"bad{HOSTILE_NAME}.py") in proc.stderr
