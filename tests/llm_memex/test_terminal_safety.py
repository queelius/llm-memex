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
import shutil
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
    CLIPBOARD,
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
from llm_memex.models import Conversation, Message, text_block, tool_use_block

ROOT = Path(__file__).resolve().parents[2]
HOSTILE_NOTE_ID = f"n{CLEAR}{CSI_C1}{RLO}\nid"
HOSTILE_ID2 = f"d{CLIPBOARD}{CSI_C1}{RLO}\nid"
HOSTILE_ROLE = f"tool{CLEAR}{CSI_C1}{RLO}\nforged role"
# A name a file or directory can have (no slash, no NUL).
HOSTILE_NAME = f"f{CLEAR}{CSI_C1}{RLO}\nname"
# HOSTILE's first line, as a module docstring's summary shows it.
HOSTILE_LINE = HOSTILE.split("\n")[0]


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
        db.add_note(conversation_id=HOSTILE_ID, text=HOSTILE,
                    note_id=HOSTILE_NOTE_ID)
    return db_dir


@pytest.fixture
def role_db(hostile_db):
    """hostile_db plus a conversation whose second message has a hostile
    role and a secret inside a tool call (a non-text block)."""
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    conv = Conversation(id=HOSTILE_ID2, created_at=now, updated_at=now,
                        title="second")
    conv.add_message(Message(id="m1", role="user",
                             content=[text_block("question")], created_at=now))
    conv.add_message(Message(id="m2", role=HOSTILE_ROLE, parent_id="m1",
                             content=[tool_use_block("t1", "search",
                                                     {"q": "secret"})],
                             created_at=now))
    with Database(str(hostile_db)) as db:
        db.save_conversation(conv, source_type="test")
    return hostile_db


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
        ["show", "--db", "{tmp}/gone" + HOSTILE],
        ["run", HOSTILE, "--db", "{db}"],
    ], ids=["show-id", "import-dir", "import-format", "export-format",
            "migrate-path", "unknown-db", "missing-db", "run-script"])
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


# ---- per-site coverage of the CLI's echoes (review F2) ----

_FAILING_IMPORTER = '''{doc!r}


def detect(path):
    return path.endswith(".failing")


def import_path(path):
    raise ValueError({hostile!r})
'''

_FAILING_STREAM = '''"""Streaming importer that fails while enumerating its source."""


def detect(path):
    return path.endswith(".streamfail")


def import_path(path):
    raise ValueError({hostile!r})


def iter_items(path):
    raise ValueError({hostile!r})
    yield
'''


class TestImportEchoes:
    def test_recursive_import_warnings(self, hostile_db, tmp_path, _isolated_home):
        """`import -r` names each walked file it skips or cannot read, and
        the database, in safe lines."""
        _plugin(_isolated_home, "importers", "failing",
                _FAILING_IMPORTER.format(doc="Fails.", hostile=HOSTILE))
        _plugin(_isolated_home, "importers", "streamfail",
                _FAILING_STREAM.format(hostile=HOSTILE))
        db = tmp_path / f"db{HOSTILE_NAME}"
        shutil.copytree(hostile_db, db)
        tree = (tmp_path / "tree").resolve()
        tree.mkdir()
        failing = tree / f"{HOSTILE_NAME}.failing"
        streaming = tree / f"{HOSTILE_NAME}.streamfail"
        for path in (failing, streaming):
            path.write_text("x", encoding="utf-8")
        bundle = tree / f"{HOSTILE_NAME}.zip"  # its conversation is stored
        assert _cli("export", bundle, "--format", "arkiv",
                    "--db", hostile_db).returncode == 0

        result = _cli("import", tree, "-r", "--db", db)
        assert result.returncode == 1  # the bundle is refused
        _assert_lines_safe(result)
        assert display(f"Warning: failed to import {failing}: {HOSTILE}") \
            in result.stderr
        assert display(f"Warning: failed to import {streaming}: {HOSTILE}") \
            in result.stderr
        assert display(f"Warning: skipped {bundle}: ") in result.stderr
        assert display(f"into {db}") in result.stdout

    def test_single_file_import(self, hostile_db, tmp_path, _isolated_home):
        _plugin(_isolated_home, "importers", "streamfail",
                _FAILING_STREAM.format(hostile=HOSTILE))
        db = tmp_path / f"db{HOSTILE_NAME}"
        bundle = tmp_path / "bundle.zip"
        assert _cli("export", bundle, "--format", "arkiv",
                    "--db", hostile_db).returncode == 0

        first = _cli("import", bundle, "--db", db)
        assert first.returncode == 0, first.stderr
        assert display(f"into {db}") in first.stdout

        refused = _cli("import", bundle, "--db", db)  # a lossy copy over it
        assert refused.returncode == 1
        assert display(str(db)) in refused.stderr

        streaming = (tmp_path / f"{HOSTILE_NAME}.streamfail").resolve()
        streaming.write_text("x", encoding="utf-8")
        failed = _cli("import", streaming, "--db", db)
        assert failed.returncode == 1
        assert display(f"Error: failed to import {streaming}: {HOSTILE}") \
            in failed.stderr

        unknown = (tmp_path / f"{HOSTILE_NAME}.unknown").resolve()
        unknown.write_text("x", encoding="utf-8")
        missed = _cli("import", unknown, "--db", db)
        assert missed.returncode == 1
        assert display(f"Error: no importer found for {unknown}") in missed.stderr

        for result in (first, refused, failed, missed):
            _assert_lines_safe(result)

    def test_format_listing_and_plugin_load_errors(self, _isolated_home):
        """A user plugin's docstring and a plugin that fails to load (its
        file name and error) are shown safely."""
        _plugin(_isolated_home, "importers", f"broken{HOSTILE_NAME}",
                f"raise ValueError({HOSTILE!r})\n")
        _plugin(_isolated_home, "importers", "described",
                _FAILING_IMPORTER.format(doc=HOSTILE, hostile="x"))
        _plugin(_isolated_home, "exporters", "described_export",
                f"{HOSTILE!r}\n\n\ndef export(convs, path, **kw):\n    return 0\n")
        for command in ("import", "export"):
            result = _cli(command, "--list-formats")
            assert result.returncode == 0, result.stderr
            _assert_lines_safe(result)
            assert display(f"  {'described':20s}  {HOSTILE_LINE}") in result.stdout
        result = _cli("import", "--list-formats")
        assert display(f"broken{HOSTILE_NAME}.py: ValueError: {HOSTILE}") \
            in result.stderr

    def test_unknown_format_when_resolving_an_importer(self, capsys):
        """_find_importer's own check (the CLI checks --format first)."""
        from llm_memex import cli

        with pytest.raises(SystemExit):
            cli._find_importer("x", HOSTILE, importers={})
        err = capsys.readouterr().err
        _assert_safe_line(err.rstrip("\n"))
        assert display(f"Error: unknown format '{HOSTILE}'") in err


class TestShowAndExportEchoes:
    def test_message_role(self, role_db):
        result = _cli("show", HOSTILE_ID2, "--db", role_db)
        assert result.returncode == 0, result.stderr
        _assert_lines_safe(result)
        assert display(f"### {HOSTILE_ROLE}") in result.stdout.split("\n")

    def test_export_lines(self, hostile_db, tmp_path, _isolated_home):
        _plugin(_isolated_home, "exporters", "failing_export",
                '"""Fails."""\n\n\ndef export(convs, path, **kw):\n'
                f"    raise ValueError({HOSTILE!r})\n")
        _plugin(_isolated_home, "exporters", "quiet_export",
                '"""Writes nothing."""\n\n\ndef export(convs, path, **kw):\n'
                "    return None\n")
        out = tmp_path / HOSTILE_NAME
        cases = [
            (["--format", "json"], f"{out}.json", 0,
             f"conversation(s) to {out}.json"),
            (["--format", "arkiv"], f"{out}.jsonl", 1,
             f"Error: cannot write an arkiv bundle as 'jsonl': {out}.jsonl"),
            (["--format", "failing"], out, 1, f"Error: {HOSTILE}"),
            (["--format", "quiet"], out, 0, f"conversation(s) to {out}"),
        ]
        for extra, target, code, expected in cases:
            result = _cli("export", target, *extra, "--db", hostile_db)
            assert result.returncode == code, (extra, result.stderr)
            _assert_lines_safe(result)
            assert display(expected) in result.stdout + result.stderr, extra


class TestMigrateEchoes:
    def test_paths(self, tmp_path):
        from test_ingest import _v8_db

        db = tmp_path / f"db{HOSTILE_NAME}"
        _v8_db(db)
        backups = tmp_path / f"bk{HOSTILE_NAME}"
        result = _cli("migrate", "--db", db, "--backup-dir", backups)
        assert result.returncode == 0, result.stderr
        _assert_lines_safe(result)
        assert display(f"{db / 'conversations.db'}: schema v8") in result.stdout
        assert display(f"into {backups} (") in result.stdout
        assert display(f"Snapshot written: {backups}/conversations-pre-v") \
            in result.stdout

        empty = tmp_path / f"empty{HOSTILE_NAME}"
        empty.mkdir()
        (empty / "conversations.db").touch()
        result = _cli("migrate", "--db", empty)
        assert result.returncode == 0, result.stderr
        _assert_lines_safe(result)
        assert display(f"{empty / 'conversations.db'}: no llm-memex database") \
            in result.stdout


_ERROR_SCRIPT = '''{doc!r}


def register_args(parser):
    pass


def run(db, args, apply=False):
    return {result!r}
'''


class TestScriptEchoes:
    def test_note_actions(self, hostile_db):
        """Dry runs and applied writes name the conversation and note ids."""
        db = str(hostile_db)
        steps = [
            (["add", "--conv", HOSTILE_ID, "hello"],
             f"[DRY] Would add note to conv {HOSTILE_ID} (conversation):"),
            (["add", "--conv", HOSTILE_ID, "hello", "--apply"],
             f" to conv {HOSTILE_ID}"),
            (["archive", HOSTILE_NOTE_ID], f"[DRY] Would archive note {HOSTILE_NOTE_ID}."),
            (["archive", HOSTILE_NOTE_ID, "--apply"], f"Archived note {HOSTILE_NOTE_ID}."),
            (["delete", HOSTILE_NOTE_ID], f"[DRY] Would delete note {HOSTILE_NOTE_ID}."),
            (["delete", HOSTILE_NOTE_ID, "--apply"], f"Deleted note {HOSTILE_NOTE_ID}."),
        ]
        for argv, expected in steps:
            result = _cli("run", "note", *argv, "--db", db)
            assert result.returncode == 0, (argv, result.stderr)
            _assert_lines_safe(result)
            assert display(expected) in result.stdout, argv

    @pytest.mark.parametrize("level,tag", [
        ("word", "[BLOCK]"), ("message", "[MSG]  "), ("conversation", "[CONV] "),
    ])
    def test_redact_dry_run_levels(self, role_db, level, tag):
        result = _cli("run", "redact", "--words", "secret", "--level", level,
                      "--db", role_db)
        assert result.returncode == 0, result.stderr
        _assert_lines_safe(result)
        conv = HOSTILE_ID2 if tag == "[BLOCK]" else HOSTILE_ID
        assert display(f"  {tag} conv {conv[:12]}...") in result.stdout

    def test_redact_failed_apply(self, hostile_db, monkeypatch):
        """A redaction that fails names the conversation and the error, and
        --verbose prints the result, which lists the failed ids."""
        def fail(*args, **kwargs):
            raise ValueError(HOSTILE)

        monkeypatch.setattr(Database, "update_message_content", fail)
        result = _cli("run", "redact", "--words", "secret", "--apply", "--yes",
                      "--verbose", "--db", hostile_db)
        assert result.returncode == 0, result.stderr
        _assert_lines_safe(result)
        assert display(f"  [FAILED] conv {HOSTILE_ID}: {HOSTILE}") in result.stdout
        assert display(f"1 conversation(s) failed: {HOSTILE_ID}") in result.stdout

    def test_redact_interactive_message_level(self, hostile_db, capsys):
        """The message-level review names the message and the matched terms
        (a --patterns term is argv as given)."""
        from llm_memex.scripts.redact import Match, ScanResult, interactive_review

        match = Match(HOSTILE_ID, HOSTILE_MSG_ID, HOSTILE, 0, 1, 0)
        result = ScanResult(HOSTILE_ID, HOSTILE_MSG_ID, [match],
                            [text_block(BODY)])
        with Database(str(hostile_db), readonly=True) as db:
            interactive_review([result], db, "message", input_fn=lambda _: "q")
        out = capsys.readouterr().out
        _assert_safe_line(out.replace("\n", " "))
        assert display(f"msg {HOSTILE_MSG_ID}:") in out
        assert display(f"  matches: {HOSTILE}") in out

    def test_user_script_listing_result_and_error(self, hostile_db, _isolated_home):
        _plugin(_isolated_home, "scripts", "loud",
                _ERROR_SCRIPT.format(doc=HOSTILE, result=HOSTILE))
        _plugin(_isolated_home, "scripts", "failing",
                _ERROR_SCRIPT.format(doc="Fails.", result={"error": HOSTILE}))
        listing = _cli("run", "--list")
        assert listing.returncode == 0, listing.stderr
        assert display(f"  {'loud':20s}  {HOSTILE_LINE}") in listing.stdout

        loud = _cli("run", "loud", "--verbose", "--db", hostile_db)
        assert loud.returncode == 0, loud.stderr
        assert display(f"Result: {HOSTILE}") in loud.stdout

        failing = _cli("run", "failing", "--db", hostile_db)
        assert failing.returncode == 1
        assert display(f"Error: {HOSTILE}") in failing.stderr
        for result in (listing, loud, failing):
            _assert_lines_safe(result)

    def test_script_usage_names_the_script(self, hostile_db, _isolated_home):
        """A script's parser shows its name (the file's) in usage and errors."""
        name = f"s{HOSTILE_NAME}"
        _plugin(_isolated_home, "scripts", name,
                _ERROR_SCRIPT.format(doc="Named.", result=None))
        result = _cli("run", name, "extra", "--db", hostile_db)
        assert result.returncode == 2
        _assert_lines_safe(result)
        assert display(f"llm-memex run {name}: error: unrecognized arguments: "
                       "extra") in result.stderr
