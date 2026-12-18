"""``export --include-sensitive``: the CLI opt-in for publishing rows the
owner marked sensitive (html and longecho leave them out by default)."""
import gzip
import os
import subprocess
import sys
from datetime import datetime

import pytest

from llm_memex.db import Database
from llm_memex.models import Conversation, Message, text_block

SECRET_TITLE = "SENSITIVE-CONV-TITLE-CLI"
SECRET_MSG = "SENSITIVE-MSG-TEXT-CLI"
SECRET_NOTE = "NOTE-QUOTING-SENSITIVE-MSG-CLI"


@pytest.fixture
def db_dir(tmp_path):
    when = datetime(2025, 6, 3, 8, 0)
    open_conv = Conversation("open", when, when, title="Open talk", source="openai")
    open_conv.add_message(Message(id="m1", role="user", content=[text_block("hi")]))
    quiet = Message(id="m2", role="assistant", parent_id="m1",
                    content=[text_block(SECRET_MSG)])
    quiet.sensitive = True
    open_conv.add_message(quiet)
    secret = Conversation("secret", when, when, title=SECRET_TITLE, source="openai")
    secret.add_message(Message(id="s1", role="user", content=[text_block("x")]))
    path = tmp_path / "db"
    with Database(str(path)) as db:
        db.save_conversation(open_conv)
        db.save_conversation(secret)
        db.update_conversation("secret", sensitive=True)
        db.add_note(conversation_id="open", message_id="m2", text=SECRET_NOTE)
    return path


def _export(db_dir, out, fmt, *extra):
    home = out.parent / "home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ, HOME=str(home), MEMEX_CONFIG=str(home / "none.yaml"))
    return subprocess.run(
        [sys.executable, "-m", "llm_memex", "export", str(out), "--format", fmt,
         "--db", str(db_dir), *extra],
        capture_output=True, text=True, env=env,
    )


def _html_db_bytes(out):
    return gzip.decompress((out / "conversations.db.gz").read_bytes())


def test_html_leaves_sensitive_out_and_counts_what_it_published(db_dir, tmp_path):
    out = tmp_path / "site"
    result = _export(db_dir, out, "html")
    assert result.returncode == 0, result.stderr
    # The count is the conversations in the bundle, not the ones loaded.
    assert "Exported 1 conversation(s)" in result.stdout
    raw = _html_db_bytes(out)
    for leak in (SECRET_TITLE, SECRET_MSG, SECRET_NOTE):
        assert leak.encode() not in raw, leak
    assert "Left out 1 conversation(s) marked sensitive" in result.stderr
    assert "--include-sensitive" in result.stderr


def test_html_include_sensitive_keeps_it(db_dir, tmp_path):
    out = tmp_path / "site"
    result = _export(db_dir, out, "html", "--include-sensitive")
    assert result.returncode == 0, result.stderr
    assert "Exported 2 conversation(s)" in result.stdout
    raw = _html_db_bytes(out)
    for kept in (SECRET_TITLE, SECRET_MSG, SECRET_NOTE):
        assert kept.encode() in raw, kept
    assert "sensitive" not in result.stderr


def test_longecho_include_sensitive_keeps_it(db_dir, tmp_path):
    out = tmp_path / "archive"
    result = _export(db_dir, out, "longecho", "--include-sensitive")
    assert result.returncode == 0, result.stderr
    assert "Exported 2 conversation(s)" in result.stdout
    jsonl = (out / "data" / "arkiv" / "conversations.jsonl").read_text()
    assert SECRET_TITLE in jsonl and SECRET_MSG in jsonl
    assert "marked sensitive are included" in (out / "README.md").read_text()


def test_html_export_does_not_load_conversations(db_dir, tmp_path, monkeypatch):
    """The bundle is a snapshot of the database, so the CLI skips loading
    every conversation first."""
    import llm_memex.cli
    import llm_memex.db

    def boom(*args, **kwargs):
        raise AssertionError("the CLI must not load conversations for html")

    monkeypatch.setattr(llm_memex.db.Database, "query_conversations", boom)
    monkeypatch.setattr(sys, "argv", [
        "llm-memex", "export", str(tmp_path / "site"), "--format", "html",
        "--db", str(db_dir), "--include-sensitive"])
    llm_memex.cli.main()
    assert SECRET_TITLE.encode() in _html_db_bytes(tmp_path / "site")


# ---- export --include-host-paths (D5: the CLI opt-in for host details) ----

HOST_CWD = "/home/host-sentinel-cwd/project"
HOST_SOURCE = "/home/host-sentinel-src/session.jsonl"


@pytest.fixture
def host_db_dir(tmp_path):
    when = datetime(2025, 6, 3, 8, 0)
    conv = Conversation("hosted", when, when, title="Agent session", source="claude_code",
                        metadata={"cwd": HOST_CWD, "client": "claude-code"})
    conv.add_message(Message(id="m1", role="user", content=[text_block("hello")]))
    path = tmp_path / "hostdb"
    with Database(str(path)) as db:
        db.save_conversation(conv)
        db.save_provenance("hosted", "claude_code_full", source_file=HOST_SOURCE)
    return path


def _export_in_process(monkeypatch, db_dir, out, fmt, *extra):
    import llm_memex.cli

    monkeypatch.setattr(sys, "argv", [
        "llm-memex", "export", str(out), "--format", fmt, "--db", str(db_dir), *extra])
    llm_memex.cli.main()


def test_html_leaves_host_paths_out_by_default(host_db_dir, tmp_path, monkeypatch):
    _export_in_process(monkeypatch, host_db_dir, tmp_path / "site", "html")
    raw = _html_db_bytes(tmp_path / "site")
    assert b"claude-code" in raw  # a listed metadata key travels
    for leak in (HOST_CWD, HOST_SOURCE):
        assert leak.encode() not in raw, leak


def test_html_include_host_paths_keeps_them(host_db_dir, tmp_path, monkeypatch):
    _export_in_process(monkeypatch, host_db_dir, tmp_path / "site", "html",
                       "--include-host-paths")
    raw = _html_db_bytes(tmp_path / "site")
    for kept in (HOST_CWD, HOST_SOURCE):
        assert kept.encode() in raw, kept


def test_longecho_include_host_paths_keeps_them_and_says_so(host_db_dir, tmp_path, monkeypatch):
    out = tmp_path / "archive"
    _export_in_process(monkeypatch, host_db_dir, out, "longecho", "--include-host-paths")
    assert HOST_CWD.encode() in (out / "data" / "conversations.db").read_bytes()
    assert "because the export was asked to keep them" in (out / "README.md").read_text()


def test_longecho_leaves_host_paths_out_by_default(host_db_dir, tmp_path, monkeypatch):
    out = tmp_path / "archive"
    _export_in_process(monkeypatch, host_db_dir, out, "longecho")
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert HOST_CWD.encode() not in data and HOST_SOURCE.encode() not in data, path


def test_other_formats_accept_the_flag(host_db_dir, tmp_path, monkeypatch):
    _export_in_process(monkeypatch, host_db_dir, tmp_path / "out.md", "markdown",
                       "--include-host-paths")
    assert "Agent session" in (tmp_path / "out.md").read_text()
