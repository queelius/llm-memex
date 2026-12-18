"""Published exports carry nothing private (contract C20, sentinel test).

A unique sentinel is planted in every place that must stay out of a
publication: archived and sensitive conversations, a sensitive message, the
subagent thread of a conversation holding a sensitive message, archived
notes and notes on hidden parents, the redact script's undo copy, host paths
in provenance and metadata, a table and columns the exporter does not know,
tombstones, and a note deleted for good (its text lingers in the source
file's free pages). Control sentinels sit in rows that must be published.
Both publication formats (the HTML bundle, compressed and not, and the
longecho folder) are scanned byte for byte by arkiv.kit.testing, including
gzip members, base64 payloads and every cell of every SQLite database.
"""
import base64
import gzip
import json
import re
import sqlite3
from datetime import datetime, timedelta

import pytest
from arkiv.kit.testing import Sentinels

from llm_memex import marginalia
from llm_memex.db import Database
from llm_memex.exporters import html, longecho
from llm_memex.models import Conversation, Message, text_block

T0 = datetime(2026, 11, 1, 9, 0, 0)
_CHUNK_RE = re.compile(r'llmMemexDbChunk\((\d+),"([A-Za-z0-9+/=]*)"\);')


def _conv(cid, title, texts, *, parent=None, archived=False, metadata=None,
          sensitive_ids=(), message_metadata=None):
    conv = Conversation(cid, T0, T0, title=title, source="claude_code",
                        archived_at=T0 if archived else None,
                        parent_conversation_id=parent, metadata=dict(metadata or {}))
    prev = None
    for i, text in enumerate(texts):
        mid = f"{cid}-m{i}"
        conv.add_message(Message(
            id=mid, role="user" if i % 2 == 0 else "assistant",
            content=[text_block(text)], parent_id=prev,
            created_at=T0 + timedelta(seconds=i), sensitive=mid in sensitive_ids,
            metadata=dict((message_metadata or {}).get(mid, {})),
        ))
        prev = mid
    return conv


def _plant(tmp_path):
    s = Sentinels()
    source = tmp_path / "source"
    with Database(str(source)) as db:
        kept = _conv(
            "kept", s.control("kept title"),
            [s.control("kept message"), "an answer", "a third turn"],
            metadata={"importer_mode": "full", "cwd": "/home/" + s.private("cwd"),
                      "workspace_uris": ["file:///srv/" + s.private("workspace uri")],
                      "unlisted_key": s.private("unknown metadata key")},
            sensitive_ids=("kept-m1",),
            message_metadata={
                "kept-m0": {"stop_reason": s.control("allowed message metadata"),
                            "tool_use_result": {"filePath": s.private("tool path")}},
                "kept-m1": {"stop_reason": s.private("sensitive message metadata")},
            },
        )
        kept.messages["kept-m1"].content = [text_block(s.private("sensitive message"))]
        kept.tags = [s.control("tag")]
        db.save_conversation(kept)
        db.save_conversation(_conv("spawned", s.private("subagent of sensitive-message conv"),
                                   [s.private("subagent prompt")], parent="kept"))
        db.save_conversation(_conv("spawned-deeper", "x", [s.private("grand-subagent")],
                                   parent="spawned"))
        db.save_conversation(_conv("old", s.private("archived title"),
                                   [s.private("archived message")], archived=True))
        db.save_conversation(_conv("old-sub", "x", [s.private("subagent of archived")],
                                   parent="old"))
        db.save_conversation(_conv("secret", s.private("sensitive conv title"),
                                   [s.private("sensitive conv message")]))
        db.update_conversation("secret", sensitive=True)
        db.save_conversation(_conv("doomed", "x", ["y"]))

        db.add_note(conversation_id="kept", text=s.control("kept note"))
        on_sensitive = db.add_note(conversation_id="kept", message_id="kept-m1",
                                   text=s.private("note on sensitive message"))
        db.add_note(conversation_id="kept", parent_note_id=on_sensitive,
                    text=s.private("reply to note on sensitive message"))
        archived_note = db.add_note(conversation_id="kept", text=s.private("archived note"))
        db.add_note(conversation_id="kept", parent_note_id=archived_note,
                    text=s.private("reply to archived note"))
        db.add_note(conversation_id="old", text=s.private("note on archived conv"))
        db.add_note(conversation_id="doomed", text=s.private("orphaned note"))
        gone = db.add_note(conversation_id="kept", text=s.private("hard-deleted note"))
        marginalia.ensure_archived_column(db)
        marginalia.set_archived(db, archived_note, True)
        marginalia.hard_delete(db, gone)
        db.delete_conversation("doomed")

        db.save_enrichment("kept", "summary", s.control("summary enrichment"), "user")
        db.save_enrichment("kept", "original_content", s.private("redaction undo copy"), "user")
        db.save_provenance("kept", "claude_code_full",
                           source_file="/home/u/" + s.private("source file") + ".jsonl",
                           source_id=s.control("source id"))
        # Columns and a table the exporter has never heard of (a later schema
        # adds such things; an allowlist must not need to know them).
        # title_user is real in track llm-A's schema (the user's own title,
        # which it also writes into title); a value only it holds stays private.
        columns = {r["name"] for r in db.execute_sql(
            "SELECT name FROM pragma_table_info('conversations')")}
        for column in ("title_user", "zz_unplanned"):
            if column not in columns:
                db.conn.execute(f"ALTER TABLE conversations ADD COLUMN {column} TEXT")
            db.conn.execute(f"UPDATE conversations SET {column} = ? WHERE id = 'kept'",
                            (s.private(f"unknown column {column}"),))
        db.conn.execute("ALTER TABLE messages ADD COLUMN scratch TEXT")
        db.conn.execute("UPDATE messages SET scratch = ?", (s.private("unknown message column"),))
        db.conn.execute("CREATE TABLE private_stuff (secret TEXT)")
        db.conn.execute("INSERT INTO private_stuff VALUES (?)", (s.private("unknown table"),))
        marginalia.write_tombstone(db, "llm-memex://conversation/" + s.private("tombstone"),
                                   "conversation")
        db.conn.commit()
    return s, source / "conversations.db"


def _site_db(site):
    chunks = {}
    for script in sorted((site / "db").glob("*.js")):
        index, b64 = _CHUNK_RE.fullmatch(script.read_text().strip()).groups()
        chunks[int(index)] = base64.b64decode(b64)
    return gzip.decompress(b"".join(chunks[i] for i in sorted(chunks)))


@pytest.mark.parametrize("compress_db", [True, False])
def test_html_bundle_publishes_nothing_private(tmp_path, compress_db):
    s, db_path = _plant(tmp_path)
    out = tmp_path / "site"
    count = html.export([], str(out), db_path=str(db_path), compress_db=compress_db)
    assert count == 1
    s.assert_clean(out)


def test_longecho_folder_publishes_nothing_private(tmp_path):
    s, db_path = _plant(tmp_path)
    out = tmp_path / "archive"
    assert longecho.export([], str(out), db_path=str(db_path), owner="Tester") == 1
    s.assert_clean(out, exclude=["site/db/*.js"], extra={"site db": _site_db(out / "site")})


def test_published_database_has_only_allowlisted_tables_and_columns(tmp_path):
    from llm_memex.exporters._snapshot import PUBLICATION_SCHEMA

    _s, db_path = _plant(tmp_path)
    out = tmp_path / "site"
    html.export([], str(out), db_path=str(db_path), compress_db=False)
    expected = sqlite3.connect(":memory:")
    expected.executescript(PUBLICATION_SCHEMA)
    with sqlite3.connect(out / "conversations.db") as conn:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'") if r[0] != "sqlite_stat1"}
        assert tables == {r[0] for r in expected.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        for table in tables:
            assert ([r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
                    == [r[1] for r in expected.execute(f"PRAGMA table_info({table})")])
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    page = (out / "index.html").read_text()
    for name in ("private_stuff", "title_user", "zz_unplanned"):
        assert name not in page


def test_include_flags_restore_what_they_name(tmp_path):
    s, db_path = _plant(tmp_path)
    out = tmp_path / "site"
    html.export([], str(out), db_path=str(db_path), compress_db=False,
                include_sensitive=True, include_host_paths=True)
    with sqlite3.connect(out / "conversations.db") as conn:
        ids = {r[0] for r in conn.execute("SELECT id FROM conversations")}
        assert ids == {"kept", "spawned", "spawned-deeper", "secret"}
        meta = json.loads(conn.execute(
            "SELECT metadata FROM conversations WHERE id = 'kept'").fetchone()[0])
        assert meta["cwd"].startswith("/home/") and "unlisted_key" in meta
        assert conn.execute("SELECT source_file FROM provenance").fetchone()[0].endswith(".jsonl")
        # Still never: the undo copy, unknown tables and columns, tombstones.
        assert conn.execute(
            "SELECT COUNT(*) FROM enrichments WHERE type = 'original_content'").fetchone()[0] == 0
    blob = (out / "conversations.db").read_bytes()
    for label_free in ("private_stuff", "title_user", "zz_unplanned", "tombstones"):
        assert label_free.encode() not in blob


def test_subagents_of_a_sensitive_message_are_counted(tmp_path, capsys):
    _s, db_path = _plant(tmp_path)
    html.export([], str(tmp_path / "site"), db_path=str(db_path))
    err = capsys.readouterr().err
    assert "Left out 2 conversation(s) spawned by a conversation that holds a message" in err
    assert "Left out 1 conversation(s) marked sensitive" in err
    assert "Withheld the content of 1 message(s)" in err
