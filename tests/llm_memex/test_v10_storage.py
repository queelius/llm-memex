"""Tests for schema v10: contentless-delete FTS5 (messages_fts_map) and
deduplicated zlib content_blobs for >=4 KiB tool_result payloads."""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone

from llm_memex.blobs import BLOB_KEY
from llm_memex.cli import main as cli_main
from llm_memex.db import Database, SCHEMA_VERSION
from llm_memex.exporters._snapshot import take_snapshot
from llm_memex.models import Conversation, Message, text_block
from llm_memex.read import fetch_messages, list_conversations, search_messages


def _make_conv(conv_id: str, text: str, tool_output: str | None = None) -> Conversation:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    conv = Conversation(id=conv_id, title=f"Title {conv_id}", created_at=now, updated_at=now)
    blocks = [text_block(text)]
    if tool_output is not None:
        blocks.append({"type": "tool_result", "tool_use_id": "t1", "content": tool_output})
    conv.add_message(Message(id="m1", role="user", content=blocks, created_at=now))
    return conv


def test_v10_contentless_fts_survives_vacuum_and_deletes(tmp_path):
    db_dir = tmp_path / "v10"
    with Database(str(db_dir)) as db:
        assert db.schema_version == SCHEMA_VERSION
        assert db.schema_version >= 10
        assert db.fts_is_v10()
        # Contentless FTS5 must not create a messages_fts_content table.
        tables = {r["name"] for r in db.execute_sql("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "messages_fts_content" not in tables
        assert "messages_fts_map" in tables

        for i in range(10):
            db.save_conversation(_make_conv(f"c{i}", f"alpha token{i} quantum mechanics"))
        db.delete_conversation("c0")
        db.delete_conversation("c1")

    # VACUUM on a plain connection (Database's authorizer denies ATTACH used by VACUUM).
    vconn = sqlite3.connect(str(db_dir / "conversations.db"))
    vconn.execute("VACUUM")
    vconn.close()

    with Database(str(db_dir)) as db:
        # Remaining hits stay searchable with highlighted snippets after VACUUM.
        res = search_messages(db, "token7")
        assert [h["conversation_id"] for h in res["hits"]] == ["c7"]
        assert "«token7»" in res["hits"][0]["snippet"]
        assert search_messages(db, "token0")["hits"] == []

        listed = list_conversations(db, search="token5")
        assert [c["id"] for c in listed["conversations"]] == ["c5"]

        # Re-saving replaces FTS entries cleanly without duplicates.
        db.save_conversation(_make_conv("c7", "completely different zebra"))
        assert search_messages(db, "token7")["hits"] == []
        assert [h["conversation_id"] for h in search_messages(db, "zebra")["hits"]] == ["c7"]


def test_v10_tool_result_blob_dedup_hydration_snapshot_and_orphan_prune(tmp_path, monkeypatch):
    db_dir = tmp_path / "blobs"
    big_output = ("BUILD LOG LINE: ok\n" * 600)  # ~11.4 KiB, highly compressible
    small_output = "short ok"

    with Database(str(db_dir)) as db:
        db.save_conversation(_make_conv("c1", "first run", big_output))
        db.save_conversation(_make_conv("c2", "second run", big_output))
        db.save_conversation(_make_conv("c3", "tiny run", small_output))

        # Identical >=4 KiB tool_result stored once in content_blobs, compressed.
        blobs = db.execute_sql("SELECT sha256, raw_bytes, LENGTH(data) AS gz_bytes FROM content_blobs")
        assert len(blobs) == 1
        assert blobs[0]["raw_bytes"] == len(big_output.encode("utf-8"))
        assert blobs[0]["gz_bytes"] < blobs[0]["raw_bytes"] // 5

        # Raw stored JSON carries the compact reference, not the 11 KiB payload.
        raw_row = db.conn.execute(
            "SELECT content FROM messages WHERE conversation_id='c1' AND id='m1'"
        ).fetchone()["content"]
        assert BLOB_KEY in raw_row
        assert len(raw_row) < 600

        # Small tool_result stays inline.
        small_row = db.conn.execute(
            "SELECT content FROM messages WHERE conversation_id='c3' AND id='m1'"
        ).fetchone()["content"]
        assert BLOB_KEY not in small_row

        # All Python read surfaces hydrate losslessly.
        assert db.load_conversation("c1").messages["m1"].content[1]["content"] == big_output
        assert db.get_message_content("c2", "m1")[1]["content"] == big_output
        fetched = fetch_messages(db, "c1", ["m1"])
        assert json.loads(fetched["m1"]["content"])[1]["content"] == big_output

        # HTML/longecho publication snapshot hydrates blobs for offline sql.js.
        snap_path = tmp_path / "snap.db"
        take_snapshot(db.db_path, snap_path, include_notes=True, include_archived=False)
        sconn = sqlite3.connect(str(snap_path))
        snap_content = json.loads(
            sconn.execute("SELECT content FROM messages WHERE conversation_id='c1'").fetchone()[0]
        )
        sconn.close()
        assert snap_content[1]["content"] == big_output

        # Deleting both referencing conversations + compact prunes the orphan blob.
        db.delete_conversation("c1")
        db.delete_conversation("c2")

    monkeypatch.setattr(sys, "argv", ["llm-memex", "compact", "--db", str(db_dir)])
    cli_main()
    with Database(str(db_dir), readonly=True) as db:
        assert db.execute_sql("SELECT COUNT(*) AS n FROM content_blobs")[0]["n"] == 0


def test_migrate_v9_to_v10_reclaims_space_and_preserves_data(tmp_path, monkeypatch):
    """Build a legacy v9 DB with content-storing messages_fts and inline tool_results,
    upgrade via `llm-memex migrate --vacuum`, and verify size shrinks + data survives."""
    db_dir = tmp_path / "legacy_v9"
    db_dir.mkdir()
    db_file = db_dir / "conversations.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT, source TEXT, model TEXT, summary TEXT,
            message_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
            starred_at DATETIME, pinned_at DATETIME, archived_at DATETIME,
            parent_conversation_id TEXT, sensitive BOOLEAN NOT NULL DEFAULT 0,
            metadata JSON NOT NULL DEFAULT '{}',
            title_user TEXT, metadata_user JSON, tags_removed JSON, modified_at TEXT
        );
        CREATE TABLE messages (
            conversation_id TEXT NOT NULL, id TEXT NOT NULL, role TEXT NOT NULL,
            parent_id TEXT, model TEXT, created_at DATETIME,
            sensitive BOOLEAN NOT NULL DEFAULT 0, content JSON NOT NULL,
            metadata JSON NOT NULL DEFAULT '{}',
            PRIMARY KEY (conversation_id, id)
        );
        CREATE TABLE tags (conversation_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (conversation_id, tag));
        CREATE TABLE enrichments (conversation_id TEXT NOT NULL, type TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL, confidence REAL, created_at DATETIME NOT NULL, PRIMARY KEY (conversation_id, type, value));
        CREATE TABLE provenance (conversation_id TEXT NOT NULL, source_type TEXT NOT NULL, source_file TEXT, source_id TEXT, source_hash TEXT, imported_at DATETIME NOT NULL, importer_version TEXT, source_format TEXT, source_fingerprint TEXT, PRIMARY KEY (conversation_id, source_type));
        CREATE TABLE notes (id TEXT PRIMARY KEY, target_kind TEXT NOT NULL, conversation_id TEXT, message_id TEXT, text TEXT NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, kind TEXT NOT NULL DEFAULT 'freeform', anchor_start INTEGER, anchor_end INTEGER, anchor_hash TEXT, parent_note_id TEXT, archived_at DATETIME, modified_at TEXT);
        CREATE TABLE tombstones (uri TEXT PRIMARY KEY, kind TEXT NOT NULL, deleted_at TEXT NOT NULL);
        CREATE TABLE schema_version (version INTEGER NOT NULL, utc_since TEXT);
        INSERT INTO schema_version (version, utc_since) VALUES (9, '2026-06-01T00:00:00.000000Z');
        CREATE VIRTUAL TABLE messages_fts USING fts5(conversation_id UNINDEXED, message_id UNINDEXED, text, tokenize='porter unicode61');
        CREATE INDEX messages_fts_content_ids ON messages_fts_content(c0, c1);
        CREATE VIRTUAL TABLE notes_fts USING fts5(note_id UNINDEXED, conversation_id UNINDEXED, message_id UNINDEXED, text, tokenize='porter unicode61');
    """)
    big_tool = "repeated compiler diagnostic output line\n" * 400
    for i in range(30):
        txt = f"conversation {i} searchable needle{i} " + ("prose word " * 80)
        blocks = [{"type": "text", "text": txt}, {"type": "tool_result", "tool_use_id": "t", "content": big_tool}]
        conn.execute(
            "INSERT INTO conversations (id, title, message_count, created_at, updated_at, modified_at) "
            "VALUES (?, ?, 1, '2026-06-01 00:00:00', '2026-06-01 00:00:00', '2026-06-01T00:00:00.000000Z')",
            (f"c{i}", f"Chat {i}"),
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, id, role, content) VALUES (?, 'm1', 'user', ?)",
            (f"c{i}", json.dumps(blocks)),
        )
        conn.execute("INSERT INTO messages_fts (conversation_id, message_id, text) VALUES (?, 'm1', ?)", (f"c{i}", txt))
    conn.commit()
    conn.close()

    size_before = db_file.stat().st_size
    monkeypatch.setattr(sys, "argv", ["llm-memex", "migrate", "--db", str(db_dir), "--no-backup", "--vacuum"])
    cli_main()
    size_after = db_file.stat().st_size

    assert size_after < size_before * 0.5
    with Database(str(db_dir), readonly=True) as db:
        assert db.schema_version == SCHEMA_VERSION
        assert db.fts_is_v10()
        assert db.execute_sql("SELECT COUNT(*) AS n FROM content_blobs")[0]["n"] == 1
        assert db.load_conversation("c15").messages["m1"].content[1]["content"] == big_tool
        hits = search_messages(db, "needle15")["hits"]
        assert [h["conversation_id"] for h in hits] == ["c15"]
