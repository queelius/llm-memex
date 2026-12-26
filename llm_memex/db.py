"""SQLite database layer for memex. Raw sqlite3 — no ORM."""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import contextlib
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_memex.models import Conversation, Message

# A fresh database is created at SCHEMA_VERSION. Opening an existing one
# applies the cheap migrations up to OPEN_SCHEMA_VERSION and no further; the
# migrations past it rewrite or backfill data and run only from
# ``llm-memex migrate`` (see EXPLICIT_MIGRATIONS), which snapshots the
# database first. The code works on any version from OPEN_SCHEMA_VERSION up.
SCHEMA_VERSION = 11
OPEN_SCHEMA_VERSION = 8

SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT, source TEXT, model TEXT, summary TEXT,
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
    starred_at DATETIME, pinned_at DATETIME, archived_at DATETIME,
    parent_conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    sensitive BOOLEAN NOT NULL DEFAULT 0,
    metadata JSON NOT NULL DEFAULT '{}',
    title_user TEXT, metadata_user JSON, tags_removed JSON, modified_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_conversations_modified ON conversations(modified_at);
CREATE TABLE IF NOT EXISTS tombstones (
    uri TEXT PRIMARY KEY, kind TEXT NOT NULL, deleted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    id TEXT NOT NULL, role TEXT NOT NULL, parent_id TEXT, model TEXT,
    created_at DATETIME, sensitive BOOLEAN NOT NULL DEFAULT 0,
    content JSON NOT NULL, metadata JSON NOT NULL DEFAULT '{}',
    PRIMARY KEY (conversation_id, id)
);
CREATE TABLE IF NOT EXISTS tags (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    tag TEXT NOT NULL, PRIMARY KEY (conversation_id, tag)
);
CREATE TABLE IF NOT EXISTS content_blobs (
    sha256 TEXT PRIMARY KEY,
    raw_bytes INTEGER NOT NULL,
    data BLOB NOT NULL,
    encoding TEXT NOT NULL DEFAULT 'zlib'
);
CREATE TABLE IF NOT EXISTS messages_fts_map (
    fts_id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    UNIQUE(conversation_id, message_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text,
    content='',
    contentless_delete=1,
    tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL,
    utc_since TEXT
);
CREATE TABLE IF NOT EXISTS enrichments (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    value TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (conversation_id, type, value)
);
CREATE TABLE IF NOT EXISTS provenance (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_file TEXT,
    source_id TEXT,
    source_hash TEXT,
    imported_at DATETIME NOT NULL,
    importer_version TEXT,
    source_format TEXT,
    source_fingerprint TEXT,
    PRIMARY KEY (conversation_id, source_type)
);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('message', 'conversation')),
    conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    message_id TEXT,
    text TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    -- Marginalia v2 additions (schema v5):
    kind TEXT NOT NULL DEFAULT 'freeform',
    anchor_start INTEGER,
    anchor_end INTEGER,
    anchor_hash TEXT,
    parent_note_id TEXT REFERENCES notes(id) ON DELETE CASCADE,
    archived_at DATETIME, modified_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_notes_modified ON notes(modified_at);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    note_id UNINDEXED, conversation_id UNINDEXED, message_id UNINDEXED, text,
    tokenize = 'porter unicode61'
);
CREATE INDEX IF NOT EXISTS idx_notes_target ON notes(conversation_id, message_id);
CREATE INDEX IF NOT EXISTS idx_notes_target_kind ON notes(target_kind);
CREATE INDEX IF NOT EXISTS idx_notes_kind ON notes(kind);
CREATE INDEX IF NOT EXISTS idx_notes_parent ON notes(parent_note_id) WHERE parent_note_id IS NOT NULL;

-- (edges table removed in schema v7: cross-record relationships belong to
-- the federation layer, not to individual archives. See memex/memex
-- docs for the new home.)

CREATE INDEX IF NOT EXISTS idx_conversations_source ON conversations(source);
CREATE INDEX IF NOT EXISTS idx_conversations_model ON conversations(model);
CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations(created_at);
CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at);
CREATE INDEX IF NOT EXISTS idx_conversations_starred ON conversations(starred_at) WHERE starred_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conversations_pinned ON conversations(pinned_at) WHERE pinned_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conversations_archived ON conversations(archived_at) WHERE archived_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(conversation_id, parent_id);
CREATE INDEX IF NOT EXISTS idx_tags_tag ON tags(tag);
CREATE INDEX IF NOT EXISTS idx_enrichments_type ON enrichments(type);
CREATE INDEX IF NOT EXISTS idx_enrichments_source ON enrichments(source);
CREATE INDEX IF NOT EXISTS idx_conversations_parent ON conversations(parent_conversation_id) WHERE parent_conversation_id IS NOT NULL;
"""


def _migrate_to_v2(conn):
    """Add enrichments and provenance tables, backfill provenance from conversations.source."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS enrichments (
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            type TEXT NOT NULL,
            value TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence REAL,
            created_at DATETIME NOT NULL,
            PRIMARY KEY (conversation_id, type, value)
        );
        CREATE TABLE IF NOT EXISTS provenance (
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            source_type TEXT NOT NULL,
            source_file TEXT,
            source_id TEXT,
            source_hash TEXT,
            imported_at DATETIME NOT NULL,
            importer_version TEXT,
            PRIMARY KEY (conversation_id, source_type)
        );
        CREATE INDEX IF NOT EXISTS idx_enrichments_type ON enrichments(type);
        CREATE INDEX IF NOT EXISTS idx_enrichments_source ON enrichments(source);
    """)
    # Backfill provenance from conversations.source
    conn.execute(
        "INSERT OR IGNORE INTO provenance "
        "(conversation_id, source_type, imported_at) "
        "SELECT id, source, created_at FROM conversations "
        "WHERE source IS NOT NULL"
    )
    conn.commit()


def _migrate_to_v3(conn):
    """Add parent_conversation_id column to conversations."""
    # Guarded against duplicates: a pre-existing (un-versioned) DB may already
    # have this column from SCHEMA_SQL via _create_missing_tables, and the
    # guard also makes the migration idempotent if it is ever re-run.
    try:
        conn.execute(
            "ALTER TABLE conversations ADD COLUMN parent_conversation_id "
            "TEXT REFERENCES conversations(id) ON DELETE SET NULL"
        )
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e):
            raise
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_parent "
        "ON conversations(parent_conversation_id) "
        "WHERE parent_conversation_id IS NOT NULL"
    )
    conn.commit()


def _migrate_to_v4(conn):
    """Add notes and notes_fts tables, migrate existing enrichment 'note' entries."""
    import uuid as _uuid

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS notes (
            id TEXT PRIMARY KEY,
            target_kind TEXT NOT NULL CHECK (target_kind IN ('message', 'conversation')),
            conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
            message_id TEXT,
            text TEXT NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            note_id UNINDEXED, conversation_id UNINDEXED, message_id UNINDEXED, text,
            tokenize = 'porter unicode61'
        );
        CREATE INDEX IF NOT EXISTS idx_notes_target ON notes(conversation_id, message_id);
        CREATE INDEX IF NOT EXISTS idx_notes_kind ON notes(target_kind);
    """)

    # Migrate any existing conversation-level notes from enrichments into notes table
    rows = conn.execute(
        "SELECT conversation_id, value, created_at FROM enrichments WHERE type = 'note'"
    ).fetchall()
    for row in rows:
        note_id = str(_uuid.uuid4())
        conv_id = row["conversation_id"]
        value = row["value"]
        created_at = row["created_at"]
        conn.execute(
            "INSERT INTO notes (id, target_kind, conversation_id, message_id, text, "
            "created_at, updated_at) VALUES (?, 'conversation', ?, NULL, ?, ?, ?)",
            (note_id, conv_id, value, created_at, created_at),
        )
        conn.execute(
            "INSERT INTO notes_fts (note_id, conversation_id, message_id, text) "
            "VALUES (?, ?, NULL, ?)",
            (note_id, conv_id, value),
        )
    conn.execute("DELETE FROM enrichments WHERE type = 'note'")
    conn.commit()


def _migrate_to_v5(conn):
    """Graph spine + marginalia v2.

    Historical migration: v5 introduced the edges and trails tables and the
    notes v2 columns. Trails were removed in v6 and edges in v7 — both moved
    to the memex federation layer. This migration still creates edges
    (and trails) for databases following the 4→5→6→7 chain; those tables
    are dropped by subsequent migrations. Fresh DBs bootstrap directly to
    the current version and never materialize them.

    Additive to the live schema:
    - ALTER TABLE notes to add: kind, anchor_start, anchor_end, anchor_hash,
      parent_note_id. All are nullable or have defaults so existing rows are
      unaffected.
    """
    # Notes v2 columns. SQLite ALTER TABLE ADD COLUMN restrictions:
    #  - NOT NULL requires a DEFAULT (kind has 'freeform')
    #  - FK REFERENCES is allowed when existing rows get NULL
    # Guarded against duplicates because pre-existing (un-versioned) DBs
    # may have created the notes table directly from SCHEMA_SQL before
    # this migration runs — see _create_missing_tables.
    _new_note_columns = [
        "ALTER TABLE notes ADD COLUMN kind TEXT NOT NULL DEFAULT 'freeform'",
        "ALTER TABLE notes ADD COLUMN anchor_start INTEGER",
        "ALTER TABLE notes ADD COLUMN anchor_end INTEGER",
        "ALTER TABLE notes ADD COLUMN anchor_hash TEXT",
        "ALTER TABLE notes ADD COLUMN parent_note_id TEXT "
        "REFERENCES notes(id) ON DELETE CASCADE",
    ]
    for stmt in _new_note_columns:
        try:
            conn.execute(stmt)
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e):
                raise

    # Rename/add indexes. idx_notes_kind previously indexed target_kind in
    # the v4 SCHEMA_SQL but that index name is now used for the new 'kind'
    # column. We preserve the old target_kind index under a new name.
    conn.executescript("""
        DROP INDEX IF EXISTS idx_notes_kind;
        CREATE INDEX IF NOT EXISTS idx_notes_target_kind
            ON notes(target_kind);
        CREATE INDEX IF NOT EXISTS idx_notes_kind ON notes(kind);
        CREATE INDEX IF NOT EXISTS idx_notes_parent
            ON notes(parent_note_id)
            WHERE parent_note_id IS NOT NULL;
    """)

    # (edges table was introduced in v5 but removed in v7; DBs that take
    # the 4 → 5 → 6 → 7 migration path transiently create it below and
    # _migrate_to_v7 drops it. Fresh DBs bootstrap directly to v7 and
    # never create it.)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS edges (
            id TEXT PRIMARY KEY,
            from_kind TEXT NOT NULL,
            from_id TEXT NOT NULL,
            to_kind TEXT NOT NULL,
            to_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            metadata JSON NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL
        );
    """)

    # Trails and trail steps.
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS trails (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            metadata JSON NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS trail_steps (
            trail_id TEXT NOT NULL REFERENCES trails(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            target_kind TEXT NOT NULL,
            target_id TEXT NOT NULL,
            annotation TEXT,
            PRIMARY KEY (trail_id, position)
        );
        CREATE INDEX IF NOT EXISTS idx_trail_steps_target
            ON trail_steps(target_kind, target_id);
    """)

    conn.commit()


def _migrate_to_v6(conn):
    """Drop trails and trail_steps.

    Trails moved to the memex layer (cross-archive coordinator).
    Each archive is now domain-focused; cross-archive operations like
    trails live above in memex. See ~/github/beta/memex/docs/
    for the new design.

    Existing trail data is discarded. This is acceptable because trails
    were brand new in v5 and not yet in production use.
    """
    conn.executescript("""
        DROP INDEX IF EXISTS idx_trail_steps_target;
        DROP TABLE IF EXISTS trail_steps;
        DROP TABLE IF EXISTS trails;
    """)
    conn.commit()


def _migrate_to_v7(conn):
    """Drop edges table and its indexes.

    The edges table was added in v5 alongside trails, intended as a generic
    polymorphic relationship store. Trails moved to memex in v6, but
    edges stayed — dormant. Nothing in llm-memex actually writes to it
    (no importer, MCP tool, or CLI), so it has been dead code.

    Per the ecosystem contract (see ~/github/memex/CLAUDE.md): archives do
    not build graphs; cross-record relationships belong in the federation
    layer. v7 aligns the archive with that contract by removing the unused
    infrastructure.

    Any existing edges are discarded. The feature has never been exposed
    through user-facing tools, so no production data is expected to exist.
    """
    conn.executescript("""
        DROP INDEX IF EXISTS idx_edges_from;
        DROP INDEX IF EXISTS idx_edges_to;
        DROP INDEX IF EXISTS idx_edges_type;
        DROP INDEX IF EXISTS idx_edges_unique;
        DROP TABLE IF EXISTS edges;
    """)
    conn.commit()


def _migrate_to_v8(conn):
    """Add provenance.source_format.

    Records which on-disk layout of the source an importer parsed (e.g.
    ``codex-rollout/2``). Together with ``importer_version`` (the importer's
    own revision, written for every import from v8 on) it lets a fixed or
    extended importer find and re-import exactly the conversations it read
    under an older revision or layout. Existing rows get NULL; the importer
    treats a NULL ``importer_version`` as stale, so the next import of each
    source backfills both columns.
    """
    # A pre-versioning DB is bootstrapped by creating missing tables from the
    # current SCHEMA_SQL (which already has the column) and then replaying
    # every migration, so the column may exist by the time this runs.
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(provenance)")}
    if "source_format" not in cols:
        conn.execute("ALTER TABLE provenance ADD COLUMN source_format TEXT")
    conn.commit()


# v9: an index on the ids the FTS5 table already stores. messages_fts keeps
# conversation_id and message_id as UNINDEXED columns (readable, not
# searchable); FTS5 stores them, with the rowid, in its content table
# messages_fts_content (columns id, c0, c1, c2). Deleting by those columns
# through the virtual table scans every row, once per re-imported, edited or
# deleted conversation (llm-A-P3). With an index on (c0, c1) a delete finds
# the rowids by key, and FTS5 keeps the index current on every insert and
# delete, by any writer. The index lives and dies with messages_fts: an
# export that drops the FTS table drops it too, and its messages_fts_ name
# keeps it out of get_schema.
FTS_IDS_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS messages_fts_content_ids "
    "ON messages_fts_content(c0, c1)"
)


def _migrate_to_v9(conn):
    """Index the FTS rows by their ids (see FTS_IDS_INDEX_SQL), and backfill
    ``conversations.modified_at`` and ``notes.modified_at``.

    Building the index reads the FTS content once and sorts its ids; the
    text is not re-tokenized. Heavy on a large archive, so it runs only
    from ``llm-memex migrate``.
    """
    cols = [r["name"] if isinstance(r, dict) else r[1]
            for r in conn.execute("PRAGMA table_info(messages_fts_content)")]
    if cols[:3] != ["id", "c0", "c1"]:
        raise RuntimeError(
            "messages_fts has no content table of the expected shape "
            f"(columns {cols}); rebuild the full-text index first"
        )
    conn.execute(FTS_IDS_INDEX_SQL)
    # Contract C16: give every conversation a change cursor. Rows not
    # changed since modified_at was added get the best existing time, the
    # source's own updated_at (UTC), in the C17 form.
    cols = {r["name"] if isinstance(r, dict) else r[1]
            for r in conn.execute("PRAGMA table_info(conversations)")}
    if "modified_at" in cols:
        conn.execute(
            "UPDATE conversations SET modified_at = "
            "strftime('%Y-%m-%dT%H:%M:%f', updated_at) || '000Z' "
            "WHERE modified_at IS NULL"
        )
    # The same for notes, from their own updated_at (the legacy form; rows
    # written before schema_version.utc_since hold local time and are read
    # as UTC, as everywhere else).
    cols = {r["name"] if isinstance(r, dict) else r[1]
            for r in conn.execute("PRAGMA table_info(notes)")}
    if "modified_at" in cols:
        conn.execute(
            "UPDATE notes SET modified_at = "
            "strftime('%Y-%m-%dT%H:%M:%f', updated_at) || '000Z' "
            "WHERE modified_at IS NULL"
        )


def _migrate_to_v10(conn):
    """Schema v10: contentless-delete FTS5 (drops messages_fts_content, ~32%
    smaller DBs) mapped by messages_fts_map, plus deduplicated zlib offloading
    of >=4 KiB tool_result blocks into content_blobs.

    Streams messages in batches by rowid so memory stays flat on multi-GB DBs.
    """
    from llm_memex.blobs import offload_blocks, store_blobs

    conn.execute(
        "CREATE TABLE IF NOT EXISTS content_blobs ("
        "sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, "
        "data BLOB NOT NULL, encoding TEXT NOT NULL DEFAULT 'zlib')"
    )
    conn.execute("DROP TABLE IF EXISTS messages_fts")
    conn.execute("DROP TABLE IF EXISTS messages_fts_map")
    conn.execute(
        "CREATE TABLE messages_fts_map ("
        "fts_id INTEGER PRIMARY KEY, "
        "conversation_id TEXT NOT NULL, "
        "message_id TEXT NOT NULL, "
        "UNIQUE(conversation_id, message_id))"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE messages_fts USING fts5("
        "text, content='', contentless_delete=1, tokenize = 'porter unicode61')"
    )

    last_rowid = 0
    fts_id = 0
    batch_size = 2000
    while True:
        rows = conn.execute(
            "SELECT rowid, conversation_id, id, content FROM messages "
            "WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (last_rowid, batch_size),
        ).fetchall()
        if not rows:
            break
        pending_blobs: Dict[str, tuple] = {}
        msg_updates = []
        map_rows = []
        fts_rows = []
        for r in rows:
            rid = r["rowid"] if isinstance(r, dict) else r[0]
            conv_id = r["conversation_id"] if isinstance(r, dict) else r[1]
            msg_id = r["id"] if isinstance(r, dict) else r[2]
            raw_content = r["content"] if isinstance(r, dict) else r[3]
            last_rowid = rid
            if not raw_content:
                continue
            try:
                blocks = json.loads(raw_content)
            except (ValueError, TypeError):
                continue
            if not isinstance(blocks, list):
                continue
            new_blocks, changed = offload_blocks(blocks, pending_blobs)
            if changed:
                msg_updates.append((json.dumps(new_blocks), conv_id, msg_id))
            text = "\n".join(
                str(b["text"]) for b in blocks
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            )
            if text:
                fts_id += 1
                map_rows.append((fts_id, conv_id, msg_id))
                fts_rows.append((fts_id, text))
        if pending_blobs:
            store_blobs(conn, pending_blobs)
        if msg_updates:
            conn.executemany(
                "UPDATE messages SET content=? WHERE conversation_id=? AND id=?",
                msg_updates,
            )
        if map_rows:
            conn.executemany(
                "INSERT INTO messages_fts_map (fts_id, conversation_id, message_id) "
                "VALUES (?, ?, ?)",
                map_rows,
            )
            conn.executemany(
                "INSERT INTO messages_fts (rowid, text) VALUES (?, ?)",
                fts_rows,
            )


def _migrate_to_v11(conn):
    """Schema v11: lossless raw binary media/image/document offloading into
    content_blobs (with ``encoding='raw'``) across both ``messages.content``
    and ``messages.metadata``.

    Existing v10 text blobs remain ``encoding='zlib'`` via ALTER TABLE DEFAULT.
    Streams messages in bounded batches by rowid and flushes pending blobs
    whenever accumulated bytes pass 64 MiB so memory stays flat on multi-GB DBs.
    """
    from llm_memex.blobs import (
        BLOB_THRESHOLD,
        offload_blocks,
        offload_metadata,
        store_blobs,
    )

    conn.execute(
        "CREATE TABLE IF NOT EXISTS content_blobs ("
        "sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, "
        "data BLOB NOT NULL, encoding TEXT NOT NULL DEFAULT 'zlib')"
    )
    cols = {
        (r["name"] if isinstance(r, dict) else r[1])
        for r in conn.execute("PRAGMA table_info(content_blobs)")
    }
    if "encoding" not in cols:
        conn.execute(
            "ALTER TABLE content_blobs ADD COLUMN encoding TEXT NOT NULL DEFAULT 'zlib'"
        )

    last_rowid = 0
    batch_size = 200
    max_pending_bytes = 64 * 1024 * 1024

    def _flush(pending_blobs: Dict[str, tuple], msg_updates: list) -> None:
        if pending_blobs:
            store_blobs(conn, pending_blobs)
            pending_blobs.clear()
        if msg_updates:
            conn.executemany(
                "UPDATE messages SET content=?, metadata=? WHERE rowid=?",
                msg_updates,
            )
            msg_updates.clear()

    while True:
        rows = conn.execute(
            "SELECT rowid, content, metadata FROM messages "
            "WHERE rowid > ? AND (LENGTH(content) >= ? OR LENGTH(metadata) >= ?) "
            "ORDER BY rowid LIMIT ?",
            (last_rowid, BLOB_THRESHOLD, BLOB_THRESHOLD, batch_size),
        ).fetchall()
        if not rows:
            break
        pending_blobs: Dict[str, tuple] = {}
        pending_bytes = 0
        msg_updates = []
        for r in rows:
            rid = r["rowid"] if isinstance(r, dict) else r[0]
            raw_content = r["content"] if isinstance(r, dict) else r[1]
            raw_meta = r["metadata"] if isinstance(r, dict) else r[2]
            last_rowid = rid

            new_content = raw_content
            new_meta = raw_meta
            row_changed = False

            if (
                isinstance(raw_content, str)
                and len(raw_content) >= BLOB_THRESHOLD
                and ('"data"' in raw_content or '"tool_result"' in raw_content)
            ):
                try:
                    blocks = json.loads(raw_content)
                except (ValueError, TypeError):
                    blocks = None
                if isinstance(blocks, list):
                    before_keys = len(pending_blobs)
                    out_blocks, c_changed = offload_blocks(blocks, pending_blobs)
                    if c_changed:
                        new_content = json.dumps(out_blocks)
                        row_changed = True
                        if len(pending_blobs) > before_keys:
                            pending_bytes = sum(len(v[1]) for v in pending_blobs.values())

            if (
                isinstance(raw_meta, str)
                and len(raw_meta) >= BLOB_THRESHOLD
                and '"tool_use_result"' in raw_meta
            ):
                try:
                    meta = json.loads(raw_meta)
                except (ValueError, TypeError):
                    meta = None
                if isinstance(meta, dict):
                    before_keys = len(pending_blobs)
                    out_meta, m_changed = offload_metadata(meta, pending_blobs)
                    if m_changed:
                        new_meta = json.dumps(out_meta)
                        row_changed = True
                        if len(pending_blobs) > before_keys:
                            pending_bytes = sum(len(v[1]) for v in pending_blobs.values())

            if row_changed:
                msg_updates.append((new_content, new_meta, rid))
            if pending_bytes >= max_pending_bytes:
                _flush(pending_blobs, msg_updates)
                pending_bytes = 0

        _flush(pending_blobs, msg_updates)


# Cheap additive steps run when a writable connection opens a DB of any
# version: each is an ALTER TABLE ... ADD COLUMN (a schema-only change, no
# row is rewritten) or a CREATE ... IF NOT EXISTS of an empty object. Fresh
# databases get the same columns from SCHEMA_SQL. Read-only connections
# skip them, so code reading these columns must tolerate their absence.
_ADDITIVE_COLUMNS = (
    # (table, column, declaration)
    # The stat fingerprint of the files an importer read (iter_items): lets
    # an unchanged source be skipped before it is parsed.
    ("provenance", "source_fingerprint", "TEXT"),
    # Authored state a re-import keeps (contract C21; see llm_memex.ingest):
    # a title the user set, metadata keys the user set (merged over the
    # importer's), and importer tags the user removed (a JSON list).
    ("conversations", "title_user", "TEXT"),
    ("conversations", "metadata_user", "JSON"),
    ("conversations", "tags_removed", "JSON"),
    # Contract C16 change cursor: when llm-memex last changed the row
    # (import, edit, archive, restore), UTC in the C17 form. NULL on rows
    # untouched since before the column existed; `migrate` backfills them.
    # updated_at keeps the source's own time.
    ("conversations", "modified_at", "TEXT"),
    # Notes (marginalia): the soft delete (C17 form, UTC), and their own
    # C16 change cursor. notes.updated_at is the note's edit time, which an
    # arkiv merge keeps from the bundle, so it cannot say when this
    # database last changed the row; modified_at does (add, edit, archive,
    # restore, merge, the target conversation deleted). NULL on rows
    # untouched since the column existed; `migrate` backfills them.
    ("notes", "archived_at", "DATETIME"),
    ("notes", "modified_at", "TEXT"),
    # When a version that writes UTC first opened this database writable
    # (C17 form; stamped once by _ensure_additive). Legacy-form times
    # llm-memex set before it are local time; get_schema quotes it.
    ("schema_version", "utc_since", "TEXT"),
    # Schema v11: blob storage encoding ('zlib' for text, 'raw' for binary media).
    ("content_blobs", "encoding", "TEXT NOT NULL DEFAULT 'zlib'"),
)
_ADDITIVE_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_conversations_modified "
    "ON conversations(modified_at)",
    "CREATE INDEX IF NOT EXISTS idx_notes_modified ON notes(modified_at)",
    # Contract C16: one row per hard-deleted record.
    "CREATE TABLE IF NOT EXISTS tombstones ("
    "uri TEXT PRIMARY KEY, kind TEXT NOT NULL, deleted_at TEXT NOT NULL)",
    # Schema v10/v11: deduplicated blob table (empty on unmigrated DBs).
    "CREATE TABLE IF NOT EXISTS content_blobs ("
    "sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, data BLOB NOT NULL, "
    "encoding TEXT NOT NULL DEFAULT 'zlib')",
)


MIGRATIONS: Dict[int, callable] = {
    1: _migrate_to_v2,
    2: _migrate_to_v3,
    3: _migrate_to_v4,
    4: _migrate_to_v5,
    5: _migrate_to_v6,
    6: _migrate_to_v7,
    7: _migrate_to_v8,
}

# Migrations that rewrite or backfill data: only ``llm-memex migrate`` runs
# them (Database.migrate), after a snapshot and a free-space check.
EXPLICIT_MIGRATIONS: Dict[int, callable] = {
    8: _migrate_to_v9,
    9: _migrate_to_v10,
    10: _migrate_to_v11,
}


def _dict_factory(cursor, row):
    return {col[0]: row[i] for i, col in enumerate(cursor.description)}


def _row_message(mr: Dict[str, Any]) -> Message:
    """A stored ``messages`` row as a Message."""
    return Message(
        id=mr["id"],
        role=mr["role"],
        content=json.loads(mr["content"]) if mr["content"] else [],
        parent_id=mr["parent_id"],
        model=mr["model"],
        created_at=_parse_dt(mr["created_at"]),
        sensitive=bool(mr["sensitive"]),
        metadata=json.loads(mr["metadata"]) if mr["metadata"] else {},
    )


def _utcnow() -> datetime:
    """Now, as a naive UTC datetime: the one clock llm-memex writes with."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _fmt_dt(dt: Optional[datetime]) -> Optional[str]:
    """A time in the legacy column form ``YYYY-MM-DD HH:MM:SS``, in UTC.

    An aware datetime is converted to UTC first (it used to be written in
    its own offset's wall time, llm-A-B7); a naive one is taken as UTC.
    """
    if not dt:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def utc_stamp(dt: Optional[datetime] = None) -> str:
    """A time in the contract C17 form, ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` (UTC).

    Used for every column added since contract v2 (``modified_at``,
    ``tombstones.deleted_at``). A naive *dt* is taken as UTC.
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _c17_from_iso(value: str) -> str:
    """An ISO 8601 time (``Z``, an offset, or naive = UTC) in the C17 form."""
    v = value.strip()
    if v.endswith(("Z", "z")):
        v = v[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(v)
    except ValueError as e:
        raise ValueError(f"not an ISO 8601 time: {value!r}") from e
    return utc_stamp(dt)


def _utc_whole(value: Any) -> Optional[datetime]:
    """An ISO 8601 time as a naive UTC datetime in whole seconds.

    ``Z`` and offsets are honored; a naive time is UTC (the legacy column
    form). None when absent or unreadable. Whole seconds because the legacy
    form has none: a time must compare equal to itself after a store and a
    re-export.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    dt = _parse_dt(text)
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.replace(microsecond=0)


def record_uri(kind: str, record_id: str) -> str:
    """``llm-memex://<kind>/<id>``, with ``%`` and ``#`` in the id escaped
    as the URI scheme says (``memex/docs/uri-scheme.md``)."""
    return f"llm-memex://{kind}/" + record_id.replace("%", "%25").replace("#", "%23")


# Message metadata marks for authored messages (see llm_memex.ingest):
# ORIGIN_KEY = "user" on a message the user appended; EDITED_KEY = when the
# user replaced a message's content (a redaction or an edit).
ORIGIN_KEY = "origin"
EDITED_KEY = "content_edited_at"
# What `run redact` puts where a match was (llm_memex/scripts/redact.py).
REDACTED_MARK = "[REDACTED]"


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse a stored timestamp.

    ``fromisoformat`` first: it reads every value ``_fmt_dt`` writes (and
    ISO values with fractions or offsets) about 40x faster than
    ``strptime``, which matters when an import reloads millions of rows.
    The ``strptime`` formats remain as a fallback for the unpadded values
    (``2024-1-5 3:04:05``) only they accept; for any value both accept they
    give the same result, so the order does not change what is read.
    """
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards (%, _) and the escape char itself."""
    return (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _sanitize_fts_query(query: str) -> str:
    """Sanitize a user query for FTS5 MATCH: strip quotes, quote each token, join with OR.

    Returns empty string if no usable tokens remain.
    """
    sanitized = query.replace('"', "").replace("'", "")
    tokens = sanitized.split()
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens if t)


def _encode_cursor(updated_at: str, id: str) -> str:
    return base64.b64encode(
        json.dumps({"u": updated_at, "id": id}).encode()
    ).decode()


def _decode_cursor(cursor: str) -> tuple[str, str]:
    d = json.loads(base64.b64decode(cursor.encode()).decode())
    return d["u"], d["id"]


def _message_row(conv_id: str, msg: Message) -> tuple:
    """Build the column-ordered value tuple for an INSERT into messages.

    Column order: conversation_id, id, role, parent_id, model, created_at,
    sensitive, content, metadata.
    """
    return (
        conv_id, msg.id, msg.role, msg.parent_id, msg.model,
        _fmt_dt(msg.created_at), int(msg.sensitive),
        json.dumps(msg.content), json.dumps(msg.metadata),
    )


# SQLite authorizer action codes that create, drop, alter, or modify data.
# Database._authorize denies these on read-only connections. An authorizer is a
# stronger guard than PRAGMA query_only, which agent-supplied SQL can flip off.
_WRITE_ACTIONS = frozenset(
    getattr(sqlite3, _name) for _name in (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
        "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TRIGGER", "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_VIEW", "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_VTABLE",
        "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_INDEX", "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TRIGGER", "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_VIEW", "SQLITE_DROP_TEMP_VIEW", "SQLITE_DROP_VTABLE",
        "SQLITE_ALTER_TABLE",
    ) if hasattr(sqlite3, _name)
)


def _authorize_action(action, arg1, arg2, *, deny_writes: bool) -> int:
    """Authorizer decision shared by every llm-memex connection; see
    Database._authorize."""
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    if deny_writes:
        if action in _WRITE_ACTIONS:
            return sqlite3.SQLITE_DENY
        if (action == sqlite3.SQLITE_PRAGMA and isinstance(arg1, str)
                and arg1.lower() == "query_only" and arg2 is not None):
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _fetch(cursor: sqlite3.Cursor, max_rows: Optional[int]) -> List[Dict[str, Any]]:
    if max_rows is not None:
        # Bounded fetch: stops after max_rows rows instead of materializing
        # an unbounded result set in memory.
        return cursor.fetchmany(max_rows)
    return cursor.fetchall()


class QueryLimitError(Exception):
    """Agent SQL stopped by its time or size bound (see execute_agent_sql)."""


# The progress handler runs every this many SQLite VM instructions: often
# enough to stop within milliseconds, rarely enough to cost nothing.
_PROGRESS_STEPS = 10_000


@contextmanager
def _deadline(conn: sqlite3.Connection, seconds: Optional[float]):
    """Interrupt any statement on *conn* still running *seconds* from now.

    Yields a callable that tells whether the deadline fired. A progress
    handler is the only way to stop a statement from Python: control stays
    inside SQLite, so a signal handler would not run until it returned."""
    if seconds is None:
        yield lambda: False
        return
    end = time.monotonic() + seconds
    fired = False

    def handler() -> int:
        nonlocal fired
        if time.monotonic() > end:
            fired = True
            return 1  # non-zero interrupts the statement
        return 0

    conn.set_progress_handler(handler, _PROGRESS_STEPS)
    try:
        yield lambda: fired
    finally:
        conn.set_progress_handler(None, 0)


def _value_size(value: Any) -> int:
    """Rough size of a value once in a JSON response."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return 16  # sent as {"$blob": <length>}, not as the bytes
    return 8


def _fetch_within(cursor: sqlite3.Cursor, max_rows: Optional[int],
                  max_bytes: int) -> List[Dict[str, Any]]:
    """Fetch rows as _fetch does, raising QueryLimitError once their
    estimated JSON size passes *max_bytes*."""
    rows: List[Dict[str, Any]] = []
    used = 0
    for row in cursor:
        used += sum(len(k) + _value_size(v) + 6 for k, v in row.items())
        if used > max_bytes:
            raise QueryLimitError(
                f"Query result is larger than {max_bytes} bytes; select fewer "
                "columns or rows (LIMIT, or substr() on long text)."
            )
        rows.append(row)
        if max_rows is not None and len(rows) >= max_rows:
            break
    return rows


def _readonly_connection(db_file: str) -> sqlite3.Connection:
    """A connection that cannot change *db_file* (``mode=ro``)."""
    return sqlite3.connect(Path(db_file).resolve().as_uri() + "?mode=ro", uri=True)


def peek_schema_version(db_file: str) -> Optional[int]:
    """The schema version of *db_file*, read without changing it.

    None when the file holds no llm-memex database yet; 1 for one from
    before versioning. Opening a :class:`Database` writable may already
    upgrade the file (the steps to ``OPEN_SCHEMA_VERSION`` and the additive
    columns), so ``migrate`` asks here first and snapshots before that open.
    """
    conn = _readonly_connection(db_file)
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "conversations" not in tables:
            return None
        if "schema_version" not in tables:
            return 1
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        return row[0] if row else 1
    finally:
        conn.close()


def snapshot_file(db_file: str, dest: str) -> None:
    """Copy *db_file* to *dest* through a read-only connection, before any
    writable open could change it (see :func:`_backup_into`)."""
    conn = _readonly_connection(db_file)
    try:
        _backup_into(conn, dest)
    finally:
        conn.close()


def _backup_into(source: sqlite3.Connection, dest: str) -> None:
    """Copy *source*'s database to *dest* with SQLite's online backup API.

    The copy is consistent even while other connections read (committed WAL
    frames included), and it is written to a temporary name first, so *dest*
    is either complete or absent. It is left in rollback-journal mode (no
    -wal sidecar) and passes ``quick_check``.
    """
    tmp = dest + ".partial"
    if os.path.exists(tmp):
        os.remove(tmp)
    target = sqlite3.connect(tmp)
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")
        ok = target.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        target.close()
    if ok != "ok":
        os.remove(tmp)
        raise RuntimeError(f"snapshot failed its integrity check: {ok}")
    os.replace(tmp, dest)


class ChangesUnavailable(RuntimeError):
    """This database has no change cursor yet (contract C16).

    ``conversations.modified_at`` and the ``tombstones`` table are added the
    first time a writable connection of this version opens the database;
    a read-only connection to an older database has neither. A caller then
    falls back to full discovery, as C16 says.
    """


class Database:
    def __init__(self, path: str, readonly: bool = False):
        if path == ":memory:":
            self.db_path = ":memory:"
        else:
            db_dir = Path(path)
            if readonly and not db_dir.exists():
                raise FileNotFoundError(f"Database not found: {path}")
            db_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = str(db_dir / "conversations.db")
        self.readonly = readonly
        # Dedicated read-only connection for agent-supplied SQL, opened on
        # first use; see execute_agent_sql.
        self._agent_conn: Optional[sqlite3.Connection] = None
        self._tx_depth = 0
        self._fingerprint_col: Optional[bool] = None
        self._fts_v10: Optional[bool] = None
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = _dict_factory
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA cache_size=-64000")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA mmap_size=268435456")
            if not readonly:
                self.conn.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema()
        if readonly:
            self.conn.execute("PRAGMA query_only=ON")
        # Install last, so schema creation/migration above is not blocked. The
        # authorizer reads self.readonly live, so flipping it later (the MCP
        # server does this) immediately tightens enforcement.
        self.conn.set_authorizer(self._authorize)

    def _authorize(self, action, arg1, arg2, db_name, source):
        """SQLite authorizer. Denies ATTACH/DETACH on every connection (nothing
        in llm-memex needs them, and they would let agent-supplied SQL reach
        arbitrary database files). On a read-only connection it additionally
        denies all writes and any attempt to turn query_only back off, so the
        read-only contract cannot be lifted from within SQL."""
        return _authorize_action(action, arg1, arg2, deny_writes=self.readonly)

    def _ensure_schema(self):
        # Check if this is a pre-existing DB (has conversations but no schema_version)
        tables = {
            r["name"]
            for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        has_conversations = "conversations" in tables
        has_version_table = "schema_version" in tables

        if not has_conversations:
            # Fresh DB: create all tables and set to current version
            self.conn.executescript(SCHEMA_SQL)
            self.conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)",
                (SCHEMA_VERSION,),
            )
            self.conn.commit()
        elif not has_version_table:
            # Pre-existing DB without versioning: create only new tables
            # (skip SCHEMA_SQL to avoid conflicts with existing tables),
            # then bootstrap at v1 and run all migrations.
            self._create_missing_tables()
            self.conn.execute(
                "INSERT INTO schema_version (version) VALUES (1)"
            )
            self.conn.commit()
            self._apply_migrations()
        else:
            # DB with version table: apply any pending migrations
            self._apply_migrations()
        if not self.readonly:
            self._ensure_additive()
        self._read_version()

    def _read_version(self) -> None:
        row = self.conn.execute("SELECT version FROM schema_version").fetchone()
        self.schema_version = row["version"] if row else OPEN_SCHEMA_VERSION

    def pending_migrations(self) -> List[int]:
        """Versions ``migrate`` would bring this database to, in order."""
        return [v + 1 for v in sorted(EXPLICIT_MIGRATIONS)
                if v >= self.schema_version]

    def migrate(self, *, progress=None) -> List[int]:
        """Apply the explicit migrations (see EXPLICIT_MIGRATIONS).

        Each step runs in one transaction with the version bump, so an
        interrupted step leaves the database at the version before it.
        Returns the versions reached. The caller takes the snapshot.
        """
        if self.readonly:
            raise RuntimeError("migrate needs a writable database")
        done = []
        while self.schema_version in EXPLICIT_MIGRATIONS:
            target = self.schema_version + 1
            if progress:
                progress(target)
            with self.transaction():
                EXPLICIT_MIGRATIONS[self.schema_version](self.conn)
                self.conn.execute("UPDATE schema_version SET version=?", (target,))
            self.schema_version = target
            self._fts_v10 = None
            done.append(target)
        if done:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return done

    def snapshot(self, dest: str) -> None:
        """Copy the database to *dest* (see :func:`_backup_into`)."""
        _backup_into(self.conn, dest)

    # ── FTS rows (v8: column scan; v9: content ids index; v10: contentless + map) ──

    def fts_is_v10(self) -> bool:
        """True when messages_fts is contentless-delete mapped via messages_fts_map."""
        if self._fts_v10 is None:
            row = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages_fts_map'"
            ).fetchone()
            self._fts_v10 = row is not None
        return self._fts_v10

    def _fts_insert(self, c, conversation_id: str, message_id: str, text: str) -> None:
        if self.fts_is_v10():
            cur = c.execute(
                "INSERT INTO messages_fts_map (conversation_id, message_id) VALUES (?, ?)",
                (conversation_id, message_id),
            )
            c.execute(
                "INSERT INTO messages_fts (rowid, text) VALUES (?, ?)",
                (cur.lastrowid, text),
            )
            return
        c.execute(
            "INSERT INTO messages_fts (conversation_id,message_id,text) VALUES (?,?,?)",
            (conversation_id, message_id, text),
        )

    def _fts_delete(self, c, conversation_id: str,
                    message_id: Optional[str] = None) -> None:
        """Delete the FTS rows of a conversation, or of one of its messages."""
        where, params = "conversation_id=?", [conversation_id]
        if message_id is not None:
            where += " AND message_id=?"
            params.append(message_id)
        if self.fts_is_v10():
            rowids = [
                (r["fts_id"],) for r in c.execute(
                    f"SELECT fts_id FROM messages_fts_map WHERE {where}", params
                ).fetchall()
            ]
            if rowids:
                c.executemany("DELETE FROM messages_fts WHERE rowid=?", rowids)
                c.execute(f"DELETE FROM messages_fts_map WHERE {where}", params)
            return
        if self.schema_version < 9:
            c.execute(f"DELETE FROM messages_fts WHERE {where}", params)
            return
        key = where.replace("conversation_id", "c0").replace("message_id", "c1")
        rowids = [
            (r["id"],) for r in c.execute(
                f"SELECT id FROM messages_fts_content WHERE {key}", params
            ).fetchall()
        ]
        if rowids:
            c.executemany("DELETE FROM messages_fts WHERE rowid=?", rowids)

    def _has_fingerprint_column(self) -> bool:
        if self._fingerprint_col is None:
            self._fingerprint_col = "source_fingerprint" in self._columns("provenance")
        return self._fingerprint_col

    def _columns(self, table: str) -> set:
        return {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}

    def _ensure_additive(self) -> None:
        """Run the cheap additive steps (see ``_ADDITIVE_COLUMNS``)."""
        cols: Dict[str, set] = {}
        for table, column, decl in _ADDITIVE_COLUMNS:
            if table == "content_blobs":
                continue
            if table not in cols:
                cols[table] = self._columns(table)
            if column not in cols[table]:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
                cols[table].add(column)
        for stmt in _ADDITIVE_SQL:
            self.conn.execute(stmt)
        for table, column, decl in _ADDITIVE_COLUMNS:
            if table != "content_blobs":
                continue
            if table not in cols:
                cols[table] = self._columns(table)
            if column not in cols[table]:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
                cols[table].add(column)
        self.conn.execute("UPDATE schema_version SET utc_since=? "
                          "WHERE utc_since IS NULL", (utc_stamp(),))
        self.conn.commit()

    def _create_missing_tables(self):
        """Create tables that don't yet exist, without touching existing tables.

        Used for pre-existing databases without versioning — runs SCHEMA_SQL
        but suppresses errors from indexes referencing columns not yet added
        by migrations (e.g., parent_conversation_id index on an old conversations table).
        """
        for stmt in SCHEMA_SQL.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            try:
                self.conn.execute(stmt)
            except sqlite3.OperationalError as e:
                msg = str(e)
                if "no such column" in msg or "already exists" in msg:
                    pass  # Expected for indexes on columns not yet migrated
                else:
                    raise
        self.conn.commit()

    def _apply_migrations(self):
        row = self.conn.execute(
            "SELECT version FROM schema_version"
        ).fetchone()
        current = row["version"] if row else 1
        if row is None:
            # The schema_version table exists but holds no row (e.g. an init
            # interrupted between table creation and the version INSERT). Seed
            # one now so the UPDATE below actually persists the version;
            # otherwise migrations silently re-run on every open and crash.
            self.conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)", (current,)
            )
            self.conn.commit()
        while current < OPEN_SCHEMA_VERSION:
            migrate_fn = MIGRATIONS.get(current)
            if migrate_fn is None:
                raise RuntimeError(
                    f"No migration from v{current} to v{current + 1}"
                )
            migrate_fn(self.conn)
            current += 1
            self.conn.execute(
                "UPDATE schema_version SET version=?", (current,)
            )
            self.conn.commit()

    @contextmanager
    def transaction(self):
        """Group writes into one transaction, committed once at the end.

        Write methods called inside commit nothing themselves; an exception
        rolls the whole group back. Nested blocks join the outermost one.
        """
        self._tx_depth += 1
        try:
            yield self
        except BaseException:
            self._tx_depth -= 1
            if self._tx_depth == 0 and self.conn is not None:
                self.conn.rollback()
            raise
        self._tx_depth -= 1
        if self._tx_depth == 0:
            self.conn.commit()

    def _commit(self) -> None:
        """Commit, unless inside :meth:`transaction` (which commits at its end)."""
        if self._tx_depth == 0:
            self.conn.commit()

    def _rollback(self) -> None:
        """Roll back, unless inside :meth:`transaction` (which rolls back
        the whole group when the exception reaches it)."""
        if self._tx_depth == 0:
            self.conn.rollback()

    @contextmanager
    def import_session(self):
        """Connection settings for a bulk import, restored afterwards.

        ``synchronous=NORMAL`` (safe in WAL mode: a crash cannot corrupt the
        database; a power loss can lose the last few commits, which the
        next import re-reads), a 60 s busy timeout so a concurrent reader's
        checkpoint does not fail the import, and a larger WAL autocheckpoint.
        """
        if self.readonly:
            yield self
            return
        conn = self.conn
        saved = {
            name: conn.execute(f"PRAGMA {name}").fetchone()
            for name in ("synchronous", "busy_timeout", "wal_autocheckpoint")
        }
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=60000")
        conn.execute("PRAGMA wal_autocheckpoint=10000")
        try:
            yield self
        finally:
            for name, row in saved.items():
                if row is not None:
                    value = next(iter(row.values())) if isinstance(row, dict) else row[0]
                    conn.execute(f"PRAGMA {name}={int(value)}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        if self._agent_conn is not None:
            try:
                self._agent_conn.close()
            except Exception:
                pass
            self._agent_conn = None
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def execute_sql(self, sql: str, params: tuple = (),
                    max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
        cursor = self.conn.execute(sql, params)
        if cursor.description is None:
            self.conn.commit()
            return []
        return _fetch(cursor, max_rows)

    def execute_agent_sql(self, sql: str, params: tuple = (),
                          max_rows: Optional[int] = None, *,
                          allow_writes: bool = False,
                          timeout: Optional[float] = None,
                          max_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        """Run SQL supplied by an MCP client rather than by llm-memex itself.

        Unless *allow_writes* (the ``sql_write`` setting), it runs on a
        dedicated read-only connection, never on ``self.conn``. That keeps
        raw SQL read-only while the structured write tools keep working on a
        writable database, and it stops agent SQL from changing the main
        connection's state (``PRAGMA foreign_keys=OFF``, say) that those
        structured writes then run under.

        *timeout* (seconds) interrupts a statement, fetching included, that
        runs longer; *max_bytes* stops a result whose estimated JSON size is
        larger. Either raises QueryLimitError. An interrupted write is rolled
        back.
        """
        writing = allow_writes and not self.readonly
        conn = self.conn if writing else self._agent_connection()
        with _deadline(conn, timeout) as expired:
            try:
                cursor = conn.execute(sql, params)
                # Closed when done, so a result cut short by max_rows or
                # max_bytes does not keep its read snapshot open.
                with contextlib.closing(cursor):
                    if cursor.description is None:
                        if writing:
                            conn.commit()
                        return []
                    if max_bytes is None:
                        return _fetch(cursor, max_rows)
                    return _fetch_within(cursor, max_rows, max_bytes)
            except sqlite3.OperationalError as e:
                if not expired():
                    raise
                if conn.in_transaction:
                    conn.rollback()
                raise QueryLimitError(
                    f"Query stopped after {timeout:g} s; narrow it (an FTS "
                    "MATCH instead of LIKE over message text, a LIMIT, or "
                    "fewer joins)."
                ) from e

    def _agent_connection(self) -> sqlite3.Connection:
        if self.readonly:
            # The main connection already denies every write.
            return self.conn
        if self._agent_conn is None:
            if self.db_path == ":memory:":
                raise ValueError(
                    "read-only agent SQL needs a file-backed database: an "
                    "in-memory database cannot be reopened read-only"
                )
            uri = Path(self.db_path).resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = _dict_factory
            conn.execute("PRAGMA cache_size=-64000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=268435456")
            conn.set_authorizer(
                lambda action, arg1, arg2, db_name, source:
                    _authorize_action(action, arg1, arg2, deny_writes=True)
            )
            self._agent_conn = conn
        return self._agent_conn

    def get_schema(self) -> str:
        # Filter out FTS5 internal tables (shadow tables) -- they're
        # implementation details that confuse LLMs trying to write SQL.
        rows = self.execute_sql(
            "SELECT name, sql, type FROM sqlite_master "
            "WHERE sql IS NOT NULL ORDER BY type, name"
        )
        # Derive shadow-table prefixes structurally from every FTS5 virtual
        # table (e.g. messages_fts -> "messages_fts_"), so adding a new FTS5
        # table later cannot reintroduce a leak. The virtual tables themselves
        # do not match their own "<name>_" prefix, so their DDL is kept.
        fts_prefixes = tuple(
            r["name"] + "_" for r in rows
            if r["type"] == "table" and "using fts5" in (r["sql"] or "").lower()
        )
        skip_prefixes = fts_prefixes + ("schema_version",)
        ddl = "\n\n".join(
            r["sql"] for r in rows
            if not any(r["name"].startswith(p) for p in skip_prefixes)
        )
        # Append relationship and query documentation
        docs = """
-- ══ Relationships ══════════════════════════════════════════════
-- messages.conversation_id   → conversations.id  (CASCADE delete)
-- tags.conversation_id       → conversations.id  (CASCADE delete)
-- enrichments.conversation_id → conversations.id (CASCADE delete)
-- provenance.conversation_id → conversations.id  (CASCADE delete)
-- conversations.parent_conversation_id → conversations.id (SET NULL on delete)
-- messages.parent_id         → messages.id (same conversation, tree structure)

-- ══ FTS5 Full-Text Search ══════════════════════════════════════
-- messages_fts indexes message text with porter stemming + unicode61.
-- Columns: conversation_id (UNINDEXED), message_id (UNINDEXED), text
--
-- FTS search query pattern:
--   SELECT m.conversation_id, c.title, m.id, m.role, m.content
--   FROM messages_fts f
--   JOIN messages m ON m.conversation_id = f.conversation_id AND m.id = f.message_id
--   JOIN conversations c ON c.id = m.conversation_id
--   WHERE messages_fts MATCH 'search terms'
--   LIMIT 20
--
-- MATCH syntax: 'word1 word2' matches rows with both words (implicit AND);
--   'word1 OR word2' either; 'word1 NOT word2'; '"exact phrase"'; 'prefix*'.
--   Wrap user text in double quotes ('"it''s"') so punctuation is not
--   read as FTS5 syntax.

-- ══ Boolean Timestamp Columns ══════════════════════════════════
-- starred_at, pinned_at, archived_at are NULL (false) or DATETIME (true).
-- Filter: WHERE starred_at IS NOT NULL (starred conversations)

-- ══ Times ══════════════════════════════════════════════════════
-- Legacy form 'YYYY-MM-DD HH:MM:SS', no offset (created_at, updated_at,
--   starred_at, pinned_at, archived_at, notes.*_at, enrichments.created_at,
--   provenance.imported_at): source times are UTC.
{set_times}
-- Contract form 'YYYY-MM-DDTHH:MM:SS.ffffffZ', UTC: conversations.modified_at
--   (last local change: import, edit, archive, restore; the change cursor)
--   and tombstones.deleted_at. Compare across forms with julianday().
-- conversations.updated_at is the source's last activity, not a local edit.

-- ══ Authored state (kept by re-imports) ═══════════════════════
-- conversations.title_user / metadata_user / tags_removed: the title,
--   metadata keys and removed tags a person set; title and metadata already
--   include them. messages.metadata.origin = 'user': a message a person
--   appended; messages.metadata.content_edited_at: content a person replaced.
-- tombstones(uri, kind, deleted_at): hard-deleted records."""
        return ddl + docs.replace("{set_times}", self._set_times_note())

    def _set_times_note(self) -> str:
        """Which legacy-form times llm-memex set in UTC (see utc_since)."""
        since = None
        if "utc_since" in self._columns("schema_version"):
            row = self.conn.execute("SELECT utc_since FROM schema_version").fetchone()
            since = row["utc_since"] if row else None
        if since is None:
            return ("--   Times llm-memex sets are local time: no version that "
                    "writes UTC has\n--   opened this database for writing yet.")
        return ("--   Times llm-memex sets are UTC if set at or after\n"
                f"--   {since} (when a version that writes UTC first\n"
                "--   opened this database for writing), local time if set "
                "before; stored\n--   values are not converted.")

    def conversation_unchanged(
        self,
        conv_id: str,
        updated_at,
        message_count: int,
        *,
        source_type: str | None = None,
        importer_version: str | None = None,
        source_hash: str | None = None,
    ) -> bool:
        """Fast check: does this conversation already exist with matching fields?

        When *source_type* is given, the stored provenance for that source must
        also record *importer_version*: a conversation read by an older
        importer revision (or before revisions were recorded, NULL) is stale
        even if its timestamps and message count match, so an importer fix
        re-imports exactly what it would now read differently. When
        *source_hash* is also provided, it must match the stored
        ``provenance.source_hash`` so same-size / same-timestamp edits are
        detected rather than skipped.
        """
        row = self.conn.execute(
            "SELECT updated_at, message_count FROM conversations WHERE id=?",
            (conv_id,),
        ).fetchone()
        if row is None:
            return False
        if not (
            row["updated_at"] == _fmt_dt(updated_at)
            and row["message_count"] == message_count
        ):
            return False
        if source_type is None:
            return True
        prov = self.conn.execute(
            "SELECT importer_version, source_hash FROM provenance "
            "WHERE conversation_id=? AND source_type=?",
            (conv_id, source_type),
        ).fetchone()
        if prov is None or prov["importer_version"] != importer_version:
            return False
        if source_hash is not None and prov["source_hash"] != source_hash:
            return False
        return True

    def source_unchanged(self, conv_id: str, source_type: str,
                         importer_version: str, source_hash: str) -> bool:
        """True when *conv_id* was last read from this exact source.

        The stored provenance for *source_type* must record the same
        importer revision and the same content hash. Same bytes read by the
        same importer revision give the same conversation, so the import
        can skip it without loading or folding the stored copy (llm-A-P2).
        """
        row = self.conn.execute(
            "SELECT importer_version, source_hash FROM provenance "
            "WHERE conversation_id=? AND source_type=?",
            (conv_id, source_type),
        ).fetchone()
        return (
            row is not None
            and row["importer_version"] == importer_version
            and row["source_hash"] == source_hash
        )

    def fingerprint_unchanged(self, conv_id: str, source_type: str,
                              importer_version: Optional[str],
                              fingerprint: str) -> bool:
        """True when *conv_id* was last imported from files with this stat
        fingerprint by this importer revision: the import skips it without
        reading the source (llm-A-P1)."""
        if importer_version is None:
            return False
        row = self.conn.execute(
            "SELECT importer_version, source_fingerprint FROM provenance "
            "WHERE conversation_id=? AND source_type=?",
            (conv_id, source_type),
        ).fetchone()
        return (
            row is not None
            and row["importer_version"] == importer_version
            and row["source_fingerprint"] == fingerprint
        )

    def set_source_fingerprint(self, conv_id: str, source_type: str,
                               fingerprint: Optional[str]) -> None:
        """Record the stat fingerprint of a source found unchanged after
        parsing (a touched file, or the first run after an upgrade), so the
        next run skips it before parsing."""
        self.conn.execute(
            "UPDATE provenance SET source_fingerprint=? "
            "WHERE conversation_id=? AND source_type=?",
            (fingerprint, conv_id, source_type),
        )
        self._commit()

    def existing_conversation_ids(self, ids: List[str]) -> set:
        """The subset of *ids* that are stored conversations."""
        wanted = list(dict.fromkeys(ids))
        found: set = set()
        for i in range(0, len(wanted), 500):
            chunk = wanted[i:i + 500]
            rows = self.conn.execute(
                "SELECT id FROM conversations WHERE id IN "
                f"({','.join('?' * len(chunk))})",
                chunk,
            ).fetchall()
            found.update(r["id"] for r in rows)
        return found

    def get_message_content(
        self, conversation_id: str, message_id: str
    ) -> Optional[List[Dict[str, Any]]]:
        """A stored message's content blocks, or None if it is not stored."""
        from llm_memex.blobs import hydrate_content_json

        row = self.conn.execute(
            "SELECT content FROM messages WHERE conversation_id=? AND id=?",
            (conversation_id, message_id),
        ).fetchone()
        return None if row is None else hydrate_content_json(self.conn, row["content"])

    def _encode_content(self, blocks: Any, pending_blobs: Dict[str, tuple]) -> str:
        from llm_memex.blobs import offload_blocks

        if isinstance(blocks, list) and not self.readonly:
            blocks, _ = offload_blocks(blocks, pending_blobs)
        return json.dumps(blocks)

    def _encode_metadata(self, metadata: Any, pending_blobs: Dict[str, tuple]) -> str:
        from llm_memex.blobs import offload_metadata

        if isinstance(metadata, dict) and not self.readonly:
            metadata, _ = offload_metadata(metadata, pending_blobs)
        return json.dumps(metadata)

    def save_conversation(self, conv: Conversation, *,
                          source_type: Optional[str] = None) -> None:
        """Store *conv*, replacing its messages, FTS rows and importer tags.

        What a person or agent authored survives (contract C21; the rules
        are in :func:`llm_memex.ingest.apply_owned_state`): a title or
        metadata they set, importer tags they removed, messages they
        appended or edited, notes, user tags, flags, summary, enrichments
        and the parent link. *conv* is updated in place to what is stored.
        *source_type* names the source being imported; its provenance row
        is removed for the caller to rewrite.
        """
        from llm_memex.ingest import apply_owned_state

        c = self.conn.cursor()
        try:
            owned = self.owned_state(conv.id)
            if owned is not None:
                apply_owned_state(conv, owned)
            # Upsert the row in place. We deliberately avoid INSERT OR REPLACE:
            # REPLACE deletes the existing row first, which fires ON DELETE SET
            # NULL on notes.conversation_id (detaching a user's marginalia from a
            # conversation that still exists) and on child conversations'
            # parent_conversation_id. ON CONFLICT DO UPDATE mutates in place, so
            # those foreign keys stay intact.
            c.execute(
                "INSERT INTO conversations "
                "(id,title,source,model,summary,message_count,"
                "created_at,updated_at,starred_at,pinned_at,archived_at,"
                "parent_conversation_id,sensitive,metadata,modified_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "  title=excluded.title, source=excluded.source,"
                "  model=excluded.model,"
                # A stored summary wins: no platform export carries one, so a
                # stored summary was set by the user (update_conversations,
                # a redaction); an importer's only fills an empty one.
                "  summary=COALESCE(conversations.summary, excluded.summary),"
                "  message_count=excluded.message_count,"
                "  created_at=excluded.created_at, updated_at=excluded.updated_at,"
                # Same rule for the user's flags: no importer carries
                # star/pin/archive state (the arkiv round-trip does not either),
                # so a NULL from the importer means "unknown", not "cleared".
                # A re-import can never clear a sensitive flag; only the user
                # can, via update_conversations. And a parent link made by an
                # earlier import survives a batch that lacks the parent (its
                # source file was pruned).
                "  starred_at=COALESCE(excluded.starred_at, conversations.starred_at),"
                "  pinned_at=COALESCE(excluded.pinned_at, conversations.pinned_at),"
                "  archived_at=COALESCE(excluded.archived_at, conversations.archived_at),"
                "  parent_conversation_id=COALESCE(excluded.parent_conversation_id,"
                "    conversations.parent_conversation_id),"
                "  sensitive=MAX(excluded.sensitive, conversations.sensitive),"
                "  metadata=excluded.metadata, modified_at=excluded.modified_at",
                (
                    conv.id, conv.title, conv.source, conv.model, conv.summary,
                    conv.message_count, _fmt_dt(conv.created_at),
                    _fmt_dt(conv.updated_at), _fmt_dt(conv.starred_at),
                    _fmt_dt(conv.pinned_at), _fmt_dt(conv.archived_at),
                    conv.parent_conversation_id,
                    int(conv.sensitive), json.dumps(conv.metadata), utc_stamp(),
                ),
            )
            # REPLACE used to CASCADE-clear child rows; replicate that explicitly
            # for everything EXCEPT notes (which must stay attached) and tags
            # (a user's tags would otherwise vanish on every re-import; the
            # importer's own tags are re-added below with INSERT OR IGNORE).
            # messages_fts is not FK-backed, so it was always cleaned by hand.
            # Only a person clears a sensitive mark; a re-import never does.
            sensitive_ids = {r["id"] for r in c.execute(
                "SELECT id FROM messages WHERE conversation_id=? AND sensitive=1",
                (conv.id,))}
            deleted_messages = c.execute(
                "DELETE FROM messages WHERE conversation_id=?", (conv.id,)
            ).rowcount
            # Enrichments are left alone: they are derived or user-authored,
            # and no importer carries them. Provenance is per source type:
            # the row for *source_type* is the caller's to rewrite, and the
            # rows of other sources stay as a record, but no longer describe
            # what is stored, so their hash and fingerprint are cleared (their
            # next import re-reads instead of skipping as unchanged).
            if source_type is not None:
                c.execute(
                    "DELETE FROM provenance WHERE conversation_id=? AND source_type=?",
                    (conv.id, source_type),
                )
            stale = "source_hash=NULL"
            if self._has_fingerprint_column():
                stale += ", source_fingerprint=NULL"
            c.execute(f"UPDATE provenance SET {stale} WHERE conversation_id=?",
                      (conv.id,))
            if deleted_messages:
                self._fts_delete(c, conv.id)
            from llm_memex.blobs import store_blobs

            pending_blobs: Dict[str, tuple] = {}
            for msg in conv.messages.values():
                if msg.id in sensitive_ids:
                    msg.sensitive = True
                row = list(_message_row(conv.id, msg))
                row[7] = self._encode_content(msg.content, pending_blobs)
                row[8] = self._encode_metadata(msg.metadata, pending_blobs)
                c.execute(
                    "INSERT INTO messages "
                    "(conversation_id,id,role,parent_id,model,created_at,"
                    "sensitive,content,metadata) VALUES (?,?,?,?,?,?,?,?,?)",
                    tuple(row),
                )
                text = msg.get_text()
                if text:
                    self._fts_insert(c, conv.id, msg.id, text)
            if pending_blobs:
                store_blobs(c, pending_blobs)
            removed = set(owned.tags_removed) if owned is not None else set()
            for tag in conv.tags:
                if tag in removed:
                    continue  # the user removed this importer tag
                c.execute(
                    "INSERT OR IGNORE INTO tags (conversation_id,tag) "
                    "VALUES (?,?)",
                    (conv.id, tag),
                )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def owned_state(self, conv_id: str):
        """What a person or agent authored on *conv_id*, or None if the
        conversation is not stored (see :class:`llm_memex.ingest.OwnedState`)."""
        from llm_memex.ingest import OwnedState

        row = self.conn.execute(
            "SELECT title, title_user, metadata_user, tags_removed FROM conversations "
            "WHERE id=?", (conv_id,),
        ).fetchone()
        if row is None:
            return None
        title = row["title_user"]
        if title is None and REDACTED_MARK in (row["title"] or ""):
            # `run redact` before title_user existed rewrote the title in
            # place: the stored title is the user's.
            title = row["title"]
        # A redaction made before content_edited_at existed carries no mark,
        # but `run redact` always stored the original beside it, as an
        # original_content enrichment naming the message: those messages
        # count as edited, and the next save writes the mark.
        redacted: Dict[str, str] = {}
        for r in self.conn.execute(
            "SELECT value, created_at FROM enrichments "
            "WHERE conversation_id=? AND type='original_content'", (conv_id,),
        ):
            try:
                mid = json.loads(r["value"]).get("message_id")
            except (TypeError, ValueError, AttributeError):
                continue
            if isinstance(mid, str):
                stamp = _utc_whole(r["created_at"])
                redacted.setdefault(mid, utc_stamp(stamp) if stamp else utc_stamp())
        marks = (
            " OR id IN (SELECT json_extract(value, '$.message_id') FROM enrichments"
            " WHERE conversation_id=? AND type='original_content' AND json_valid(value))"
            if redacted else ""
        )
        from llm_memex.blobs import hydrate_message_rows

        authored = []
        raw_authored = self.conn.execute(
            "SELECT * FROM messages WHERE conversation_id=? AND ("
            f"json_extract(metadata, '$.{ORIGIN_KEY}') = 'user' OR "
            f"json_extract(metadata, '$.{EDITED_KEY}') IS NOT NULL{marks}) "
            "ORDER BY created_at, rowid",
            (conv_id, conv_id) if redacted else (conv_id,),
        ).fetchall()
        for r in hydrate_message_rows(self.conn, raw_authored):
            msg = _row_message(r)
            if msg.id in redacted and not msg.metadata.get(EDITED_KEY):
                msg.metadata = {**msg.metadata, EDITED_KEY: redacted[msg.id]}
            authored.append(msg)
        return OwnedState(
            title=title,
            metadata=json.loads(row["metadata_user"]) if row["metadata_user"] else {},
            tags_removed=json.loads(row["tags_removed"]) if row["tags_removed"] else [],
            messages=authored,
        )

    def merge_conversation(self, conv: Conversation, *,
                           mark_authored: bool = True) -> Dict[str, int]:
        """Merge a conversation into the DB without clobbering existing state.

        If the conversation does not exist, this is equivalent to
        save_conversation. If it already exists, we:

        - leave its conversations-row metadata (title, model, timestamps,
          starred_at, pinned_at, archived_at, enrichments, provenance)
          untouched;
        - INSERT OR IGNORE each message, so new messages are added and
          existing ones by the same (conversation_id, id) PK are kept;
        - INSERT INTO messages_fts for each new message (tryExec-style
          tolerance: if the FTS table is absent, skip);
        - INSERT OR IGNORE each tag;
        - recompute conversations.message_count from live rows;
        - push conversations.updated_at forward to the newest inserted
          message's created_at (only moves forward);
        - with *mark_authored* (the arkiv/SPA round trip, the default),
          mark each message added to an existing conversation as authored
          (``metadata.origin = "user"``, unless it says otherwise), so a
          later re-import from the platform carries it over (C21). A
          platform importer's ``--merge`` passes False: its messages are
          the source's, not a person's;
        - bump ``modified_at``.

        Returns a stats dict: {"added_messages": N, "added_tags": N,
        "created_conversation": 0 or 1}.

        This is the round-trip mode for merging annotations and chat
        continuations back from an exported HTML bundle into the primary
        DB. The assumption is that the bundle side may have added new
        messages and notes, but cannot have changed enrichments or
        provenance in ways we want to trust.
        """
        c = self.conn.cursor()
        stats = {"added_messages": 0, "added_tags": 0, "created_conversation": 0}
        try:
            existing = c.execute(
                "SELECT 1 FROM conversations WHERE id=?", (conv.id,)
            ).fetchone()
            if not existing:
                # Fall back to full save for new conversations.
                self.save_conversation(conv)
                stats["created_conversation"] = 1
                stats["added_messages"] = len(conv.messages)
                stats["added_tags"] = len(conv.tags)
                return stats

            # Existing conversation: merge messages + tags only.
            from llm_memex.blobs import store_blobs

            pending_blobs: Dict[str, tuple] = {}
            for msg in conv.messages.values():
                row = list(_message_row(conv.id, msg))
                row[7] = self._encode_content(msg.content, pending_blobs)
                meta = dict(msg.metadata) if isinstance(msg.metadata, dict) else {}
                if mark_authored and ORIGIN_KEY not in meta:
                    meta[ORIGIN_KEY] = "user"
                row[-1] = self._encode_metadata(meta, pending_blobs)
                cur = c.execute(
                    "INSERT OR IGNORE INTO messages "
                    "(conversation_id,id,role,parent_id,model,created_at,"
                    "sensitive,content,metadata) VALUES (?,?,?,?,?,?,?,?,?)",
                    tuple(row),
                )
                if cur.rowcount:
                    stats["added_messages"] += 1
                    text = msg.get_text()
                    if text:
                        # Tolerate missing messages_fts (stripped on export).
                        try:
                            self._fts_insert(c, conv.id, msg.id, text)
                        except sqlite3.Error:
                            pass
            if pending_blobs:
                store_blobs(c, pending_blobs)

            for tag in conv.tags:
                cur = c.execute(
                    "INSERT OR IGNORE INTO tags (conversation_id,tag) "
                    "VALUES (?,?)",
                    (conv.id, tag),
                )
                if cur.rowcount:
                    stats["added_tags"] += 1

            if stats["added_messages"]:
                # Always recompute the denormalized count when messages were
                # added. This must NOT be coupled to the updated_at guard below:
                # a merged message with a NULL or non-increasing created_at would
                # otherwise leave message_count stale (and feed a wrong
                # conversation_unchanged skip decision on later imports).
                c.execute(
                    "UPDATE conversations SET message_count = "
                    "(SELECT COUNT(*) FROM messages WHERE conversation_id=?) "
                    "WHERE id=?",
                    (conv.id, conv.id),
                )
                # Move updated_at forward only (never backward).
                c.execute(
                    "UPDATE conversations SET updated_at = "
                    "  (SELECT MAX(created_at) FROM messages WHERE conversation_id=?) "
                    "WHERE id=? AND ("
                    "  updated_at IS NULL OR updated_at < "
                    "    (SELECT MAX(created_at) FROM messages WHERE conversation_id=?)"
                    ")",
                    (conv.id, conv.id, conv.id),
                )
            if stats["added_messages"] or stats["added_tags"]:
                c.execute("UPDATE conversations SET modified_at=? WHERE id=?",
                          (utc_stamp(), conv.id))

            self._commit()
        except Exception:
            self._rollback()
            raise
        return stats

    def merge_notes(self, notes: List[Dict[str, Any]]) -> int:
        """Merge notes an import carried, keyed by note id (contract C21);
        returns the number newly inserted.

        One implementation: :func:`llm_memex.marginalia.merge_notes`. A new
        note keeps every field (times in the legacy form, UTC, whole
        seconds; parents before replies), a known note changes only for a
        later ``updated_at``, a tombstoned note stays deleted, and a note
        that arrives archived is stored archived (``notes.archived_at``),
        never live. Nothing is restored. Inside :meth:`transaction` it
        commits nothing itself.
        """
        from llm_memex import marginalia
        return marginalia.merge_notes(self, notes)["added"]

    def load_conversation(self, id: str) -> Optional[Conversation]:
        rows = self.execute_sql(
            "SELECT * FROM conversations WHERE id=?", (id,)
        )
        if not rows:
            return None
        r = rows[0]
        conv = Conversation(
            id=r["id"],
            created_at=_parse_dt(r["created_at"]) or _utcnow(),
            updated_at=_parse_dt(r["updated_at"]) or _utcnow(),
            title=r["title"],
            source=r["source"],
            model=r["model"],
            summary=r["summary"],
            message_count=r["message_count"],
            starred_at=_parse_dt(r["starred_at"]),
            pinned_at=_parse_dt(r["pinned_at"]),
            archived_at=_parse_dt(r["archived_at"]),
            parent_conversation_id=r["parent_conversation_id"],
            sensitive=bool(r["sensitive"]),
            metadata=json.loads(r["metadata"]) if r["metadata"] else {},
        )
        conv.tags = [
            t["tag"]
            for t in self.execute_sql(
                "SELECT tag FROM tags WHERE conversation_id=?", (id,)
            )
        ]
        from llm_memex.blobs import hydrate_message_rows

        msg_rows = self.execute_sql(
            "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at, rowid",
            (id,),
        )
        for mr in hydrate_message_rows(self.conn, msg_rows):
            conv.add_message(_row_message(mr))
        return conv

    def query_conversations(
        self,
        query=None,
        title=None,
        starred=None,
        pinned=None,
        archived=None,
        sensitive=None,
        source=None,
        model=None,
        tag=None,
        before=None,
        after=None,
        enrichment_type=None,
        enrichment_value=None,
        limit=20,
        cursor=None,
    ) -> Dict[str, Any]:
        conds: List[str] = []
        params: List[Any] = []
        if query:
            fts_q = _sanitize_fts_query(query)
            if not fts_q:
                return {"items": [], "next_cursor": None, "has_more": False}
            # Use a correlated subquery rather than materializing matching ids:
            # this applies the final ORDER BY + LIMIT across ALL matches (no
            # silent row cap) and avoids a host-parameter explosion when many
            # conversations match.
            if self.fts_is_v10():
                conds.append(
                    "c.id IN (SELECT DISTINCT fm.conversation_id FROM messages_fts f "
                    "JOIN messages_fts_map fm ON fm.fts_id = f.rowid "
                    "WHERE messages_fts MATCH ?)"
                )
            else:
                conds.append(
                    "c.id IN (SELECT DISTINCT conversation_id FROM messages_fts "
                    "WHERE messages_fts MATCH ?)"
                )
            params.append(fts_q)
        if title:
            conds.append("c.title LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(title)}%")
        for flag, column in (
            (starred, "c.starred_at"),
            (pinned, "c.pinned_at"),
            (archived, "c.archived_at"),
        ):
            if flag is True:
                conds.append(f"{column} IS NOT NULL")
            elif flag is False:
                conds.append(f"{column} IS NULL")
        if sensitive is True:
            conds.append("c.sensitive=1")
        elif sensitive is False:
            conds.append("c.sensitive=0")
        if source:
            conds.append("c.source=?")
            params.append(source)
        if model:
            conds.append("c.model=?")
            params.append(model)
        if tag:
            conds.append(
                "EXISTS(SELECT 1 FROM tags t "
                "WHERE t.conversation_id=c.id AND t.tag=?)"
            )
            params.append(tag)
        if enrichment_type or enrichment_value:
            e_conds = ["e.conversation_id=c.id"]
            if enrichment_type:
                e_conds.append("e.type=?")
                params.append(enrichment_type)
            if enrichment_value:
                e_conds.append("e.value LIKE ? ESCAPE '\\'")
                params.append(f"%{_escape_like(enrichment_value)}%")
            conds.append(
                f"EXISTS(SELECT 1 FROM enrichments e "
                f"WHERE {' AND '.join(e_conds)})"
            )
        if before:
            conds.append("c.created_at<?")
            params.append(before)
        if after:
            conds.append("c.created_at>?")
            params.append(after)
        if cursor:
            cdt, cid = _decode_cursor(cursor)
            conds.append(
                "(c.updated_at<? OR (c.updated_at=? AND c.id<?))"
            )
            params.extend([cdt, cdt, cid])
        where = " AND ".join(conds) if conds else "1=1"
        params.append(limit + 1)
        rows = self.execute_sql(
            f"SELECT c.id,c.title,c.source,c.model,c.message_count,"
            f"c.created_at,c.updated_at,c.starred_at,c.pinned_at,"
            f"c.archived_at,c.sensitive,c.summary,"
            f"(SELECT GROUP_CONCAT(t.tag) FROM tags t"
            f" WHERE t.conversation_id=c.id) as tags_csv "
            f"FROM conversations c WHERE {where} "
            f"ORDER BY c.updated_at DESC,c.id DESC LIMIT ?",
            tuple(params),
        )
        has_more = len(rows) > limit
        items = rows[:limit]
        nc = (
            _encode_cursor(items[-1]["updated_at"], items[-1]["id"])
            if has_more and items
            else None
        )
        return {"items": items, "next_cursor": nc, "has_more": has_more}

    def _fts_search(self, query: str) -> List[str]:
        fts_q = _sanitize_fts_query(query)
        if not fts_q:
            return []
        try:
            if self.fts_is_v10():
                rows = self.execute_sql(
                    "SELECT DISTINCT fm.conversation_id FROM messages_fts f "
                    "JOIN messages_fts_map fm ON fm.fts_id = f.rowid "
                    "WHERE messages_fts MATCH ? LIMIT 1000",
                    (fts_q,),
                )
            else:
                rows = self.execute_sql(
                    "SELECT DISTINCT conversation_id FROM messages_fts "
                    "WHERE messages_fts MATCH ? LIMIT 1000",
                    (fts_q,),
                )
        except sqlite3.OperationalError:
            rows = self.execute_sql(
                "SELECT DISTINCT conversation_id FROM messages "
                "WHERE content LIKE ? ESCAPE '\\' LIMIT 1000",
                (f"%{_escape_like(query)}%",),
            )
        return [r["conversation_id"] for r in rows]

    def search_messages(
        self,
        query: str,
        mode: str = "fts",
        conversation_id: str | None = None,
        role: str | None = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Search within message content. Returns message-level results with conversation metadata.

        Modes:
            fts: FTS5 MATCH (token OR, porter stemming)
            phrase: exact substring via LIKE (escapes wildcards)
            like: raw LIKE pattern (caller provides wildcards)
        """
        conds: List[str] = []
        params: List[Any] = []

        if mode == "fts":
            fts_q = _sanitize_fts_query(query)
            if not fts_q:
                return []
            if self.fts_is_v10():
                join_clause = (
                    "INNER JOIN messages_fts_map fm "
                    "ON m.conversation_id=fm.conversation_id AND m.id=fm.message_id "
                    "INNER JOIN messages_fts f ON f.rowid=fm.fts_id "
                )
            else:
                join_clause = (
                    "INNER JOIN messages_fts f "
                    "ON m.conversation_id=f.conversation_id AND m.id=f.message_id "
                )
            conds.append("f.messages_fts MATCH ?")
            params.append(fts_q)
        elif mode == "phrase":
            join_clause = ""
            conds.append("m.content LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(query)}%")
        elif mode == "like":
            join_clause = ""
            conds.append("m.content LIKE ?")
            params.append(query)
        else:
            raise ValueError(f"Invalid search mode: {mode}")

        if conversation_id:
            conds.append("m.conversation_id=?")
            params.append(conversation_id)
        if role:
            conds.append("m.role=?")
            params.append(role)

        where = " AND ".join(conds) if conds else "1=1"
        params.append(limit)

        try:
            rows = self.execute_sql(
                f"SELECT m.conversation_id, m.id as message_id, m.role,"
                f" m.content, m.parent_id, m.model, m.created_at,"
                f" c.title as conversation_title "
                f"FROM messages m "
                f"{join_clause}"
                f"INNER JOIN conversations c ON m.conversation_id=c.id "
                f"WHERE {where} "
                f"LIMIT ?",
                tuple(params),
            )
        except sqlite3.OperationalError:
            return []

        from llm_memex.blobs import hydrate_message_rows

        return hydrate_message_rows(self.conn, rows)

    def get_context_messages(
        self, conversation_id: str, message_id: str, context: int = 1,
    ) -> List[Dict[str, Any]]:
        """Get surrounding messages for a matched message by walking the tree."""
        # Walk up to find ancestors
        ancestors: List[str] = []
        current_id = message_id
        for _ in range(context):
            rows = self.execute_sql(
                "SELECT parent_id FROM messages "
                "WHERE conversation_id=? AND id=?",
                (conversation_id, current_id),
            )
            if not rows or rows[0]["parent_id"] is None:
                break
            current_id = rows[0]["parent_id"]
            ancestors.append(current_id)
        ancestors.reverse()

        # Walk down to find descendants (BFS by depth)
        descendants: List[str] = []
        frontier = [message_id]
        for _ in range(context):
            if not frontier:
                break
            placeholders = ",".join("?" for _ in frontier)
            rows = self.execute_sql(
                f"SELECT id FROM messages "
                f"WHERE conversation_id=? AND parent_id IN ({placeholders}) "
                f"ORDER BY created_at",
                (conversation_id, *frontier),
            )
            next_frontier = [r["id"] for r in rows]
            descendants.extend(next_frontier)
            frontier = next_frontier

        # Fetch all messages in order
        all_ids = ancestors + [message_id] + descendants
        if not all_ids:
            return []
        placeholders = ",".join("?" for _ in all_ids)
        rows = self.execute_sql(
            f"SELECT id, role, content, parent_id, model, created_at "
            f"FROM messages WHERE conversation_id=? "
            f"AND id IN ({placeholders}) ORDER BY created_at",
            (conversation_id, *all_ids),
        )
        from llm_memex.blobs import hydrate_message_rows

        return hydrate_message_rows(self.conn, rows)

    def update_conversation(
        self,
        id,
        title=None,
        summary=None,
        starred=None,
        pinned=None,
        archived=None,
        sensitive=None,
        add_tags=None,
        remove_tags=None,
        metadata=None,
    ):
        """Apply a person's or agent's edits to a conversation.

        A title or metadata set here is authored: it is also stored in
        ``title_user`` / ``metadata_user`` so a re-import keeps it (C21).
        Removing an importer tag is remembered the same way. Every change
        bumps ``modified_at`` (C16); ``updated_at`` keeps the source's time.
        """
        existing = self.execute_sql(
            "SELECT id,metadata,metadata_user,tags_removed FROM conversations "
            "WHERE id=?", (id,)
        )
        if not existing:
            raise ValueError(f"Conversation not found: {id}")
        try:
            sets: List[str] = []
            params: List[Any] = []
            now = _fmt_dt(_utcnow())
            if title is not None:
                sets.append("title=?, title_user=?")
                params.extend([title, title])
            if summary is not None:
                sets.append("summary=?")
                params.append(summary)
            if starred is True:
                sets.append("starred_at=?")
                params.append(now)
            elif starred is False:
                sets.append("starred_at=NULL")
            if pinned is True:
                sets.append("pinned_at=?")
                params.append(now)
            elif pinned is False:
                sets.append("pinned_at=NULL")
            if archived is True:
                sets.append("archived_at=?")
                params.append(now)
            elif archived is False:
                sets.append("archived_at=NULL")
            if sensitive is not None:
                sets.append("sensitive=?")
                params.append(int(sensitive))
            if metadata is not None:
                m = json.loads(existing[0]["metadata"] or "{}")
                m.update(metadata)
                mu = json.loads(existing[0]["metadata_user"] or "{}")
                mu.update(metadata)
                sets.append("metadata=?, metadata_user=?")
                params.extend([json.dumps(m), json.dumps(mu)])
            removed = json.loads(existing[0]["tags_removed"] or "[]")
            if add_tags or remove_tags:
                gone = set(removed) - set(add_tags or ()) | set(remove_tags or ())
                if gone != set(removed):
                    sets.append("tags_removed=?")
                    params.append(json.dumps(sorted(gone)) if gone else None)
            if sets or add_tags or remove_tags:
                sets.append("modified_at=?")
                params.append(utc_stamp())
                params.append(id)
                self.conn.execute(
                    f"UPDATE conversations SET {','.join(sets)} WHERE id=?",
                    tuple(params),
                )
            if add_tags:
                for t in add_tags:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO tags (conversation_id,tag) "
                        "VALUES (?,?)",
                        (id, t),
                    )
            if remove_tags:
                for t in remove_tags:
                    self.conn.execute(
                        "DELETE FROM tags WHERE conversation_id=? AND tag=?",
                        (id, t),
                    )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def append_message(self, conversation_id, message):
        """Add a message a person or agent wrote (a continuation).

        It is marked ``metadata.origin = "user"`` so a re-import carries it
        over (C21). ``updated_at`` moves to the message's time if later;
        ``modified_at`` records the change.
        """
        if not self.execute_sql(
            "SELECT id FROM conversations WHERE id=?", (conversation_id,)
        ):
            raise ValueError(f"Conversation not found: {conversation_id}")
        try:
            from llm_memex.blobs import store_blobs

            now = _fmt_dt(_utcnow())
            created = _fmt_dt(message.created_at) or now
            pending_blobs: Dict[str, tuple] = {}
            encoded = self._encode_content(message.content, pending_blobs)
            encoded_meta = self._encode_metadata(
                {**message.metadata, ORIGIN_KEY: "user"}, pending_blobs
            )
            self.conn.execute(
                "INSERT INTO messages "
                "(conversation_id,id,role,parent_id,model,created_at,"
                "sensitive,content,metadata) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    conversation_id, message.id, message.role, message.parent_id,
                    message.model, created,
                    int(message.sensitive), encoded,
                    encoded_meta,
                ),
            )
            if pending_blobs:
                store_blobs(self.conn, pending_blobs)
            text = message.get_text()
            if text:
                self._fts_insert(self.conn, conversation_id, message.id, text)
            self.conn.execute(
                "UPDATE conversations SET message_count="
                "(SELECT COUNT(*) FROM messages WHERE conversation_id=?),"
                "updated_at=MAX(updated_at, ?), modified_at=? WHERE id=?",
                (conversation_id, created, utc_stamp(), conversation_id),
            )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def update_message_content(
        self, conversation_id: str, message_id: str, content: list
    ) -> None:
        """Replace a message's content (an edit or a redaction); re-index FTS5.

        The message is marked ``metadata.content_edited_at`` so a re-import
        keeps this content over the source's (C21: a redaction is never
        undone by the next backup).
        """
        existing = self.execute_sql(
            "SELECT id, metadata FROM messages WHERE conversation_id=? AND id=?",
            (conversation_id, message_id),
        )
        if not existing:
            raise ValueError(
                f"Message not found: {message_id} in conversation {conversation_id}"
            )
        try:
            from llm_memex.blobs import store_blobs

            stamp = utc_stamp()
            meta = json.loads(existing[0]["metadata"] or "{}")
            meta[EDITED_KEY] = stamp
            pending_blobs: Dict[str, tuple] = {}
            encoded = self._encode_content(content, pending_blobs)
            self.conn.execute(
                "UPDATE messages SET content=?, metadata=? "
                "WHERE conversation_id=? AND id=?",
                (encoded, json.dumps(meta), conversation_id, message_id),
            )
            if pending_blobs:
                store_blobs(self.conn, pending_blobs)
            self.conn.execute(
                "UPDATE conversations SET modified_at=? WHERE id=?",
                (stamp, conversation_id),
            )
            # Re-index FTS: delete old entry, insert new if text content exists
            self._fts_delete(self.conn, conversation_id, message_id)
            text = "\n".join(
                b.get("text", "") for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            if text:
                self._fts_insert(self.conn, conversation_id, message_id, text)
            self._commit()
        except Exception:
            self._rollback()
            raise

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all related data. Returns True if found."""
        try:
            # Clean FTS first (not covered by CASCADE)
            self._fts_delete(self.conn, conversation_id)
            # Notes survive via ON DELETE SET NULL (orphan survival), but their
            # notes_fts shadow rows still carry the now-deleted conversation_id.
            # Capture the surviving note ids before the delete, then re-sync
            # their FTS rows afterward so the shadow column matches the notes
            # table (conversation_id NULL), the same way update_note does.
            orphaned_note_ids = [
                r["id"] for r in self.conn.execute(
                    "SELECT id FROM notes WHERE conversation_id=?",
                    (conversation_id,),
                ).fetchall()
            ]
            # CASCADE handles messages, tags, enrichments, provenance
            cursor = self.conn.execute(
                "DELETE FROM conversations WHERE id=?",
                (conversation_id,),
            )
            if cursor.rowcount:
                # Contract C16: a hard delete leaves a tombstone, and a later
                # import does not bring the conversation back (C21) unless
                # it is run with --force.
                self._tombstone("conversation", conversation_id)
            if orphaned_note_ids and self._notes_have("modified_at"):
                # Their target is gone (C16: the note record changed).
                stamp = utc_stamp()
                self.conn.executemany(
                    "UPDATE notes SET modified_at=? WHERE id=?",
                    [(stamp, nid) for nid in orphaned_note_ids],
                )
            for note_id in orphaned_note_ids:
                row = self.conn.execute(
                    "SELECT conversation_id, message_id, text FROM notes "
                    "WHERE id=?",
                    (note_id,),
                ).fetchone()
                self.conn.execute(
                    "DELETE FROM notes_fts WHERE note_id=?", (note_id,)
                )
                if row is not None:
                    self.conn.execute(
                        "INSERT INTO notes_fts "
                        "(note_id, conversation_id, message_id, text) "
                        "VALUES (?, ?, ?, ?)",
                        (note_id, row["conversation_id"], row["message_id"],
                         row["text"]),
                    )
            self._commit()
            return cursor.rowcount > 0
        except Exception:
            self._rollback()
            raise

    # ── Tombstones and changes (contract C16) ────────────────────

    def _tombstone(self, kind: str, record_id: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO tombstones (uri, kind, deleted_at) VALUES (?,?,?)",
            (record_uri(kind, record_id), kind, utc_stamp()),
        )

    def is_tombstoned(self, conv_id: str) -> bool:
        """True when *conv_id* was hard-deleted (and not imported since with --force)."""
        try:
            return self.conn.execute(
                "SELECT 1 FROM tombstones WHERE uri=?",
                (record_uri("conversation", conv_id),),
            ).fetchone() is not None
        except sqlite3.OperationalError:  # read-only DB without the table
            return False

    def clear_tombstone(self, conv_id: str) -> None:
        """Forget that *conv_id* was deleted (an explicit re-import, --force)."""
        self.conn.execute(
            "DELETE FROM tombstones WHERE uri=?", (record_uri("conversation", conv_id),)
        )
        self._commit()

    def list_changes(self, since: Optional[str] = None, limit: int = 500,
                     cursor: Optional[str] = None) -> Dict[str, Any]:
        """Records changed and records hard-deleted since a time (C16).

        *since* is an inclusive ISO 8601 time (``Z`` or an offset; a naive
        time is taken as UTC). Upserts are conversations and notes
        (marginalia) by their ``modified_at``, the time this database last
        changed the row (rows not changed since before that column existed
        have none and are listed only without *since*); tombstones come
        from the ``tombstones`` table. Results are ordered by (time, uri)
        and paged with an opaque *cursor*.

        Raises :class:`ChangesUnavailable` on a database without the change
        cursors (a read-only open of a database no writable connection of
        this version has opened yet).
        """
        if "modified_at" not in self._columns("conversations") or \
                "modified_at" not in self._columns("notes") or \
                self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                  "AND name='tombstones'").fetchone() is None:
            raise ChangesUnavailable(
                "this database has no change cursor yet (conversations.modified_at, "
                "notes.modified_at and tombstones): any writable open, such as the "
                "next import, adds it, and `llm-memex migrate` backfills it; until "
                "then, use full discovery"
            )
        limit = max(1, min(int(limit), 5000))
        floor = _c17_from_iso(since) if since else ""
        after = ("", "")
        if cursor:
            try:
                t, u = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
                after = (str(t), str(u))
            except Exception as e:
                raise ValueError("invalid cursor") from e
        # The ids are escaped as record_uri escapes them (% and #).
        escaped = "REPLACE(REPLACE(id, '%', '%25'), '#', '%23')"
        rows = self.conn.execute(
            "SELECT t, uri, kind, archived_at, tomb FROM ("
            "  SELECT COALESCE(modified_at, '') AS t,"
            f"    'llm-memex://conversation/' || {escaped} AS uri,"
            "    'conversation' AS kind, archived_at, 0 AS tomb FROM conversations"
            "  WHERE COALESCE(modified_at, '') >= ?"
            "  UNION ALL"
            "  SELECT COALESCE(modified_at, ''),"
            f"    'llm-memex://marginalia/' || {escaped},"
            "    'marginalia', archived_at, 0 FROM notes"
            "  WHERE COALESCE(modified_at, '') >= ?"
            "  UNION ALL"
            "  SELECT deleted_at, uri, kind, NULL, 1 FROM tombstones"
            "  WHERE deleted_at >= ?"
            ") WHERE (t, uri) > (?, ?) ORDER BY t, uri LIMIT ?",
            (floor, floor, floor, after[0], after[1], limit + 1),
        ).fetchall()
        has_more = len(rows) > limit
        rows = rows[:limit]
        upserts, tombstones = [], []
        for r in rows:
            if r["tomb"]:
                tombstones.append({"uri": r["uri"], "kind": r["kind"],
                                   "deleted_at": r["t"]})
            else:
                upserts.append({"uri": r["uri"], "kind": r["kind"],
                                "updated_at": r["t"] or None,
                                "archived_at": r["archived_at"]})
        next_cursor = None
        if has_more and rows:
            last = rows[-1]
            next_cursor = base64.urlsafe_b64encode(
                json.dumps([last["t"], last["uri"]]).encode()).decode()
        return {"upserts": upserts, "tombstones": tombstones,
                "next_cursor": next_cursor, "has_more": has_more}

    # ── Enrichments ──────────────────────────────────────────────

    def save_enrichment(
        self,
        conversation_id: str,
        type: str,
        value: str,
        source: str,
        confidence: float | None = None,
    ) -> None:
        self.save_enrichments(conversation_id, [
            {"type": type, "value": value, "source": source, "confidence": confidence},
        ])

    def save_enrichments(
        self, conversation_id: str, enrichments: List[Dict[str, Any]]
    ) -> None:
        now = _fmt_dt(_utcnow())
        try:
            for e in enrichments:
                self.conn.execute(
                    "INSERT OR REPLACE INTO enrichments "
                    "(conversation_id,type,value,source,confidence,created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        conversation_id,
                        e["type"],
                        e["value"],
                        e["source"],
                        e.get("confidence"),
                        now,
                    ),
                )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def get_enrichments(self, conversation_id: str) -> List[Dict[str, Any]]:
        return self.execute_sql(
            "SELECT type,value,source,confidence,created_at "
            "FROM enrichments WHERE conversation_id=? "
            "ORDER BY type,value",
            (conversation_id,),
        )

    def query_enrichments(
        self,
        type: str | None = None,
        value: str | None = None,
        source: str | None = None,
        conversation_id: str | None = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        conds: List[str] = []
        params: List[Any] = []
        if type:
            conds.append("e.type=?")
            params.append(type)
        if value:
            conds.append("e.value LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(value)}%")
        if source:
            conds.append("e.source=?")
            params.append(source)
        if conversation_id:
            conds.append("e.conversation_id=?")
            params.append(conversation_id)
        where = " AND ".join(conds) if conds else "1=1"
        params.append(limit)
        return self.execute_sql(
            f"SELECT e.conversation_id,e.type,e.value,e.source,"
            f"e.confidence,e.created_at,"
            f"c.title as conversation_title "
            f"FROM enrichments e "
            f"INNER JOIN conversations c ON e.conversation_id=c.id "
            f"WHERE {where} "
            f"ORDER BY e.created_at DESC LIMIT ?",
            tuple(params),
        )

    def delete_enrichment(
        self, conversation_id: str, type: str, value: str
    ) -> bool:
        try:
            cursor = self.conn.execute(
                "DELETE FROM enrichments "
                "WHERE conversation_id=? AND type=? AND value=?",
                (conversation_id, type, value),
            )
            self._commit()
            return cursor.rowcount > 0
        except Exception:
            self._rollback()
            raise

    # ── Notes (marginalia) ──────────────────────────────────────

    def add_note(
        self,
        *,
        conversation_id: str,
        text: str,
        message_id: Optional[str] = None,
        note_id: Optional[str] = None,
        kind: str = "freeform",
        anchor_start: Optional[int] = None,
        anchor_end: Optional[int] = None,
        anchor_hash: Optional[str] = None,
        parent_note_id: Optional[str] = None,
    ) -> str:
        """Add a free-form text note to a conversation or message.

        If message_id is provided, creates a message-level note
        (target_kind='message'). Otherwise creates a conversation-level note
        (target_kind='conversation'). Returns the note id.

        Marginalia v2 (schema v5):
            kind: note classifier, e.g. 'freeform', 'highlight', 'question',
                'contradiction', 'synthesis', 'todo'. Applications define
                their own vocabulary.
            anchor_start, anchor_end: character offsets pinning the note
                to a range within the target message's text content.
            anchor_hash: SHA-256 of the anchored substring. If the source
                content changes, the hash mismatch lets validators detect
                the note has drifted off its anchor.
            parent_note_id: if given, threads this note as a reply to
                another note. Deleting the parent cascades to the reply.
        """
        import uuid as _uuid
        if note_id is None:
            note_id = str(_uuid.uuid4())
        target_kind = "message" if message_id else "conversation"
        # A message-level note must anchor to a real message in this
        # conversation; otherwise the note points at nothing.
        if message_id is not None:
            exists = self.conn.execute(
                "SELECT 1 FROM messages WHERE conversation_id = ? AND id = ?",
                (conversation_id, message_id),
            ).fetchone()
            if exists is None:
                raise ValueError(
                    f"message_id {message_id!r} not found in conversation "
                    f"{conversation_id!r}; cannot anchor a note to it"
                )
        now = _fmt_dt(_utcnow())
        columns = ["id", "target_kind", "conversation_id", "message_id", "text",
                   "created_at", "updated_at", "kind", "anchor_start",
                   "anchor_end", "anchor_hash", "parent_note_id"]
        values = [note_id, target_kind, conversation_id, message_id, text,
                  now, now, kind, anchor_start, anchor_end, anchor_hash,
                  parent_note_id]
        if self._notes_have("modified_at"):
            columns.append("modified_at")
            values.append(utc_stamp())
        try:
            self.conn.execute(
                f"INSERT INTO notes ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' * len(values))})",
                values,
            )
            self.conn.execute(
                "INSERT INTO notes_fts "
                "(note_id, conversation_id, message_id, text) "
                "VALUES (?, ?, ?, ?)",
                (note_id, conversation_id, message_id, text),
            )
            self._commit()
        except Exception:
            self._rollback()
            raise
        return note_id

    def update_note(self, note_id: str, text: str) -> bool:
        """Replace a note's text. Returns False when the note does not exist.

        One implementation: :func:`llm_memex.marginalia.update` (the text,
        ``updated_at``, ``modified_at`` and the full-text entry change in
        one transaction).
        """
        from llm_memex import marginalia
        return marginalia.update(self, note_id, body=text)

    def delete_note(self, note_id: str) -> bool:
        """Delete a note for good. Returns False when it does not exist.

        One implementation: :func:`llm_memex.marginalia.hard_delete`. Its
        replies go too (the database would cascade to them anyway), each
        with its full-text entry and its own tombstone, in one transaction.
        """
        from llm_memex import marginalia
        if not self.conn.execute("SELECT 1 FROM notes WHERE id = ?",
                                 (note_id,)).fetchone():
            return False
        marginalia.hard_delete(self, note_id, with_replies=True)
        return True

    def get_notes(
        self,
        *,
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
        target_kind: Optional[str] = None,
        include_archived: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query notes filtered by conversation, message, or target kind.

        With no filters, returns all notes in the database, ordered by
        created_at ascending. Each row has ``archived_at`` (NULL when the
        database predates the column). ``include_archived=False`` leaves
        archived notes out, as exports do unless asked otherwise.
        """
        conds = []
        params: List[Any] = []
        if conversation_id is not None:
            conds.append("conversation_id = ?")
            params.append(conversation_id)
        if message_id is not None:
            conds.append("message_id = ?")
            params.append(message_id)
        if target_kind is not None:
            conds.append("target_kind = ?")
            params.append(target_kind)
        has_archived = self._notes_have("archived_at")
        if not include_archived and has_archived:
            conds.append("archived_at IS NULL")
        archived = "archived_at" if has_archived else "NULL AS archived_at"
        where = " AND ".join(conds) if conds else "1=1"
        rows = self.conn.execute(
            f"SELECT id, target_kind, conversation_id, message_id, text, "
            f"created_at, updated_at, {archived} FROM notes WHERE {where} "
            f"ORDER BY created_at ASC, rowid ASC",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def _notes_have(self, column: str) -> bool:
        """True when the notes table has *column* (a writable open adds the
        additive ones; a read-only open of an older database may lack them)."""
        return column in self._columns("notes")

    def search_notes(
        self, query: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """FTS5 search across note text. Returns note dicts in match order."""
        sanitized = _sanitize_fts_query(query)
        if not sanitized:
            return []
        fts_rows = self.conn.execute(
            "SELECT note_id FROM notes_fts WHERE notes_fts MATCH ? LIMIT ?",
            (sanitized, limit),
        ).fetchall()
        ids = [r["note_id"] for r in fts_rows]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT id, target_kind, conversation_id, message_id, text, "
            f"created_at, updated_at FROM notes WHERE id IN ({placeholders})",
            tuple(ids),
        ).fetchall()
        # Preserve FTS match order
        by_id = {r["id"]: dict(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    # ── Provenance ──────────────────────────────────────────────

    def save_provenance(
        self,
        conversation_id: str,
        source_type: str,
        imported_at: str | None = None,
        source_file: str | None = None,
        source_id: str | None = None,
        source_hash: str | None = None,
        importer_version: str | None = None,
        source_format: str | None = None,
        source_fingerprint: str | None = None,
    ) -> None:
        now = imported_at or _fmt_dt(_utcnow())
        try:
            self.conn.execute(
                "INSERT OR REPLACE INTO provenance "
                "(conversation_id,source_type,source_file,source_id,"
                "source_hash,imported_at,importer_version,source_format,"
                "source_fingerprint) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    conversation_id, source_type, source_file,
                    source_id, source_hash, now, importer_version,
                    source_format, source_fingerprint,
                ),
            )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def get_provenance(self, conversation_id: str) -> List[Dict[str, Any]]:
        return self.execute_sql(
            "SELECT source_type,source_file,source_id,source_hash,"
            "imported_at,importer_version,source_format "
            "FROM provenance WHERE conversation_id=?",
            (conversation_id,),
        )

    # ── Statistics ──────────────────────────────────────────────

    def get_statistics(self):
        tc = self.execute_sql(
            "SELECT COUNT(*) as n FROM conversations"
        )[0]["n"]
        tm = self.execute_sql(
            "SELECT COUNT(*) as n FROM messages"
        )[0]["n"]
        sources = {
            r["source"]: r["n"]
            for r in self.execute_sql(
                "SELECT source,COUNT(*) as n FROM conversations "
                "WHERE source IS NOT NULL GROUP BY source"
            )
        }
        models = {
            r["model"]: r["n"]
            for r in self.execute_sql(
                "SELECT model,COUNT(*) as n FROM conversations "
                "WHERE model IS NOT NULL GROUP BY model"
            )
        }
        tags = {
            r["tag"]: r["n"]
            for r in self.execute_sql(
                "SELECT tag,COUNT(*) as n FROM tags GROUP BY tag"
            )
        }
        enrichment_types = {
            r["type"]: r["n"]
            for r in self.execute_sql(
                "SELECT type,COUNT(*) as n FROM enrichments GROUP BY type"
            )
        }
        provenance_tracked = self.execute_sql(
            "SELECT COUNT(DISTINCT conversation_id) as n FROM provenance"
        )[0]["n"]
        return {
            "total_conversations": tc,
            "total_messages": tm,
            "sources": sources,
            "models": models,
            "tags": tags,
            "enrichment_types": enrichment_types,
            "provenance_tracked": provenance_tracked,
        }

    def list_paths(self, conversation_id):
        conv = self.load_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Conversation not found: {conversation_id}")
        result = []
        for i, path in enumerate(conv.get_all_paths()):
            first = path[0] if path else None
            last = path[-1] if path else None
            result.append({
                "index": i,
                "message_count": len(path),
                "first_message": {
                    "id": first.id,
                    "role": first.role,
                    "preview": first.get_text()[:100],
                } if first else None,
                "last_message": {
                    "id": last.id,
                    "role": last.role,
                    "preview": last.get_text()[:100],
                } if last else None,
                "leaf_id": last.id if last else None,
            })
        return result

    def get_path_messages(
        self,
        conversation_id,
        path_index=None,
        leaf_message_id=None,
        offset=0,
        limit=None,
    ):
        conv = self.load_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Conversation not found: {conversation_id}")
        if leaf_message_id:
            path = conv.get_path(leaf_message_id)
            if path is None:
                raise ValueError(f"Message not found: {leaf_message_id}")
        elif path_index is not None:
            all_paths = conv.get_all_paths()
            if path_index < 0 or path_index >= len(all_paths):
                raise ValueError(f"Path index out of range: {path_index}")
            path = all_paths[path_index]
        else:
            all_paths = conv.get_all_paths()
            path = all_paths[0] if all_paths else []
        if offset:
            path = path[offset:]
        if limit is not None:
            path = path[:limit]
        return [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "parent_id": m.parent_id,
                "model": m.model,
                "created_at": _fmt_dt(m.created_at),
                "sensitive": m.sensitive,
                "metadata": m.metadata,
            }
            for m in path
        ]

    # (edges methods removed in schema v7; see _migrate_to_v7 docstring.
    # Cross-record graph persistence belongs to the memex federation
    # layer, not to individual archives.)
