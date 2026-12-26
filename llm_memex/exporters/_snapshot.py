"""Publication snapshot helpers shared by the HTML and longecho exporters.

A published bundle (HTML viewer, longecho folder) is built from a fresh
SQLite database that holds only what an explicit allowlist names (contract
C20, the publication profile): the tables and columns in
``PUBLICATION_SCHEMA``, filled from one read transaction on the live
database. Nothing is copied and then deleted, so a table, a column or a
metadata key the exporter does not know about never travels, and no deleted
row can linger in a free page. These helpers build that database, gzip it,
and copy only the media it references.
"""
import contextlib
import gzip
import json
import os
import re
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List
from urllib.parse import unquote, urlsplit

# gzip level 6 is the sweet spot: near-maximum ratio with modest CPU cost.
# On text-heavy llm-memex DBs, this yields ~65% transfer reduction.
_DB_GZIP_LEVEL = 6

# The shape of every published database: the v8 tables a reader needs,
# without full-text indexes (sql.js has no FTS5), tombstones, import
# fingerprints, user-override columns or anything added later. Opening one
# with ``Database(..., readonly=True)`` needs no migration.
PUBLICATION_SCHEMA_VERSION = 8
PUBLICATION_SCHEMA = """\
CREATE TABLE conversations (
    id TEXT PRIMARY KEY, title TEXT, source TEXT, model TEXT, summary TEXT,
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
    starred_at DATETIME, pinned_at DATETIME, archived_at DATETIME,
    parent_conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    sensitive BOOLEAN NOT NULL DEFAULT 0,
    metadata JSON NOT NULL DEFAULT '{}'
);
CREATE TABLE messages (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    id TEXT NOT NULL, role TEXT NOT NULL, parent_id TEXT, model TEXT,
    created_at DATETIME, sensitive BOOLEAN NOT NULL DEFAULT 0,
    content JSON NOT NULL, metadata JSON NOT NULL DEFAULT '{}',
    PRIMARY KEY (conversation_id, id)
);
CREATE TABLE tags (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    tag TEXT NOT NULL, PRIMARY KEY (conversation_id, tag)
);
CREATE TABLE schema_version (
    version INTEGER NOT NULL
);
CREATE TABLE enrichments (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    value TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (conversation_id, type, value)
);
CREATE TABLE provenance (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_file TEXT,
    source_id TEXT,
    source_hash TEXT,
    imported_at DATETIME NOT NULL,
    importer_version TEXT,
    source_format TEXT,
    PRIMARY KEY (conversation_id, source_type)
);
CREATE TABLE notes (
    id TEXT PRIMARY KEY,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('message', 'conversation')),
    conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    message_id TEXT,
    text TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    kind TEXT NOT NULL DEFAULT 'freeform',
    anchor_start INTEGER,
    anchor_end INTEGER,
    anchor_hash TEXT,
    parent_note_id TEXT REFERENCES notes(id) ON DELETE CASCADE,
    archived_at DATETIME
);
"""
# Built after the rows are in (faster than maintaining them row by row).
_PUBLICATION_INDEXES = """\
CREATE INDEX idx_conversations_source ON conversations(source);
CREATE INDEX idx_conversations_model ON conversations(model);
CREATE INDEX idx_conversations_created ON conversations(created_at);
CREATE INDEX idx_conversations_updated ON conversations(updated_at);
CREATE INDEX idx_conversations_parent ON conversations(parent_conversation_id) WHERE parent_conversation_id IS NOT NULL;
CREATE INDEX idx_messages_parent ON messages(conversation_id, parent_id);
CREATE INDEX idx_tags_tag ON tags(tag);
CREATE INDEX idx_enrichments_type ON enrichments(type);
CREATE INDEX idx_notes_target ON notes(conversation_id, message_id);
CREATE INDEX idx_notes_parent ON notes(parent_note_id) WHERE parent_note_id IS NOT NULL;
"""

# Metadata keys a published copy keeps. Every other key is left out unless
# the exporter is asked for host paths: cwd, git_branch, workspace and
# workspace_uris, project_id, source_files, the importers' raw fields
# (tool_use_result, raw_*), request ids, and whatever an importer adds later.
PUBLIC_CONVERSATION_METADATA = frozenset({
    "importer_mode", "transcript_variant", "client", "client_version",
    "originator", "session_id", "grouping", "subagent_kind", "agent_id",
    "agent_name", "agent_nickname", "agent_role", "parent_thread_id",
    "parent_conversation_id", "nesting_depth", "summary_step_count",
    "session_version",
})
PUBLIC_MESSAGE_METADATA = frozenset({
    "usage", "stop_reason", "is_meta", "phase", "status", "origin",
    "token_counts", "canceled", "is_truncated", "agy_type", "step_index",
})
# Keys dropped even when host paths are kept: note text the arkiv importer
# once left in metadata (it must not travel past --no-notes), and import
# provenance, which holds the source file's path.
_ALWAYS_DROPPED_KEYS = ("_arkiv_notes", "_arkiv_conversation_notes", "_provenance")

_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class SnapshotReport:
    """What a published snapshot left out, as counts (never content)."""

    # Conversations removed because they, or a conversation they descend
    # from, are marked sensitive (and were not already removed as archived).
    sensitive_conversations: int = 0
    # Messages marked sensitive inside kept conversations whose content and
    # metadata were withheld.
    sensitive_messages: int = 0
    # Notes (and replies to them) on those messages, removed.
    sensitive_message_notes: int = 0
    # Conversations spawned by a conversation that holds a sensitive message
    # (subagent threads, and their own subagents), removed: nothing records
    # which message spawned them, and they may carry its content.
    sensitive_subagent_conversations: int = 0


def _columns(conn: sqlite3.Connection, schema: str, table: str) -> List[str]:
    return [row[1] for row in conn.execute(f'PRAGMA "{schema}".table_info("{table}")')]


def _select_list(source_columns: Iterable[str], wanted: Iterable[str],
                 overrides: Dict[str, str]) -> str:
    """``src.<col>`` for each wanted column the source has, else NULL; an
    override expression replaces a column outright."""
    have = set(source_columns)
    parts = []
    for col in wanted:
        if col in overrides:
            parts.append(overrides[col])
        elif col in have:
            parts.append(f"s.{col}")
        else:
            parts.append("NULL")
    return ", ".join(parts)


def _json_object_sql(expr: str) -> str:
    """SQL true when *expr* holds a JSON object."""
    return f"(json_valid({expr}) AND json_type({expr}) = 'object')"


def _kept_keys_sql(expr: str, keys: frozenset) -> str:
    """SQL for the JSON object *expr* with only *keys* (in document order);
    ``'{}'`` for anything that is not a JSON object."""
    assert all(_KEY.match(k) for k in keys)
    names = ", ".join(f"'{k}'" for k in sorted(keys))
    value = (
        "CASE j.type WHEN 'object' THEN json(j.value) WHEN 'array' THEN json(j.value) "
        "WHEN 'true' THEN json('true') WHEN 'false' THEN json('false') "
        "WHEN 'null' THEN json('null') ELSE j.value END"
    )
    return (
        f"CASE WHEN {_json_object_sql(expr)} THEN (SELECT COALESCE("
        f"json_group_object(j.key, {value}), '{{}}') FROM json_each({expr}) AS j "
        f"WHERE j.key IN ({names})) ELSE '{{}}' END"
    )


def _without_dropped_keys_sql(expr: str) -> str:
    paths = ", ".join(f"'$.\"{k}\"'" for k in _ALWAYS_DROPPED_KEYS)
    return f"CASE WHEN {_json_object_sql(expr)} THEN json_remove({expr}, {paths}) ELSE {expr} END"


def _metadata_sql(expr: str, keys: frozenset, include_host_paths: bool) -> str:
    if include_host_paths:
        return _without_dropped_keys_sql(expr)
    return _kept_keys_sql(expr, keys)


def _count(conn: sqlite3.Connection, sql: str) -> int:
    return conn.execute(sql).fetchone()[0]


def _hide_with_descendants(conn: sqlite3.Connection, roots_sql: str,
                           has_parent_column: bool) -> int:
    """Add the conversations *roots_sql* selects, and everything descended
    from them, to ``temp.hidden``; return how many were new."""
    before = _count(conn, "SELECT COUNT(*) FROM temp.hidden")
    if has_parent_column:
        conn.execute(
            f"INSERT OR IGNORE INTO temp.hidden WITH RECURSIVE h(id) AS ({roots_sql} "
            "UNION SELECT c.id FROM src.conversations c "
            "JOIN h ON c.parent_conversation_id = h.id) SELECT id FROM h"
        )
    else:  # pre-v3 schema: no subagent links
        conn.execute(f"INSERT OR IGNORE INTO temp.hidden {roots_sql}")
    return _count(conn, "SELECT COUNT(*) FROM temp.hidden") - before


def _drop_orphan_replies(conn: sqlite3.Connection) -> None:
    """Remove from ``temp.kept_notes`` every reply whose parent note is not
    kept, and their replies in turn: a reply often quotes what it answers."""
    conn.execute(
        "WITH RECURSIVE gone(id) AS ("
        "SELECT k.id FROM temp.kept_notes k WHERE k.parent_note_id IS NOT NULL "
        "AND k.parent_note_id NOT IN (SELECT id FROM temp.kept_notes) "
        "UNION SELECT k.id FROM temp.kept_notes k JOIN gone g ON k.parent_note_id = g.id) "
        "DELETE FROM temp.kept_notes WHERE id IN (SELECT id FROM gone)"
    )


def take_snapshot(
    db_path: Path,
    dest_db: Path,
    *,
    include_notes: bool,
    include_archived: bool,
    include_sensitive: bool = False,
    include_host_paths: bool = False,
) -> SnapshotReport:
    """Build the published database ``dest_db`` from the live ``db_path``;
    return what the privacy rules left out, as counts.

    The new database has exactly ``PUBLICATION_SCHEMA``. Rows come from one
    read transaction on the live file (opened ``mode=ro``), so the copy is
    consistent while an import writes, and the user's connection is never
    touched or checkpointed. What is published:

    - Conversations, except archived ones (unless ``include_archived``) and
      sensitive ones (unless ``include_sensitive``), each with every
      conversation descended from it (subagent threads carry the prompts
      and files of the session that spawned them). Unless
      ``include_sensitive``, the conversations spawned by a conversation
      that holds a message marked sensitive go too, with their
      descendants: nothing records which message spawned them.
    - Their messages. A message marked sensitive keeps its place in the tree
      but loses its content and metadata (so no media it refers to is
      copied), unless ``include_sensitive``.
    - Their tags, enrichments (except ``original_content``, the redact
      script's undo copy of the secrets it removed) and provenance without
      ``source_file`` (a host path).
    - Notes, unless ``include_notes`` is false (the table then stays, empty:
      the viewer saves new notes into it). Left out: archived notes (unless
      ``include_archived``), notes whose conversation was deleted or is not
      published, notes on sensitive messages (unless ``include_sensitive``),
      and replies to any note left out.
    - Metadata keys on ``PUBLIC_CONVERSATION_METADATA`` and
      ``PUBLIC_MESSAGE_METADATA`` only. ``include_host_paths`` keeps the
      stored metadata (cwd, workspace URIs, source file lists and any other
      key) and ``provenance.source_file``; the arkiv importer's note side
      channels and ``_provenance`` are dropped either way.

    Nothing else: no full-text tables (sql.js has no FTS5, and they are
    about half a typical database), tombstones, import fingerprints, or any
    table or column not named above. The file uses
    ``journal_mode=DELETE``, so no -wal/-shm sidecar travels with it.
    """
    dest_db = Path(dest_db)
    building = dest_db.with_name(f".{dest_db.name}.building-{os.getpid()}")
    for leftover in (building, Path(f"{building}-journal")):
        leftover.unlink(missing_ok=True)
    source_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    try:
        with contextlib.closing(
            sqlite3.connect(building.resolve().as_uri(), uri=True, isolation_level=None)
        ) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("ATTACH DATABASE ? AS src", (source_uri,))
            conn.executescript(PUBLICATION_SCHEMA)
            conn.execute("BEGIN")
            report = _project(
                conn, include_notes=include_notes, include_archived=include_archived,
                include_sensitive=include_sensitive, include_host_paths=include_host_paths,
            )
            conn.execute("COMMIT")
            conn.execute("DETACH DATABASE src")
            conn.executescript(_PUBLICATION_INDEXES)
            conn.execute("ANALYZE")
        os.replace(building, dest_db)
    except BaseException:
        building.unlink(missing_ok=True)
        raise
    return report


def _project(
    conn: sqlite3.Connection,
    *,
    include_notes: bool,
    include_archived: bool,
    include_sensitive: bool,
    include_host_paths: bool,
) -> SnapshotReport:
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM src.sqlite_master WHERE type = 'table'")}
    conv_cols = _columns(conn, "src", "conversations")
    msg_cols = _columns(conn, "src", "messages")
    has_parent = "parent_conversation_id" in conv_cols
    has_sensitive_conv = "sensitive" in conv_cols
    has_sensitive_msg = "sensitive" in msg_cols

    conn.execute("CREATE TEMP TABLE hidden(id TEXT PRIMARY KEY)")
    if not include_archived:
        _hide_with_descendants(
            conn, "SELECT id FROM src.conversations WHERE archived_at IS NOT NULL", has_parent)
    sensitive_conversations = sensitive_subagents = 0
    if not include_sensitive and has_sensitive_conv:
        sensitive_conversations = _hide_with_descendants(
            conn, "SELECT id FROM src.conversations WHERE sensitive != 0", has_parent)
    if not include_sensitive and has_sensitive_msg and has_parent:
        sensitive_subagents = _hide_with_descendants(
            conn,
            "SELECT c.id FROM src.conversations c WHERE c.parent_conversation_id IN "
            "(SELECT DISTINCT conversation_id FROM src.messages WHERE sensitive != 0)",
            has_parent,
        )
    conn.execute(
        "CREATE TEMP TABLE kept AS SELECT id FROM src.conversations "
        "WHERE id NOT IN (SELECT id FROM temp.hidden)"
    )
    conn.execute("CREATE UNIQUE INDEX temp.kept_id ON kept(id)")
    in_kept = "s.conversation_id IN (SELECT id FROM temp.kept)"

    conn.execute(
        "INSERT INTO conversations (id, title, source, model, summary, message_count, "
        "created_at, updated_at, starred_at, pinned_at, archived_at, "
        "parent_conversation_id, sensitive, metadata) SELECT "
        + _select_list(conv_cols, (
            "id", "title", "source", "model", "summary", "message_count", "created_at",
            "updated_at", "starred_at", "pinned_at", "archived_at",
            "parent_conversation_id", "sensitive", "metadata"), {
            "message_count": "COALESCE(s.message_count, 0)",
            "sensitive": "COALESCE(s.sensitive, 0)" if has_sensitive_conv else "0",
            "metadata": "COALESCE(" + _metadata_sql(
                "s.metadata", PUBLIC_CONVERSATION_METADATA, include_host_paths) + ", '{}')"
            if "metadata" in conv_cols else "'{}'",
        })
        + " FROM src.conversations s WHERE s.id IN (SELECT id FROM temp.kept)"
    )

    withheld = (
        "s.sensitive != 0" if (has_sensitive_msg and not include_sensitive) else "0"
    )
    msg_meta = (
        "COALESCE(" + _metadata_sql("s.metadata", PUBLIC_MESSAGE_METADATA,
                                    include_host_paths) + ", '{}')"
        if "metadata" in msg_cols else "'{}'"
    )
    conn.execute(
        "INSERT INTO messages (conversation_id, id, role, parent_id, model, created_at, "
        "sensitive, content, metadata) SELECT "
        + _select_list(msg_cols, (
            "conversation_id", "id", "role", "parent_id", "model", "created_at",
            "sensitive", "content", "metadata"), {
            "sensitive": "COALESCE(s.sensitive, 0)" if has_sensitive_msg else "0",
            "content": f"CASE WHEN {withheld} THEN '[]' ELSE s.content END",
            "metadata": f"CASE WHEN {withheld} THEN '{{}}' ELSE {msg_meta} END",
        })
        + f" FROM src.messages s WHERE {in_kept}"
    )
    sensitive_messages = (
        _count(conn, "SELECT COUNT(*) FROM messages WHERE sensitive != 0")
        if has_sensitive_msg and not include_sensitive else 0
    )

    if "content_blobs" in tables:
        from llm_memex.blobs import (
            BLOB_KEY,
            collect_blob_refs,
            hydrate_blocks,
            hydrate_metadata,
            load_blobs,
        )

        pattern = f'%"{BLOB_KEY}"%'
        last_rowid = 0
        while True:
            ref_rows = conn.execute(
                "SELECT rowid, content, metadata FROM messages "
                "WHERE rowid > ? AND (content LIKE ? OR metadata LIKE ?) "
                "ORDER BY rowid LIMIT 200",
                (last_rowid, pattern, pattern),
            ).fetchall()
            if not ref_rows:
                break
            parsed = []
            all_refs = set()
            for rowid, raw_content, raw_meta in ref_rows:
                last_rowid = rowid
                blocks = None
                meta = None
                if isinstance(raw_content, str) and BLOB_KEY in raw_content:
                    try:
                        blocks = json.loads(raw_content)
                    except (ValueError, TypeError):
                        blocks = None
                    if blocks is not None:
                        all_refs.update(collect_blob_refs(blocks))
                if isinstance(raw_meta, str) and BLOB_KEY in raw_meta:
                    try:
                        meta = json.loads(raw_meta)
                    except (ValueError, TypeError):
                        meta = None
                    if meta is not None:
                        all_refs.update(collect_blob_refs(meta))
                if blocks is not None or meta is not None:
                    parsed.append((rowid, raw_content, blocks, raw_meta, meta))
            if all_refs:
                blob_map = load_blobs(conn, all_refs, table="src.content_blobs")
                if blob_map:
                    conn.executemany(
                        "UPDATE messages SET content = ?, metadata = ? WHERE rowid = ?",
                        [
                            (
                                json.dumps(hydrate_blocks(blocks, blob_map))
                                if blocks is not None else raw_content,
                                json.dumps(hydrate_metadata(meta, blob_map))
                                if meta is not None else raw_meta,
                                rowid,
                            )
                            for rowid, raw_content, blocks, raw_meta, meta in parsed
                        ],
                    )

    if "tags" in tables:
        conn.execute(f"INSERT INTO tags (conversation_id, tag) "
                     f"SELECT s.conversation_id, s.tag FROM src.tags s WHERE {in_kept}")
    if "enrichments" in tables:
        cols = _columns(conn, "src", "enrichments")
        conn.execute(
            "INSERT INTO enrichments (conversation_id, type, value, source, confidence, "
            "created_at) SELECT " + _select_list(cols, (
                "conversation_id", "type", "value", "source", "confidence", "created_at"),
                {}) + f" FROM src.enrichments s WHERE {in_kept} "
            "AND s.type != 'original_content'"
        )
    if "provenance" in tables:
        cols = _columns(conn, "src", "provenance")
        conn.execute(
            "INSERT INTO provenance (conversation_id, source_type, source_file, source_id, "
            "source_hash, imported_at, importer_version, source_format) SELECT "
            + _select_list(cols, (
                "conversation_id", "source_type", "source_file", "source_id",
                "source_hash", "imported_at", "importer_version", "source_format"),
                {} if include_host_paths else {"source_file": "NULL"})
            + f" FROM src.provenance s WHERE {in_kept}"
        )

    sensitive_message_notes = 0
    if include_notes and "notes" in tables:
        note_cols = _columns(conn, "src", "notes")
        archived_ok = include_archived or "archived_at" not in note_cols
        conn.execute(
            "CREATE TEMP TABLE kept_notes AS SELECT s.id, s.conversation_id, s.message_id, "
            + ("s.parent_note_id" if "parent_note_id" in note_cols else "NULL")
            + " AS parent_note_id FROM src.notes s WHERE s.conversation_id IS NOT NULL "
            f"AND {in_kept}" + ("" if archived_ok else " AND s.archived_at IS NULL")
        )
        _drop_orphan_replies(conn)
        if not include_sensitive and has_sensitive_msg:
            before = _count(conn, "SELECT COUNT(*) FROM temp.kept_notes")
            conn.execute(
                "DELETE FROM temp.kept_notes WHERE message_id IS NOT NULL AND EXISTS ("
                "SELECT 1 FROM src.messages m WHERE m.conversation_id = kept_notes.conversation_id "
                "AND m.id = kept_notes.message_id AND m.sensitive != 0)"
            )
            _drop_orphan_replies(conn)
            sensitive_message_notes = before - _count(conn, "SELECT COUNT(*) FROM temp.kept_notes")
        wanted = ("id", "target_kind", "conversation_id", "message_id", "text", "created_at",
                  "updated_at", "kind", "anchor_start", "anchor_end", "anchor_hash",
                  "parent_note_id", "archived_at")
        conn.execute(
            f"INSERT INTO notes ({', '.join(wanted)}) SELECT "
            + _select_list(note_cols, wanted, {
                "kind": "COALESCE(s.kind, 'freeform')" if "kind" in note_cols else "'freeform'",
            })
            + " FROM src.notes s WHERE s.id IN (SELECT id FROM temp.kept_notes)"
        )

    conn.execute("INSERT INTO schema_version (version) VALUES (?)",
                 (PUBLICATION_SCHEMA_VERSION,))
    return SnapshotReport(
        sensitive_conversations=sensitive_conversations,
        sensitive_messages=sensitive_messages,
        sensitive_message_notes=sensitive_message_notes,
        sensitive_subagent_conversations=sensitive_subagents,
    )


def publication_schema(db_path: Path) -> str:
    """The DDL of a published database's tables, for the viewer's librarian."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
            "AND name != 'schema_version' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return "\n\n".join(r[0] for r in rows)


def gzip_file(
    src: Path, dst: Path, level: int = _DB_GZIP_LEVEL, *, keep_source: bool = False
) -> None:
    """Stream src → gzip → dst, then delete src unless ``keep_source``.

    Chunked to avoid loading the whole DB into memory for big archives.
    """
    with open(src, "rb") as fin, gzip.open(
        str(dst), "wb", compresslevel=level
    ) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    if not keep_source:
        src.unlink()


def media_urls(value) -> Iterator[str]:
    """Walk structured content, including media nested in tool results."""
    if isinstance(value, dict):
        if value.get("type") == "media" and isinstance(value.get("url"), str):
            yield value["url"]
        for child in value.values():
            yield from media_urls(child)
    elif isinstance(value, list):
        for child in value:
            yield from media_urls(child)


def _retained_asset(url: str, root: Path) -> tuple[Path, Path] | None:
    """(source file, path under assets/) for a media URL, or None if it does
    not name a real file inside ``root``. URLs come from imported content, so
    a malformed one is skipped like a missing file, never fatal to the export.
    """
    try:
        parsed = urlsplit(url)
        relative = Path(unquote(parsed.path))
        if parsed.scheme or parsed.netloc or relative.is_absolute():
            return None
        if not relative.parts or relative.parts[0] != "assets" or ".." in relative.parts:
            return None
        relative = Path(*relative.parts[1:])
        src = (root / relative).resolve()
        if not src.is_relative_to(root) or not src.is_file():
            return None
    except (ValueError, OSError):
        return None
    return src, relative


def copy_retained_assets(db_path: Path, source: Path, destination: Path) -> None:
    """Copy only media referenced by the sanitized snapshot, within assets/."""
    if destination.exists():
        shutil.rmtree(destination)
    root = source.resolve()
    seen: set[str] = set()
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        for (content,) in conn.execute("SELECT content FROM messages"):
            for url in media_urls(json.loads(content)):
                if url in seen:
                    continue
                seen.add(url)
                asset = _retained_asset(url, root)
                if asset is None:
                    continue
                src, relative = asset
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)


def check_destination(db_path: Path, out_dir: Path) -> None:
    """Refuse an output directory that would overwrite the source archive.

    Raises ``ValueError`` when ``out_dir`` is the source database's directory,
    an ancestor of it, a path inside its ``assets/``, or when its own
    ``assets/`` (e.g. a symlink) resolves into the source ``assets/``, or when
    the source ``assets/`` (e.g. a symlink) resolves to somewhere inside
    ``out_dir``. Called before any file is touched.
    """
    source_dir = Path(db_path).resolve().parent
    # Resolved, so a symlinked source assets/ is judged by where it leads.
    source_assets = (source_dir / "assets").resolve()
    out = Path(out_dir).resolve()
    out_assets = (out / "assets").resolve()
    if (
        source_dir.is_relative_to(out)
        or out.is_relative_to(source_assets)
        or out_assets.is_relative_to(source_assets)
        or source_assets.is_relative_to(out_assets)
        or source_assets.is_relative_to(out)
    ):
        raise ValueError(
            "Export destination must not overwrite the source database or assets"
        )


def report_left_out(report: SnapshotReport, *, stream=None) -> None:
    """Tell the person exporting what privacy rules kept out, as counts."""
    stream = stream if stream is not None else sys.stderr
    if report.sensitive_conversations:
        print(
            f"Left out {report.sensitive_conversations} conversation(s) marked "
            "sensitive (or descended from one); export with --include-sensitive "
            "to publish them.",
            file=stream,
        )
    if report.sensitive_subagent_conversations:
        print(
            f"Left out {report.sensitive_subagent_conversations} conversation(s) "
            "spawned by a conversation that holds a message marked sensitive "
            "(subagent threads); export with --include-sensitive to publish them.",
            file=stream,
        )
    if report.sensitive_messages:
        print(
            f"Withheld the content of {report.sensitive_messages} message(s) "
            "marked sensitive; export with --include-sensitive to publish it.",
            file=stream,
        )
    if report.sensitive_message_notes:
        print(
            f"Left out {report.sensitive_message_notes} note(s) on messages "
            "marked sensitive (replies included).",
            file=stream,
        )


class SensitiveTally:
    """Counts rows marked sensitive in conversations as they stream past."""

    def __init__(self) -> None:
        self.conversations = 0
        self.messages = 0

    def see(self, conv: Any) -> None:
        if getattr(conv, "sensitive", False):
            self.conversations += 1
        self.messages += sum(
            1 for m in getattr(conv, "messages", {}).values()
            if getattr(m, "sensitive", False)
        )

    def watch(self, conversations: Iterable[Any]) -> Iterator[Any]:
        for conv in conversations:
            self.see(conv)
            yield conv

    def report(self, fmt: str, *, stream=None) -> None:
        """Tell the person exporting that an interchange format (arkiv,
        json, markdown) kept rows marked sensitive. These formats are copies
        for the owner, not publications, so nothing is dropped; the count is
        printed so it is never a surprise."""
        stream = stream if stream is not None else sys.stderr
        if self.conversations or self.messages:
            print(
                f"Note: this {fmt} export includes {self.conversations} "
                f"conversation(s) and {self.messages} message(s) marked "
                "sensitive. Do not publish it as is; the html and longecho "
                "exports leave them out.",
                file=stream,
            )


def report_sensitive_kept(conversations: Iterable[Any], fmt: str, *, stream=None) -> None:
    """``SensitiveTally.report`` over a finished list of conversations."""
    tally = SensitiveTally()
    for conv in conversations:
        tally.see(conv)
    tally.report(fmt, stream=stream)
