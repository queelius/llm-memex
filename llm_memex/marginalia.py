"""Notes (marginalia) as records: ``llm-memex://marginalia/<note id>``.

The ``notes`` table predates contract v2. This module adds what the
contract asks of a record kind on top of it, without changing ``db.py``:

- **Soft delete.** ``notes.archived_at`` is added by :func:`ensure_archived_column`,
  a cheap additive step (``ALTER TABLE ... ADD COLUMN``, no table rewrite)
  that the MCP server runs on writable databases when it starts. Every read
  here works on a database that does not have the column yet: a note is then
  simply active. ``archived_at`` is written in the contract C17 form
  (``YYYY-MM-DDTHH:MM:SS.ffffffZ``, UTC); it is a new column, so it holds one
  form from the start.
- **Mutation time.** ``notes.updated_at`` is the change cursor (C16). It is
  bumped on every edit, archive and restore, in the column's existing legacy
  form (local time, ``YYYY-MM-DD HH:MM:SS``, as ``Database.add_note`` writes
  it), so the column never holds two forms.
- **Tombstones.** A hard delete writes ``(uri, kind, deleted_at)`` into a
  ``tombstones`` table, created on first use.

Notes keep their storage shape: one target per note (a conversation, or one
message of it). As a URI, a message target is the conversation URI with a
``#msg=<message id>`` fragment.
"""
from __future__ import annotations

import logging
import sqlite3
import weakref
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from arkiv.kit.uri import build_uri

from llm_memex.db import Database, _fmt_dt

ARCHIVE = "llm-memex"
KIND = "marginalia"

log = logging.getLogger("llm_memex.marginalia")

# Per-Database cache of "notes.archived_at exists". Weak keys, so a closed
# Database is forgotten with its connection.
_HAS_ARCHIVED: "weakref.WeakKeyDictionary[Database, bool]" = weakref.WeakKeyDictionary()

_TOMBSTONES_DDL = (
    "CREATE TABLE IF NOT EXISTS tombstones ("
    "uri TEXT PRIMARY KEY, kind TEXT NOT NULL, deleted_at TEXT NOT NULL)"
)

_BASE_COLUMNS = (
    "id, target_kind, conversation_id, message_id, text, created_at, "
    "updated_at, kind, anchor_start, anchor_end, anchor_hash, parent_note_id"
)


class MarginaliaError(ValueError):
    """A note operation the caller asked for cannot be done (message is safe to show)."""


def utc_now() -> str:
    """Now in the contract C17 form: ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _legacy_now() -> str:
    """Now in the legacy form ``notes.updated_at`` already holds (local time)."""
    return _fmt_dt(datetime.now())


def note_uri(note_id: str) -> str:
    return build_uri(ARCHIVE, KIND, note_id)


def conversation_uri(conversation_id: str, message_id: Optional[str] = None) -> str:
    """A conversation's URI, with ``#msg=<message id>`` for one of its messages."""
    return build_uri(
        ARCHIVE, "conversation", conversation_id,
        f"msg={message_id}" if message_id else None,
    )


def has_archived_column(database: Database) -> bool:
    cached = _HAS_ARCHIVED.get(database)
    if cached:
        return True
    rows = database.execute_sql("SELECT name FROM pragma_table_info('notes')")
    present = any(r["name"] == "archived_at" for r in rows)
    if present:
        _HAS_ARCHIVED[database] = True
    return present


def ensure_archived_column(database: Database, busy_ms: int = 500) -> bool:
    """Add ``notes.archived_at`` if it is missing. Returns whether it exists.

    Cheap and additive (SQLite records the column in the schema; no row is
    rewritten). Skipped on a read-only database. A database another process
    holds locked is left alone for now (a short busy timeout, so a server
    starting during the daily import does not stall), and the next write
    tool that needs the column tries again.
    """
    if has_archived_column(database):
        return True
    if database.readonly or database.conn is None:
        return False
    conn = database.conn
    previous = next(iter(conn.execute("PRAGMA busy_timeout").fetchone().values()))
    conn.execute(f"PRAGMA busy_timeout = {int(busy_ms)}")
    try:
        conn.execute("ALTER TABLE notes ADD COLUMN archived_at DATETIME")
        conn.commit()
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e).lower():
            log.warning("could not add notes.archived_at yet: %s", e)
            return False
    finally:
        conn.execute(f"PRAGMA busy_timeout = {int(previous)}")
    _HAS_ARCHIVED[database] = True
    return True


def _select_columns(database: Database) -> str:
    archived = "archived_at" if has_archived_column(database) else "NULL AS archived_at"
    return f"{_BASE_COLUMNS}, {archived}"


def target_uris(row: Dict[str, Any]) -> List[str]:
    """The note's target as URIs: none when its conversation was deleted."""
    if row.get("conversation_id") is None:
        return []
    message_id = row.get("message_id") if row.get("target_kind") == "message" else None
    return [conversation_uri(row["conversation_id"], message_id)]


def to_record(row: Dict[str, Any], db_name: Optional[str] = None) -> Dict[str, Any]:
    """A notes row as the record ``get_record`` returns for kind ``marginalia``."""
    parent = row.get("parent_note_id")
    record = {
        "uri": note_uri(row["id"]),
        "kind": KIND,
        "id": row["id"],
        "target_uris": target_uris(row),
        "body": row["text"],
        "note_kind": row.get("kind") or "freeform",
        "anchor_start": row.get("anchor_start"),
        "anchor_end": row.get("anchor_end"),
        "anchor_hash": row.get("anchor_hash"),
        "parent_uri": note_uri(parent) if parent else None,
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "archived_at": row.get("archived_at"),
        "orphaned": row.get("conversation_id") is None,
    }
    if db_name is not None:
        record["db"] = db_name
    return record


def get_row(database: Database, note_id: str) -> Optional[Dict[str, Any]]:
    rows = database.execute_sql(
        f"SELECT {_select_columns(database)} FROM notes WHERE id = ?", (note_id,)
    )
    return rows[0] if rows else None


def exists(database: Database, note_id: str) -> bool:
    return bool(database.execute_sql("SELECT 1 FROM notes WHERE id = ?", (note_id,)))


def add(
    database: Database,
    *,
    conversation_id: str,
    body: str,
    message_id: Optional[str] = None,
    note_kind: str = "freeform",
    anchor_start: Optional[int] = None,
    anchor_end: Optional[int] = None,
    parent_note_id: Optional[str] = None,
) -> str:
    """Create a note; returns its id. Raises MarginaliaError for a bad target."""
    if not isinstance(body, str) or not body.strip():
        raise MarginaliaError("body must be non-empty text")
    if not database.execute_sql(
        "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
    ):
        raise MarginaliaError(f"Conversation not found: {conversation_id}")
    if parent_note_id is not None and not exists(database, parent_note_id):
        raise MarginaliaError(f"Parent note not found: {parent_note_id}")
    try:
        return database.add_note(
            conversation_id=conversation_id, message_id=message_id, text=body,
            kind=note_kind or "freeform", anchor_start=anchor_start,
            anchor_end=anchor_end, parent_note_id=parent_note_id,
        )
    except (ValueError, sqlite3.IntegrityError) as e:
        raise MarginaliaError(str(e)) from None


def update(
    database: Database, note_id: str, *, body: Optional[str] = None,
    note_kind: Optional[str] = None,
) -> bool:
    """Change a note's body and/or kind. False when the note does not exist."""
    if not exists(database, note_id):
        return False
    if body is not None:
        if not body.strip():
            raise MarginaliaError("body must be non-empty text")
        database.update_note(note_id, body)
    if note_kind is not None:
        if not note_kind.strip():
            raise MarginaliaError("note_kind must be non-empty")
        database.execute_sql(
            "UPDATE notes SET kind = ?, updated_at = ? WHERE id = ?",
            (note_kind, _legacy_now(), note_id),
        )
    return True


def set_archived(database: Database, note_id: str, archived: bool) -> Optional[str]:
    """Archive (``archived=True``) or restore a note; returns its archived_at.

    Idempotent: archiving an archived note keeps its first archive time, and
    restoring an active note changes nothing. Either real change bumps
    ``updated_at``.
    """
    if not ensure_archived_column(database):
        raise MarginaliaError(
            "this database cannot record archived notes yet (it is read-only "
            "or locked); try again later"
        )
    row = get_row(database, note_id)
    if row is None:
        raise MarginaliaError(f"Note not found: {note_id}")
    current = row.get("archived_at")
    if archived and current is None:
        current = utc_now()
        database.execute_sql(
            "UPDATE notes SET archived_at = ?, updated_at = ? WHERE id = ?",
            (current, _legacy_now(), note_id),
        )
    elif not archived and current is not None:
        current = None
        database.execute_sql(
            "UPDATE notes SET archived_at = NULL, updated_at = ? WHERE id = ?",
            (_legacy_now(), note_id),
        )
    return current


def reply_count(database: Database, note_id: str) -> int:
    return database.execute_sql(
        "SELECT COUNT(*) AS n FROM notes WHERE parent_note_id = ?", (note_id,)
    )[0]["n"]


def write_tombstone(database: Database, uri: str, kind: str) -> str:
    """Record a hard delete (contract C16); returns the deleted_at time."""
    deleted_at = utc_now()
    database.execute_sql(_TOMBSTONES_DDL)
    database.execute_sql(
        "INSERT OR REPLACE INTO tombstones (uri, kind, deleted_at) VALUES (?, ?, ?)",
        (uri, kind, deleted_at),
    )
    return deleted_at


def hard_delete(database: Database, note_id: str) -> str:
    """Delete a note for good and leave a tombstone; returns deleted_at.

    Refuses a note that has replies: deleting it would cascade to them
    (``parent_note_id ... ON DELETE CASCADE``), and replies are authored data.
    """
    if not exists(database, note_id):
        raise MarginaliaError(f"Note not found: {note_id}")
    replies = reply_count(database, note_id)
    if replies:
        raise MarginaliaError(
            f"note {note_id} has {replies} repl{'y' if replies == 1 else 'ies'}; "
            "deleting it would delete them too. Archive it instead, or delete "
            "the replies first."
        )
    database.delete_note(note_id)
    return write_tombstone(database, note_uri(note_id), KIND)


def list_rows(
    database: Database,
    *,
    conversation_id: Optional[str] = None,
    message_id: Optional[str] = None,
    since: Optional[str] = None,
    include_archived: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Notes in (created_at, id) order: one page and whether more follow.

    *since* is already in the ``updated_at`` column's form (see
    ``read.to_column_time``): notes created or updated at or after it match.
    """
    conds: List[str] = []
    params: List[Any] = []
    if conversation_id is not None:
        conds.append("conversation_id = ?")
        params.append(conversation_id)
    if message_id is not None:
        conds.append("target_kind = 'message' AND message_id = ?")
        params.append(message_id)
    if since is not None:
        conds.append("(updated_at >= ? OR created_at >= ?)")
        params.extend([since, since])
    if not include_archived and has_archived_column(database):
        conds.append("archived_at IS NULL")
    where = " AND ".join(conds) if conds else "1=1"
    rows = database.execute_sql(
        f"SELECT {_select_columns(database)} FROM notes WHERE {where} "
        "ORDER BY created_at, rowid LIMIT ? OFFSET ?",
        (*params, limit + 1, offset),
    )
    return rows[:limit], len(rows) > limit


def count(database: Database, *, include_archived: bool = False,
          conversation_id: Optional[str] = None) -> int:
    conds = []
    params: List[Any] = []
    if conversation_id is not None:
        conds.append("conversation_id = ?")
        params.append(conversation_id)
    if not include_archived and has_archived_column(database):
        conds.append("archived_at IS NULL")
    where = " AND ".join(conds) if conds else "1=1"
    return database.execute_sql(
        f"SELECT COUNT(*) AS n FROM notes WHERE {where}", tuple(params)
    )[0]["n"]
