"""Notes (marginalia) as records: ``llm-memex://marginalia/<note id>``.

The ``notes`` table predates contract v2. This module is the one
implementation of what the contract asks of a record kind on top of it
(``Database.update_note``, ``delete_note`` and ``merge_notes`` call it):

- **Soft delete.** ``notes.archived_at`` is one of db.py's cheap additive
  columns (``ALTER TABLE ... ADD COLUMN``, no table rewrite), added by every
  writable open; a fresh database has it from the start. Every read here
  works on a database that does not have the column yet (a read-only open
  of an older database): a note is then simply active. ``archived_at`` is
  written in the contract C17 form (``YYYY-MM-DDTHH:MM:SS.ffffffZ``, UTC);
  it is a new column, so it holds one form from the start.
- **Edit time.** ``notes.updated_at`` is the note's own edit time: set on
  add, edit, archive and restore, in the column's legacy form
  (``YYYY-MM-DD HH:MM:SS``) and in UTC, as contract C17 asks of new writes.
  An arkiv merge keeps the bundle's time (last writer wins on it). Rows
  written before December 2026 hold local time in the same form; they are
  read as UTC (off by at most the UTC offset). ``llm-memex migrate`` does
  not convert them (open question Q12); ``schema_version.utc_since`` dates
  the switch.
- **Change cursor.** ``notes.modified_at`` (C16, C17 form) is when this
  database last changed the row: add, edit, archive, restore, a merge that
  inserted or changed it, and the deletion of its conversation. It is the
  marginalia ``updated_column`` and what ``Database.list_changes`` lists
  notes by; ``updated_at`` cannot be, because a merge keeps an older time.
- **Tombstones.** A hard delete writes ``(uri, kind, deleted_at)`` into a
  ``tombstones`` table, created on first use, in the same transaction as
  the delete: a note is never gone without its tombstone.
- **Round trip.** Exports carry every note field (:func:`export_payload`;
  the HTML viewer's download emits the same keys), and :func:`merge_notes`
  merges them back by id, last writer wins on ``updated_at``. A deletion
  made elsewhere arrives as ``archived_at``; a merge never restores, and a
  note hard-deleted here (a tombstone) stays deleted.
- **Transactions.** Inside a caller's ``Database.transaction()`` block (an
  import groups each conversation's writes into one), nothing here commits
  or rolls back on its own: the block does, once.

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

from llm_memex.db import Database

ARCHIVE = "llm-memex"
KIND = "marginalia"
# How this module writes and reads notes.created_at and updated_at (the
# legacy naive form, in UTC); get_schema reports it as their tz, and
# list_marginalia converts a caller's `since` with it.
TIME_TZ = "utc-naive"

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
    """Now in the legacy column form (``YYYY-MM-DD HH:MM:SS``), UTC."""
    return _legacy(datetime.now(timezone.utc))


def _in_outer_transaction(database: Database) -> bool:
    """True inside a ``Database.transaction()`` block, which commits (or
    rolls back) the whole group itself."""
    return getattr(database, "_tx_depth", 0) > 0


def _commit(database: Database) -> None:
    if not _in_outer_transaction(database):
        database.conn.commit()


def _rollback(database: Database) -> None:
    if not _in_outer_transaction(database):
        database.conn.rollback()


def _has_table(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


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
    present = "archived_at" in _note_columns(database)
    # Inside a caller's transaction the column may come from an ALTER that
    # the transaction can still roll back: remember it only once committed.
    if present and not _in_outer_transaction(database):
        _HAS_ARCHIVED[database] = True
    return present


def _note_columns(database: Database) -> set:
    return {r["name"] for r in database.conn.execute(
        "SELECT name FROM pragma_table_info('notes')")}


def _stamp_modified(database: Database, changes: Dict[str, Any]) -> None:
    """Add ``modified_at`` (now, C17 form) to a row's *changes* when the
    table has the column (every writable open adds it)."""
    if "modified_at" in _note_columns(database):
        changes["modified_at"] = utc_now()


def ensure_archived_column(database: Database, busy_ms: int = 500) -> bool:
    """Add ``notes.archived_at`` if it is missing. Returns whether it exists.

    Every writable open already adds the column (db.py's additive steps), so
    this is a guard for a connection that predates it. Cheap and additive
    (SQLite records the column in the schema; no row is rewritten). Skipped
    on a read-only database. A database another process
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
        _commit(database)
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e).lower():
            log.warning("could not add notes.archived_at yet: %s", e)
            return False
    finally:
        conn.execute(f"PRAGMA busy_timeout = {int(previous)}")
    if not _in_outer_transaction(database):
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
    """Change a note's body and/or kind. False when the note does not exist.

    One transaction: the fields, ``updated_at`` (UTC) and the full-text
    entry change together.
    """
    if body is not None and (not isinstance(body, str) or not body.strip()):
        raise MarginaliaError("body must be non-empty text")
    if note_kind is not None and not note_kind.strip():
        raise MarginaliaError("note_kind must be non-empty")
    row = get_row(database, note_id)
    if row is None:
        return False
    changes: Dict[str, Any] = {}
    if body is not None:
        changes["text"] = body
    if note_kind is not None:
        changes["kind"] = note_kind
    if not changes:
        return True
    changes["updated_at"] = _legacy_now()
    _stamp_modified(database, changes)
    conn = database.conn
    try:
        conn.execute(
            f"UPDATE notes SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
            (*changes.values(), note_id),
        )
        if body is not None:
            _reindex(conn, note_id, row["conversation_id"], row["message_id"], body)
        _commit(database)
    except Exception:
        _rollback(database)
        raise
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
    if (current is None) != archived:
        return current  # already as asked: nothing changes
    current = utc_now() if archived else None
    changes: Dict[str, Any] = {"archived_at": current, "updated_at": _legacy_now()}
    _stamp_modified(database, changes)
    try:
        database.conn.execute(
            f"UPDATE notes SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
            (*changes.values(), note_id),
        )
        _commit(database)
    except Exception:
        _rollback(database)
        raise
    return current


def descendants(database: Database, note_id: str) -> List[str]:
    """Ids of every reply under *note_id* (replies to replies too), deepest first."""
    rows = database.execute_sql(
        "WITH RECURSIVE r(id, depth) AS ("
        " SELECT id, 1 FROM notes WHERE parent_note_id = ?"
        " UNION SELECT n.id, r.depth + 1 FROM notes n JOIN r ON n.parent_note_id = r.id"
        " WHERE r.depth < 1000)"
        " SELECT id, MAX(depth) AS depth FROM r GROUP BY id ORDER BY depth DESC, id",
        (note_id,),
    )
    return [r["id"] for r in rows]


def write_tombstone(database: Database, uri: str, kind: str) -> str:
    """Record a hard delete (contract C16); returns the deleted_at time.

    Commits unless inside a caller's transaction. Deleting a note goes
    through :func:`hard_delete`, which writes the tombstone in the delete's
    own transaction.
    """
    deleted_at = utc_now()
    database.conn.execute(_TOMBSTONES_DDL)
    database.conn.execute(
        "INSERT OR REPLACE INTO tombstones (uri, kind, deleted_at) VALUES (?, ?, ?)",
        (uri, kind, deleted_at),
    )
    _commit(database)
    return deleted_at


def hard_delete(database: Database, note_id: str, *, with_replies: bool = False) -> str:
    """Delete a note for good and leave a tombstone; returns deleted_at.

    Refuses a note that has replies unless *with_replies*: deleting it would
    cascade to them (``parent_note_id ... ON DELETE CASCADE``), and replies
    are authored data. With *with_replies* every reply goes too, deepest
    first, each with its own full-text entry and tombstone.

    One transaction: each note's full-text entry, its row and its tombstone
    go together or not at all, so a failed tombstone write (a locked
    database, say) leaves the note in place.
    """
    if not exists(database, note_id):
        raise MarginaliaError(f"Note not found: {note_id}")
    replies = descendants(database, note_id)
    if replies and not with_replies:
        raise MarginaliaError(
            f"note {note_id} has {len(replies)} repl{'y' if len(replies) == 1 else 'ies'}; "
            "deleting it would delete them too. Archive it instead, or delete "
            "the replies first."
        )
    conn = database.conn
    # Outside a transaction this commits on its own; an empty table is harmless.
    conn.execute(_TOMBSTONES_DDL)
    deleted_at = utc_now()
    try:
        for nid in [*replies, note_id]:
            conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (nid,))
            conn.execute("DELETE FROM notes WHERE id = ?", (nid,))
            conn.execute(
                "INSERT OR REPLACE INTO tombstones (uri, kind, deleted_at) VALUES (?, ?, ?)",
                (note_uri(nid), KIND, deleted_at),
            )
        _commit(database)
    except Exception:
        _rollback(database)
        raise
    return deleted_at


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


# ---------------------------------------------------------------- round trip
#
# A note travels in an arkiv record (the Python exporter, the HTML viewer's
# "download arkiv") with every field it has, and comes back through
# ``merge_notes``. Both builders emit the same keys in the same order.

EXPORT_FIELDS = (
    "id", "text", "kind", "created_at", "updated_at", "anchor_start",
    "anchor_end", "anchor_hash", "parent_note_id", "archived_at",
)


def export_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    """A note as an arkiv record carries it: each of ``EXPORT_FIELDS`` that
    has a value (an absent key means NULL)."""
    return {k: row[k] for k in EXPORT_FIELDS if row.get(k) is not None}


def rows_for_export(
    database: Database, conversation_id: str, *, include_archived: bool,
) -> List[Dict[str, Any]]:
    """Every note on one conversation, in (created_at, rowid) order."""
    archived = ""
    if not include_archived and has_archived_column(database):
        archived = " AND archived_at IS NULL"
    return database.execute_sql(
        f"SELECT {_select_columns(database)} FROM notes WHERE conversation_id = ?"
        f"{archived} ORDER BY created_at, rowid",
        (conversation_id,),
    )


def _instant(value: Any, *, whole_seconds: bool = True) -> Optional[datetime]:
    """A stored or incoming time as an aware UTC instant.

    Naive values (the legacy column form) are UTC; ``Z`` and offsets are
    honored. None when absent or unreadable. Whole seconds by default,
    because the legacy form has no fraction: a time must compare equal to
    itself after a store and a re-export.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text[-1:] in ("Z", "z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0) if whole_seconds else dt


def _legacy(instant: datetime) -> str:
    """An aware instant in the legacy column form, UTC, whole seconds."""
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _c17(instant: datetime) -> str:
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parents_first(notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order *notes* so a reply follows its parent when both are present
    (otherwise input order; a repeated id is kept, in place)."""
    first_by_id: Dict[str, Dict[str, Any]] = {}
    for note in notes:
        first_by_id.setdefault(note["id"], note)
    placed: set = set()
    ordered: List[Dict[str, Any]] = []

    def visit(note: Dict[str, Any], path: set) -> None:
        if id(note) in placed or id(note) in path:
            return
        parent = first_by_id.get(note.get("parent_note_id"))
        if parent is not None:
            visit(parent, path | {id(note)})
        placed.add(id(note))
        ordered.append(note)

    for note in notes:
        visit(note, set())
    return ordered


def merge_notes(database: Database, notes: List[Dict[str, Any]]) -> Dict[str, int]:
    """Merge incoming notes (from an arkiv import) by id, last writer wins.

    Each note needs ``id``, ``conversation_id`` and non-empty ``text``; the
    other ``EXPORT_FIELDS`` plus ``message_id`` and ``target_kind`` are
    optional. Rules:

    - A new id is inserted with every field it brings (times stored in the
      column's legacy form in UTC, ``archived_at`` in the C17 form). Its target
      conversation must exist. A reply whose parent is in neither the batch
      nor the database is kept as a top-level note (``detached``).
    - A known id changes only when the incoming ``updated_at`` is later than
      the stored one (whole seconds; a naive time is UTC): text, kind and
      the anchor fields it carries are taken, and ``updated_at`` moves
      forward. Identity fields (target, parent, ``created_at``) never change.
    - An incoming ``archived_at`` archives a known note when it wins; nothing
      here ever restores an archived note (restore is an explicit edit), so
      an older bundle cannot bring back what was deleted.
    - A note hard-deleted here (a ``tombstones`` row for its URI) stays
      deleted: an older bundle that still carries it is not a reason to bring
      it back (contract C21). It counts as ``tombstoned``.

    Returns counts: added, updated, archived, unchanged, skipped, detached,
    tombstoned.
    """
    counts = {"added": 0, "updated": 0, "archived": 0, "unchanged": 0,
              "skipped": 0, "detached": 0, "tombstoned": 0}
    valid = []
    for note in notes or []:
        if (isinstance(note, dict) and isinstance(note.get("id"), str) and note["id"]
                and isinstance(note.get("conversation_id"), str)
                and isinstance(note.get("text"), str) and note["text"]):
            valid.append(note)
        else:
            counts["skipped"] += 1
    if not valid:
        return counts
    if any(n.get("archived_at") for n in valid):
        has_archived = ensure_archived_column(database)
    else:
        has_archived = has_archived_column(database)
    conn = database.conn
    now = datetime.now(timezone.utc).replace(microsecond=0)
    tombstones = _has_table(conn, "tombstones")
    # The change cursor: when this database changed the row (now), whatever
    # edit time the note brings.
    modified = utc_now() if "modified_at" in _note_columns(database) else None
    try:
        for note in _parents_first(valid):
            _merge_one(conn, database, note, has_archived, tombstones, now, counts,
                       modified)
        _commit(database)
    except Exception:
        _rollback(database)
        raise
    return counts


def _merge_one(conn, database, note, has_archived, tombstones, now, counts,
               modified=None) -> None:
    nid = note["id"]
    row = conn.execute(
        f"SELECT {_select_columns(database)} FROM notes WHERE id = ?", (nid,)
    ).fetchone()
    incoming_updated = _instant(note.get("updated_at"))
    incoming_archived = (
        _instant(note.get("archived_at"), whole_seconds=False) if has_archived else None
    )
    kind = note.get("kind") if isinstance(note.get("kind"), str) and note["kind"] else None

    if row is None:
        if tombstones and conn.execute(
            "SELECT 1 FROM tombstones WHERE uri = ?", (note_uri(nid),)
        ).fetchone() is not None:
            counts["tombstoned"] += 1  # hard-deleted here: stays deleted
            return
        if note.get("archived_at") and not has_archived:
            # Deleted in the copy, and this database cannot record that yet
            # (the column could not be added): storing it would bring the
            # deletion back as a live note.
            counts["skipped"] += 1
            return
        cid = note["conversation_id"]
        if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,)).fetchone() is None:
            counts["skipped"] += 1
            return
        message_id = note.get("message_id") if isinstance(note.get("message_id"), str) else None
        target_kind = note.get("target_kind")
        if target_kind not in ("message", "conversation"):
            target_kind = "message" if message_id else "conversation"
        parent = note.get("parent_note_id") if isinstance(note.get("parent_note_id"), str) else None
        if parent and conn.execute("SELECT 1 FROM notes WHERE id = ?", (parent,)).fetchone() is None:
            parent = None
            counts["detached"] += 1
        created = _instant(note.get("created_at")) or incoming_updated or now
        updated = incoming_updated or created
        columns = ["id", "target_kind", "conversation_id", "message_id", "text",
                   "created_at", "updated_at", "kind", "anchor_start", "anchor_end",
                   "anchor_hash", "parent_note_id"]
        values = [nid, target_kind, cid, message_id, note["text"], _legacy(created),
                  _legacy(updated), kind or "freeform", _int_or_none(note.get("anchor_start")),
                  _int_or_none(note.get("anchor_end")),
                  note.get("anchor_hash") if isinstance(note.get("anchor_hash"), str) else None,
                  parent]
        if has_archived:
            columns.append("archived_at")
            values.append(_c17(incoming_archived) if incoming_archived else None)
        if modified is not None:
            columns.append("modified_at")
            values.append(modified)
        conn.execute(
            f"INSERT INTO notes ({', '.join(columns)}) VALUES ({', '.join('?' * len(values))})",
            values,
        )
        _reindex(conn, nid, cid, message_id, note["text"])
        counts["added"] += 1
        return

    stored_updated = _instant(row["updated_at"])
    if incoming_updated is None or (stored_updated is not None
                                    and incoming_updated <= stored_updated):
        counts["unchanged"] += 1
        return
    changes: Dict[str, Any] = {}
    if note["text"] != row["text"]:
        changes["text"] = note["text"]
    if kind is not None and kind != row["kind"]:
        changes["kind"] = kind
    for key in ("anchor_start", "anchor_end"):
        if key in note and _int_or_none(note[key]) != row[key]:
            changes[key] = _int_or_none(note[key])
    if "anchor_hash" in note and note["anchor_hash"] != row["anchor_hash"]:
        changes["anchor_hash"] = note["anchor_hash"] if isinstance(note["anchor_hash"], str) else None
    archiving = incoming_archived is not None and row["archived_at"] is None
    if archiving:
        changes["archived_at"] = _c17(incoming_archived)
    visible = bool(changes)
    changes["updated_at"] = _legacy(incoming_updated)
    if modified is not None:
        changes["modified_at"] = modified
    conn.execute(
        f"UPDATE notes SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
        (*changes.values(), nid),
    )
    if "text" in changes:
        _reindex(conn, nid, row["conversation_id"], row["message_id"], changes["text"])
    if archiving:
        counts["archived"] += 1
    if visible and set(changes) - {"archived_at", "updated_at", "modified_at"}:
        counts["updated"] += 1
    elif not visible:
        counts["unchanged"] += 1


def _reindex(conn, note_id: str, conversation_id, message_id, text: str) -> None:
    """Keep ``notes_fts`` in step (absent in a published copy: tolerated)."""
    try:
        conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (note_id,))
        conn.execute(
            "INSERT INTO notes_fts (note_id, conversation_id, message_id, text) "
            "VALUES (?, ?, ?, ?)",
            (note_id, conversation_id, message_id, text),
        )
    except sqlite3.OperationalError:
        pass
