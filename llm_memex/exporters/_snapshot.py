"""Publication snapshot helpers shared by the HTML and longecho exporters.

A published bundle must be built from a consistent, sanitized copy of the
database, never from the live file: these helpers take that copy, strip what
must not travel (FTS5 shadow tables, redaction-undo plaintext, archived and
sensitive conversations, optionally notes), gzip it, and copy only the media
it references.
"""
import contextlib
import gzip
import json
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import unquote, urlsplit

_FTS5_TABLES = ("messages_fts", "notes_fts")
# Metadata keys the arkiv importer stashed note text in before it
# materialized the notes. Older imports left them in stored metadata, so
# every published copy scrubs them.
_SIDE_CHANNEL_KEYS = (
    ("messages", "_arkiv_notes"),
    ("conversations", "_arkiv_conversation_notes"),
)
# gzip level 6 is the sweet spot: near-maximum ratio with modest CPU cost.
# On text-heavy llm-memex DBs, this yields ~65% transfer reduction.
_DB_GZIP_LEVEL = 6


def _hidden_ids_sql(conn: sqlite3.Connection, roots: str) -> str:
    """SELECT of the conversation ids matching *roots* (a WHERE condition on
    ``conversations``) plus everything descended from them."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(conversations)")}
    matching = f"SELECT id FROM conversations WHERE {roots}"
    if "parent_conversation_id" not in columns:  # pre-v3 schema
        return matching
    return (
        f"WITH RECURSIVE h(id) AS ({matching} UNION SELECT c.id FROM conversations c "
        "JOIN h ON c.parent_conversation_id = h.id) SELECT id FROM h"
    )


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return column in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _drop_orphan_replies(conn: sqlite3.Connection) -> None:
    """Delete replies whose parent note is gone, and their replies in turn.

    Foreign-key cascades are off on the copy, so removing a note leaves its
    replies behind; a reply often quotes what it answers."""
    if not _has_column(conn, "notes", "parent_note_id"):
        return  # pre-v5 schema: notes have no replies
    conn.execute(
        "WITH RECURSIVE gone(id) AS ("
        "SELECT id FROM notes WHERE parent_note_id IS NOT NULL "
        "AND parent_note_id NOT IN (SELECT id FROM notes) "
        "UNION SELECT n.id FROM notes n JOIN gone g ON n.parent_note_id = g.id) "
        "DELETE FROM notes WHERE id IN (SELECT id FROM gone)"
    )


def _drop_notes_on_sensitive_messages(conn: sqlite3.Connection) -> int:
    """Delete notes attached to messages marked sensitive, and their replies;
    return how many. Such a note often quotes the message it annotates."""
    try:
        before = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    except sqlite3.OperationalError:
        return 0  # no notes table (pre-v4 schema)
    conn.execute(
        "DELETE FROM notes WHERE message_id IS NOT NULL AND EXISTS ("
        "SELECT 1 FROM messages m WHERE m.conversation_id = notes.conversation_id "
        "AND m.id = notes.message_id AND m.sensitive != 0)"
    )
    _drop_orphan_replies(conn)
    return before - conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]


@dataclass(frozen=True)
class SnapshotReport:
    """What a sanitized snapshot left out, as counts (never content)."""

    # Conversations removed because they, or a conversation they descend
    # from, are marked sensitive (and were not already removed as archived).
    sensitive_conversations: int = 0
    # Messages marked sensitive inside kept conversations whose content and
    # metadata were withheld.
    sensitive_messages: int = 0
    # Notes (and replies to them) on those messages, removed.
    sensitive_message_notes: int = 0


def strip_fts5_and_vacuum(
    db_path: Path,
    *,
    drop_notes: bool = False,
    include_archived: bool = False,
    include_sensitive: bool = False,
) -> SnapshotReport:
    """Sanitize the exported DB copy: drop FTS5 tables, remove redaction-undo
    plaintext, drop soft-deleted and sensitive conversations, optionally empty
    marginalia, and VACUUM. Returns what was left out for privacy, as counts.

    sql.js (used by the HTML SPA) cannot query FTS5 — it's not compiled in.
    The shadow tables are ~50% of a typical DB, so dropping them before
    export roughly halves bundle size. The SPA falls back to LIKE queries.

    The redact script stores the pre-redaction content in ``original_content``
    enrichments so redaction is reversible. That undo copy holds exactly the
    secrets the user asked to remove, so it must never travel into a published
    bundle (treat any exported HTML as potentially public). It is deleted here.

    When ``drop_notes`` is true (the ``--no-notes`` export path), every row
    of the ``notes`` marginalia table is deleted so private annotations never
    travel in a published bundle. The empty table stays: the viewer saves
    new notes into it and its arkiv download reads it. ``notes_fts`` is
    already dropped via ``_FTS5_TABLES``.

    Unless ``include_archived`` is true, soft-deleted conversations
    (``archived_at IS NOT NULL``), the conversations descended from them
    (subagent threads carry the prompts and files of the session that was
    hidden), and all their child rows are physically removed from the copy.
    The SPA never references ``archived_at``, so a conversation the user
    "deleted" before publishing would otherwise appear in the home list,
    search, and librarian SQL of a public bundle. Treat any exported HTML as
    potentially public.

    Unless ``include_sensitive`` is true, conversations marked ``sensitive``
    and their descendants are removed the same way, and messages marked
    ``sensitive`` inside kept conversations keep their place in the tree but
    lose their content and metadata (so no media they refer to is copied).
    Notes on those messages, and replies to such notes, are removed: a note
    often quotes the message it annotates.

    Replies whose parent note was removed (with a hidden conversation, say)
    are always removed too, since cascades are off on the copy.

    The arkiv importer's note side-channel keys (``_arkiv_notes``,
    ``_arkiv_conversation_notes``), which older imports left in message and
    conversation metadata, are always removed: they hold note text, which
    must not travel past ``--no-notes``.

    Orphaned notes (``conversation_id`` NULL, their conversation deleted) are
    always removed: nothing in the bundle shows what they were written about.

    Sets ``PRAGMA journal_mode=DELETE`` on the copy so no -wal/-shm sidecar
    files are left next to the exported database when the process is
    interrupted, and a subsequent VACUUM produces a fully-packed file.
    """
    sensitive_conversations = sensitive_messages = sensitive_message_notes = 0
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        for fts in _FTS5_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {fts}")
        try:
            conn.execute("DELETE FROM enrichments WHERE type='original_content'")
        except sqlite3.OperationalError:
            pass  # no enrichments table (pre-v2 schema): nothing to strip
        hide_sensitive = not include_sensitive and _has_column(
            conn, "conversations", "sensitive"
        )
        conn.execute("CREATE TEMP TABLE hidden(id TEXT PRIMARY KEY)")
        if not include_archived:
            conn.execute(
                "INSERT OR IGNORE INTO hidden "
                + _hidden_ids_sql(conn, "archived_at IS NOT NULL")
            )
        if hide_sensitive:
            before = conn.execute("SELECT COUNT(*) FROM hidden").fetchone()[0]
            conn.execute(
                "INSERT OR IGNORE INTO hidden " + _hidden_ids_sql(conn, "sensitive != 0")
            )
            sensitive_conversations = (
                conn.execute("SELECT COUNT(*) FROM hidden").fetchone()[0] - before
            )
        # Remove hidden conversations and their child rows. Done explicitly
        # per table (rather than relying on FK cascade, which needs PRAGMA
        # foreign_keys=ON set before any transaction) so it is robust across
        # schema versions and ON DELETE SET NULL on notes (which would
        # otherwise orphan a note's text in the copy).
        for tbl in ("messages", "tags", "enrichments", "provenance", "notes"):
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    f"DELETE FROM {tbl} WHERE conversation_id IN (SELECT id FROM hidden)"
                )
        conn.execute("DELETE FROM conversations WHERE id IN (SELECT id FROM hidden)")
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("DELETE FROM notes WHERE conversation_id IS NULL")
            _drop_orphan_replies(conn)
        if not include_sensitive and _has_column(conn, "messages", "sensitive"):
            if not drop_notes:  # otherwise every note is removed below
                sensitive_message_notes = _drop_notes_on_sensitive_messages(conn)
            sensitive_messages = conn.execute(
                "UPDATE messages SET content = '[]', metadata = '{}' WHERE sensitive != 0"
            ).rowcount
        for table, key in _SIDE_CHANNEL_KEYS:
            with contextlib.suppress(sqlite3.OperationalError):
                # instr() first: a cheap substring test, so only rows that
                # mention the key are parsed as JSON.
                conn.execute(
                    f"UPDATE {table} SET metadata = json_remove(metadata, '$.{key}') "
                    f"WHERE instr(metadata, '\"{key}\"') > 0 AND json_valid(metadata) "
                    f"AND json_type(metadata, '$.{key}') IS NOT NULL"
                )
        if drop_notes:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("DELETE FROM notes")
        conn.commit()
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("VACUUM")
    return SnapshotReport(
        sensitive_conversations=sensitive_conversations,
        sensitive_messages=sensitive_messages,
        sensitive_message_notes=sensitive_message_notes,
    )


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


def take_snapshot(
    db_path: Path,
    dest_db: Path,
    *,
    include_notes: bool,
    include_archived: bool,
    include_sensitive: bool = False,
) -> SnapshotReport:
    """Copy the live database to ``dest_db`` and sanitize the copy; return
    what the sanitizing left out (see :func:`strip_fts5_and_vacuum`).

    A filesystem copy omits committed WAL frames, including an entire
    newly-created schema. SQLite's backup API includes committed changes
    without checkpointing or closing the user's live connection.
    """
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as source:
        with contextlib.closing(sqlite3.connect(dest_db)) as destination:
            source.backup(destination)
    return strip_fts5_and_vacuum(
        dest_db,
        drop_notes=not include_notes,
        include_archived=include_archived,
        include_sensitive=include_sensitive,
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


def report_sensitive_kept(conversations: Iterable[Any], fmt: str, *, stream=None) -> None:
    """Tell the person exporting that an interchange format (arkiv, json,
    markdown) kept rows marked sensitive. These formats are copies for the
    owner, not publications, so nothing is dropped; the count is printed so
    it is never a surprise."""
    stream = stream if stream is not None else sys.stderr
    sensitive_conversations = sensitive_messages = 0
    for conv in conversations:
        if getattr(conv, "sensitive", False):
            sensitive_conversations += 1
        sensitive_messages += sum(
            1 for m in getattr(conv, "messages", {}).values()
            if getattr(m, "sensitive", False)
        )
    if sensitive_conversations or sensitive_messages:
        print(
            f"Note: this {fmt} export includes {sensitive_conversations} "
            f"conversation(s) and {sensitive_messages} message(s) marked "
            "sensitive. Do not publish it as is; the html and longecho "
            "exports leave them out.",
            file=stream,
        )
