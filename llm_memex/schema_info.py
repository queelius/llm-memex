"""``get_schema`` (contract C14): the database schema as JSON, with meanings.

The DDL and column list come from the database itself (``sqlite_master`` and
``pragma_table_xinfo``), so a column added by a migration shows up without
a code change. What SQL cannot say (time zones, soft delete, enums, the URI
of a row) comes from :data:`COLUMN_NOTES` and :data:`TABLE_NOTES`.

Hidden: FTS5 shadow tables (derived from each FTS5 table's name, so a new
FTS table cannot leak its shadows), ``sqlite_*`` tables, ``schema_version``,
and tables older schemas had and this code no longer writes (``edges``,
``trails``, ``trail_steps``).
"""
from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional

from llm_memex import marginalia
from llm_memex.db import Database

_FTS_SHADOW_SUFFIXES = ("_data", "_idx", "_content", "_docsize", "_config")
_LEGACY_TABLES = frozenset({"schema_version", "edges", "trails", "trail_steps"})

# Which record kind each table holds (contract C11). Kept here, beside the
# column notes, and checked against records.RECORD_KINDS by a test.
RECORD_TABLES = {"conversations": "conversation", "notes": "marginalia"}

_SOURCE_UTC = (
    "UTC without an offset, as the source reported it (importers convert to "
    "UTC); the import time in local time when the source gave none"
)
_LOCAL = "set by llm-memex in local time, without an offset (legacy form)"
_FLAG = "NULL = no; a time = yes, and when it was set"

# Times llm-memex sets itself, in the legacy naive form. Their zone depends on
# the database (see _set_time): a version that writes UTC stamps
# schema_version.utc_since (C17 form) the first time it opens a database for
# writing; values set before that instant are local time, never converted on
# open. Their notes in COLUMN_NOTES leave the zone out; describe() adds it.
_SET_TIMES = frozenset({
    ("conversations", "starred_at"), ("conversations", "pinned_at"),
    ("conversations", "archived_at"), ("enrichments", "created_at"),
    ("provenance", "imported_at"), ("notes", "created_at"), ("notes", "updated_at"),
})

COLUMN_NOTES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "conversations": {
        "id": {"note": "llm-memex://conversation/<id>; the platform's conversation or session id"},
        "source": {"note": "importer family: openai, anthropic, gemini, claude_code, codex, agy, copilot"},
        "message_count": {"note": "messages stored for this conversation (all branches)"},
        "created_at": {"tz": "utc-naive", "note": _SOURCE_UTC},
        "updated_at": {
            "tz": "utc-naive",
            "note": ("the source's last activity, UTC without an offset. "
                     "append_message moves it to the new message's time when "
                     "later ({edit_zone}); versions before December 2026 also "
                     "set it on every update_conversations edit. Not a change "
                     "cursor: use modified_at"),
        },
        "modified_at": {"tz": "utc", "change_cursor": True,
                        "note": ("last local change (import, edit, archive, restore), "
                                 "YYYY-MM-DDTHH:MM:SS.ffffffZ. NULL on a row untouched "
                                 "since the column was added, until llm-memex migrate "
                                 "(schema v9) fills it from updated_at")},
        "title_user": {"note": ("the title a person set (update_conversations); "
                                "title already shows it, and a re-import keeps it")},
        "metadata_user": {"note": ("JSON object: the metadata keys a person set; "
                                   "metadata already includes them, and a re-import "
                                   "keeps them over the importer's")},
        "tags_removed": {"note": ("JSON list: importer tags a person removed; a "
                                  "re-import does not add them back. NULL = none")},
        "starred_at": {"note": _FLAG},
        "pinned_at": {"note": _FLAG},
        "archived_at": {
            "soft_delete": True,
            "note": (f"{_FLAG}. Archived conversations stay visible in local "
                     "reads (filter with archived_at IS NULL) and are left out "
                     "of published exports"),
        },
        "parent_conversation_id": {"note": "the conversation this one was spawned from (subagents, forks)"},
        "sensitive": {"note": "1 = kept out of published exports"},
        "metadata": {"note": "JSON object; agent sessions carry cwd, git_branch and client_version. Read with json_extract(metadata, '$.cwd')"},
    },
    "messages": {
        "conversation_id": {"note": "with id, the primary key"},
        "id": {"note": "unique within its conversation only; as a position: llm-memex://conversation/<conversation_id>#msg=<id>"},
        "role": {"note": "user, assistant, system or tool"},
        "parent_id": {"note": "previous message in the tree (same conversation); NULL for a root. Several children = branches"},
        "created_at": {"tz": "utc-naive", "note": _SOURCE_UTC},
        "sensitive": {"note": "1 = content kept out of published exports"},
        "content": {"note": "JSON array of blocks with a type: text, thinking, tool_use, tool_result, media"},
        "metadata": {"note": "JSON object, importer-specific"},
    },
    "tags": {"tag": {"note": "free-form label; user tags survive re-import"}},
    "enrichments": {
        "type": {"note": "summary, topic, importance or excerpt"},
        "source": {"note": "user, claude or heuristic"},
        "created_at": {"note": "when the enrichment was added"},
    },
    "provenance": {
        "source_type": {"note": "the importer that wrote the conversation (e.g. claude_code_full)"},
        "source_file": {"note": "absolute path of the imported file on this host"},
        "imported_at": {"note": "when the conversation was last imported"},
        "importer_version": {"note": "<importer>@<IMPORTER_REVISION>"},
        "source_format": {"note": "the on-disk layout the importer read, e.g. codex-rollout/2"},
        "source_fingerprint": {"note": ("stat1:<sha256> of the source files' paths, "
                                        "sizes and modification times: an import skips "
                                        "an unchanged source before parsing it. "
                                        "NULL = read the source again")},
    },
    "notes": {
        "id": {"note": "llm-memex://marginalia/<id>"},
        "target_kind": {"note": "conversation or message"},
        "conversation_id": {"note": "the target conversation; NULL once it was deleted (the note survives)"},
        "message_id": {"note": "the target message when target_kind = 'message'"},
        "text": {"note": "the note body"},
        "kind": {"note": "note classifier: freeform, highlight, question, todo, ..."},
        "anchor_start": {"note": "character offset into the message text"},
        "anchor_end": {"note": "character offset into the message text"},
        "parent_note_id": {"note": "the note this one replies to"},
        "created_at": {"note": "when the note was written"},
        "updated_at": {"note": ("the note's edit time: set on add, edit, archive and "
                                "restore; an arkiv merge keeps the bundle's. Not a "
                                "change cursor: use modified_at")},
        "archived_at": {"tz": "utc", "soft_delete": True,
                        "note": "NULL = active. Written as YYYY-MM-DDTHH:MM:SS.ffffffZ"},
        "modified_at": {"tz": "utc", "change_cursor": True,
                        "note": ("last local change (add, edit, archive, restore, a merge "
                                 "that changed it, its conversation deleted), "
                                 "YYYY-MM-DDTHH:MM:SS.ffffffZ. NULL on a row untouched "
                                 "since the column was added, until llm-memex migrate "
                                 "(schema v9) fills it from updated_at")},
    },
    "tombstones": {
        "uri": {"note": "the hard-deleted record's URI"},
        "kind": {"note": "conversation or marginalia"},
        "deleted_at": {"tz": "utc", "note": "YYYY-MM-DDTHH:MM:SS.ffffffZ"},
    },
}

TABLE_NOTES = {
    "conversations": "one row per conversation or agent session",
    "messages": "every message of every branch; a conversation is a tree",
    "content_blobs": "content-addressed storage for >=4 KiB tool_result text (encoding='zlib') and binary media/image/document payloads (encoding='raw'), hydrated transparently by tools",
    "messages_fts": "full-text index of message text (schema v10: contentless-delete mapped via messages_fts_map)",
    "messages_fts_map": "maps messages_fts.rowid (fts_id) to (conversation_id, message_id) on schema v10",
    "notes": "marginalia: personal notes on a conversation or one message",
    "notes_fts": "full-text index of note text: note_id, conversation_id, message_id (UNINDEXED), text",
    "tombstones": ("hard-deleted records (not records themselves). Imports and "
                   "merges do not bring them back (import --force does, for a "
                   "conversation)"),
}

# Said of an FTS5 table whose shadow tables carry an index (schema v9 adds
# messages_fts_content_ids, by `llm-memex migrate`). The shadow tables stay
# hidden; the note says what the index is for.
_FTS_INDEX_NOTE = ("its rows are indexed by id ({names}), so one conversation's "
                   "rows are found by key; FTS5 keeps the index up to date")

TIPS = [
    "Use the search tool for ranked message hits with snippets; it quotes your words safely.",
    "Raw FTS5 in SQL: JOIN messages_fts f ON ... WHERE messages_fts MATCH '\"word1\" \"word2\"'. "
    "Whitespace means AND; OR, NOT, \"phrase\" and prefix* are FTS5 syntax. Quote user text, or "
    "punctuation reads as syntax.",
    "Join FTS hits to messages via messages_fts_map (v10: JOIN messages_fts_map fm ON fm.fts_id = f.rowid JOIN messages m ON m.conversation_id = fm.conversation_id AND m.id = fm.message_id) or directly on v8/v9.",
    "starred_at, pinned_at and archived_at are flags: test IS NOT NULL.",
    "Times are naive strings ('YYYY-MM-DD HH:MM:SS'); see each column's tz before comparing.",
    "Several databases may be configured (get_stats lists them); every tool takes db=<name>, "
    "and get_record resolves a URI across all of them.",
]


def utc_since(database: Database) -> Optional[str]:
    """``schema_version.utc_since``: when a version that writes UTC first
    opened this database for writing (C17 form), or None."""
    try:
        columns = {r["name"] for r in database.execute_sql(
            "SELECT name FROM pragma_table_info('schema_version')")}
        if "utc_since" not in columns:
            return None
        rows = database.execute_sql("SELECT MIN(utc_since) AS since FROM schema_version")
    except sqlite3.Error:
        return None
    return rows[0]["since"] if rows else None


def _set_time(table: str, since: Optional[str]) -> Dict[str, str]:
    """``tz`` and the zone sentence for a time llm-memex sets (``_SET_TIMES``)."""
    if since:
        return {"tz": "utc-naive",
                "zone": (f"set by llm-memex in UTC without an offset since {since}; "
                         "values set before then are local time (not converted)")}
    if table == "notes":
        return {"tz": marginalia.TIME_TZ,
                "zone": ("set by llm-memex in UTC without an offset; notes older "
                         "versions wrote hold local time (not converted)")}
    return {"tz": "local-naive", "zone": _LOCAL}


def _shadow_names(fts_tables: List[str]) -> set:
    return {f"{t}{suffix}" for t in fts_tables for suffix in _FTS_SHADOW_SUFFIXES}


def describe(database: Database, record_kinds: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The C14 ``get_schema`` result for one database."""
    record_kinds = record_kinds or RECORD_TABLES
    objects = database.execute_sql(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE sql IS NOT NULL ORDER BY type DESC, name"
    )
    fts = [o["name"] for o in objects
           if o["type"] == "table" and "using fts5" in (o["sql"] or "").lower()]
    hidden = _shadow_names(fts) | _LEGACY_TABLES
    indexes: Dict[str, List[str]] = {}
    for o in objects:
        if o["type"] == "index":
            indexes.setdefault(o["tbl_name"], []).append(o["sql"])
    since = utc_since(database)
    edit_zone = (f"UTC since {since}, local time before" if since
                 else "in local time (legacy; mixed)")
    tables: Dict[str, Any] = {}
    for o in objects:
        name = o["name"]
        if o["type"] not in ("table", "view") or name in hidden or name.startswith("sqlite_"):
            continue
        is_fts = name in fts
        entry: Dict[str, Any] = {
            "type": "fts5" if is_fts else o["type"],
            "ddl": o["sql"],
        }
        if name in TABLE_NOTES:
            entry["note"] = TABLE_NOTES[name]
        if is_fts:
            shadow_indexes = sorted(
                idx["name"] for idx in objects
                if idx["type"] == "index" and idx["tbl_name"] in _shadow_names([name]))
            if shadow_indexes:
                entry["note"] = "; ".join(part for part in (
                    entry.get("note"),
                    _FTS_INDEX_NOTE.format(names=", ".join(shadow_indexes))) if part)
        if name in record_kinds:
            entry["record_kind"] = record_kinds[name]
        if not is_fts:
            notes = COLUMN_NOTES.get(name, {})
            columns = []
            for col in database.execute_sql(
                "SELECT name, type, \"notnull\", pk FROM pragma_table_xinfo(?)", (name,)
            ):
                column = {
                    "name": col["name"], "type": col["type"],
                    "notnull": bool(col["notnull"]), "pk": bool(col["pk"]),
                }
                column.update(notes.get(col["name"], {}))
                if (name, col["name"]) in _SET_TIMES:
                    zone = _set_time(name, since)
                    column["tz"] = zone["tz"]
                    column["note"] = "; ".join(
                        part for part in (column.get("note"), zone["zone"]) if part)
                elif "{edit_zone}" in column.get("note", ""):
                    column["note"] = column["note"].replace("{edit_zone}", edit_zone)
                columns.append(column)
            entry["columns"] = columns
            if name in indexes:
                entry["indexes"] = indexes[name]
        tables[name] = entry
    return {"tables": tables, "tips": list(TIPS)}
