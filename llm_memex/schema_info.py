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

from typing import Any, Dict, List, Optional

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

COLUMN_NOTES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "conversations": {
        "id": {"note": "llm-memex://conversation/<id>; the platform's conversation or session id"},
        "source": {"note": "importer family: openai, anthropic, gemini, claude_code, codex, agy, copilot"},
        "message_count": {"note": "messages stored for this conversation (all branches)"},
        "created_at": {"tz": "utc-naive", "note": _SOURCE_UTC},
        "updated_at": {
            "tz": "utc-naive",
            "note": ("the source's last activity, UTC without an offset. Edits "
                     "through update_conversations and append_message also set "
                     "it, in local time (legacy; mixed). Not a change cursor"),
        },
        "modified_at": {"tz": "utc", "change_cursor": True,
                        "note": "last local change (import, edit, archive, restore)"},
        "starred_at": {"tz": "local-naive", "note": f"{_FLAG}; {_LOCAL}"},
        "pinned_at": {"tz": "local-naive", "note": f"{_FLAG}; {_LOCAL}"},
        "archived_at": {
            "tz": "local-naive", "soft_delete": True,
            "note": (f"{_FLAG}; {_LOCAL}. Archived conversations stay visible "
                     "in local reads (filter with archived_at IS NULL) and are "
                     "left out of published exports"),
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
        "created_at": {"tz": "local-naive", "note": _LOCAL},
    },
    "provenance": {
        "source_type": {"note": "the importer that wrote the conversation (e.g. claude_code_full)"},
        "source_file": {"note": "absolute path of the imported file on this host"},
        "imported_at": {"tz": "local-naive", "note": _LOCAL},
        "importer_version": {"note": "<importer>@<IMPORTER_REVISION>"},
        "source_format": {"note": "the on-disk layout the importer read, e.g. codex-rollout/2"},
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
        "created_at": {"tz": "local-naive", "note": _LOCAL},
        "updated_at": {"tz": "local-naive", "change_cursor": True,
                       "note": f"bumped on edit, archive and restore; {_LOCAL}"},
        "archived_at": {"tz": "utc", "soft_delete": True,
                        "note": "NULL = active. Written as YYYY-MM-DDTHH:MM:SS.ffffffZ"},
    },
    "tombstones": {
        "uri": {"note": "the hard-deleted record's URI"},
        "deleted_at": {"tz": "utc", "note": "YYYY-MM-DDTHH:MM:SS.ffffffZ"},
    },
}

TABLE_NOTES = {
    "conversations": "one row per conversation or agent session",
    "messages": "every message of every branch; a conversation is a tree",
    "messages_fts": "full-text index of message text: conversation_id and message_id (UNINDEXED), text",
    "notes": "marginalia: personal notes on a conversation or one message",
    "notes_fts": "full-text index of note text: note_id, conversation_id, message_id (UNINDEXED), text",
    "tombstones": "hard-deleted records (not records themselves)",
}

TIPS = [
    "Use the search tool for ranked message hits with snippets; it quotes your words safely.",
    "Raw FTS5 in SQL: JOIN messages_fts f ON ... WHERE messages_fts MATCH '\"word1\" \"word2\"'. "
    "Whitespace means AND; OR, NOT, \"phrase\" and prefix* are FTS5 syntax. Quote user text, or "
    "punctuation reads as syntax.",
    "Join FTS hits to messages with m.conversation_id = f.conversation_id AND m.id = f.message_id.",
    "starred_at, pinned_at and archived_at are flags: test IS NOT NULL.",
    "Times are naive strings ('YYYY-MM-DD HH:MM:SS'); see each column's tz before comparing.",
    "Several databases may be configured (get_stats lists them); every tool takes db=<name>, "
    "and get_record resolves a URI across all of them.",
]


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
                columns.append(column)
            entry["columns"] = columns
            if name in indexes:
                entry["indexes"] = indexes[name]
        tables[name] = entry
    return {"tables": tables, "tips": list(TIPS)}
