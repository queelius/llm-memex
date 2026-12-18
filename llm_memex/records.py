"""Record kinds, URIs and ``get_record`` (contract C11, C13, C15).

URIs (``memex/docs/uri-scheme.md``)::

    llm-memex://conversation/<conversation id>[#<fragment>]
    llm-memex://marginalia/<note id>

``note`` is accepted as an alias of ``marginalia`` and never declared.

Fragments on a conversation (positions, not records):

- ``msg=<message id>``: one message, by its stored id (everything after
  ``msg=``, verbatim).
- ``msg-<a>-<b>``: messages *a* to *b* (1-based, inclusive) along the
  conversation's default path, the branch ``get_conversation`` reads by
  default (``path_index`` 0). ``msg-<a>`` is the one message at *a*.
  Positions depend on which branch is the default; ``msg=<id>`` does not, so
  prefer it for anything stored.

Any other fragment is echoed back and not resolved.

One server can serve several databases. A URI names no database:
``get_record`` looks the id up in each, in resolution order, and the first
hit answers (``"db"``; other databases holding the same id are listed in
``"also_in"``). The order is the config's ``resolve_order`` list when it has
one; otherwise the configured order, except that a database whose name has a
``<name>_full`` sibling comes after all the others, so the full-fidelity copy
of a session answers first (contract.md, Q3).

Writes pick a database separately (:func:`write_order`): a new note goes to
the primary when it holds the conversation, and to a ``<name>_full`` copy
only when nothing else does, because those copies are rebuilt from raw
sources and left out of backups.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from arkiv.kit.uri import InvalidURIError, build_uri, not_found, parse_uri

from llm_memex import marginalia, read
from llm_memex.db import Database

ARCHIVE = "llm-memex"


@dataclass(frozen=True)
class RecordKind:
    table: str
    id_column: str
    # Mutation-time column candidates (contract C16), first present wins.
    # conversations.updated_at holds the source's time, not local changes,
    # so a conversation has a change cursor only once modified_at exists.
    # notes.updated_at is the note's edit time (an arkiv merge keeps the
    # bundle's), so notes use modified_at too, and updated_at only on a
    # read-only open of a database no writable open has upgraded yet.
    updated_columns: Tuple[str, ...]


RECORD_KINDS: Dict[str, RecordKind] = {
    "conversation": RecordKind("conversations", "id", ("modified_at",)),
    "marginalia": RecordKind("notes", "id", ("modified_at", "updated_at")),
}
ALIAS_KINDS = {"note": "marginalia"}

# get_record bounds: one message's text, a range's message count and its
# total text.
MESSAGE_CHARS = 4000
RANGE_MESSAGES = 50
RANGE_CHARS = 32 * 1024
PREVIEW_CHARS = 300

_RANGE = re.compile(r"^msg-(\d+)(?:-(\d+))?$")

Databases = Sequence[Tuple[str, Database]]


def resolution_order(dbs: Mapping[str, Database], configured: Optional[Sequence[str]] = None) -> List[str]:
    """Database names in the order ``get_record`` tries them."""
    names = list(dbs)
    if configured:
        first = [n for n in configured if n in dbs]
        return first + [n for n in names if n not in first]
    has_full = {n for n in names if f"{n}_full" in dbs}
    return [n for n in names if n not in has_full] + [n for n in names if n in has_full]


def write_order(dbs: Mapping[str, Database], configured: Optional[Sequence[str]] = None,
                primary: Optional[str] = None) -> List[str]:
    """Database names in the order a new note's database is chosen.

    The config's ``write_order`` list when it has one (unlisted databases
    follow in configured order). Otherwise the primary first, then the
    configured order, with each ``<name>_full`` database whose ``<name>``
    sibling is configured last: a full-fidelity copy is rebuilt from raw
    sources and left out of backups, so a note written only there could be
    lost. The caller picks the first writable database that holds the
    note's conversation.
    """
    names = list(dbs)
    if configured:
        first = [n for n in configured if n in dbs]
        return first + [n for n in names if n not in first]
    head = [primary] if primary in dbs else []
    rest = [n for n in names if n not in head]
    rebuildable = {n for n in rest if n.endswith("_full") and n[:-len("_full")] in dbs}
    return head + [n for n in rest if n not in rebuildable] + [n for n in rest if n in rebuildable]


def _columns(database: Database, table: str) -> set:
    return {r["name"] for r in database.execute_sql(
        "SELECT name FROM pragma_table_info(?)", (table,)
    )}


def kinds_declaration(database: Database) -> Dict[str, Any]:
    """``get_record_kinds``: each kind's table, id column and change cursor."""
    kinds = []
    for kind, spec in RECORD_KINDS.items():
        entry: Dict[str, Any] = {"kind": kind, "table": spec.table, "id_column": spec.id_column}
        present = _columns(database, spec.table)
        updated = next((c for c in spec.updated_columns if c in present), None)
        if updated:
            entry["updated_column"] = updated
        kinds.append(entry)
    return {"kinds": kinds}


def _exists(database: Database, kind: str, raw_id: str) -> bool:
    spec = RECORD_KINDS[kind]
    return bool(database.execute_sql(
        f"SELECT 1 FROM {spec.table} WHERE {spec.id_column} = ?", (raw_id,)
    ))


def holders(dbs: Databases, kind: str, raw_id: str) -> List[Tuple[str, Database]]:
    """The databases (in resolution order) that hold this record."""
    return [(name, db) for name, db in dbs if _exists(db, kind, raw_id)]


class URIError(ValueError):
    """A URI this archive cannot interpret: ``code`` is the C13 error name."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail

    def payload(self) -> Dict[str, str]:
        return {"error": self.code, "detail": self.detail}


def parse(uri: str) -> Tuple[str, str, Optional[str]]:
    """``(canonical kind, raw id, fragment)`` of an llm-memex URI."""
    try:
        parsed = parse_uri(uri)
    except InvalidURIError as e:
        raise URIError("invalid_uri", str(e)) from None
    if parsed.archive != ARCHIVE:
        raise URIError("wrong_archive", f"this server resolves {ARCHIVE}:// URIs, not {parsed.archive}://")
    kind = ALIAS_KINDS.get(parsed.kind, parsed.kind)
    if kind not in RECORD_KINDS:
        raise URIError("unknown_kind", f"valid kinds: {', '.join(RECORD_KINDS)}")
    return kind, parsed.id, parsed.fragment


def parse_fragment(fragment: Optional[str]) -> Optional[Tuple[str, Any, Any]]:
    """``("message", id, None)``, ``("range", a, b)``, or None (not ours)."""
    if not fragment:
        return None
    if fragment.startswith("msg="):
        return ("message", fragment[4:], None)
    match = _RANGE.match(fragment)
    if match:
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        return ("range", start, end)
    return None


def _message_segment(database: Database, conversation_id: str, message_id: str) -> Dict[str, Any]:
    rows = read.fetch_messages(database, conversation_id, [message_id])
    if message_id not in rows:
        return {"segment": None, "segment_error": "no message with that id in this conversation"}
    view = read.message_view(rows[message_id], conversation_id, MESSAGE_CHARS)
    view["type"] = "message"
    return {"segment": view}


def _range_segment(database: Database, conversation_id: str, start: int, end: int) -> Dict[str, Any]:
    if start < 1 or end < start:
        return {"segment": None,
                "segment_error": "a range is msg-<a>-<b> with 1 <= a <= b"}
    path = read.Tree.load(database, conversation_id).default_path()
    if start > len(path):
        return {"segment": None,
                "segment_error": f"the default path has {len(path)} messages"}
    last = min(end, len(path), start + RANGE_MESSAGES - 1)
    ids = path[start - 1:last]
    rows = read.fetch_messages(database, conversation_id, ids)
    messages, budget, truncated = [], RANGE_CHARS, last < min(end, len(path))
    for position, mid in enumerate(ids, start=start):
        if budget <= 0:
            truncated = True
            break
        view = read.message_view(rows[mid], conversation_id, min(MESSAGE_CHARS, budget))
        budget -= len(view["text"])
        view["position"] = position
        messages.append(view)
    return {"segment": {
        "type": "messages",
        "path_index": 0,
        "path_length": len(path),
        "start": start,
        "end": start + len(messages) - 1,
        "messages": messages,
        "truncated": truncated,
    }}


def conversation_record(database: Database, conversation_id: str) -> Dict[str, Any]:
    """A conversation's metadata, bounded: previews instead of every message."""
    row = database.execute_sql(
        "SELECT id, title, source, model, summary, message_count, created_at, "
        "updated_at, starred_at, pinned_at, archived_at, parent_conversation_id, "
        "sensitive, metadata FROM conversations WHERE id = ?", (conversation_id,)
    )[0]
    try:
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
    except ValueError:
        metadata = {}
    tags = [t["tag"] for t in database.execute_sql(
        "SELECT tag FROM tags WHERE conversation_id = ? ORDER BY tag", (conversation_id,)
    )]
    children = database.execute_sql(
        "SELECT COUNT(*) AS n FROM conversations WHERE parent_conversation_id = ?",
        (conversation_id,),
    )[0]["n"]
    parent = row["parent_conversation_id"]
    return {
        "id": row["id"],
        "title": row["title"],
        "source": row["source"],
        "model": row["model"],
        "summary": row["summary"],
        "message_count": row["message_count"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "starred_at": row["starred_at"],
        "pinned_at": row["pinned_at"],
        "archived_at": row["archived_at"],
        "sensitive": bool(row["sensitive"]),
        "parent_uri": marginalia.conversation_uri(parent) if parent else None,
        "child_conversations": children,
        "tags": tags,
        "enrichments": database.get_enrichments(conversation_id),
        "metadata": metadata,
        "marginalia_count": marginalia.count(database, conversation_id=conversation_id),
        "first_message": read.first_message_preview(database, conversation_id, PREVIEW_CHARS),
        "last_message": read.first_message_preview(database, conversation_id, PREVIEW_CHARS, last=True),
        "read_more": ("get_conversation(id, db, path_index=0, offset, limit) pages the "
                      "messages; get_context reads around one message"),
    }


def get_record(dbs: Databases, uri: str) -> Dict[str, Any]:
    """Resolve *uri* across *dbs* (in order); the C13/C15 result shape."""
    try:
        kind, raw_id, fragment = parse(uri)
    except URIError as e:
        return e.payload()
    found = holders(dbs, kind, raw_id)
    if not found:
        return not_found(uri)
    name, database = found[0]
    if kind == "conversation":
        record = conversation_record(database, raw_id)
    else:
        record = marginalia.to_record(marginalia.get_row(database, raw_id))
    head: Dict[str, Any] = {"uri": build_uri(ARCHIVE, kind, raw_id), "kind": kind}
    if fragment:
        head["fragment"] = fragment
    head.update({k: v for k, v in record.items() if k not in ("uri", "kind")})
    head["db"] = name
    if len(found) > 1:
        head["also_in"] = [n for n, _ in found[1:]]
        if kind == "conversation":
            # A note lives in one database, not always the one that answered
            # (see write_order): count the conversation's notes in each.
            head["marginalia_count"] = sum(
                marginalia.count(d, conversation_id=raw_id) for _, d in found)
    if kind == "conversation":
        parsed = parse_fragment(fragment)
        if parsed and parsed[0] == "message":
            head.update(_message_segment(database, raw_id, parsed[1]))
        elif parsed and parsed[0] == "range":
            head.update(_range_segment(database, raw_id, parsed[1], parsed[2]))
    return head
