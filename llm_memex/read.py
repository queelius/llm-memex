"""Read-side queries behind the MCP tools: search, context, listing, stats.

Nothing here writes. Queries that can take long on a large archive (ranked
search over every message, filtered listing) run through ``arkiv.kit.sql``'s
bounded read-only runner on a separate ``mode=ro`` connection, so a slow one
stops at a deadline instead of freezing the server. Primary-key lookups use
the database's own connection.

Time columns are naive ``YYYY-MM-DD HH:MM:SS`` strings (see
``schema_info``, which gives each column's zone): importers store source
times in UTC. Times llm-memex stamps itself (stars, edits, notes) are UTC
from the first writable open by a version that writes UTC
(``schema_version.utc_since``) and local time before; notes' times are read
as UTC. A time a caller passes is rewritten in the column's form by
:func:`to_column_time` before any string comparison (contract C17).
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from arkiv.kit.fts import fts_literal, fts_terms, quote_term
from arkiv.kit.sql import ReadOnlyQueryError, run_readonly

from llm_memex.db import Database, _fmt_dt, _parse_dt
from llm_memex.marginalia import conversation_uri

# Bounds a tool documents in its description (contract C23).
SEARCH_DEFAULT, SEARCH_MAX = 20, 100
LIST_DEFAULT, LIST_MAX = 50, 200
CONTEXT_MAX_STEPS = 50
TEXT_DEFAULT_CHARS, TEXT_MAX_CHARS = 2000, 20000
# Deadline for one bounded read (seconds). Ranked search over a multi-GB
# archive is the slow case.
READ_DEADLINE_S = 10.0

_SNIPPET_OPEN, _SNIPPET_CLOSE, _SNIPPET_ELLIPSIS, _SNIPPET_TOKENS = "«", "»", "…", 16


class ReadError(ValueError):
    """A read request that cannot be served; the message is safe to show."""


# --------------------------------------------------------------------------
# Times
# --------------------------------------------------------------------------


def to_column_time(value: str, tz: str, name: str = "time") -> str:
    """Rewrite a caller's ISO 8601 date or time in a naive column's form.

    *tz* is the column's convention: ``"utc-naive"`` (an aware value is
    converted to UTC; a naive one is taken as UTC) or ``"local-naive"`` (an
    aware value is converted to local time; a naive one is taken as local).
    A bare date means its midnight.
    """
    if not isinstance(value, str) or not value.strip():
        raise ReadError(f"{name} must be an ISO 8601 date or time")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ReadError(
            f"{name} must be an ISO 8601 date or time, e.g. 2026-12-01 or "
            f"2026-12-01T14:00:00Z; got {value[:40]!r}"
        ) from None
    if parsed.tzinfo is not None:
        if tz == "utc-naive":
            parsed = parsed.astimezone(timezone.utc)
        else:
            parsed = parsed.astimezone()
        parsed = parsed.replace(tzinfo=None)
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------
# Bounded reads and cursors
# --------------------------------------------------------------------------


def bounded_rows(
    database: Database, sql: str, params: Sequence[Any] = (), *,
    limit: int, deadline_s: float | None = None,
) -> List[Dict[str, Any]]:
    """Rows of a read query, at most *limit*, stopped at a deadline.

    A deadline before the first row raises ReadError. (A deadline after some
    rows cannot happen for the ORDER BY queries here: SQLite sorts every
    match before it returns the first.)
    """
    if deadline_s is None:
        deadline_s = READ_DEADLINE_S
    if database.db_path == ":memory:":
        # No second connection to an in-memory database (tests only).
        return database.execute_sql(sql, tuple(params))[:limit]
    try:
        envelope = run_readonly(
            database.db_path, sql, list(params), limit=limit,
            default_limit=limit, max_limit=max(limit, 1),
            max_bytes=None, deadline_s=deadline_s,
        )
    except ReadOnlyQueryError as e:
        if e.code == "deadline":
            raise ReadError(
                f"the query took longer than {deadline_s:g} s; narrow it "
                "(conversation_id, source, a date range, or more words)"
            ) from None
        raise ReadError(str(e)) from None
    return envelope["rows"]


def _fingerprint(*parts: Any) -> str:
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def encode_cursor(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str, fingerprint: str) -> Dict[str, Any]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
    except (ValueError, UnicodeDecodeError):
        raise ReadError("cursor is not valid; pass next_cursor unchanged") from None
    if not isinstance(payload, dict) or payload.get("f") != fingerprint:
        raise ReadError(
            "cursor belongs to a different query; repeat the same arguments "
            "with next_cursor, or start again without a cursor"
        )
    return payload


def clamp(value: Optional[int], default: int, maximum: int) -> int:
    if value is None:
        return default
    return max(1, min(int(value), maximum))


# --------------------------------------------------------------------------
# Message text
# --------------------------------------------------------------------------


def _block_text(block: Any) -> str:
    if not isinstance(block, dict):
        return str(block)
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text") or "")
    if kind == "thinking":
        return "[thinking] " + str(block.get("text") or block.get("thinking") or "")
    if kind == "tool_use":
        args = json.dumps(block.get("input"), ensure_ascii=False, default=str)
        return f"[tool_use {block.get('name') or ''}] {args}"
    if kind == "tool_result":
        inner = block.get("content")
        if isinstance(inner, list):
            inner = "\n".join(_block_text(b) for b in inner)
        elif not isinstance(inner, str):
            inner = json.dumps(inner, ensure_ascii=False, default=str)
        return "[tool_result] " + (inner or "")
    if kind == "media":
        label = block.get("filename") or block.get("media_type") or "attachment"
        return f"[media: {label}]"
    return f"[{kind or 'block'}]"


def render_text(content: Any, max_chars: int) -> Tuple[str, bool]:
    """A message's content as plain text, cut at *max_chars*.

    Text blocks as they are; other blocks (thinking, tool calls and
    results, media) as short bracketed lines, so an agent session's tool
    traffic stays readable.
    """
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            pass
    if isinstance(content, list):
        text = "\n".join(t for t in (_block_text(b) for b in content) if t)
    else:
        text = "" if content is None else str(content)
    if len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def block_types(content: Any) -> List[str]:
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return []
    if not isinstance(content, list):
        return []
    seen: List[str] = []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind and kind not in seen:
            seen.append(kind)
    return seen


# --------------------------------------------------------------------------
# Tree structure
# --------------------------------------------------------------------------


class Tree:
    """A conversation's message tree from ids and parent ids only (no content).

    Children keep load order (``created_at, rowid``), as
    ``Database.load_conversation`` builds them, so :meth:`default_path`
    equals ``Conversation.get_all_paths()[0]`` without the quadratic path
    enumeration.
    """

    def __init__(self, rows: Iterable[Dict[str, Any]]):
        self.order: List[str] = []
        self.parent: Dict[str, Optional[str]] = {}
        self.children: Dict[Optional[str], List[str]] = {}
        for row in rows:
            mid, pid = row["id"], row["parent_id"]
            self.order.append(mid)
            self.parent[mid] = pid
            self.children.setdefault(pid, []).append(mid)

    @classmethod
    def load(cls, database: Database, conversation_id: str) -> "Tree":
        return cls(database.execute_sql(
            "SELECT id, parent_id FROM messages WHERE conversation_id = ? "
            "ORDER BY created_at, rowid", (conversation_id,),
        ))

    def roots(self) -> List[str]:
        """Real roots, then messages whose parent is missing (orphans)."""
        roots = [m for m in self.order if self.parent[m] is None]
        seen = set(roots)
        for mid in self.order:
            pid = self.parent[mid]
            if pid is not None and pid not in self.parent and mid not in seen:
                roots.append(mid)
                seen.add(mid)
        return roots

    def first_child(self, mid: str, exclude: set) -> Optional[str]:
        for child in self.children.get(mid, ()):
            if child not in exclude:
                return child
        return None

    def default_path(self) -> List[str]:
        roots = self.roots()
        if not roots:
            return []
        path = [roots[0]]
        on_path = {roots[0]}
        while True:
            nxt = self.first_child(path[-1], on_path)
            if nxt is None:
                return path
            path.append(nxt)
            on_path.add(nxt)


def fetch_messages(
    database: Database, conversation_id: str, ids: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    """Message rows by id (content included), in chunks of 500 ids."""
    from llm_memex.blobs import hydrate_message_rows

    found: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(ids), 500):
        chunk = list(ids[start:start + 500])
        marks = ",".join("?" for _ in chunk)
        rows = database.execute_sql(
            "SELECT id, role, parent_id, model, created_at, sensitive, content "
            f"FROM messages WHERE conversation_id = ? AND id IN ({marks})",
            (conversation_id, *chunk),
        )
        for row in hydrate_message_rows(database.conn, rows):
            found[row["id"]] = row
    return found


def message_view(row: Dict[str, Any], conversation_id: str, max_chars: int) -> Dict[str, Any]:
    text, truncated = render_text(row["content"], max_chars)
    return {
        "id": row["id"],
        "uri": conversation_uri(conversation_id, row["id"]),
        "role": row["role"],
        "created_at": row["created_at"],
        "parent_id": row["parent_id"],
        "sensitive": bool(row.get("sensitive")),
        "blocks": block_types(row["content"]),
        "text": text,
        "text_truncated": truncated,
    }


# --------------------------------------------------------------------------
# Search (message level)
# --------------------------------------------------------------------------


def _make_snippet(content: Any, terms: Sequence[str]) -> str:
    """Build a short excerpt with ``_SNIPPET_OPEN``/``_SNIPPET_CLOSE`` around matching terms."""
    import re

    if isinstance(content, str):
        try:
            blocks = json.loads(content)
        except ValueError:
            blocks = None
    else:
        blocks = content
    if isinstance(blocks, list):
        text = "\n".join(
            str(b["text"]) for b in blocks
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        )
    else:
        text = "" if content is None else str(content)
    if not text:
        return ""
    tokens = [t for t in terms if t]
    match = None
    if tokens:
        pat = re.compile("|".join(re.escape(t) for t in tokens), re.IGNORECASE)
        match = pat.search(text)
    else:
        pat = None
    window = _SNIPPET_TOKENS * 8
    if match is None:
        excerpt = text[:window]
        return excerpt + (_SNIPPET_ELLIPSIS if len(text) > window else "")
    start = max(0, match.start() - window // 3)
    end = min(len(text), start + window)
    if start > 0:
        sp = text.find(" ", start, match.start())
        if sp != -1:
            start = sp + 1
    if end < len(text):
        sp = text.rfind(" ", match.end(), end)
        if sp != -1:
            end = sp
    excerpt = text[start:end]
    if pat is not None:
        excerpt = pat.sub(lambda m: f"{_SNIPPET_OPEN}{m.group(0)}{_SNIPPET_CLOSE}", excerpt)
    prefix = _SNIPPET_ELLIPSIS if start > 0 else ""
    suffix = _SNIPPET_ELLIPSIS if end < len(text) else ""
    return f"{prefix}{excerpt}{suffix}"


def search_messages(
    database: Database,
    query: str,
    *,
    conversation_id: Optional[str] = None,
    role: Optional[str] = None,
    source: Optional[str] = None,
    after: Optional[str] = None,
    before: Optional[str] = None,
    archived: Optional[bool] = None,
    raw_fts: bool = False,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Ranked message hits (bm25), with snippets, one page at a time.

    The words are matched as FTS literals, all of them (C22). When nothing
    matches all the words, the same quoted words are matched with OR, and
    the result says ``"fallback": "or"``. ``raw_fts`` passes FTS5 syntax
    through unchanged (no fallback).
    """
    page = clamp(limit, SEARCH_DEFAULT, SEARCH_MAX)
    filters = (conversation_id, role, source, after, before, archived)
    fingerprint = _fingerprint("search", query, raw_fts, *filters)
    offset, mode = 0, "and"
    if cursor:
        state = decode_cursor(cursor, fingerprint)
        offset, mode = int(state.get("o", 0)), state.get("m", "and")

    if raw_fts:
        expression = fts_literal(query, raw=True)
    else:
        terms = fts_terms(query)
        expression = (
            " OR ".join(quote_term(t) for t in terms) if mode == "or"
            else fts_literal(query)
        ) if terms else None
    if expression is None:
        return {"hits": [], "has_more": False, "next_cursor": None}

    v10 = database.fts_is_v10()
    conds = ["messages_fts MATCH ?"]
    params: List[Any] = [expression]
    if conversation_id:
        conds.append(("fm.conversation_id = ?" if v10 else "f.conversation_id = ?"))
        params.append(conversation_id)
    if role:
        conds.append("m.role = ?")
        params.append(role)
    if source:
        conds.append("c.source = ?")
        params.append(source)
    if after:
        conds.append("m.created_at >= ?")
        params.append(to_column_time(after, "utc-naive", "after"))
    if before:
        conds.append("m.created_at < ?")
        params.append(to_column_time(before, "utc-naive", "before"))
    if archived is True:
        conds.append("c.archived_at IS NOT NULL")
    elif archived is False:
        conds.append("c.archived_at IS NULL")
    if v10:
        sql = (
            "SELECT fm.conversation_id AS conversation_id, fm.message_id AS message_id, "
            "bm25(messages_fts) AS rank, m.content AS content, "
            "m.role AS role, m.created_at AS created_at, m.sensitive AS message_sensitive, "
            "c.title AS title, c.source AS source, c.archived_at AS archived_at, "
            "c.sensitive AS conversation_sensitive "
            "FROM messages_fts f "
            "JOIN messages_fts_map fm ON fm.fts_id = f.rowid "
            "JOIN messages m ON m.conversation_id = fm.conversation_id AND m.id = fm.message_id "
            "JOIN conversations c ON c.id = fm.conversation_id "
            f"WHERE {' AND '.join(conds)} "
            "ORDER BY rank, f.rowid LIMIT ? OFFSET ?"
        )
    else:
        sql = (
            "SELECT f.conversation_id AS conversation_id, f.message_id AS message_id, "
            "bm25(messages_fts) AS rank, "
            f"snippet(messages_fts, 2, '{_SNIPPET_OPEN}', '{_SNIPPET_CLOSE}', "
            f"'{_SNIPPET_ELLIPSIS}', {_SNIPPET_TOKENS}) AS snippet, "
            "m.role AS role, m.created_at AS created_at, m.sensitive AS message_sensitive, "
            "c.title AS title, c.source AS source, c.archived_at AS archived_at, "
            "c.sensitive AS conversation_sensitive "
            "FROM messages_fts f "
            "JOIN messages m ON m.conversation_id = f.conversation_id AND m.id = f.message_id "
            "JOIN conversations c ON c.id = f.conversation_id "
            f"WHERE {' AND '.join(conds)} "
            "ORDER BY rank, f.rowid LIMIT ? OFFSET ?"
        )
    rows = bounded_rows(database, sql, [*params, page + 1, offset], limit=page + 1)
    fallback = mode == "or"
    if not rows and not cursor and not raw_fts and mode == "and" and len(fts_terms(query)) > 1:
        params[0] = " OR ".join(quote_term(t) for t in fts_terms(query))
        rows = bounded_rows(database, sql, [*params, page + 1, 0], limit=page + 1)
        mode, fallback = "or", True

    has_more = len(rows) > page
    snippet_terms = fts_terms(query) if v10 else ()
    hits = []
    for row in rows[:page]:
        snippet = _make_snippet(row["content"], snippet_terms) if v10 else row["snippet"]
        hits.append({
            "uri": conversation_uri(row["conversation_id"], row["message_id"]),
            "conversation_uri": conversation_uri(row["conversation_id"]),
            "conversation_id": row["conversation_id"],
            "message_id": row["message_id"],
            "title": row["title"],
            "source": row["source"],
            "role": row["role"],
            "created_at": row["created_at"],
            "snippet": snippet,
            "score": round(-float(row["rank"] or 0.0), 6),
            "archived": row["archived_at"] is not None,
            "sensitive": bool(row["message_sensitive"] or row["conversation_sensitive"]),
        })
    result: Dict[str, Any] = {
        "hits": hits,
        "has_more": has_more,
        "next_cursor": encode_cursor(
            {"f": fingerprint, "o": offset + len(hits), "m": mode}
        ) if has_more else None,
    }
    if fallback:
        result["fallback"] = "or"
    return result


# --------------------------------------------------------------------------
# Context around a message
# --------------------------------------------------------------------------


def context_window(
    database: Database, conversation_id: str, message_id: str, *,
    before: int = 2, after: int = 2, max_chars: int = TEXT_DEFAULT_CHARS,
) -> Optional[Dict[str, Any]]:
    """Up to *before* ancestors and *after* continuations of one message.

    Ancestors follow ``parent_id``; continuations follow the first child
    (the branch ``get_conversation`` reads by default). None when the
    message is not in the conversation.
    """
    tree = Tree.load(database, conversation_id)
    if message_id not in tree.parent:
        return None
    up: List[str] = []
    seen = {message_id}
    cur = tree.parent[message_id]
    while cur is not None and cur in tree.parent and cur not in seen and len(up) < before:
        up.append(cur)
        seen.add(cur)
        cur = tree.parent[cur]
    has_before = cur is not None and cur in tree.parent and cur not in seen
    up.reverse()
    down: List[str] = []
    cur = message_id
    while len(down) < after:
        nxt = tree.first_child(cur, seen)
        if nxt is None:
            break
        down.append(nxt)
        seen.add(nxt)
        cur = nxt
    has_after = tree.first_child(cur, seen) is not None
    ids = up + [message_id] + down
    rows = fetch_messages(database, conversation_id, ids)
    messages = []
    for mid in ids:
        view = message_view(rows[mid], conversation_id, max_chars)
        view["is_target"] = mid == message_id
        view["siblings"] = max(0, len(tree.children.get(tree.parent[mid], ())) - 1)
        messages.append(view)
    return {
        "conversation_uri": conversation_uri(conversation_id),
        "message_uri": conversation_uri(conversation_id, message_id),
        "messages": messages,
        "has_before": has_before,
        "has_after": has_after,
    }


# --------------------------------------------------------------------------
# One conversation: metadata and paths
# --------------------------------------------------------------------------


def conversation_metadata(
    database: Database, conversation_id: str, conv: Any = None,
) -> Optional[Dict[str, Any]]:
    """A conversation's metadata with boolean flags, tags, enrichments and
    provenance; None when it does not exist.

    With *conv* (an already loaded ``Conversation``) its fields are used;
    without, only the ``conversations`` row is read (no message content), so
    a write tool can report the result of its change cheaply. Both give the
    same dict.
    """
    if conv is None:
        rows = database.execute_sql(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        )
        if not rows:
            return None
        row = rows[0]
        count = database.execute_sql(
            "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )[0]["n"]
        meta = {
            "id": row["id"],
            "title": row["title"],
            "source": row["source"],
            "model": row["model"],
            "summary": row["summary"],
            "message_count": count,
            "created_at": _fmt_dt(_parse_dt(row["created_at"]) or datetime.now()),
            "updated_at": _fmt_dt(_parse_dt(row["updated_at"]) or datetime.now()),
            "parent_conversation_id": row["parent_conversation_id"],
            "starred": row["starred_at"] is not None,
            "pinned": row["pinned_at"] is not None,
            "archived": row["archived_at"] is not None,
            "sensitive": bool(row["sensitive"]),
            "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
        }
    else:
        meta = {
            "id": conv.id,
            "title": conv.title,
            "source": conv.source,
            "model": conv.model,
            "summary": conv.summary,
            "message_count": conv.message_count,
            "created_at": _fmt_dt(conv.created_at),
            "updated_at": _fmt_dt(conv.updated_at),
            "parent_conversation_id": conv.parent_conversation_id,
            "starred": conv.starred_at is not None,
            "pinned": conv.pinned_at is not None,
            "archived": conv.archived_at is not None,
            "sensitive": conv.sensitive,
            "metadata": conv.metadata,
        }
    tags = [
        t["tag"] for t in database.execute_sql(
            "SELECT tag FROM tags WHERE conversation_id=?", (conversation_id,)
        )
    ]
    # Key order as get_conversation has always returned it.
    ordered = {k: meta[k] for k in (
        "id", "title", "source", "model", "summary", "message_count",
        "created_at", "updated_at", "parent_conversation_id", "starred",
        "pinned", "archived", "sensitive")}
    ordered["tags"] = tags
    ordered["metadata"] = meta["metadata"]
    ordered["enrichments"] = database.get_enrichments(conversation_id)
    ordered["provenance"] = database.get_provenance(conversation_id)
    return ordered


def path_summaries(conv: Any) -> List[Dict[str, Any]]:
    """Every path of a loaded conversation: index, length, first and last
    message (as ``Database.list_paths`` returns them, without a reload)."""
    result = []
    for i, path in enumerate(conv.get_all_paths()):
        first = path[0] if path else None
        last = path[-1] if path else None
        result.append({
            "index": i,
            "message_count": len(path),
            "first_message": {
                "id": first.id, "role": first.role, "preview": first.get_text()[:100],
            } if first else None,
            "last_message": {
                "id": last.id, "role": last.role, "preview": last.get_text()[:100],
            } if last else None,
            "leaf_id": last.id if last else None,
        })
    return result


def path_messages(
    conv: Any, *, path_index: Optional[int] = None,
    leaf_message_id: Optional[str] = None, offset: int = 0,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """One path's messages of a loaded conversation, sliced (as
    ``Database.get_path_messages`` returns them, without a reload).

    The path ends at *leaf_message_id*, else it is path *path_index*, else
    the first path. Raises ReadError for an unknown leaf or index.
    """
    if leaf_message_id:
        path = conv.get_path(leaf_message_id)
        if path is None:
            raise ReadError(f"Message not found: {leaf_message_id}")
    else:
        paths = conv.get_all_paths()
        if path_index is not None:
            if path_index < 0 or path_index >= len(paths):
                raise ReadError(f"Path index out of range: {path_index}")
            path = paths[path_index]
        else:
            path = paths[0] if paths else []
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


# --------------------------------------------------------------------------
# Listing conversations
# --------------------------------------------------------------------------

_SORTS = {"updated": "updated_at", "created": "created_at"}


def list_conversations(
    database: Database,
    *,
    ids: Optional[Sequence[str]] = None,
    source: Optional[str] = None,
    model: Optional[str] = None,
    tag: Optional[str] = None,
    title: Optional[str] = None,
    search: Optional[str] = None,
    raw_fts: bool = False,
    starred: Optional[bool] = None,
    pinned: Optional[bool] = None,
    archived: Optional[bool] = None,
    sensitive: Optional[bool] = None,
    after: Optional[str] = None,
    before: Optional[str] = None,
    updated_after: Optional[str] = None,
    updated_before: Optional[str] = None,
    sort: str = "updated",
    preview: bool = False,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Conversations newest first (by ``updated_at`` or ``created_at``), keyset-paged."""
    if sort not in _SORTS:
        raise ReadError(f"sort must be one of: {', '.join(_SORTS)}")
    column = _SORTS[sort]
    page = clamp(limit, LIST_DEFAULT, LIST_MAX)
    args = (ids, source, model, tag, title, search, raw_fts, starred, pinned,
            archived, sensitive, after, before, updated_after, updated_before, sort)
    fingerprint = _fingerprint("list", *args)

    conds: List[str] = []
    params: List[Any] = []
    if ids:
        marks = ",".join("?" for _ in ids)
        conds.append(f"c.id IN ({marks})")
        params.extend(ids)
    for value, sql in ((source, "c.source = ?"), (model, "c.model = ?")):
        if value:
            conds.append(sql)
            params.append(value)
    if tag:
        conds.append("EXISTS (SELECT 1 FROM tags t WHERE t.conversation_id = c.id AND t.tag = ?)")
        params.append(tag)
    if title:
        escaped = title.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        conds.append("c.title LIKE ? ESCAPE '\\'")
        params.append(f"%{escaped}%")
    if search is not None:
        expression = fts_literal(search, raw=raw_fts)
        if expression is None:
            return {"conversations": [], "has_more": False, "next_cursor": None}
        if database.fts_is_v10():
            conds.append(
                "c.id IN (SELECT fm.conversation_id FROM messages_fts f "
                "JOIN messages_fts_map fm ON fm.fts_id = f.rowid "
                "WHERE messages_fts MATCH ?)"
            )
        else:
            conds.append(
                "c.id IN (SELECT conversation_id FROM messages_fts WHERE messages_fts MATCH ?)"
            )
        params.append(expression)
    for flag, col in ((starred, "starred_at"), (pinned, "pinned_at"), (archived, "archived_at")):
        if flag is True:
            conds.append(f"c.{col} IS NOT NULL")
        elif flag is False:
            conds.append(f"c.{col} IS NULL")
    if sensitive is not None:
        conds.append("c.sensitive = ?")
        params.append(1 if sensitive else 0)
    for value, op, col, name in (
        (after, ">=", "created_at", "after"), (before, "<", "created_at", "before"),
        (updated_after, ">=", "updated_at", "updated_after"),
        (updated_before, "<", "updated_at", "updated_before"),
    ):
        if value:
            conds.append(f"c.{col} {op} ?")
            params.append(to_column_time(value, "utc-naive", name))
    if cursor:
        state = decode_cursor(cursor, fingerprint)
        conds.append(f"(c.{column} < ? OR (c.{column} = ? AND c.id < ?))")
        params.extend([state["v"], state["v"], state["id"]])
    where = " AND ".join(conds) if conds else "1=1"
    rows = bounded_rows(
        database,
        "SELECT c.id AS id, c.title AS title, c.source AS source, c.model AS model, "
        "c.summary AS summary, c.message_count AS message_count, "
        "c.created_at AS created_at, c.updated_at AS updated_at, "
        "c.starred_at AS starred_at, c.pinned_at AS pinned_at, "
        "c.archived_at AS archived_at, c.sensitive AS sensitive, "
        "c.parent_conversation_id AS parent_conversation_id, "
        "(SELECT group_concat(t.tag, char(31)) FROM tags t "
        " WHERE t.conversation_id = c.id) AS tags "
        f"FROM conversations c WHERE {where} "
        f"ORDER BY c.{column} DESC, c.id DESC LIMIT ?",
        [*params, page + 1], limit=page + 1,
    )
    has_more = len(rows) > page
    rows = rows[:page]
    items = []
    for row in rows:
        item = {
            "uri": conversation_uri(row["id"]),
            "id": row["id"],
            "title": row["title"],
            "source": row["source"],
            "model": row["model"],
            "summary": row["summary"],
            "message_count": row["message_count"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "starred": row["starred_at"] is not None,
            "pinned": row["pinned_at"] is not None,
            "archived_at": row["archived_at"],
            "sensitive": bool(row["sensitive"]),
            "parent_uri": (conversation_uri(row["parent_conversation_id"])
                           if row["parent_conversation_id"] else None),
            "tags": sorted(row["tags"].split("\x1f")) if row["tags"] else [],
        }
        if preview:
            item["preview"] = first_message_preview(database, row["id"], 200)
        items.append(item)
    next_cursor = None
    if has_more and rows:
        last = rows[-1]
        next_cursor = encode_cursor({"f": fingerprint, "v": last[column], "id": last["id"]})
    return {"conversations": items, "has_more": has_more, "next_cursor": next_cursor}


def first_message_preview(
    database: Database, conversation_id: str, max_chars: int, last: bool = False,
) -> Optional[Dict[str, Any]]:
    from llm_memex.blobs import hydrate_content_json

    order = "DESC" if last else "ASC"
    rows = database.execute_sql(
        "SELECT id, role, content FROM messages WHERE conversation_id = ? "
        f"ORDER BY created_at {order}, rowid {order} LIMIT 1",
        (conversation_id,),
    )
    if not rows:
        return None
    raw = rows[0]["content"]
    content = (
        hydrate_content_json(database.conn, raw, include_media=False)
        if isinstance(raw, str)
        else raw
    )
    text, truncated = render_text(content, max_chars)
    return {"id": rows[0]["id"], "role": rows[0]["role"], "text": text,
            "text_truncated": truncated}


# --------------------------------------------------------------------------
# Statistics and import status
# --------------------------------------------------------------------------

_STATS_TTL_S = 30.0
_MODULE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_stats_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_TOP = 20


def _top(database: Database, column: str) -> Dict[str, int]:
    return {
        r["k"]: r["n"] for r in database.execute_sql(
            f"SELECT {column} AS k, COUNT(*) AS n FROM conversations "
            f"WHERE {column} IS NOT NULL GROUP BY {column} ORDER BY n DESC, k LIMIT ?",
            (_TOP,),
        )
    }


def stats(database: Database) -> Dict[str, Any]:
    """Counts for one database, from the conversations table only.

    Messages are summed from ``conversations.message_count`` rather than
    counted (``COUNT(*)`` over messages took about 15 s on the 6 GB
    archive). Cached for 30 s per database file.
    """
    key = database.db_path
    now = time.monotonic()
    hit = _stats_cache.get(key)
    if hit is not None and key != ":memory:" and now - hit[0] < _STATS_TTL_S:
        return dict(hit[1])
    from llm_memex import marginalia

    head = database.execute_sql(
        "SELECT COUNT(*) AS conversations, COALESCE(SUM(message_count), 0) AS messages, "
        "COALESCE(SUM(archived_at IS NOT NULL), 0) AS archived, "
        "COALESCE(SUM(sensitive != 0), 0) AS sensitive, "
        "COALESCE(SUM(starred_at IS NOT NULL), 0) AS starred, "
        "MIN(created_at) AS first_created_at, MAX(created_at) AS last_created_at, "
        "MAX(updated_at) AS last_updated_at FROM conversations"
    )[0]
    result = dict(head)
    result["sources"] = _top(database, "source")
    result["models"] = _top(database, "model")
    result["tags"] = {
        r["tag"]: r["n"] for r in database.execute_sql(
            "SELECT tag, COUNT(*) AS n FROM tags GROUP BY tag ORDER BY n DESC, tag LIMIT ?",
            (_TOP,),
        )
    }
    result["marginalia"] = marginalia.count(database)
    result["marginalia_archived"] = (
        marginalia.count(database, include_archived=True) - result["marginalia"]
    )
    _stats_cache[key] = (now, dict(result))
    return result


def _schema_version(database: Database) -> Optional[int]:
    rows = database.execute_sql("SELECT version FROM schema_version LIMIT 1")
    return rows[0]["version"] if rows else None


def import_status(database: Database) -> Dict[str, Any]:
    """What was imported into one database, by importer, and what is stale.

    ``stale`` counts conversations whose stored importer revision is older
    than the installed importer's ``IMPORTER_REVISION`` (or unrecorded):
    the next import of their source re-reads them.
    """
    import importlib

    by_type = database.execute_sql(
        "SELECT source_type, COUNT(*) AS conversations, "
        "MIN(imported_at) AS first_imported_at, MAX(imported_at) AS last_imported_at "
        "FROM provenance GROUP BY source_type ORDER BY source_type"
    )
    versions = database.execute_sql(
        "SELECT source_type, importer_version, COUNT(*) AS n FROM provenance "
        "GROUP BY source_type, importer_version"
    )
    formats = database.execute_sql(
        "SELECT source_type, source_format, COUNT(*) AS n FROM provenance "
        "GROUP BY source_type, source_format"
    )
    importers: Dict[str, Dict[str, Any]] = {}
    for row in by_type:
        importers[row["source_type"]] = {
            "conversations": row["conversations"],
            "first_imported_at": row["first_imported_at"],
            "last_imported_at": row["last_imported_at"],
            "importer_versions": {},
            "source_formats": {},
            "stale": 0,
        }
    current: Dict[str, Optional[int]] = {}
    for row in versions:
        entry = importers[row["source_type"]]
        version = row["importer_version"]
        entry["importer_versions"][version or "unrecorded"] = row["n"]
        name, _, rev = (version or "").partition("@")
        name = name or row["source_type"]
        if name not in current:
            current[name] = None
            # Only built-in importer modules, by a plain module name: the name
            # comes from stored data, and a user plugin is not importable here.
            if _MODULE_NAME.match(name or ""):
                try:
                    module = importlib.import_module(f"llm_memex.importers.{name}")
                    current[name] = getattr(module, "IMPORTER_REVISION", None)
                except Exception:
                    pass
        latest = current[name]
        if latest is not None:
            entry["current_revision"] = latest
            if not rev.isdigit() or int(rev) < latest:
                entry["stale"] += row["n"]
    for row in formats:
        importers[row["source_type"]]["source_formats"][row["source_format"] or "unrecorded"] = row["n"]
    untracked = database.execute_sql(
        "SELECT COUNT(*) AS n FROM conversations c WHERE NOT EXISTS "
        "(SELECT 1 FROM provenance p WHERE p.conversation_id = c.id)"
    )[0]["n"]
    return {
        "schema_version": _schema_version(database),
        "importers": importers,
        "conversations_without_provenance": untracked,
        "times": "imported_at is local time without an offset (legacy form)",
    }
