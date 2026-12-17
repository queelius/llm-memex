"""Memex MCP server -- the primary interface."""
# NOTE: deliberately NOT using `from __future__ import annotations`. FastMCP
# builds each tool's pydantic argument schema by resolving the function's type
# hints at registration time. With stringized (deferred) annotations, the
# `Annotated[...]` hints are eval'd against a namespace that does not contain
# `Annotated`/`Field`, raising `NameError: name 'Annotated' is not defined`
# under fastmcp 2.14+. Keeping annotations as real objects avoids that eval.

import json
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastmcp import FastMCP, Context
from fastmcp.exceptions import ToolError
from pydantic import Field

from llm_memex.config import load_config, DatabaseRegistry
from llm_memex.db import QueryLimitError, _fmt_dt
from llm_memex.models import Message

# Absolute filesystem paths, scrubbed from error strings before they cross the
# MCP boundary so the agent cannot use them to map the host.
_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")
_READONLY_HINTS = ("not authorized", "readonly database", "read-only", "query_only")


def _scrub(message: str) -> str:
    """Replace absolute host paths in an error message with ``<path>``."""
    return _PATH_RE.sub("<path>", message)


def _sql_error_to_tool_error(e: Exception, readonly: bool) -> ToolError:
    """Map a database error to a ToolError. A write blocked on a read-only
    database (by the authorizer or query_only) becomes the standard
    'writes disabled' message; every other message has host paths scrubbed."""
    msg = str(e)
    if readonly and any(h in msg.lower() for h in _READONLY_HINTS):
        return ToolError(
            "SQL writes are disabled for this database. "
            "Set MEMEX_SQL_WRITE=true to enable."
        )
    return ToolError(_scrub(msg))


@asynccontextmanager
async def lifespan(server):
    """Initialize database registry from config on server startup.

    Resolution order matches the CLI:
      1. MEMEX_CONFIG env var (if set and file exists)
      2. ~/.memex/config.yaml (if exists)
      3. MEMEX_DATABASE_PATH env var (single-db fallback)
      4. ~/.memex/default (last-resort single-db fallback)
    """
    import os
    import logging
    from pathlib import Path

    log = logging.getLogger("llm_memex.mcp")
    config_path = os.environ.get("MEMEX_CONFIG")
    if not config_path:
        default_yaml = Path.home() / ".memex" / "config.yaml"
        if default_yaml.exists():
            config_path = str(default_yaml)
    config = load_config(config_path)
    if not config.get("databases"):
        fallback = Path.home() / ".memex" / "default"
        config["databases"] = {"default": {"path": str(fallback)}}
        config["primary"] = "default"
        log.warning(
            "No llm-memex config found. Using fallback database at %s. "
            "Set MEMEX_CONFIG or create ~/.memex/config.yaml to configure.",
            fallback,
        )
    registry = DatabaseRegistry(config)
    try:
        yield {"registry": registry}
    finally:
        registry.close()


def create_server(db=None, sql_write=False):
    """Create the MCP server.

    Pass db for testing (skips lifespan and uses injected database).
    """
    mcp = FastMCP("llm-memex", lifespan=lifespan if db is None else None)
    if db is not None:
        mcp._test_db = db
        mcp._test_sql_write = sql_write
    _register_tools(mcp)
    _register_resources(mcp)
    return mcp


def _get_registry(ctx) -> DatabaseRegistry | None:
    """Get the DatabaseRegistry from the lifespan context, or None for test injection."""
    try:
        return ctx.request_context.lifespan_context["registry"]
    except (AttributeError, TypeError, KeyError):
        return None


# Upper bound on rows execute_sql will return, so an unbounded query (e.g. a
# cartesian product or a SELECT * over a huge table) cannot exhaust memory.
_MAX_SQL_ROWS = 10000
# execute_sql's time and size bounds. A tool call runs on the server's event
# loop, so a runaway query (a recursive CTE without an end, say) would
# otherwise freeze every tool. Generous on purpose: a LIKE scan over a
# multi-GB archive is slow but legitimate. The shared contract (C12) may
# tighten them.
_SQL_TIMEOUT_SECONDS = 30.0
_MAX_SQL_BYTES = 4 * 1024 * 1024

# get_conversations page sizes: the most conversations one call returns, and
# the (smaller) most when each carries all of its messages.
_MAX_CONVERSATIONS = 200
_MAX_CONVERSATIONS_WITH_MESSAGES = 20
_DEFAULT_CONVERSATIONS = 20
# With include_messages, the most messages, and the most bytes of stored
# message content, one conversation carries; a longer one is cut and marked
# ``messages_truncated``. An agent session can hold thousands of messages.
_MAX_MESSAGES_PER_CONVERSATION = 200
_MAX_MESSAGE_BYTES_PER_CONVERSATION = 256 * 1024  # get_conversations' docstring says both

_EXPORT_FORMATS = ("markdown", "json")
_MESSAGE_ROLES = ("user", "assistant", "system", "tool")

# Tool annotations (MCP hints). Every tool states both read-only and
# destructive hints; none reaches outside the local database.
_READ = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}
_ADD = {
    "readOnlyHint": False, "destructiveHint": False,
    "idempotentHint": False, "openWorldHint": False,
}
_EDIT = {
    "readOnlyHint": False, "destructiveHint": True,
    "idempotentHint": True, "openWorldHint": False,
}


def _json_safe(value):
    """A SQL value as JSON can carry it: BLOBs become ``{"$blob": <bytes>}``
    (their length), so a BLOB column cannot crash the response."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"$blob": len(value)}
    return value


def _json_safe_rows(rows: list[dict]) -> list[dict]:
    return [{k: _json_safe(v) for k, v in row.items()} for row in rows]


def _parse_content(content):
    """Message content as stored (a JSON array string) as a list of blocks."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    return content


def _bounded_messages(database, conv_id: str) -> tuple[list[dict], bool]:
    """A conversation's messages in created_at order, at most
    ``_MAX_MESSAGES_PER_CONVERSATION`` of them and
    ``_MAX_MESSAGE_BYTES_PER_CONVERSATION`` bytes of stored content, and
    whether any were cut. A message that would cross the byte budget ends
    the list, so one huge message cannot blow the response."""
    rows = database.execute_sql(
        "SELECT id, role, content, parent_id, model, created_at FROM messages "
        "WHERE conversation_id = ? ORDER BY created_at, rowid LIMIT ?",
        (conv_id, _MAX_MESSAGES_PER_CONVERSATION + 1),
    )
    kept: list[dict] = []
    used = 0
    for row in rows[:_MAX_MESSAGES_PER_CONVERSATION]:
        content = row["content"]
        size = len(content.encode("utf-8")) if isinstance(content, str) else 0
        if used + size > _MAX_MESSAGE_BYTES_PER_CONVERSATION:
            break
        used += size
        row["content"] = _parse_content(content)
        kept.append(row)
    return kept, len(kept) < len(rows)


def _require_non_negative(name: str, value: int | None) -> None:
    if value is not None and value < 0:
        raise ToolError(f"{name} must be 0 or more, got {value}")


def _sql_write_from_ctx(mcp, ctx) -> bool:
    """Whether raw execute_sql may write (the ``sql_write`` setting)."""
    registry = _get_registry(ctx)
    if registry is not None:
        return bool(registry.sql_write)
    return bool(mcp._test_sql_write)


def _get_db_from_ctx(mcp, ctx, db_name=None):
    """Get database from either lifespan context or test injection."""
    registry = _get_registry(ctx)
    if registry is not None:
        try:
            return registry.get_db(db_name)
        except ValueError as e:
            # An unknown db name is a caller error; surface it as the uniform
            # ToolError contract, not a raw ValueError.
            raise ToolError(_scrub(str(e)))
    return mcp._test_db


def _extract_text(content) -> str:
    """Extract text from a message content field (JSON string or list of blocks)."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except (ValueError, TypeError):
            return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        )
    return str(content) if content else ""


def _conv_metadata(conv, db) -> dict:
    """Build conversation metadata dict with boolean flags, tags, enrichments, provenance."""
    tags = [
        t["tag"]
        for t in db.execute_sql(
            "SELECT tag FROM tags WHERE conversation_id=?", (conv.id,)
        )
    ]
    return {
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
        "tags": tags,
        "metadata": conv.metadata,
        "enrichments": db.get_enrichments(conv.id),
        "provenance": db.get_provenance(conv.id),
    }


# URI kind -> (table, id column) for every kind the record tool
# (get_conversation) resolves: llm-memex://conversation/<id>. Served by
# get_record_kinds, the archive-contract declaration of what a record is.
RECORD_KINDS: dict[str, tuple[str, str]] = {"conversation": ("conversations", "id")}


def _register_tools(mcp: FastMCP):
    """Register all MCP tools on the server."""

    @mcp.tool(annotations=_READ)
    def get_record_kinds() -> dict:
        """Declare the URI kinds this archive resolves (llm-memex://<kind>/<id>)
        and the table and id column backing each. Part of the *-memex archive
        contract; conversations are the only record kind (messages are
        positions within one, addressed by #fragment)."""
        return {
            "kinds": [
                {"kind": kind, "table": table, "id_column": id_column}
                for kind, (table, id_column) in RECORD_KINDS.items()
            ]
        }

    @mcp.tool(annotations=_READ)
    def execute_sql(
        sql: Annotated[str, Field(description="SQL query to execute")],
        params: Annotated[list | None, Field(description="Query parameters for ? placeholders")] = None,
        db: Annotated[str | None, Field(description="Target database name")] = None,
        ctx: Context = None,
    ) -> list[dict]:
        """Run a SQL query against the database. Read-only by default (writes and ATTACH are blocked by a SQLite authorizer; set MEMEX_SQL_WRITE=true to allow writes).

Use llm-memex://schema resource for full DDL. Common queries:

List conversations:
  SELECT id, title, source, model, message_count, created_at, updated_at
  FROM conversations ORDER BY updated_at DESC LIMIT 20

FTS message search:
  SELECT m.conversation_id, c.title, m.id, m.role, m.content
  FROM messages_fts f
  JOIN messages m ON m.conversation_id = f.conversation_id AND m.id = f.message_id
  JOIN conversations c ON c.id = m.conversation_id
  WHERE messages_fts MATCH 'search terms'
  LIMIT 20

Filter by tag:
  SELECT c.id, c.title FROM conversations c
  JOIN tags t ON c.id = t.conversation_id WHERE t.tag = 'python'

Enrichments:
  SELECT e.*, c.title FROM enrichments e
  JOIN conversations c ON c.id = e.conversation_id
  WHERE e.type = 'topic'

Starred/pinned (use IS NOT NULL for boolean timestamp columns):
  SELECT id, title FROM conversations WHERE starred_at IS NOT NULL

BLOB values come back as {"$blob": <length in bytes>}. A query is stopped after 30 s, and a
result over 10,000 rows or about 4 MB is an error: add a LIMIT, select fewer columns, or
substr() long text.
"""
        database = _get_db_from_ctx(mcp, ctx, db)
        allow_writes = _sql_write_from_ctx(mcp, ctx)
        try:
            rows = database.execute_agent_sql(
                sql, tuple(params) if params else (), max_rows=_MAX_SQL_ROWS + 1,
                allow_writes=allow_writes,
                timeout=_SQL_TIMEOUT_SECONDS, max_bytes=_MAX_SQL_BYTES,
            )
        except QueryLimitError as e:
            raise ToolError(str(e))
        except Exception as e:
            raise _sql_error_to_tool_error(e, database.readonly or not allow_writes)
        if len(rows) > _MAX_SQL_ROWS:
            raise ToolError(
                f"Query returned more than {_MAX_SQL_ROWS} rows; add a LIMIT "
                "clause to bound the result."
            )
        return _json_safe_rows(rows)

    @mcp.tool(annotations=_READ)
    def get_conversation(
        id: Annotated[str, Field(description="Conversation ID")],
        path_index: Annotated[int | None, Field(description="Path index to read messages from")] = None,
        leaf_message_id: Annotated[str | None, Field(description="Leaf message ID to trace path from")] = None,
        offset: Annotated[int, Field(description="Skip first N messages (only in messages mode; 0 or more)")] = 0,
        limit: Annotated[int | None, Field(description="Max messages to return (only in messages mode; 0 or more)")] = None,
        format: Annotated[str | None, Field(description="Export format: 'markdown' or 'json'. When set, returns formatted string.")] = None,
        db: Annotated[str | None, Field(description="Target database")] = None,
        ctx: Context = None,
    ) -> dict | str:
        """Get conversation metadata, messages along a path, or export. Three modes:
        - id only → metadata + all path summaries
        - id + path_index/leaf_message_id → messages along that path (with offset/limit)
        - id + format → exported string (markdown or json)
        """
        if format is not None and format not in _EXPORT_FORMATS:
            raise ToolError(
                f"Unknown format: {format!r}. Use one of: {', '.join(_EXPORT_FORMATS)}"
            )
        _require_non_negative("offset", offset)
        _require_non_negative("limit", limit)
        database = _get_db_from_ctx(mcp, ctx, db)
        conv = database.load_conversation(id)
        if conv is None:
            raise ToolError(f"Conversation not found: {id}")

        # Export mode
        if format is not None:
            if format == "json":
                return json.dumps({
                    "id": conv.id,
                    "title": conv.title,
                    "messages": [
                        {
                            "id": m.id, "role": m.role,
                            "content": m.content, "parent_id": m.parent_id,
                        }
                        for m in conv.messages.values()
                    ],
                }, indent=2)
            # Default export: markdown
            paths = conv.get_all_paths()
            if path_index is not None:
                if path_index < 0 or path_index >= len(paths):
                    raise ToolError(f"Path index out of range: {path_index}")
                paths = [paths[path_index]]
            lines = [f"# {conv.title or conv.id}\n"]
            for i, path in enumerate(paths):
                if len(paths) > 1:
                    lines.append(f"\n## Path {i}\n")
                for msg in path:
                    lines.append(f"**{msg.role}**: {msg.get_content_md()}\n")
            return "\n".join(lines)

        # Messages mode: path_index or leaf_message_id specified
        if path_index is not None or leaf_message_id is not None:
            try:
                messages = database.get_path_messages(
                    id, path_index=path_index,
                    leaf_message_id=leaf_message_id,
                    offset=offset, limit=limit,
                )
            except ValueError as e:
                raise ToolError(_scrub(str(e)))
            return {
                "conversation": _conv_metadata(conv, database),
                "messages": messages,
            }

        # Metadata mode: id only
        meta = _conv_metadata(conv, database)
        meta["paths"] = database.list_paths(id)
        return meta

    @mcp.tool(annotations=_READ)
    def get_conversations(
        tag: Annotated[str | None, Field(description="Filter by tag")] = None,
        source: Annotated[str | None, Field(description="Filter by source (openai, anthropic, etc.)")] = None,
        model: Annotated[str | None, Field(description="Filter by model")] = None,
        search: Annotated[str | None, Field(description="FTS5 full-text search across messages")] = None,
        ids: Annotated[list[str] | None, Field(description="Specific conversation IDs")] = None,
        starred: Annotated[bool | None, Field(description="Filter by starred status")] = None,
        pinned: Annotated[bool | None, Field(description="Filter by pinned status")] = None,
        include_messages: Annotated[bool, Field(description="Include full message content (default false — returns metadata + preview)")] = False,
        limit: Annotated[int | None, Field(description=(
            f"Max conversations to return: default {_DEFAULT_CONVERSATIONS}, or len(ids) "
            f"when ids are given; clamped to 1..{_MAX_CONVERSATIONS} "
            f"(1..{_MAX_CONVERSATIONS_WITH_MESSAGES} with include_messages)"))] = None,
        offset: Annotated[int, Field(description="Skip this many matches (pass next_offset to page on)")] = 0,
        db: Annotated[str | None, Field(description="Target database")] = None,
        ctx: Context = None,
    ) -> dict:
        """Retrieve multiple conversations with metadata, tags, enrichments, and optionally messages in a single call.

Use this instead of execute_sql + get_conversation × N for bulk retrieval.
Without include_messages, returns metadata + first/last message preview (fast orientation).
With include_messages=True, each conversation carries its messages (content as a list of
blocks, ordered by created_at across branches), so pages are smaller. Each carries at most
200 messages and 256 KiB of message content; past that it is cut and marked
"messages_truncated": true. Read a long one along a path with
get_conversation(id, path_index=..., offset=..., limit=...).

Filters are combined with AND. At least one filter or ids must be provided.
Results are ordered by updated_at (newest first) and paged:
{"conversations": [...], "has_more": bool, "next_offset": int | null}.

Examples:
  get_conversations(tag="python", limit=5)                  → 5 python-tagged conversations
  get_conversations(search="bayesian inference", limit=10)  → FTS search with previews
  get_conversations(source="anthropic", include_messages=True, limit=3) → full content
  get_conversations(starred=True, offset=20)                → the second page of starred
  get_conversations(ids=["abc", "def"])                     → specific conversations by ID
"""
        if not any([tag, source, model, search, ids, starred is not None, pinned is not None]):
            raise ToolError("Provide at least one filter: tag, source, model, search, ids, starred, or pinned")
        _require_non_negative("offset", offset)
        ceiling = _MAX_CONVERSATIONS_WITH_MESSAGES if include_messages else _MAX_CONVERSATIONS
        if limit is None:
            limit = len(ids) if ids else _DEFAULT_CONVERSATIONS
        limit = max(1, min(limit, ceiling))

        database = _get_db_from_ctx(mcp, ctx, db)

        conds = []
        params = []

        if ids:
            placeholders = ",".join("?" for _ in ids)
            conds.append(f"c.id IN ({placeholders})")
            params.extend(ids)
        if source:
            conds.append("c.source = ?")
            params.append(source)
        if model:
            conds.append("c.model = ?")
            params.append(model)
        if starred is True:
            conds.append("c.starred_at IS NOT NULL")
        elif starred is False:
            conds.append("c.starred_at IS NULL")
        if pinned is True:
            conds.append("c.pinned_at IS NOT NULL")
        elif pinned is False:
            conds.append("c.pinned_at IS NULL")
        if tag:
            conds.append(
                "EXISTS(SELECT 1 FROM tags t WHERE t.conversation_id = c.id AND t.tag = ?)"
            )
            params.append(tag)

        # FTS search via a correlated subquery: applies the final ORDER BY +
        # LIMIT across ALL matches (no silent 1000-row cap that could drop the
        # most-recent conversations) and avoids a host-parameter explosion.
        if search:
            from llm_memex.db import _sanitize_fts_query
            fts_q = _sanitize_fts_query(search)
            if not fts_q:
                # Query sanitized to empty (only stop-words, punctuation, etc.)
                # Return empty rather than silently ignoring the search filter.
                return {"conversations": [], "has_more": False, "next_offset": None}
            conds.append(
                "c.id IN (SELECT DISTINCT conversation_id FROM messages_fts "
                "WHERE messages_fts MATCH ?)"
            )
            params.append(fts_q)

        where = " AND ".join(conds) if conds else "1=1"
        # One row past the page tells whether another page exists.
        params.extend([limit + 1, offset])

        try:
            rows = database.execute_sql(
                f"SELECT c.id, c.title, c.source, c.model, c.summary, "
                f"c.message_count, c.created_at, c.updated_at, "
                f"c.starred_at, c.pinned_at, c.archived_at, "
                f"c.parent_conversation_id, c.sensitive, c.metadata "
                f"FROM conversations c WHERE {where} "
                f"ORDER BY c.updated_at DESC, c.id LIMIT ? OFFSET ?",
                tuple(params),
            )
        except Exception as e:
            raise ToolError(_scrub(str(e)))
        has_more = len(rows) > limit
        rows = rows[:limit]

        result = []
        for row in rows:
            conv_id = row["id"]

            # Tags
            tags = [
                r["tag"] for r in database.execute_sql(
                    "SELECT tag FROM tags WHERE conversation_id = ?", (conv_id,)
                )
            ]

            # Enrichments
            enrichments = database.get_enrichments(conv_id)

            entry = {
                "id": conv_id,
                "title": row["title"],
                "source": row["source"],
                "model": row["model"],
                "summary": row["summary"],
                "message_count": row["message_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "starred": row["starred_at"] is not None,
                "pinned": row["pinned_at"] is not None,
                "archived": row["archived_at"] is not None,
                "sensitive": bool(row["sensitive"]),
                "tags": tags,
                "enrichments": enrichments,
            }

            if include_messages:
                # Message content, as blocks (like get_conversation), bounded
                # per conversation by count and by bytes.
                messages, truncated = _bounded_messages(database, conv_id)
                entry["messages"] = messages
                entry["messages_truncated"] = truncated
            else:
                # Preview: first and last message text
                first, last = (
                    database.execute_sql(
                        "SELECT id, role, content FROM messages WHERE conversation_id = ? "
                        f"ORDER BY created_at {order}, rowid {order} LIMIT 1",
                        (conv_id,),
                    )
                    for order in ("ASC", "DESC")
                )
                if first:
                    entry["first_message"] = {
                        "role": first[0]["role"],
                        "preview": _extract_text(first[0]["content"])[:500],
                    }
                    if last[0]["id"] != first[0]["id"]:
                        entry["last_message"] = {
                            "role": last[0]["role"],
                            "preview": _extract_text(last[0]["content"])[:500],
                        }

            result.append(entry)

        return {
            "conversations": result,
            "has_more": has_more,
            "next_offset": offset + len(result) if has_more else None,
        }

    VALID_ENRICHMENT_TYPES = {"summary", "topic", "importance", "excerpt"}
    VALID_ENRICHMENT_SOURCES = {"user", "claude", "heuristic"}

    @mcp.tool(annotations=_EDIT)
    def update_conversations(
        ids: Annotated[list[str], Field(description="Conversation IDs to update (1..N)")],
        title: Annotated[str | None, Field(description="New title")] = None,
        summary: Annotated[str | None, Field(description="New summary")] = None,
        starred: Annotated[bool | None, Field(description="Star/unstar")] = None,
        pinned: Annotated[bool | None, Field(description="Pin/unpin")] = None,
        archived: Annotated[bool | None, Field(description="Archive/unarchive")] = None,
        sensitive: Annotated[bool | None, Field(description="Mark sensitive")] = None,
        add_tags: Annotated[list[str] | None, Field(description="Tags to add")] = None,
        remove_tags: Annotated[list[str] | None, Field(description="Tags to remove")] = None,
        metadata: Annotated[dict | None, Field(description="Metadata to merge")] = None,
        add_enrichments: Annotated[list[dict] | None, Field(description="Enrichments to add: [{type, value, source, confidence?}]")] = None,
        remove_enrichments: Annotated[list[dict] | None, Field(description="Enrichments to remove: [{type, value}]")] = None,
        db: Annotated[str | None, Field(description="Target database")] = None,
        ctx: Context = None,
    ) -> dict:
        """Update conversation properties. Only provided fields change."""
        # Validate all enrichments upfront to avoid partial updates
        if add_enrichments:
            for e in add_enrichments:
                if not e.get("value"):
                    raise ToolError("Enrichment must have a non-empty 'value'")
                if e.get("type") not in VALID_ENRICHMENT_TYPES:
                    raise ToolError(
                        f"Invalid enrichment type: {e.get('type')}. "
                        f"Must be one of: {', '.join(sorted(VALID_ENRICHMENT_TYPES))}"
                    )
                if e.get("source") not in VALID_ENRICHMENT_SOURCES:
                    raise ToolError(
                        f"Invalid enrichment source: {e.get('source')}. "
                        f"Must be one of: {', '.join(sorted(VALID_ENRICHMENT_SOURCES))}"
                    )
                conf = e.get("confidence")
                if conf is not None and (conf < 0.0 or conf > 1.0):
                    raise ToolError(f"Confidence must be 0.0-1.0, got: {conf}")
        if remove_enrichments:
            for e in remove_enrichments:
                if "type" not in e or "value" not in e:
                    raise ToolError("Each remove_enrichments entry must have 'type' and 'value'")

        database = _get_db_from_ctx(mcp, ctx, db)
        # Fail fast on readonly databases: the whole call is going to fail,
        # don't crash mid-loop leaving caller with a partial-update state.
        if database.readonly:
            raise ToolError(
                "This database is opened read-only (readonly: true in the "
                "llm-memex config); writes are disabled."
            )
        updated = []
        errors = []
        for cid in ids:
            try:
                database.update_conversation(
                    cid, title=title, summary=summary, starred=starred,
                    pinned=pinned, archived=archived, sensitive=sensitive,
                    add_tags=add_tags, remove_tags=remove_tags,
                    metadata=metadata,
                )
                if remove_enrichments:
                    for e in remove_enrichments:
                        database.delete_enrichment(cid, e["type"], e["value"])
                if add_enrichments:
                    database.save_enrichments(cid, add_enrichments)
                conv = database.load_conversation(cid)
                updated.append(_conv_metadata(conv, database))
            except (ValueError, sqlite3.OperationalError) as e:
                errors.append({"id": cid, "error": _scrub(str(e))})
        return {"updated": updated, "errors": errors}

    @mcp.tool(annotations=_ADD)
    def append_message(
        conversation_id: Annotated[str, Field(description="Conversation ID")],
        role: Annotated[str, Field(description="Message role: user, assistant, system, tool")],
        content: Annotated[list[dict], Field(description="Content blocks array")],
        parent_message_id: Annotated[str | None, Field(description="Parent message ID")] = None,
        message_model: Annotated[str | None, Field(description="Model that generated this message")] = None,
        db: Annotated[str | None, Field(description="Target database")] = None,
        ctx: Context = None,
    ) -> dict:
        """Add a message to the conversation tree. Returns created message and updated conversation metadata.

Content is a non-empty list of blocks, each an object with a string "type",
e.g. [{"type": "text", "text": "..."}]."""
        if role not in _MESSAGE_ROLES:
            raise ToolError(
                f"Unknown role: {role!r}. Use one of: {', '.join(_MESSAGE_ROLES)}"
            )
        if not content or not all(
            isinstance(block, dict) and isinstance(block.get("type"), str)
            and block["type"] for block in content
        ):
            raise ToolError(
                'content must be a non-empty list of blocks, each with a string '
                '"type" (e.g. {"type": "text", "text": "..."})'
            )
        database = _get_db_from_ctx(mcp, ctx, db)
        if database.readonly:
            raise ToolError(
                "This database is opened read-only (readonly: true in the "
                "llm-memex config); writes are disabled."
            )
        msg_id = str(uuid.uuid4())
        msg = Message(
            id=msg_id, role=role, content=content,
            parent_id=parent_message_id, model=message_model,
        )
        try:
            database.append_message(conversation_id, msg)
            conv = database.load_conversation(conversation_id)
            return {
                "message_id": msg_id,
                "conversation": _conv_metadata(conv, database),
            }
        except ValueError as e:
            raise ToolError(_scrub(str(e)))

    @mcp.tool(annotations=_ADD)
    def add_note(
        conversation_id: Annotated[str, Field(description="Conversation ID the note attaches to")],
        text: Annotated[str, Field(description="Free-form text content of the note")],
        message_id: Annotated[str | None, Field(description="Message ID for message-level note (omit for conversation-level)")] = None,
        db: Annotated[str | None, Field(description="Target database")] = None,
        ctx: Context = None,
    ) -> dict:
        """Add a free-form text note (marginalia) to a message or conversation.

Use this when the user wants to annotate something in their archive with
their own observations, thoughts, or corrections. If message_id is provided,
creates a message-level note. Otherwise creates a conversation-level note.

Notes are searchable via execute_sql against notes_fts (FTS5):
  SELECT n.* FROM notes_fts f JOIN notes n ON n.id = f.note_id WHERE notes_fts MATCH 'query'
"""
        database = _get_db_from_ctx(mcp, ctx, db)
        if database.readonly:
            raise ToolError(
                "This database is opened read-only (readonly: true in the "
                "llm-memex config); writes are disabled."
            )
        exists = database.execute_sql(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        )
        if not exists:
            raise ToolError(f"Conversation not found: {conversation_id}")
        try:
            note_id = database.add_note(
                conversation_id=conversation_id,
                message_id=message_id,
                text=text,
            )
        except (ValueError, sqlite3.IntegrityError) as e:
            raise ToolError(_scrub(str(e)))
        return {
            "note_id": note_id,
            "target_kind": "message" if message_id else "conversation",
        }


def _register_resources(mcp: FastMCP):
    """Register all MCP resources on the server."""

    @mcp.resource("llm-memex://schema")
    def schema_resource(ctx: Context = None) -> str:
        """Database schema: DDL, indexes, relationships, FTS5 docs, and query patterns. Read this before writing SQL."""
        db = _get_db_from_ctx(mcp, ctx)
        return db.get_schema()

    @mcp.resource("llm-memex://databases")
    def databases_resource(ctx: Context = None) -> str:
        """Registered databases with statistics."""
        registry = _get_registry(ctx)
        if registry is not None:
            result = {}
            for name, db in registry.all_dbs().items():
                result[name] = db.get_statistics()
                result[name]["primary"] = (name == registry.primary)
            return json.dumps(result, indent=2)
        stats = mcp._test_db.get_statistics()
        stats["primary"] = True
        return json.dumps({"default": stats}, indent=2)


def main():
    """Entry point for `memex mcp`."""
    create_server().run()
