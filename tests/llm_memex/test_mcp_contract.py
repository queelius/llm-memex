"""Contract v2 surface of the llm-memex MCP server, tested over the wire.

Every call here goes through a real MCP client session (the SDK's in-memory
transport), so these tests see what an agent sees: tool annotations, the
structured result, the text block, and error results.
"""
import asyncio
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta
from importlib.metadata import version

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from llm_memex.config import DatabaseRegistry
from llm_memex.db import Database
from llm_memex.mcp import HARD_DELETE_ENV, create_server
from llm_memex.models import Conversation, Message, text_block

T0 = datetime(2026, 3, 1, 12, 0, 0)


def _conv(cid, *, title="T", source="openai", texts=("hello",), when=T0,
          roles=None, tags=()):
    conv = Conversation(id=cid, created_at=when, updated_at=when, title=title,
                        source=source, tags=list(tags))
    parent = None
    for i, text in enumerate(texts):
        mid = f"{cid}-m{i + 1}"
        role = roles[i] if roles else ("user" if i % 2 == 0 else "assistant")
        conv.add_message(Message(id=mid, role=role, content=[text_block(text)],
                                 parent_id=parent, created_at=when + timedelta(seconds=i)))
        parent = mid
    return conv


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "main"))
    d.save_conversation(_conv("c1", title="Alpha talk",
                              texts=("alpha beta", "beta gamma", "delta epsilon")))
    d.save_conversation(_conv("c2", title="Codex run", source="codex",
                              texts=("gamma rays", "zeta"), when=T0 + timedelta(days=10)))
    yield d
    d.close()


def run(server, fn):
    """Run ``fn(session)`` against *server* over an in-memory MCP session."""
    async def main():
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            return await fn(session)
    return asyncio.run(main())


# Tools whose return type is not an object (get_conversation: dict | str):
# their structuredContent is boxed as {"result": value}, as outputSchema says.
WRAPPED = {"get_conversation"}


async def call(session, name, args=None):
    """A tool call's structured result (unboxed); an error result raises
    AssertionError carrying the error text."""
    result = await session.call_tool(name, args or {})
    if result.isError:
        raise AssertionError("tool error: " + result.content[0].text)
    structured = result.structuredContent
    assert structured is not None, name
    if name in WRAPPED:
        assert set(structured) == {"result"}, name
        structured = structured["result"]
        if isinstance(structured, str):  # a string goes out as itself
            assert result.content[0].text == structured
            return structured
    # The text block carries the same object.
    assert json.loads(result.content[0].text) == structured
    return structured


async def error(session, name, args=None) -> str:
    result = await session.call_tool(name, args or {})
    assert result.isError, f"{name} should have failed: {result.content[0].text[:200]}"
    return result.content[0].text


def one(server, name, args=None):
    return run(server, lambda s: call(s, name, args))


def fails(server, name, args=None) -> str:
    return run(server, lambda s: error(s, name, args))


# --------------------------------------------------------------------------
# C19 hygiene
# --------------------------------------------------------------------------


class TestHygiene:




    # The second run configures the root logger at INFO before the server
    # exists, as importing mcp 1.10 does (mcp/client/session.py calls
    # logging.basicConfig(level=INFO)); the SDK's own level setting is then
    # a no-op, and only the server's explicit "mcp" logger level keeps the
    # per-request lines off stderr.
    @pytest.mark.parametrize("args", [
        ["-m", "llm_memex", "mcp"],
        ["-c", ("import logging, sys; logging.basicConfig(level=logging.INFO); "
                "sys.argv = ['llm-memex', 'mcp']; "
                "from llm_memex.cli import main; main()")],
    ], ids=["plain", "root-logger-preconfigured"])
    def test_stdio_end_to_end(self, tmp_path, args):
        """`llm-memex mcp` over real stdio, configured by MEMEX_CONFIG."""

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        d = Database(str(tmp_path / "a"))
        d.save_conversation(_conv("s1", texts=("stdio works",)))
        d.close()
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"primary: a\ndatabases:\n  a:\n    path: {tmp_path / 'a'}\n")
        env = dict(os.environ, MEMEX_CONFIG=str(cfg), HOME=str(tmp_path))
        params = StdioServerParameters(command=sys.executable, args=args, env=env)

        env.pop("FASTMCP_LOG_LEVEL", None)
        errlog = tmp_path / "stderr.log"

        async def main():
            with errlog.open("w") as err:
                async with stdio_client(params, errlog=err) as (r, w):
                    async with ClientSession(r, w) as session:
                        init = await session.initialize()
                        hit = await call(session, "search", {"query": "stdio"})
                        return init, hit

        init, hit = asyncio.run(main())
        assert init.serverInfo.version == version("llm-memex")
        assert hit["hits"][0]["uri"] == "llm-memex://conversation/s1#msg=s1-m1"
        assert hit["db"] == "a"
        # The SDK's INFO default logs every request on stderr; fastmcp 2 did
        # not, and neither does this server (D7).
        assert "Processing request" not in errlog.read_text()




# --------------------------------------------------------------------------
# D7: the fastmcp 2 wire format, kept on the official SDK
# --------------------------------------------------------------------------


def _titles(schema, path="$"):
    """Paths of pydantic ``title`` annotations in a JSON schema (a property
    named title is a name, not an annotation)."""
    found = []
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "title" and isinstance(value, str):
                found.append(path)
            elif key == "properties" and isinstance(value, dict):
                for name, sub in value.items():
                    found += _titles(sub, f"{path}.properties.{name}")
            else:
                found += _titles(value, f"{path}.{key}")
    elif isinstance(schema, list):
        for i, item in enumerate(schema):
            found += _titles(item, f"{path}[{i}]")
    return found




# --------------------------------------------------------------------------
# C14 get_schema
# --------------------------------------------------------------------------




# --------------------------------------------------------------------------
# C11/C13/C15 get_record_kinds and get_record
# --------------------------------------------------------------------------


class TestGetRecord:


    def test_message_fragment(self, db):
        rec = one(create_server(db=db), "get_record",
                  {"uri": "llm-memex://conversation/c1#msg=c1-m2"})
        assert rec["uri"] == "llm-memex://conversation/c1"
        assert rec["fragment"] == "msg=c1-m2"
        seg = rec["segment"]
        assert seg["type"] == "message" and seg["id"] == "c1-m2"
        assert seg["text"] == "beta gamma"
        assert seg["uri"] == "llm-memex://conversation/c1#msg=c1-m2"




    def test_not_found_shape(self, db):
        uri = "llm-memex://conversation/missing#msg=x"
        assert one(create_server(db=db), "get_record", {"uri": uri}) == {
            "status": "not_found", "uri": uri}


    def test_escaped_ids_round_trip(self, tmp_path):
        d = Database(str(tmp_path / "e"))
        try:
            d.save_conversation(_conv("odd#id%1", texts=("x",)))
            listed = one(create_server(db=d), "list_conversations", {})["conversations"]
            uri = listed[0]["uri"]
            assert uri == "llm-memex://conversation/odd%23id%251"
            assert one(create_server(db=d), "get_record", {"uri": uri})["id"] == "odd#id%1"
        finally:
            d.close()


class TestMultiDatabaseResolution:
    """D8: get_record resolves across the configured databases in order,
    full-fidelity copies first."""

    @pytest.fixture
    def registry(self, tmp_path):
        for name in ("claude_code", "claude_code_full", "openai"):
            d = Database(str(tmp_path / name))
            if name != "openai":
                d.save_conversation(_conv("shared", title=name, source="claude_code"))
            else:
                d.save_conversation(_conv("only-openai", title=name))
            d.close()
        reg = DatabaseRegistry({
            "primary": "claude_code",
            "databases": {n: {"path": str(tmp_path / n)}
                          for n in ("claude_code", "claude_code_full", "openai")},
        })
        yield reg
        reg.close()

    def test_full_fidelity_first(self, registry):
        rec = one(create_server(registry=registry), "get_record",
                  {"uri": "llm-memex://conversation/shared"})
        assert rec["db"] == "claude_code_full" and rec["title"] == "claude_code_full"
        assert rec["also_in"] == ["claude_code"]

    def test_found_in_a_non_primary_db(self, registry):
        rec = one(create_server(registry=registry), "get_record",
                  {"uri": "llm-memex://conversation/only-openai"})
        assert rec["db"] == "openai" and "also_in" not in rec




class TestNoteHome:
    """llmB-3/4: where a new note is written when several databases hold its
    conversation, and the CLI hint that names that database."""

    @pytest.fixture
    def registry(self, tmp_path):
        names = ("conversations", "codex", "codex_full")
        for name in names:
            d = Database(str(tmp_path / name))
            d.save_conversation(_conv("chat", title=name))
            if name != "conversations":
                d.save_conversation(_conv("sess1", title=name, source="codex"))
            d.close()
        reg = DatabaseRegistry({
            "primary": "conversations",
            "databases": {n: {"path": str(tmp_path / n)} for n in names},
        })
        yield reg
        reg.close()

    def _add(self, registry, cid):
        return one(create_server(registry=registry), "add_marginalia",
                   {"target_uris": [f"llm-memex://conversation/{cid}"], "body": "mine"})

    def test_not_in_the_rebuildable_full_copy(self, registry):
        server = create_server(registry=registry)
        note = self._add(registry, "sess1")
        assert note["db"] == "codex"
        assert registry.get_db("codex_full").execute_sql("SELECT COUNT(*) AS n FROM notes") == [{"n": 0}]
        # Reads still find it: the conversation answers from the full copy,
        # and its note count covers every database.
        rec = one(server, "get_record", {"uri": "llm-memex://conversation/sess1"})
        assert rec["db"] == "codex_full" and rec["marginalia_count"] == 1
        assert one(server, "get_record", {"uri": note["uri"]})["db"] == "codex"
        listed = one(server, "list_marginalia", {"target_uri": "llm-memex://conversation/sess1"})
        assert [n["id"] for n in listed["marginalia"]] == [note["id"]]







# --------------------------------------------------------------------------
# C12 execute_sql
# --------------------------------------------------------------------------


class TestExecuteSql:
    def test_envelope_params_and_limit(self, db):
        server = create_server(db=db)
        page = one(server, "execute_sql",
                   {"sql": "SELECT id FROM conversations WHERE source = ?", "params": ["codex"]})
        assert page == {"columns": ["id"], "rows": [{"id": "c2"}], "row_count": 1,
                        "truncated": False, "reason": None}
        named = one(server, "execute_sql",
                    {"sql": "SELECT id FROM conversations WHERE id = :id", "params": {"id": "c1"}})
        assert named["rows"] == [{"id": "c1"}]
        limited = one(server, "execute_sql", {"sql": "SELECT id FROM messages", "limit": 2})
        assert limited["row_count"] == 2 and limited["reason"] == "row_limit"

    @pytest.mark.parametrize("sql", [
        "UPDATE conversations SET title = 'x'",
        "DELETE FROM notes",
        "ATTACH DATABASE 'x.db' AS x",
        "PRAGMA database_list",
        "SELECT * FROM pragma_database_list",
        "PRAGMA journal_mode=DELETE",
        "SELECT 1; SELECT 2",
    ])
    def test_refused(self, db, sql):
        server = create_server(db=db, sql_write=True)
        text = fails(server, "execute_sql", {"sql": sql})
        assert db.db_path not in text
        assert one(server, "execute_sql", {"sql": "SELECT COUNT(*) AS n FROM conversations"})["rows"] == [{"n": 2}]

    def test_the_kit_refuses_database_list(self, db):
        """llmB-6: the installed arkiv kit refuses the pragma in every form,
        so the server needs no text check of its own and a query that only
        mentions the word works."""
        from arkiv.kit import sql as kit_sql
        from llm_memex import mcp as mcp_module

        assert "database_list" not in kit_sql.READ_PRAGMAS
        assert mcp_module._KIT_ALLOWS_DATABASE_LIST is False
        server = create_server(db=db)
        for sql in ("PRAGMA database_list", "PRAGMA main.database_list",
                    "SELECT * FROM pragma_database_list()", 'PRAGMA "database_list"'):
            assert db.db_path not in fails(server, "execute_sql", {"sql": sql}), sql
        out = one(server, "execute_sql", {
            "sql": "SELECT count(*) AS n FROM messages WHERE content LIKE '%database_list%'"})
        assert out["rows"] == [{"n": 0}]


    def test_write_tool_only_with_sql_write(self, db):
        names = {t.name for t in run(create_server(db=db), lambda s: s.list_tools()).tools}
        assert "execute_sql_write" not in names
        server = create_server(db=db, sql_write=True)
        out = one(server, "execute_sql_write",
                  {"sql": "UPDATE conversations SET summary = 's' WHERE id = ?", "params": ["c1"]})
        assert out["changes"] == 1
        tool = {t.name: t for t in run(server, lambda s: s.list_tools()).tools}["execute_sql_write"]
        assert tool.annotations.destructiveHint is True



# --------------------------------------------------------------------------
# search (C22 literal quoting, C23 bounds)
# --------------------------------------------------------------------------


class TestSearch:



    @pytest.mark.parametrize("query", [
        '"', "-", "*", "alpha:", "NEAR(", "AND", "OR", "NOT alpha", "alpha -beta",
        "c++", "col:alpha", "\x00\x07alpha", "(", "'; DROP TABLE x; --", "^alpha",
    ])
    def test_hostile_input_is_literal(self, db, query):
        out = one(create_server(db=db), "search", {"query": query})
        assert isinstance(out["hits"], list)



    def test_cursor_pages_are_disjoint_and_complete(self, tmp_path):
        d = Database(str(tmp_path / "p"))
        try:
            for i in range(5):
                d.save_conversation(_conv(f"p{i}", texts=tuple(f"needle {i} {j}" for j in range(5))))
            server = create_server(db=d)
            seen, cursor, pages = [], None, 0
            while True:
                args = {"query": "needle", "limit": 7}
                if cursor:
                    args["cursor"] = cursor
                page = one(server, "search", args)
                pages += 1
                seen += [h["uri"] for h in page["hits"]]
                if not page["has_more"]:
                    assert page.get("next_cursor") is None
                    break
                cursor = page["next_cursor"]
            assert pages == 4 and len(seen) == len(set(seen)) == 25
            # A cursor belongs to its query.
            text = fails(server, "search", {"query": "other", "cursor": cursor})
            assert "cursor" in text
        finally:
            d.close()


    def test_archived_filter(self, db):
        db.update_conversation("c2", archived=True)
        server = create_server(db=db)
        hits = one(server, "search", {"query": "gamma", "archived": False})["hits"]
        assert [h["conversation_id"] for h in hits] == ["c1"]
        hits = one(server, "search", {"query": "gamma", "archived": True})["hits"]
        assert [h["conversation_id"] for h in hits] == ["c2"] and hits[0]["archived"] is True


# --------------------------------------------------------------------------
# get_context
# --------------------------------------------------------------------------


class TestGetContext:
    def test_window_around_a_message(self, db):
        out = one(create_server(db=db), "get_context",
                  {"uri": "llm-memex://conversation/c1#msg=c1-m2", "before": 1, "after": 1})
        assert [m["id"] for m in out["messages"]] == ["c1-m1", "c1-m2", "c1-m3"]
        assert [m.get("is_target", False) for m in out["messages"]] == [False, True, False]
        assert out["has_before"] is False and out["has_after"] is False




# --------------------------------------------------------------------------
# list_conversations (and its get_conversations alias)
# --------------------------------------------------------------------------


class TestListConversations:
    @pytest.fixture
    def many(self, tmp_path):
        d = Database(str(tmp_path / "many"))
        for i in range(30):
            d.save_conversation(_conv(f"k{i:02d}", texts=(f"body {i}",),
                                      when=T0 + timedelta(days=i),
                                      source="openai" if i % 2 else "codex"))
        yield d
        d.close()

    def test_cursor_paging_is_stable(self, many):
        server = create_server(db=many)
        ids, cursor = [], None
        while True:
            args = {"limit": 7}
            if cursor:
                args["cursor"] = cursor
            page = one(server, "list_conversations", args)
            ids += [c["id"] for c in page["conversations"]]
            if not page["has_more"]:
                break
            cursor = page["next_cursor"]
        assert ids == [f"k{i:02d}" for i in reversed(range(30))]






# --------------------------------------------------------------------------
# get_conversation (legacy reader, now paged)
# --------------------------------------------------------------------------


class TestGetConversationPaging:
    def test_messages_mode_pages(self, tmp_path):
        d = Database(str(tmp_path / "long"))
        try:
            d.save_conversation(_conv("long", texts=tuple(f"t{i}" for i in range(250))))
            server = create_server(db=d)
            first = one(server, "get_conversation", {"id": "long", "path_index": 0})
            assert len(first["messages"]) == 200 and first["has_more"] is True
            assert first["next_offset"] == 200
            rest = one(server, "get_conversation",
                       {"id": "long", "path_index": 0, "offset": 200, "limit": 5000})
            assert len(rest["messages"]) == 50 and rest["has_more"] is False
        finally:
            d.close()




# --------------------------------------------------------------------------
# C18 marginalia and lifecycle
# --------------------------------------------------------------------------


class TestMarginalia:
    def test_add_read_list_update(self, db):
        server = create_server(db=db)
        conv_note = one(server, "add_marginalia",
                        {"target_uris": ["llm-memex://conversation/c1"], "body": "on the whole"})
        assert conv_note["uri"] == f"llm-memex://marginalia/{conv_note['id']}"
        msg_note = one(server, "add_marginalia",
                       {"target_uris": ["llm-memex://conversation/c1#msg=c1-m2"],
                        "body": "this line", "note_kind": "highlight"})
        rec = one(server, "get_record", {"uri": msg_note["uri"]})
        assert rec["kind"] == "marginalia" and rec["body"] == "this line"
        assert rec["target_uris"] == ["llm-memex://conversation/c1#msg=c1-m2"]
        assert rec["note_kind"] == "highlight" and rec["archived_at"] is None
        # The 'note' kind is an alias of 'marginalia'.
        alias = one(server, "get_record", {"uri": f"llm-memex://note/{msg_note['id']}"})
        assert alias["uri"] == msg_note["uri"] and alias["kind"] == "marginalia"

        listed = one(server, "list_marginalia", {"target_uri": "llm-memex://conversation/c1"})
        assert [n["id"] for n in listed["marginalia"]] == [conv_note["id"], msg_note["id"]]
        assert listed["has_more"] is False
        narrowed = one(server, "list_marginalia",
                       {"target_uri": "llm-memex://conversation/c1#msg=c1-m2"})
        assert [n["id"] for n in narrowed["marginalia"]] == [msg_note["id"]]
        assert one(server, "list_marginalia",
                   {"target_uri": "llm-memex://conversation/c2"})["marginalia"] == []

        updated = one(server, "update_marginalia", {"id_or_uri": msg_note["uri"], "body": "edited"})
        assert updated["body"] == "edited" and updated["uri"] == msg_note["uri"]
        updated = one(server, "update_marginalia", {"id_or_uri": msg_note["id"], "note_kind": "question"})
        assert updated["note_kind"] == "question" and updated["body"] == "edited"
        assert one(server, "update_marginalia",
                   {"id_or_uri": "llm-memex://marginalia/nope", "body": "x"})["status"] == "not_found"




    def test_archive_and_restore_a_note(self, db):
        server = create_server(db=db)
        note = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c1"], "body": "keep"})
        archived = one(server, "archive_record", {"uri": note["uri"]})
        assert archived["uri"] == note["uri"] and archived["archived_at"].endswith("Z")
        again = one(server, "archive_record", {"uri": note["uri"]})
        assert again["archived_at"] == archived["archived_at"]  # idempotent
        assert one(server, "list_marginalia", {})["marginalia"] == []
        assert len(one(server, "list_marginalia", {"include_archived": True})["marginalia"]) == 1
        # An archived record still resolves (C1).
        assert one(server, "get_record", {"uri": note["uri"]})["archived_at"] == archived["archived_at"]
        restored = one(server, "restore_record", {"uri": note["uri"]})
        assert restored == {"uri": note["uri"], "archived_at": None, "dbs": ["default"]}
        assert len(one(server, "list_marginalia", {})["marginalia"]) == 1




class TestArchiveRecord:
    def test_conversation_soft_delete(self, db):
        server = create_server(db=db)
        out = one(server, "archive_record", {"uri": "llm-memex://conversation/c1#msg=c1-m1"})
        assert out["uri"] == "llm-memex://conversation/c1" and out["archived_at"]
        again = one(server, "archive_record", {"uri": "llm-memex://conversation/c1"})
        assert again["archived_at"] == out["archived_at"]
        assert one(server, "get_record", {"uri": "llm-memex://conversation/c1"})["archived_at"]
        restored = one(server, "restore_record", {"uri": "llm-memex://conversation/c1"})
        assert restored["archived_at"] is None
        assert db.execute_sql("SELECT archived_at FROM conversations WHERE id='c1'")[0]["archived_at"] is None


    def test_hard_delete_is_off_by_default(self, db, monkeypatch):
        monkeypatch.delenv(HARD_DELETE_ENV, raising=False)
        server = create_server(db=db)
        note = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        text = fails(server, "archive_record", {"uri": note["uri"], "hard": True})
        assert "llm-memex run note delete <note id> --apply" in text
        assert note["id"] not in text
        assert one(server, "get_record", {"uri": note["uri"]})["body"] == "x"


    def test_hard_delete_with_the_server_switch(self, db, monkeypatch):
        monkeypatch.setenv(HARD_DELETE_ENV, "1")
        server = create_server(db=db)
        note = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        out = one(server, "archive_record", {"uri": note["uri"], "hard": True})
        assert out == {"uri": note["uri"], "deleted": True}
        assert one(server, "get_record", {"uri": note["uri"]})["status"] == "not_found"
        tomb = db.execute_sql("SELECT uri, kind, deleted_at FROM tombstones")
        assert tomb[0]["uri"] == note["uri"] and tomb[0]["kind"] == "marginalia"
        assert tomb[0]["deleted_at"].endswith("Z")


    def test_conversations_are_never_hard_deleted(self, db, monkeypatch):
        monkeypatch.setenv(HARD_DELETE_ENV, "1")
        server = create_server(db=db)
        assert fails(server, "archive_record",
                     {"uri": "llm-memex://conversation/c1", "hard": True})
        assert db.load_conversation("c1") is not None



# --------------------------------------------------------------------------
# C16 list_changes
# --------------------------------------------------------------------------


class TestListChanges:
    """The tool wraps Database.list_changes."""




    def test_changes_end_to_end(self, db, monkeypatch):
        """Over the wire the tool lists archived conversations, notes and
        hard-deleted notes."""
        from datetime import timezone
        monkeypatch.setenv(HARD_DELETE_ENV, "1")
        server = create_server(db=db)
        first = one(server, "list_changes", {"limit": 1})
        assert first["has_more"] is True and first["next_cursor"]
        rest = one(server, "list_changes", {"cursor": first["next_cursor"]})
        uris = {u["uri"] for u in first["upserts"] + rest["upserts"]}
        assert {"llm-memex://conversation/c1", "llm-memex://conversation/c2"} <= uris
        since = (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        note = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        one(server, "archive_record", {"uri": note["uri"], "hard": True})
        one(server, "archive_record", {"uri": "llm-memex://conversation/c1"})
        kept = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c2"], "body": "kept"})
        one(server, "archive_record", {"uri": kept["uri"]})
        changes = one(server, "list_changes", {"since": since})
        assert note["uri"] in {t["uri"] for t in changes["tombstones"]}
        c1 = [u for u in changes["upserts"] if u["uri"] == "llm-memex://conversation/c1"]
        assert c1 and c1[0]["archived_at"]
        listed = [u for u in changes["upserts"] if u["uri"] == kept["uri"]]
        assert listed and listed[0]["kind"] == "marginalia" and listed[0]["archived_at"]


# --------------------------------------------------------------------------
# get_stats and get_import_status
# --------------------------------------------------------------------------




# --------------------------------------------------------------------------
# notes.archived_at on a database without it
# --------------------------------------------------------------------------


class TestNotesArchivedColumn:
    def _columns(self, path):
        conn = sqlite3.connect(path)
        try:
            return {r[1] for r in conn.execute("PRAGMA table_info(notes)")}
        finally:
            conn.close()

    def test_old_schema_reads_and_cheap_upgrade(self, tmp_path):
        """A database from before this change has no notes.archived_at: a
        read-only server reads it as-is; a writable one adds the column."""
        d = Database(str(tmp_path / "old"))
        d.save_conversation(_conv("c1"))
        note_id = d.add_note(conversation_id="c1", text="old note")
        path = d.db_path
        # As a version before the column left it.
        d.conn.execute("DROP INDEX idx_notes_modified")
        for col in ("modified_at", "archived_at"):
            d.conn.execute(f"ALTER TABLE notes DROP COLUMN {col}")
        d.conn.commit()
        d.close()
        assert "archived_at" not in self._columns(path)

        ro = Database(str(tmp_path / "old"), readonly=True)
        try:
            server = create_server(db=ro)
            assert one(server, "list_marginalia", {})["marginalia"][0]["archived_at"] is None
            assert one(server, "get_record",
                       {"uri": f"llm-memex://marginalia/{note_id}"})["body"] == "old note"
        finally:
            ro.close()
        assert "archived_at" not in self._columns(path)

        rw = Database(str(tmp_path / "old"))  # a writable open adds both columns
        try:
            assert {"archived_at", "modified_at"} <= self._columns(path)
            server = create_server(db=rw)
            create_server(db=rw)  # idempotent
            out = one(server, "archive_record", {"uri": f"llm-memex://marginalia/{note_id}"})
            assert out["archived_at"]
        finally:
            rw.close()
        # The database still opens with the stock schema code afterwards.
        again = Database(str(tmp_path / "old"))
        try:
            assert again.get_notes(conversation_id="c1")[0]["text"] == "old note"
        finally:
            again.close()


# --------------------------------------------------------------------------
# One load per call (llm-P2) and branches shown once (llm-P8)
# --------------------------------------------------------------------------






# --------------------------------------------------------------------------
# D12: `llm-memex mcp` never creates its store
# --------------------------------------------------------------------------


def _write_config(path, primary, dbs):
    lines = [f"primary: {primary}", "databases:"] if primary else ["databases:"]
    for name, location in dbs.items():
        lines += [f"  {name}:", f"    path: {json.dumps(str(location))}"]
    path.write_text("\n".join(lines) + "\n")


def _main_refuses(capsys):
    from llm_memex import mcp as mcp_module

    with pytest.raises(SystemExit) as exc:
        mcp_module.main()
    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""  # nothing on stdout: no MCP was spoken
    return err


class TestStoreNeverCreated:
    def test_missing_primary_refuses_before_serving(self, tmp_path, monkeypatch, capsys):
        cfg = tmp_path / "config.yaml"
        _write_config(cfg, "main", {"main": tmp_path / "main", "b": tmp_path / "b"})
        monkeypatch.setenv("MEMEX_CONFIG", str(cfg))
        err = _main_refuses(capsys)
        assert err.count("\n") == 1  # one line
        assert "'main'" in err and str(tmp_path / "main" / "conversations.db") in err
        assert f"llm-memex import <source> --db {tmp_path / 'main'}" in err
        assert not (tmp_path / "main").exists() and not (tmp_path / "b").exists()







    def test_missing_secondary_is_skipped_and_reported(self, tmp_path, monkeypatch):
        main = Database(str(tmp_path / "main"))
        main.save_conversation(_conv("c1"))
        main.close()
        cfg = tmp_path / "config.yaml"
        _write_config(cfg, "main", {"main": tmp_path / "main", "gone": tmp_path / "gone"})
        monkeypatch.setenv("MEMEX_CONFIG", str(cfg))
        from llm_memex.mcp import _load_server_config, startup_refusal

        assert startup_refusal(_load_server_config()) is None
        server = create_server()

        async def session_calls(s):
            stats = await call(s, "get_stats")
            status = await call(s, "get_import_status")
            error_text = await error(s, "get_stats", {"db": "gone"})
            record = await call(s, "get_record", {"uri": "llm-memex://conversation/c1"})
            return stats, status, error_text, record

        stats, status, error_text, record = run(server, session_calls)
        assert set(stats["databases"]) == {"main"} and stats["missing"] == ["gone"]
        assert status["missing"] == ["gone"]
        assert "does not exist yet" in error_text
        assert "llm-memex import <source> --db <name>" in error_text
        assert str(tmp_path) not in error_text
        assert record["db"] == "main"
        assert not (tmp_path / "gone").exists()


