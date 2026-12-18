"""Contract v2 surface of the llm-memex MCP server, tested over the wire.

Every call here goes through a real MCP client session (the SDK's in-memory
transport), so these tests see what an agent sees: tool annotations, the
structured result, the text block, and error results.
"""
import asyncio
import json
import os
import shlex
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path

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
    def test_server_info_and_instructions(self, db):
        server = create_server(db=db)

        async def check(session):
            # The in-memory helper initializes for us; re-initializing returns
            # the same InitializeResult.
            return await session.initialize()

        init = run(server, check)
        assert init.serverInfo.name == "llm-memex"
        assert init.serverInfo.version == version("llm-memex")
        assert init.instructions and "llm-memex://conversation/" in init.instructions
        assert "untrusted" in init.instructions

    def test_every_tool_has_hints_and_a_description(self, db):
        server = create_server(db=db, sql_write=True)
        tools = run(server, lambda s: s.list_tools()).tools
        assert len(tools) == 21
        for tool in tools:
            assert tool.description and tool.description.strip(), tool.name
            assert tool.annotations.readOnlyHint is not None, tool.name
            assert tool.annotations.destructiveHint is not None, tool.name
            if tool.annotations.readOnlyHint:
                assert tool.annotations.destructiveHint is False, tool.name
        deprecated = {t.name for t in tools if t.description.startswith("Deprecated alias")}
        assert deprecated == {"get_conversations", "add_note"}

    def test_schema_prose_is_not_in_tool_descriptions(self, db):
        tools = run(create_server(db=db), lambda s: s.list_tools()).tools
        for tool in tools:
            assert "CREATE TABLE" not in tool.description, tool.name
            assert len(tool.description) < 600, tool.name

    def test_does_not_import_fastmcp(self):
        import subprocess
        import sys
        out = subprocess.run(
            [sys.executable, "-c", "import sys, llm_memex.mcp; print('fastmcp' in sys.modules)"],
            capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "False"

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
        import os
        import sys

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

    def test_resources_still_served(self, db):
        server = create_server(db=db)

        async def read(session):
            schema = await session.read_resource("llm-memex://schema")
            dbs = await session.read_resource("llm-memex://databases")
            return schema.contents[0].text, json.loads(dbs.contents[0].text)

        schema, dbs = run(server, read)
        assert "CREATE TABLE conversations" in schema
        # llmB-7: the resource keeps the shape it had before contract v2.
        assert dbs == {"default": {**db.get_statistics(), "primary": True}}
        assert set(dbs["default"]) == {
            "total_conversations", "total_messages", "sources", "models", "tags",
            "enrichment_types", "provenance_tracked", "primary"}
        assert dbs["default"]["total_conversations"] == 2

    def test_databases_resource_lists_every_database(self, tmp_path):
        for name in ("a", "b"):
            Database(str(tmp_path / name)).close()
        registry = DatabaseRegistry({"primary": "b", "databases": {
            n: {"path": str(tmp_path / n)} for n in ("a", "b")}})
        try:
            async def read(session):
                dbs = await session.read_resource("llm-memex://databases")
                return json.loads(dbs.contents[0].text)

            dbs = run(create_server(registry=registry), read)
            assert list(dbs) == ["a", "b"]
            assert (dbs["a"]["primary"], dbs["b"]["primary"]) == (False, True)
            assert dbs["a"]["total_conversations"] == 0
        finally:
            registry.close()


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


class TestWireFormat:
    """What the fastmcp 2 server sent, the SDK server sends too (D7)."""

    def test_every_tool_declares_fastmcp_2s_output_schema(self, db):
        tools = run(create_server(db=db, sql_write=True), lambda s: s.list_tools()).tools
        wrapped = {t.name for t in tools if set(t.outputSchema.get("properties", {})) == {"result"}}
        assert wrapped == WRAPPED
        for tool in tools:
            if tool.name not in WRAPPED:
                assert tool.outputSchema == {"additionalProperties": True, "type": "object"}, tool.name
        conv = next(t for t in tools if t.name == "get_conversation").outputSchema
        assert conv == {
            "type": "object", "required": ["result"],
            "properties": {"result": {"anyOf": [
                {"additionalProperties": True, "type": "object"}, {"type": "string"}]}},
        }

    def test_schemas_carry_no_titles_but_keep_title_arguments(self, db):
        tools = run(create_server(db=db, sql_write=True), lambda s: s.list_tools()).tools
        for tool in tools:
            assert _titles(tool.inputSchema) == [], tool.name
            assert _titles(tool.outputSchema) == [], tool.name
        by_name = {t.name: t for t in tools}
        for name in ("list_conversations", "update_conversations"):
            prop = by_name[name].inputSchema["properties"]["title"]
            assert prop["description"] and prop["anyOf"], name

    def test_titles_do_not_change_argument_validation(self, db):
        """Pruned schemas still validate on the server: a wrong type fails."""
        text = fails(create_server(db=db), "list_conversations", {"title": 5})
        assert "validation error" in text and "title" in text

    def test_a_dict_is_one_compact_block_plus_structured_content(self, tmp_path):
        d = Database(str(tmp_path / "u"))
        try:
            d.save_conversation(_conv("u1", title="Café ☕ notes"))
            server = create_server(db=d)

            async def raw(session):
                return await session.call_tool("get_record", {"uri": "llm-memex://conversation/u1"})

            result = run(server, raw)
            assert not result.isError and len(result.content) == 1
            text = result.content[0].text
            assert text == json.dumps(result.structuredContent, ensure_ascii=False,
                                      separators=(",", ":"))
            assert "Café ☕ notes" in text
        finally:
            d.close()

    def test_get_conversation_dict_mode_is_boxed(self, db):
        async def raw(session):
            return await session.call_tool("get_conversation", {"id": "c1"})

        result = run(create_server(db=db), raw)
        assert set(result.structuredContent) == {"result"}
        assert json.loads(result.content[0].text) == result.structuredContent["result"]
        assert result.structuredContent["result"]["id"] == "c1"

    def test_tool_errors_carry_their_own_message(self, db):
        server = create_server(db=db)
        assert fails(server, "get_conversation", {"id": "zz"}) == "Conversation not found: zz"
        assert fails(server, "no_such_tool") == "Unknown tool: no_such_tool"

    def test_argument_errors_have_no_prefix_and_keep_urls(self, db):
        text = fails(create_server(db=db), "append_message",
                     {"conversation_id": "c1", "role": "user", "content": "not a list"})
        assert text.startswith("1 validation error for ")
        assert "Error executing tool" not in text and "Error calling tool" not in text
        assert "https://errors.pydantic.dev/" in text and "<path>" not in text

    def test_an_unexpected_exception_names_the_tool(self, db, monkeypatch):
        from llm_memex import read

        def boom(database):
            raise RuntimeError("stats broke at /home/someone/.memex/db/conversations.db")

        monkeypatch.setattr(read, "stats", boom)
        text = fails(create_server(db=db), "get_stats")
        assert text == "Error calling tool 'get_stats': stats broke at <path>"

    @pytest.mark.parametrize("message, scrubbed", [
        ("open /home/u/.memex/db failed", "open <path> failed"),
        ('path "/srv/a/b"', 'path "<path>"'),
        ("file:///home/u/db?mode=ro", "file://<path>?mode=ro"),
        ("see https://errors.pydantic.dev/2.13/v/list_type", None),
        ("llm-memex://conversation/a/b is archived", None),
    ])
    def test_scrub_keeps_urls_and_hides_host_paths(self, message, scrubbed):
        from llm_memex.mcp import _scrub
        assert _scrub(message) == (message if scrubbed is None else scrubbed)

    @pytest.mark.parametrize("env, level", [
        (None, "WARNING"), ("debug", "DEBUG"), ("INFO", "INFO"), ("loud", "WARNING"),
    ])
    def test_log_level(self, monkeypatch, env, level):
        from llm_memex.mcp import _log_level
        if env is None:
            monkeypatch.delenv("FASTMCP_LOG_LEVEL", raising=False)
        else:
            monkeypatch.setenv("FASTMCP_LOG_LEVEL", env)
        assert _log_level() == level


# --------------------------------------------------------------------------
# C14 get_schema
# --------------------------------------------------------------------------


class TestGetSchema:
    def test_tables_columns_and_hidden_tables(self, db):
        schema = one(create_server(db=db), "get_schema")
        tables = schema["tables"]
        assert {"conversations", "messages", "notes", "tags", "provenance"} <= set(tables)
        assert tables["messages_fts"]["type"] == "fts5"
        for hidden in ("messages_fts_data", "messages_fts_idx", "messages_fts_content",
                       "messages_fts_docsize", "messages_fts_config", "schema_version"):
            assert hidden not in tables
        assert not any(name.startswith("sqlite_") for name in tables)
        conv = tables["conversations"]
        assert conv["record_kind"] == "conversation"
        assert tables["notes"]["record_kind"] == "marginalia"
        cols = {c["name"]: c for c in conv["columns"]}
        assert cols["archived_at"]["soft_delete"] is True
        assert cols["created_at"]["tz"]
        assert cols["id"]["pk"]
        assert conv["ddl"].startswith("CREATE TABLE")
        assert schema["tips"]

    def test_unknown_db_is_an_error(self, db, tmp_path):
        registry = DatabaseRegistry({"primary": "a",
                                     "databases": {"a": {"path": str(tmp_path / "a")}}})
        try:
            text = fails(create_server(registry=registry), "get_schema", {"db": "nope"})
            assert "nope" in text and str(tmp_path) not in text
        finally:
            registry.close()


# --------------------------------------------------------------------------
# C11/C13/C15 get_record_kinds and get_record
# --------------------------------------------------------------------------


class TestGetRecord:
    def test_kinds_declare_only_real_kinds(self, db):
        kinds = one(create_server(db=db), "get_record_kinds")["kinds"]
        assert [k["kind"] for k in kinds] == ["conversation", "marginalia"]
        marg = kinds[1]
        # notes.updated_at is the note's edit time (a merge keeps the bundle's),
        # so the change cursor is modified_at.
        assert (marg["table"], marg["id_column"], marg["updated_column"]) == ("notes", "id", "modified_at")
        # conversations has a change cursor once modified_at exists (track
        # llm-A adds it on a writable open); never updated_at, the source's time.
        has_cursor = any(r["name"] == "modified_at" for r in db.execute_sql(
            "SELECT name FROM pragma_table_info('conversations')"))
        assert kinds[0].get("updated_column") == ("modified_at" if has_cursor else None)

    def test_conversation(self, db):
        rec = one(create_server(db=db), "get_record", {"uri": "llm-memex://conversation/c1"})
        assert rec["uri"] == "llm-memex://conversation/c1"
        assert rec["kind"] == "conversation"
        assert rec["title"] == "Alpha talk"
        assert "fragment" not in rec and "segment" not in rec

    def test_message_fragment(self, db):
        rec = one(create_server(db=db), "get_record",
                  {"uri": "llm-memex://conversation/c1#msg=c1-m2"})
        assert rec["uri"] == "llm-memex://conversation/c1"
        assert rec["fragment"] == "msg=c1-m2"
        seg = rec["segment"]
        assert seg["type"] == "message" and seg["id"] == "c1-m2"
        assert seg["text"] == "beta gamma"
        assert seg["uri"] == "llm-memex://conversation/c1#msg=c1-m2"

    def test_unknown_message_is_a_segment_error_not_not_found(self, db):
        rec = one(create_server(db=db), "get_record",
                  {"uri": "llm-memex://conversation/c1#msg=nope"})
        assert rec["segment"] is None and rec["segment_error"]
        assert rec["fragment"] == "msg=nope"

    def test_range_fragment(self, db):
        rec = one(create_server(db=db), "get_record",
                  {"uri": "llm-memex://conversation/c1#msg-2-3"})
        seg = rec["segment"]
        assert seg["type"] == "messages" and seg["path_length"] == 3
        assert [m["position"] for m in seg["messages"]] == [2, 3]
        assert [m["text"] for m in seg["messages"]] == ["beta gamma", "delta epsilon"]
        single = one(create_server(db=db), "get_record",
                     {"uri": "llm-memex://conversation/c1#msg-1"})["segment"]
        assert [m["id"] for m in single["messages"]] == ["c1-m1"]
        past = one(create_server(db=db), "get_record",
                   {"uri": "llm-memex://conversation/c1#msg-5-9"})
        assert past["segment"] is None and "3 messages" in past["segment_error"]

    def test_unknown_fragment_is_echoed(self, db):
        rec = one(create_server(db=db), "get_record",
                  {"uri": "llm-memex://conversation/c1#something-else"})
        assert rec["fragment"] == "something-else" and "segment" not in rec

    def test_not_found_shape(self, db):
        uri = "llm-memex://conversation/missing#msg=x"
        assert one(create_server(db=db), "get_record", {"uri": uri}) == {
            "status": "not_found", "uri": uri}

    def test_errors_are_top_level(self, db):
        server = create_server(db=db)
        wrong = one(server, "get_record", {"uri": "mail-memex://email/x"})
        assert wrong["error"] == "wrong_archive"
        kind = one(server, "get_record", {"uri": "llm-memex://message/x"})
        assert kind["error"] == "unknown_kind" and "marginalia" in kind["detail"]
        bad = one(server, "get_record", {"uri": "not a uri"})
        assert bad["error"] == "invalid_uri"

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

    def test_db_argument_pins_one_database(self, registry):
        rec = one(create_server(registry=registry), "get_record",
                  {"uri": "llm-memex://conversation/shared", "db": "claude_code"})
        assert rec["db"] == "claude_code"
        missing = one(create_server(registry=registry), "get_record",
                      {"uri": "llm-memex://conversation/shared", "db": "openai"})
        assert missing["status"] == "not_found"

    def test_configured_order_wins(self, registry):
        registry.config["resolve_order"] = ["claude_code", "claude_code_full"]
        rec = one(create_server(registry=registry), "get_record",
                  {"uri": "llm-memex://conversation/shared"})
        assert rec["db"] == "claude_code" and rec["also_in"] == ["claude_code_full"]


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

    def test_primary_first(self, registry):
        assert self._add(registry, "chat")["db"] == "conversations"

    def test_full_copy_when_it_alone_holds_it(self, registry):
        registry.get_db("codex").execute_sql("DELETE FROM conversations WHERE id = 'sess1'")
        assert self._add(registry, "sess1")["db"] == "codex_full"

    def test_configured_write_order(self, registry):
        registry.config["write_order"] = ["codex_full"]
        assert self._add(registry, "sess1")["db"] == "codex_full"

    def test_db_argument_pins_one_database(self, registry):
        note = one(create_server(registry=registry), "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/sess1"], "body": "x",
                    "db": "codex_full"})
        assert note["db"] == "codex_full"

    def test_hard_delete_hint_names_the_database(self, registry, monkeypatch):
        monkeypatch.delenv(HARD_DELETE_ENV, raising=False)
        server = create_server(registry=registry)
        for cid, holder in (("sess1", "codex"), ("chat", "conversations")):
            note = self._add(registry, cid)
            text = fails(server, "archive_record", {"uri": note["uri"], "hard": True})
            assert "llm-memex run note delete <note id> --db <name> --apply" in text
            assert f'in the database named "{holder}"' in text
            assert note["id"] not in text  # D13: never the id in a command
            assert one(server, "get_record", {"uri": note["uri"]})["body"] == "mine"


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

    def test_fallback_check_for_an_older_kit(self, db, monkeypatch):
        """With a kit that still allows the pragma, the server refuses it by
        name, but not a string literal or comment that mentions it."""
        from llm_memex import mcp as mcp_module

        monkeypatch.setattr(mcp_module, "_KIT_ALLOWS_DATABASE_LIST", True)
        server = create_server(db=db)
        for sql in ("PRAGMA database_list", "select * from Pragma_Database_List",
                    "SELECT 1; -- x\nPRAGMA database_list"):
            assert "database_list is not permitted" in fails(server, "execute_sql", {"sql": sql})
        for sql in ("SELECT count(*) AS n FROM messages WHERE content LIKE '%database_list%'",
                    "SELECT 0 AS n -- database_list", "SELECT 0 AS n /* database_list */",
                    "SELECT count(*) AS n FROM messages WHERE content = 'it''s database_list'"):
            assert one(server, "execute_sql", {"sql": sql})["rows"] == [{"n": 0}], sql

    def test_write_tool_only_with_sql_write(self, db):
        names = {t.name for t in run(create_server(db=db), lambda s: s.list_tools()).tools}
        assert "execute_sql_write" not in names
        server = create_server(db=db, sql_write=True)
        out = one(server, "execute_sql_write",
                  {"sql": "UPDATE conversations SET summary = 's' WHERE id = ?", "params": ["c1"]})
        assert out["changes"] == 1
        tool = {t.name: t for t in run(server, lambda s: s.list_tools()).tools}["execute_sql_write"]
        assert tool.annotations.destructiveHint is True

    def test_sql_write_from_config(self, tmp_path, monkeypatch):
        Database(str(tmp_path / "a")).close()  # the server never creates it (D12)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"primary: a\nsql_write: true\ndatabases:\n  a:\n    path: {tmp_path / 'a'}\n")
        monkeypatch.setenv("MEMEX_CONFIG", str(cfg))
        server = create_server()
        names = {t.name for t in run(server, lambda s: s.list_tools()).tools}
        assert "execute_sql_write" in names
        # The lifespan opened the configured database.
        assert one(server, "get_stats")["databases"]["a"]["conversations"] == 0


# --------------------------------------------------------------------------
# search (C22 literal quoting, C23 bounds)
# --------------------------------------------------------------------------


class TestSearch:
    def test_and_first(self, db):
        out = one(create_server(db=db), "search", {"query": "beta gamma"})
        assert [h["message_id"] for h in out["hits"]] == ["c1-m2"]
        assert "fallback" not in out
        hit = out["hits"][0]
        assert hit["uri"] == "llm-memex://conversation/c1#msg=c1-m2"
        assert hit["conversation_uri"] == "llm-memex://conversation/c1"
        assert "«" in hit["snippet"] and hit["score"] > 0

    def test_or_fallback_is_marked(self, db):
        out = one(create_server(db=db), "search", {"query": "alpha zeta"})
        assert out["fallback"] == "or"
        assert {h["message_id"] for h in out["hits"]} == {"c1-m1", "c2-m2"}

    def test_no_fallback_for_one_word(self, db):
        out = one(create_server(db=db), "search", {"query": "nothinglikethis"})
        assert out["hits"] == [] and "fallback" not in out and out["has_more"] is False

    @pytest.mark.parametrize("query", [
        '"', "-", "*", "alpha:", "NEAR(", "AND", "OR", "NOT alpha", "alpha -beta",
        "c++", "col:alpha", "\x00\x07alpha", "(", "'; DROP TABLE x; --", "^alpha",
    ])
    def test_hostile_input_is_literal(self, db, query):
        out = one(create_server(db=db), "search", {"query": query})
        assert isinstance(out["hits"], list)

    def test_raw_fts_is_opt_in(self, db):
        server = create_server(db=db)
        out = one(server, "search", {"query": "alpha OR zeta", "raw_fts": True})
        assert len(out["hits"]) == 2 and "fallback" not in out
        assert fails(server, "search", {"query": "NEAR(", "raw_fts": True})

    def test_filters(self, db):
        server = create_server(db=db)
        assert [h["message_id"] for h in one(server, "search",
                {"query": "gamma", "source": "codex"})["hits"]] == ["c2-m1"]
        assert [h["message_id"] for h in one(server, "search",
                {"query": "gamma", "role": "assistant"})["hits"]] == ["c1-m2"]
        assert [h["message_id"] for h in one(server, "search",
                {"query": "gamma", "after": "2026-03-05"})["hits"]] == ["c2-m1"]
        assert [h["message_id"] for h in one(server, "search",
                {"query": "gamma", "before": "2026-03-05T00:00:00Z"})["hits"]] == ["c1-m2"]
        assert one(server, "search", {"query": "gamma", "conversation_id": "c2"})["hits"][0]["conversation_id"] == "c2"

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

    def test_limit_is_clamped(self, db):
        server = create_server(db=db)
        assert len(one(server, "search", {"query": "gamma", "limit": 0})["hits"]) == 1
        assert len(one(server, "search", {"query": "gamma", "limit": 10**6})["hits"]) == 2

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

    def test_ids_instead_of_uri_and_bounds(self, db):
        out = one(create_server(db=db), "get_context",
                  {"conversation_id": "c1", "message_id": "c1-m3", "before": 1, "after": 5})
        assert [m["id"] for m in out["messages"]] == ["c1-m2", "c1-m3"]
        assert out["has_before"] is True

    def test_not_found_and_errors(self, db):
        server = create_server(db=db)
        assert one(server, "get_context", {"conversation_id": "c1", "message_id": "x"})["status"] == "not_found"
        assert one(server, "get_context", {"uri": "llm-memex://conversation/zz#msg=x"})["status"] == "not_found"
        assert "conversation_id" in fails(server, "get_context", {})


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

    def test_date_range_and_filters(self, many):
        server = create_server(db=many)
        page = one(server, "list_conversations",
                   {"after": "2026-03-05", "before": "2026-03-08", "sort": "created"})
        assert [c["id"] for c in page["conversations"]] == ["k06", "k05", "k04"]
        codex = one(server, "list_conversations", {"source": "codex", "limit": 200})
        assert len(codex["conversations"]) == 15
        first = codex["conversations"][0]
        assert first["uri"] == f"llm-memex://conversation/{first['id']}"
        assert one(server, "list_conversations", {"ids": ["k01", "k02"]})["conversations"][0]["id"] == "k02"
        preview = one(server, "list_conversations", {"ids": ["k03"], "preview": True})
        assert preview["conversations"][0]["preview"]["text"].startswith("body 3")
        assert one(server, "list_conversations", {"search": "body 7"})["conversations"][0]["id"] == "k07"

    def test_limit_is_clamped(self, many):
        server = create_server(db=many)
        assert len(one(server, "list_conversations", {"limit": 10**6})["conversations"]) == 30
        page = one(server, "list_conversations", {"limit": 0})
        assert len(page["conversations"]) == 1 and page["has_more"] is True

    def test_bad_inputs_are_errors(self, many):
        server = create_server(db=many)
        assert fails(server, "list_conversations", {"after": "yesterday"})
        assert fails(server, "list_conversations", {"sort": "title"})
        assert fails(server, "list_conversations", {"cursor": "garbage"})

    def test_get_conversations_alias(self, many):
        server = create_server(db=many)
        page = one(server, "get_conversations", {"source": "codex", "limit": 5})
        assert len(page["conversations"]) == 5 and page["has_more"] is True
        assert page["next_offset"] == 5
        # Words are ANDed literals now (C22); it used to OR them.
        hit = one(server, "get_conversations", {"search": "body 7"})["conversations"]
        assert [c["id"] for c in hit] == ["k07"]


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


    def test_formats_are_plain_text(self, db):
        """A string result goes out as one text block, the string itself, and
        as {"result": text} in structuredContent (fastmcp 2's wrapper)."""
        server = create_server(db=db)

        async def both(session):
            md = await session.call_tool("get_conversation", {"id": "c1", "format": "markdown"})
            js = await session.call_tool("get_conversation", {"id": "c1", "format": "json"})
            one_path = await session.call_tool(
                "get_conversation", {"id": "c1", "format": "markdown", "path_index": 0})
            bad = await session.call_tool(
                "get_conversation", {"id": "c1", "format": "markdown", "path_index": 9})
            return md, js, one_path, bad

        md, js, one_path, bad = run(server, both)
        assert len(md.content) == 1 and md.content[0].text.startswith("# Alpha talk")
        assert md.structuredContent == {"result": md.content[0].text}
        assert "**assistant**: beta gamma" in md.content[0].text
        assert [m["id"] for m in json.loads(js.content[0].text)["messages"]] == ["c1-m1", "c1-m2", "c1-m3"]
        assert one_path.content[0].text == md.content[0].text
        assert bad.isError and "out of range" in bad.content[0].text
        assert "not found" in fails(server, "get_conversation", {"id": "zz"})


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

    def test_replies_and_validation(self, db):
        server = create_server(db=db)
        parent = one(server, "add_marginalia",
                     {"target_uris": ["llm-memex://conversation/c1"], "body": "first"})
        reply = one(server, "add_marginalia",
                    {"target_uris": ["llm-memex://conversation/c1"], "body": "reply",
                     "parent_uri": parent["uri"]})
        assert one(server, "get_record", {"uri": reply["uri"]})["parent_uri"] == parent["uri"]
        assert "exactly one" in fails(server, "add_marginalia", {
            "target_uris": ["llm-memex://conversation/c1", "llm-memex://conversation/c2"],
            "body": "x"})
        assert fails(server, "add_marginalia",
                     {"target_uris": ["llm-memex://conversation/c1"], "body": "   "})
        assert one(server, "add_marginalia", {"target_uris": ["llm-memex://conversation/zz"],
                                              "body": "x"})["status"] == "not_found"
        assert fails(server, "add_marginalia",
                     {"target_uris": ["llm-memex://conversation/c1#msg=nope"], "body": "x"})

    def test_paging(self, db):
        server = create_server(db=db)
        ids = [one(server, "add_marginalia", {"target_uris": ["llm-memex://conversation/c2"],
                                              "body": f"n{i}"})["id"] for i in range(5)]
        page = one(server, "list_marginalia", {"limit": 2})
        assert [n["id"] for n in page["marginalia"]] == ids[:2]
        assert page["has_more"] is True and page["next_offset"] == 2
        last = one(server, "list_marginalia", {"limit": 2, "offset": 4})
        assert [n["id"] for n in last["marginalia"]] == ids[4:] and last["has_more"] is False
        assert "next_offset" not in last
        assert len(one(server, "list_marginalia", {"limit": 0})["marginalia"]) == 1

    def test_add_note_alias(self, db):
        server = create_server(db=db)
        out = one(server, "add_note", {"conversation_id": "c1", "message_id": "c1-m1", "text": "t"})
        assert out["target_kind"] == "message"
        assert out["uri"] == f"llm-memex://marginalia/{out['note_id']}"
        assert one(server, "get_record", {"uri": out["uri"]})["body"] == "t"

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

    def test_since_filter(self, db):
        server = create_server(db=db)
        one(server, "add_marginalia", {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        assert len(one(server, "list_marginalia", {"since": "2000-01-01T00:00:00Z"})["marginalia"]) == 1
        assert one(server, "list_marginalia", {"since": "2999-01-01"})["marginalia"] == []
        assert fails(server, "list_marginalia", {"since": "last week"})

    def test_since_compares_in_the_zone_get_schema_gives(self, db, monkeypatch):
        """llmB-5: in a UTC-6 zone, a note edited just now is after a time a
        minute ago and before a time a minute ahead, both given in UTC, and
        get_schema says the column is UTC."""
        import time
        from datetime import timezone
        monkeypatch.setenv("TZ", "America/Chicago")
        time.tzset()
        try:
            server = create_server(db=db)
            note = one(server, "add_marginalia",
                       {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
            one(server, "update_marginalia", {"id_or_uri": note["uri"], "body": "edited"})
            now = datetime.now(timezone.utc)
            iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
            ago = one(server, "list_marginalia", {"since": iso(now - timedelta(minutes=1))})
            assert [n["id"] for n in ago["marginalia"]] == [note["id"]]
            ahead = one(server, "list_marginalia", {"since": iso(now + timedelta(minutes=1))})
            assert ahead["marginalia"] == []
            notes = {c["name"]: c for c in
                     one(server, "get_schema")["tables"]["notes"]["columns"]}
            assert notes["updated_at"]["tz"] == "utc-naive"
        finally:
            monkeypatch.undo()
            time.tzset()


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

    def test_not_found(self, db):
        server = create_server(db=db)
        for tool in ("archive_record", "restore_record"):
            uri = "llm-memex://conversation/none"
            assert one(server, tool, {"uri": uri}) == {"status": "not_found", "uri": uri}

    def test_hard_delete_is_off_by_default(self, db, monkeypatch):
        monkeypatch.delenv(HARD_DELETE_ENV, raising=False)
        server = create_server(db=db)
        note = one(server, "add_marginalia",
                   {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        text = fails(server, "archive_record", {"uri": note["uri"], "hard": True})
        assert "llm-memex run note delete <note id> --apply" in text
        assert note["id"] not in text
        assert one(server, "get_record", {"uri": note["uri"]})["body"] == "x"

    def test_hard_delete_refusal_never_echoes_a_hostile_id(self, db, monkeypatch):
        """D13: a note id from an imported bundle can hold shell syntax; the
        refusal's command uses a placeholder and the id appears nowhere."""
        from llm_memex import marginalia

        monkeypatch.delenv(HARD_DELETE_ENV, raising=False)
        hostile = "n'; touch pwned; $(id) `id`\nrm -rf ~"
        added = marginalia.merge_notes(db, [{"id": hostile, "conversation_id": "c1",
                                             "text": "from a bundle"}])
        assert added["added"] == 1
        uri = marginalia.note_uri(hostile)
        server = create_server(db=db)
        assert one(server, "get_record", {"uri": uri})["id"] == hostile
        text = fails(server, "archive_record", {"uri": uri, "hard": True})
        assert "llm-memex run note delete <note id> --apply" in text
        for part in ("pwned", "$(id)", "`id`", "rm -rf"):
            assert part not in text
        assert one(server, "get_record", {"uri": uri})["body"] == "from a bundle"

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

    def test_hard_delete_refuses_a_note_with_replies(self, db, monkeypatch):
        monkeypatch.setenv(HARD_DELETE_ENV, "1")
        server = create_server(db=db)
        parent = one(server, "add_marginalia",
                     {"target_uris": ["llm-memex://conversation/c1"], "body": "p"})
        one(server, "add_marginalia", {"target_uris": ["llm-memex://conversation/c1"],
                                       "body": "r", "parent_uri": parent["uri"]})
        assert "repl" in fails(server, "archive_record", {"uri": parent["uri"], "hard": True})

    def test_conversations_are_never_hard_deleted(self, db, monkeypatch):
        monkeypatch.setenv(HARD_DELETE_ENV, "1")
        server = create_server(db=db)
        assert fails(server, "archive_record",
                     {"uri": "llm-memex://conversation/c1", "hard": True})
        assert db.load_conversation("c1") is not None

    def test_readonly_database(self, db, tmp_path):
        path = str(tmp_path / "main")
        ro = Database(path, readonly=True)
        try:
            server = create_server(db=ro)
            assert "read-only" in fails(server, "archive_record", {"uri": "llm-memex://conversation/c1"})
            assert "read-only" in fails(server, "add_marginalia",
                                        {"target_uris": ["llm-memex://conversation/c1"], "body": "x"})
        finally:
            ro.close()


# --------------------------------------------------------------------------
# C16 list_changes
# --------------------------------------------------------------------------


class TestListChanges:
    """The tool wraps Database.list_changes."""

    def test_passes_through_and_clamps(self, db, monkeypatch):
        calls = []

        def fake(since=None, limit=500, cursor=None):
            calls.append((since, limit, cursor))
            return {"upserts": [], "tombstones": [], "next_cursor": None, "has_more": False}

        monkeypatch.setattr(db, "list_changes", fake, raising=False)
        server = create_server(db=db)
        out = one(server, "list_changes", {"since": "2026-12-01T00:00:00Z", "limit": 99999})
        assert out == {"upserts": [], "tombstones": [], "next_cursor": None,
                       "has_more": False, "db": "default"}
        one(server, "list_changes", {"limit": 0, "cursor": "abc"})
        assert calls == [("2026-12-01T00:00:00Z", 5000, None), (None, 1, "abc")]

    def test_errors_are_tool_errors(self, db, monkeypatch):
        def bad(**kwargs):
            raise ValueError("invalid cursor")

        monkeypatch.setattr(db, "list_changes", bad, raising=False)
        assert "invalid cursor" in fails(create_server(db=db), "list_changes", {"cursor": "x"})
        import llm_memex.db
        unavailable = getattr(llm_memex.db, "ChangesUnavailable", None)
        if unavailable is not None:
            def none_yet(**kwargs):
                raise unavailable("this database has no change cursor yet")

            monkeypatch.setattr(db, "list_changes", none_yet, raising=False)
            assert "no change cursor" in fails(create_server(db=db), "list_changes")

    def test_without_a_change_feed(self, db, monkeypatch):
        monkeypatch.delattr(Database, "list_changes", raising=False)
        assert "full discovery" in fails(create_server(db=db), "list_changes")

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


class TestStatsAndImportStatus:
    def test_stats(self, db):
        stats = one(create_server(db=db), "get_stats")["databases"]["default"]
        assert stats["conversations"] == 2 and stats["messages"] == 5
        assert stats["sources"] == {"openai": 1, "codex": 1}
        assert stats["primary"] is True

    def test_import_status_marks_stale_revisions(self, db):
        from llm_memex.importers import openai
        db.save_provenance("c1", "openai", importer_version=f"openai@{openai.IMPORTER_REVISION - 1}",
                           source_format="export-json")
        db.save_provenance("c2", "codex", importer_version="codex@999")
        status = one(create_server(db=db), "get_import_status")["databases"]["default"]
        openai_entry = status["importers"]["openai"]
        assert openai_entry["stale"] == 1
        assert openai_entry["current_revision"] == openai.IMPORTER_REVISION
        assert openai_entry["source_formats"] == {"export-json": 1}
        assert status["importers"]["codex"]["stale"] == 0
        assert status["conversations_without_provenance"] == 0

    def test_import_status_ignores_odd_stored_names(self, db):
        db.save_provenance("c1", "x", importer_version="../../evil@1")
        status = one(create_server(db=db), "get_import_status")["databases"]["default"]
        assert status["importers"]["x"]["stale"] == 0
        assert "current_revision" not in status["importers"]["x"]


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


def _branching(cid="br"):
    conv = Conversation(id=cid, created_at=T0, updated_at=T0, title="Fork")
    conv.add_message(Message(id="r", role="user", content=[text_block("shared root")],
                             created_at=T0))
    conv.add_message(Message(id="a", role="assistant", content=[text_block("answer one")],
                             parent_id="r", created_at=T0 + timedelta(seconds=1)))
    conv.add_message(Message(id="b", role="assistant", content=[text_block("answer two")],
                             parent_id="r", created_at=T0 + timedelta(seconds=2)))
    return conv


class TestOneLoadAndBranches:
    def _count_loads(self, db, monkeypatch):
        calls = []
        real = db.load_conversation

        def counting(cid):
            calls.append(cid)
            return real(cid)

        monkeypatch.setattr(db, "load_conversation", counting)
        return calls

    def test_get_conversation_loads_once_in_every_mode(self, db, monkeypatch):
        db.save_conversation(_branching())
        server = create_server(db=db)
        calls = self._count_loads(db, monkeypatch)
        meta = one(server, "get_conversation", {"id": "br"})
        assert len(calls) == 1 and len(meta["paths"]) == 2
        assert meta["paths"][1]["last_message"]["id"] == "b"
        page = one(server, "get_conversation", {"id": "br", "path_index": 1})
        assert len(calls) == 2 and [m["id"] for m in page["messages"]] == ["r", "b"]
        page = one(server, "get_conversation", {"id": "br", "leaf_message_id": "a"})
        assert len(calls) == 3 and [m["id"] for m in page["messages"]] == ["r", "a"]
        one(server, "get_conversation", {"id": "br", "format": "markdown"})
        assert len(calls) == 4

    def test_write_tools_do_not_load_messages(self, db, monkeypatch):
        server = create_server(db=db)
        before = one(server, "get_conversation", {"id": "c1"})
        calls = self._count_loads(db, monkeypatch)
        out = one(server, "update_conversations", {"ids": ["c1"], "starred": True})
        appended = one(server, "append_message", {
            "conversation_id": "c1", "role": "user",
            "content": [{"type": "text", "text": "more"}], "parent_message_id": "c1-m3"})
        assert calls == []
        meta = out["updated"][0]
        assert meta["starred"] is True and meta["message_count"] == 3
        assert list(meta) == [k for k in before if k != "paths"]
        assert appended["conversation"]["message_count"] == 4
        missing = one(server, "update_conversations", {"ids": ["nope"], "starred": True})
        assert missing["updated"] == [] and missing["errors"][0]["id"] == "nope"

    def test_row_metadata_equals_loaded_metadata(self, db):
        from llm_memex import read

        db.update_conversation("c1", starred=True, add_tags=["x"])
        loaded = read.conversation_metadata(db, "c1", db.load_conversation("c1"))
        assert read.conversation_metadata(db, "c1") == loaded
        assert read.conversation_metadata(db, "missing") is None

    def test_markdown_shows_a_shared_start_once(self, db):
        db.save_conversation(_branching())
        server = create_server(db=db)
        md = one(server, "get_conversation", {"id": "br", "format": "markdown"})
        assert md.count("**user**: shared root") == 1
        assert "## Path 0" in md and "## Path 1" in md
        assert "*Continues after user message r: shared root*" in md
        assert md.index("answer one") < md.index("## Path 1") < md.index("answer two")
        whole = one(server, "get_conversation",
                    {"id": "br", "format": "markdown", "path_index": 1})
        assert "shared root" in whole and "answer two" in whole and "answer one" not in whole
        assert "## Path" not in whole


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

    def test_cli_mcp_command_refuses(self, tmp_path, monkeypatch, capsys):
        """`llm-memex mcp` with the default fallback (no config at all)."""
        from llm_memex import cli

        monkeypatch.setattr("sys.argv", ["llm-memex", "mcp"])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        err = capsys.readouterr().err
        default = Path(os.environ["HOME"]) / ".memex" / "default"
        assert err.count("\n") == 1  # one line, which also says no config was found
        assert "no llm-memex config was found" in err and "'default'" in err
        assert str(default / "conversations.db") in err and "llm-memex import <source>" in err
        assert not default.exists()

    def test_no_config_refusal_is_one_line_in_a_real_process(self, tmp_path):
        """D12 as a user sees it: a real `llm-memex mcp` with no config and an
        empty HOME prints exactly one stderr line (not the fallback warning
        and then the refusal), nothing on stdout, and creates nothing."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("MEMEX_CONFIG", "MEMEX_DATABASE_PATH")}
        env["HOME"] = str(tmp_path)
        proc = subprocess.run(
            [sys.executable, "-m", "llm_memex", "mcp"], env=env,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
            check=False)
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.count("\n") == 1, proc.stderr
        assert proc.stderr.startswith("llm-memex mcp: no llm-memex config was found")
        assert "Create it first with: llm-memex import <source> --db " in proc.stderr
        assert list(tmp_path.iterdir()) == []

    def test_fallback_warning_is_logged_when_the_server_starts(
            self, monkeypatch, caplog):
        """With no config but an existing fallback database the server starts,
        and only then is the fallback warning logged."""
        from llm_memex import mcp as mcp_module

        Database(str(Path(os.environ["HOME"]) / ".memex" / "default")).close()
        started = []

        class _Server:
            def run(self):
                started.append(True)

        monkeypatch.setattr(mcp_module, "create_server", lambda config: _Server())
        with caplog.at_level("WARNING", logger="llm_memex.mcp"):
            mcp_module.main()
        assert started == [True]
        assert "No llm-memex config found" in caplog.text

    def test_no_primary_needs_one_existing_database(self, tmp_path, monkeypatch, capsys):
        from llm_memex.mcp import startup_refusal

        config = {"databases": {"a": {"path": str(tmp_path / "a")},
                                "b": {"path": str(tmp_path / "b")}}}
        assert "no configured database exists" in startup_refusal(config)
        Database(str(tmp_path / "b")).close()
        assert startup_refusal(config) is None
        assert startup_refusal({"databases": {}}) == "llm-memex mcp: no database is configured"
        assert "not defined" in startup_refusal({"primary": "x", "databases": config["databases"]})
        assert "missing required 'path'" in startup_refusal({"databases": {"a": {}}})
        assert not (tmp_path / "a").exists()

    def test_the_suggested_import_creates_the_store(self, tmp_path, monkeypatch, capsys):
        """D12: import still creates a store; after the import the refusal
        names, `llm-memex mcp` starts."""
        from llm_memex import cli
        from llm_memex.mcp import _load_server_config, startup_refusal

        cfg = tmp_path / "config.yaml"
        _write_config(cfg, "main", {"main": tmp_path / "main"})
        monkeypatch.setenv("MEMEX_CONFIG", str(cfg))
        assert startup_refusal(_load_server_config()) is not None
        source = tmp_path / "export.json"
        source.write_text(json.dumps([{
            "id": "c1", "title": "T", "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {"m1": {"id": "m1", "parent": None, "children": [], "message": {
                "id": "m1", "author": {"role": "user"}, "content": {"parts": ["hi"]},
                "create_time": 1700000000}}},
        }]))
        monkeypatch.setattr("sys.argv", ["llm-memex", "import", str(source), "--db", "main"])
        cli.main()
        assert (tmp_path / "main" / "conversations.db").is_file()
        assert startup_refusal(_load_server_config()) is None

    def test_hostile_path_is_shell_quoted(self, tmp_path):
        """D13: a path in the suggested command is quoted, so pasting it runs
        no part of the path."""
        from llm_memex.mcp import startup_refusal

        hostile = str(tmp_path / "x'; touch pwned; $(id)\nrm -rf ~")
        line = startup_refusal({"primary": "p", "databases": {"p": {"path": hostile}}})
        command = line.split("Create it first with: ", 1)[1]
        assert shlex.split(command) == ["llm-memex", "import", "<source>", "--db", hostile]
        assert not Path(hostile).exists()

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

    def test_a_database_removed_mid_session_is_an_error_not_a_crash(self, tmp_path):
        import shutil

        for name in ("a", "b"):
            Database(str(tmp_path / name)).close()
        registry = DatabaseRegistry({"primary": "a", "databases": {
            "a": {"path": str(tmp_path / "a")}, "b": {"path": str(tmp_path / "b")}}},
            create=False)
        server = create_server(registry=registry)

        async def session_calls(s):
            shutil.rmtree(tmp_path / "b")
            text = await error(s, "execute_sql", {"sql": "SELECT 1 AS one", "db": "b"})
            rows = (await call(s, "execute_sql", {"sql": "SELECT 1 AS one"}))["rows"]
            return text, rows

        try:
            text, rows = run(server, session_calls)
        finally:
            registry.close()
        assert "not found" in text and str(tmp_path) not in text
        assert rows == [{"one": 1}]
        assert not (tmp_path / "b").exists()

    def test_registry_create_false_creates_nothing(self, tmp_path):
        registry = DatabaseRegistry({"databases": {"x": {"path": str(tmp_path / "x" / "y")}}},
                                    create=False)
        try:
            assert registry.all_dbs() == {} and registry.missing == {"x": str(tmp_path / "x" / "y")}
            with pytest.raises(ValueError, match="does not exist yet"):
                registry.get_db("x")
        finally:
            registry.close()
        assert not (tmp_path / "x").exists()
