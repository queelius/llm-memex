"""Tests for memex MCP server.

These tests exercise the database methods that back the MCP tools
directly, plus smoke-test that the server object can be created.
Full MCP protocol testing is deferred to integration tests.
"""
import json
from datetime import datetime, timedelta
import sqlite3

import pytest

from llm_memex.db import Database
from llm_memex.models import Conversation, Message, text_block
from llm_memex.mcp import ToolError, create_server, _conv_metadata


def _get_tool_fn(server, name):
    """Extract a tool's underlying function from the FastMCP server."""
    tool = server._tool_manager._tools[name]
    return tool.fn


@pytest.fixture
def db(tmp_db_path):
    """Database with one conversation containing two messages."""
    d = Database(tmp_db_path)
    now = datetime.now()
    conv = Conversation(
        id="c1", created_at=now, updated_at=now,
        title="Test", source="openai", tags=["python"],
    )
    conv.add_message(Message(id="m1", role="user", content=[text_block("hello")]))
    conv.add_message(Message(
        id="m2", role="assistant", content=[text_block("hi")], parent_id="m1",
    ))
    d.save_conversation(conv)
    return d


@pytest.fixture
def multi_db(tmp_db_path):
    """Database with multiple conversations for bulk/search tests."""
    d = Database(tmp_db_path)
    for i in range(1, 4):
        now = datetime(2024, 1, i)
        conv = Conversation(
            id=f"c{i}", created_at=now, updated_at=now,
            title=f"Chat {i}", source="openai" if i <= 2 else "anthropic",
            model="gpt-4", tags=["python"] if i % 2 == 0 else ["rust"],
        )
        conv.add_message(
            Message(id="m1", role="user", content=[text_block(f"topic {i}")])
        )
        conv.add_message(
            Message(
                id="m2", role="assistant",
                content=[text_block(f"answer {i}")], parent_id="m1",
            )
        )
        d.save_conversation(conv)
    return d


class TestCreateServer:
    def test_creates_server(self, db):
        server = create_server(db=db)
        assert server is not None

    def test_creates_server_with_sql_write(self, db):
        server = create_server(db=db, sql_write=True)
        assert server._test_sql_write is True

    def test_server_has_test_db(self, db):
        server = create_server(db=db)
        assert server._test_db is db

    def test_server_tool_set(self, db):
        server = create_server(db=db)
        tool_names = [t.name for t in server._tool_manager._tools.values()]
        assert sorted(tool_names) == sorted([
            "get_record_kinds", "get_schema", "get_record", "execute_sql",
            "search", "get_context", "list_conversations", "get_conversation",
            "get_conversations", "list_marginalia", "get_stats",
            "get_import_status", "list_changes", "update_conversations", "append_message",
            "add_marginalia", "add_note", "update_marginalia",
            "archive_record", "restore_record",
        ])

    def test_sql_write_adds_a_separate_write_tool(self, db):
        """Writes never go through execute_sql (contract C12): sql_write
        registers execute_sql_write instead."""
        assert "execute_sql_write" not in create_server(db=db)._tool_manager._tools
        assert "execute_sql_write" in create_server(db=db, sql_write=True)._tool_manager._tools


class TestRecordKinds:
    def test_declaration_matches_schema_and_resolves(self, db):
        """Every declared kind's table/id column exists, and the record tool
        resolves a real row of it."""
        server = create_server(db=db)
        db.add_note(conversation_id="c1", text="n")
        kinds = _get_tool_fn(server, "get_record_kinds")()["kinds"]
        assert [k["kind"] for k in kinds] == ["conversation", "marginalia"]
        for k in kinds:
            rows = db.execute_sql(f'SELECT `{k["id_column"]}` AS id FROM `{k["table"]}` LIMIT 1')
            got = _get_tool_fn(server, "get_record")(uri=f"llm-memex://{k['kind']}/{rows[0]['id']}")
            assert got["id"] == rows[0]["id"]
            # C1: every declared record table has archived_at.
            db.execute_sql(f'SELECT archived_at FROM `{k["table"]}` LIMIT 1')

    def test_server_has_two_resources(self, db):
        server = create_server(db=db)
        # Resources are registered — we check the count
        resource_names = list(server._resource_manager._resources.keys())
        assert len(resource_names) == 2


class TestExecuteSQL:
    def test_select(self, db):
        result = db.execute_sql("SELECT id, title FROM conversations")
        assert len(result) == 1
        assert result[0]["id"] == "c1"

    def test_select_messages(self, db):
        result = db.execute_sql(
            "SELECT id, role FROM messages WHERE conversation_id=?", ("c1",)
        )
        assert len(result) == 2

    def test_pragma(self, db):
        result = db.execute_sql("PRAGMA table_info(conversations)")
        assert len(result) > 0


class TestGetConversation:
    """Test get_conversation through the DB methods it calls."""

    def test_metadata_mode(self, db):
        """id only → metadata + path summaries."""
        conv = db.load_conversation("c1")
        assert conv is not None
        meta = _conv_metadata(conv, db)
        assert meta["id"] == "c1"
        assert meta["title"] == "Test"
        assert meta["starred"] is False
        assert meta["pinned"] is False
        assert meta["archived"] is False
        assert meta["tags"] == ["python"]

    def test_metadata_paths(self, db):
        paths = db.list_paths("c1")
        assert len(paths) >= 1
        assert paths[0]["message_count"] == 2

    def test_messages_mode_by_index(self, db):
        messages = db.get_path_messages("c1", path_index=0)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_messages_mode_by_leaf(self, db):
        messages = db.get_path_messages("c1", leaf_message_id="m2")
        assert len(messages) == 2

    def test_messages_mode_with_offset(self, db):
        messages = db.get_path_messages("c1", offset=1)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"

    def test_messages_mode_with_limit(self, db):
        messages = db.get_path_messages("c1", limit=1)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    def test_not_found(self, db):
        assert db.load_conversation("nonexistent") is None

    def test_invalid_path_index(self, db):
        with pytest.raises(ValueError, match="out of range"):
            db.get_path_messages("c1", path_index=99)

    def test_invalid_leaf_id(self, db):
        with pytest.raises(ValueError, match="not found"):
            db.get_path_messages("c1", leaf_message_id="nonexistent")

    def test_export_markdown(self, db):
        conv = db.load_conversation("c1")
        paths = conv.get_all_paths()
        lines = [f"# {conv.title or conv.id}\n"]
        for i, path in enumerate(paths):
            if len(paths) > 1:
                lines.append(f"\n## Path {i}\n")
            for msg in path:
                lines.append(f"**{msg.role}**: {msg.get_text()}\n")
        md = "\n".join(lines)
        assert "# Test" in md
        assert "**user**: hello" in md

    def test_export_json(self, db):
        conv = db.load_conversation("c1")
        exported = json.dumps({
            "id": conv.id, "title": conv.title,
            "messages": [
                {"id": m.id, "role": m.role, "content": m.content, "parent_id": m.parent_id}
                for m in conv.messages.values()
            ],
        }, indent=2)
        data = json.loads(exported)
        assert data["id"] == "c1"
        assert len(data["messages"]) == 2


class TestUpdateConversations:
    """Test bulk update (the DB method is per-id, MCP layer loops)."""

    def test_single_update(self, db):
        db.update_conversation("c1", starred=True)
        conv = db.load_conversation("c1")
        assert conv.starred_at is not None

    def test_update_returns_state(self, db):
        db.update_conversation("c1", title="New Title")
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert meta["title"] == "New Title"
        assert meta["tags"] == ["python"]

    def test_bulk_tags(self, multi_db):
        """Simulate bulk tagging of multiple conversations."""
        for cid in ["c1", "c2", "c3"]:
            multi_db.update_conversation(cid, add_tags=["bulk-tagged"])
        for cid in ["c1", "c2", "c3"]:
            conv = multi_db.load_conversation(cid)
            assert "bulk-tagged" in conv.tags

    def test_update_not_found(self, db):
        with pytest.raises(ValueError, match="not found"):
            db.update_conversation("nonexistent", title="x")

    def test_pin_unpin(self, db):
        db.update_conversation("c1", pinned=True)
        assert db.load_conversation("c1").pinned_at is not None
        db.update_conversation("c1", pinned=False)
        assert db.load_conversation("c1").pinned_at is None

    def test_archive(self, db):
        db.update_conversation("c1", archived=True)
        assert db.load_conversation("c1").archived_at is not None

    def test_sensitive(self, db):
        db.update_conversation("c1", sensitive=True)
        assert db.load_conversation("c1").sensitive is True

    def test_summary(self, db):
        db.update_conversation("c1", summary="A summary")
        assert db.load_conversation("c1").summary == "A summary"

    def test_metadata_merge(self, db):
        db.update_conversation("c1", metadata={"key": "value"})
        conv = db.load_conversation("c1")
        assert conv.metadata["key"] == "value"


class TestUpdateConversationsEnrichments:
    """Tests for enrichment support in update_conversations MCP tool."""

    def test_add_enrichments(self, db):
        """Adding enrichments via update_conversations saves them."""
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        result = tool_fn(
            ids=["c1"],
            add_enrichments=[
                {"type": "topic", "value": "greetings", "source": "claude"},
            ],
        )
        assert len(result["updated"]) == 1
        enrichments = result["updated"][0]["enrichments"]
        assert len(enrichments) == 1
        assert enrichments[0]["type"] == "topic"
        assert enrichments[0]["value"] == "greetings"

    def test_add_multiple_enrichments(self, db):
        """Can add multiple enrichments in one call."""
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        result = tool_fn(
            ids=["c1"],
            add_enrichments=[
                {"type": "topic", "value": "greetings", "source": "claude"},
                {"type": "importance", "value": "low", "source": "heuristic", "confidence": 0.3},
            ],
        )
        enrichments = result["updated"][0]["enrichments"]
        assert len(enrichments) == 2

    def test_remove_enrichments(self, db):
        """Removing enrichments via update_conversations deletes them."""
        db.save_enrichment("c1", "topic", "greetings", "claude")
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        result = tool_fn(
            ids=["c1"],
            remove_enrichments=[{"type": "topic", "value": "greetings"}],
        )
        enrichments = result["updated"][0]["enrichments"]
        assert len(enrichments) == 0

    def test_enrichment_validation_invalid_type(self, db):
        """Invalid enrichment type raises ToolError."""
        from llm_memex.mcp import ToolError
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        with pytest.raises(ToolError, match="Invalid enrichment type"):
            tool_fn(
                ids=["c1"],
                add_enrichments=[
                    {"type": "invalid_type", "value": "x", "source": "claude"},
                ],
            )

    def test_enrichment_validation_invalid_source(self, db):
        """Invalid enrichment source raises ToolError."""
        from llm_memex.mcp import ToolError
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        with pytest.raises(ToolError, match="Invalid enrichment source"):
            tool_fn(
                ids=["c1"],
                add_enrichments=[
                    {"type": "topic", "value": "x", "source": "invalid_source"},
                ],
            )

    def test_enrichment_validation_confidence_range(self, db):
        """Confidence outside 0.0-1.0 raises ToolError."""
        from llm_memex.mcp import ToolError
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        with pytest.raises(ToolError, match="Confidence must be"):
            tool_fn(
                ids=["c1"],
                add_enrichments=[
                    {"type": "topic", "value": "x", "source": "claude", "confidence": 1.5},
                ],
            )

    def test_add_and_remove_enrichments_same_call(self, db):
        """Can add and remove enrichments in same update call."""
        db.save_enrichment("c1", "topic", "old_topic", "claude")
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        result = tool_fn(
            ids=["c1"],
            add_enrichments=[
                {"type": "topic", "value": "new_topic", "source": "claude"},
            ],
            remove_enrichments=[{"type": "topic", "value": "old_topic"}],
        )
        enrichments = result["updated"][0]["enrichments"]
        values = [e["value"] for e in enrichments]
        assert "new_topic" in values
        assert "old_topic" not in values

    def test_remove_enrichments_missing_keys(self, db):
        """remove_enrichments with missing type/value raises ToolError."""
        from llm_memex.mcp import ToolError
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        with pytest.raises(ToolError, match="must have 'type' and 'value'"):
            tool_fn(ids=["c1"], remove_enrichments=[{"type": "topic"}])

    def test_add_enrichments_missing_value(self, db):
        """add_enrichments with missing value raises ToolError."""
        from llm_memex.mcp import ToolError
        server = create_server(db=db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        with pytest.raises(ToolError, match="non-empty 'value'"):
            tool_fn(
                ids=["c1"],
                add_enrichments=[{"type": "topic", "source": "claude"}],
            )

    def test_enrichments_applied_to_multiple_conversations(self, multi_db):
        """Enrichments are applied to all conversation IDs in the batch."""
        server = create_server(db=multi_db, sql_write=True)
        tool_fn = _get_tool_fn(server, "update_conversations")
        result = tool_fn(
            ids=["c1", "c2"],
            add_enrichments=[
                {"type": "topic", "value": "shared_topic", "source": "claude"},
            ],
        )
        assert len(result["updated"]) == 2
        for conv in result["updated"]:
            topics = [e["value"] for e in conv["enrichments"] if e["type"] == "topic"]
            assert "shared_topic" in topics


class TestGetConversations:
    """Test bulk conversation retrieval."""

    def test_by_tag(self, multi_db):
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(tag="python")["conversations"]
        assert len(result) >= 1
        for r in result:
            assert "python" in r["tags"]

    def test_by_source(self, multi_db):
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(source="openai")["conversations"]
        assert len(result) >= 1
        for r in result:
            assert r["source"] == "openai"

    def test_by_ids(self, multi_db):
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(ids=["c1", "c3"])["conversations"]
        assert len(result) == 2
        ids = {r["id"] for r in result}
        assert ids == {"c1", "c3"}

    def test_preview_mode(self, multi_db):
        """Default: includes first/last message preview, not full messages."""
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(tag="python")["conversations"]
        assert len(result) >= 1
        r = result[0]
        assert "first_message" in r
        assert "preview" in r["first_message"]
        assert "messages" not in r

    def test_include_messages(self, multi_db):
        """include_messages=True returns full message content."""
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(tag="python", include_messages=True)["conversations"]
        assert len(result) >= 1
        r = result[0]
        assert "messages" in r
        assert len(r["messages"]) >= 2

    def test_includes_enrichments(self, multi_db):
        multi_db.save_enrichment("c2", "topic", "coding", "claude")
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(ids=["c2"])["conversations"]
        assert len(result) == 1
        assert len(result[0]["enrichments"]) == 1
        assert result[0]["enrichments"][0]["value"] == "coding"

    def test_limit(self, multi_db):
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(source="openai", limit=1)["conversations"]
        assert len(result) == 1

    def test_requires_filter(self, multi_db):
        from llm_memex.mcp import ToolError
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        with pytest.raises(ToolError, match="filter"):
            fn()

    def test_fts_search(self, multi_db):
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(search="topic 2")["conversations"]
        assert len(result) >= 1

    def test_starred_filter(self, multi_db):
        multi_db.update_conversation("c1", starred=True)
        server = create_server(db=multi_db)
        fn = _get_tool_fn(server, "get_conversations")
        result = fn(starred=True)["conversations"]
        assert len(result) == 1
        assert result[0]["id"] == "c1"


class TestAppendMessage:
    def test_append(self, db):
        db.append_message(
            "c1",
            Message(id="m3", role="user", content=[text_block("more")], parent_id="m2"),
        )
        conv = db.load_conversation("c1")
        assert conv.message_count == 3

    def test_append_returns_updated_state(self, db):
        """After append, we should be able to get updated conversation metadata."""
        db.append_message(
            "c1",
            Message(id="m3", role="user", content=[text_block("more")], parent_id="m2"),
        )
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert meta["message_count"] == 3

    def test_append_updates_count(self, db):
        db.append_message(
            "c1",
            Message(id="m3", role="user", content=[text_block("q1")], parent_id="m2"),
        )
        db.append_message(
            "c1",
            Message(id="m4", role="assistant", content=[text_block("a1")], parent_id="m3"),
        )
        conv = db.load_conversation("c1")
        assert conv.message_count == 4

    def test_append_not_found(self, db):
        with pytest.raises(ValueError, match="not found"):
            db.append_message(
                "nonexistent",
                Message(id="m3", role="user", content=[text_block("x")]),
            )


class TestResources:
    def test_schema_resource(self, db):
        schema = db.get_schema()
        assert "CREATE TABLE conversations" in schema
        assert "CREATE TABLE messages" in schema
        assert "messages_fts" in schema

    def test_statistics(self, db):
        stats = db.get_statistics()
        assert stats["total_conversations"] == 1
        assert stats["total_messages"] == 2
        assert "openai" in stats["sources"]
        assert "python" in stats["tags"]


class TestConvMetadata:
    """Test the _conv_metadata helper used by all tools."""

    def test_fields(self, db):
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert "id" in meta
        assert "title" in meta
        assert "tags" in meta
        assert "starred" in meta
        assert "pinned" in meta
        assert "archived" in meta
        assert isinstance(meta["starred"], bool)
        assert isinstance(meta["pinned"], bool)
        assert isinstance(meta["archived"], bool)

    def test_tags_list(self, db):
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert meta["tags"] == ["python"]

    def test_boolean_flags_default_false(self, db):
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert meta["starred"] is False
        assert meta["pinned"] is False
        assert meta["archived"] is False

    def test_enrichments_in_metadata(self, db):
        db.save_enrichment("c1", "topic", "greetings", "claude")
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert "enrichments" in meta
        assert len(meta["enrichments"]) == 1
        assert meta["enrichments"][0]["type"] == "topic"

    def test_provenance_in_metadata(self, db):
        db.save_provenance("c1", source_type="openai", source_file="export.json")
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert "provenance" in meta
        assert len(meta["provenance"]) == 1
        assert meta["provenance"][0]["source_type"] == "openai"

    def test_empty_enrichments_and_provenance(self, db):
        conv = db.load_conversation("c1")
        meta = _conv_metadata(conv, db)
        assert meta["enrichments"] == []
        assert meta["provenance"] == []


class TestBranchingConversation:
    """Test with a branching conversation tree."""

    @pytest.fixture
    def branching_db(self, tmp_db_path):
        d = Database(tmp_db_path)
        now = datetime.now()
        conv = Conversation(
            id="c2", created_at=now, updated_at=now,
            title="Branching", source="test",
        )
        conv.add_message(Message(id="m1", role="user", content=[text_block("start")]))
        conv.add_message(Message(id="m2a", role="assistant", content=[text_block("branch a")], parent_id="m1"))
        conv.add_message(Message(id="m2b", role="assistant", content=[text_block("branch b")], parent_id="m1"))
        d.save_conversation(conv)
        return d

    def test_list_paths_branching(self, branching_db):
        paths = branching_db.list_paths("c2")
        assert len(paths) == 2

    def test_get_path_by_leaf(self, branching_db):
        msgs_a = branching_db.get_path_messages("c2", leaf_message_id="m2a")
        assert len(msgs_a) == 2
        assert msgs_a[1]["id"] == "m2a"

        msgs_b = branching_db.get_path_messages("c2", leaf_message_id="m2b")
        assert len(msgs_b) == 2
        assert msgs_b[1]["id"] == "m2b"


class TestSqlSecurity:
    def test_readonly_cannot_be_bypassed_via_pragma(self, db):
        """Agent SQL must not flip query_only off and then write (MCP-1)."""
        server = create_server(db=db, sql_write=False)
        fn = _get_tool_fn(server, "execute_sql")
        try:
            fn(sql="PRAGMA query_only=OFF")  # denial is fine; success must not unlock writes
        except Exception:
            pass
        with pytest.raises(Exception):
            fn(sql="UPDATE conversations SET title='HACKED' WHERE id='c1'")
        rows = db.execute_sql("SELECT title FROM conversations WHERE id='c1'")
        assert rows[0]["title"] == "Test", "readonly bypass mutated the database"

    def test_attach_database_is_denied(self, db, tmp_path):
        """ATTACH must be denied so agent SQL cannot reach other database files (MCP-2)."""
        import sqlite3
        other = tmp_path / "secret.db"
        oc = sqlite3.connect(str(other))
        oc.execute("CREATE TABLE s(v)")
        oc.execute("INSERT INTO s VALUES('SECRET')")
        oc.commit()
        oc.close()
        server = create_server(db=db, sql_write=False)
        fn = _get_tool_fn(server, "execute_sql")
        with pytest.raises(Exception):
            fn(sql=f"ATTACH DATABASE '{other}' AS x")

    def test_attach_denied_even_when_writable(self, db, tmp_path):
        """ATTACH is denied even on a writable server (no llm-memex query needs it)."""
        import sqlite3
        other = tmp_path / "secret.db"
        oc = sqlite3.connect(str(other))
        oc.execute("CREATE TABLE s(v)")
        oc.commit()
        oc.close()
        server = create_server(db=db, sql_write=True)
        fn = _get_tool_fn(server, "execute_sql")
        with pytest.raises(Exception):
            fn(sql=f"ATTACH DATABASE '{other}' AS x")

    def test_append_message_denied_on_readonly(self, db, tmp_db_path):
        """append_message must refuse cleanly on a readonly DB, like the other write tools (MCP-4)."""
        from llm_memex.mcp import ToolError
        ro = Database(tmp_db_path, readonly=True)
        server = create_server(db=ro, sql_write=False)
        fn = _get_tool_fn(server, "append_message")
        with pytest.raises(ToolError):
            fn(conversation_id="c1", role="user",
               content=[{"type": "text", "text": "x"}])


class TestSqlWriteDecoupling:
    """sql_write governs raw execute_sql only; structured write tools work
    on any writable database (previously one flag gated both)."""

    @pytest.mark.parametrize("sql", [
        "UPDATE conversations SET title='HACKED' WHERE id='c1'",
        "CREATE TABLE probe(x)",
        "DELETE FROM messages",
    ])
    def test_raw_sql_writes_denied_without_sql_write(self, db, sql):
        server = create_server(db=db, sql_write=False)
        with pytest.raises(Exception):
            _get_tool_fn(server, "execute_sql")(sql=sql)
        assert db.execute_sql("SELECT title FROM conversations")[0]["title"] == "Test"
        assert not db.execute_sql("SELECT name FROM sqlite_master WHERE name='probe'")

    def test_structured_writes_work_without_sql_write(self, db):
        server = create_server(db=db, sql_write=False)
        _get_tool_fn(server, "update_conversations")(ids=["c1"], title="Renamed")
        _get_tool_fn(server, "add_note")(conversation_id="c1", text="a note")
        _get_tool_fn(server, "append_message")(
            conversation_id="c1", role="user", content=[{"type": "text", "text": "more"}]
        )
        assert db.execute_sql("SELECT title FROM conversations")[0]["title"] == "Renamed"
        assert db.execute_sql("SELECT text FROM notes")[0]["text"] == "a note"

    def test_raw_sql_reads_see_structured_writes(self, db):
        server = create_server(db=db, sql_write=False)
        _get_tool_fn(server, "update_conversations")(ids=["c1"], title="Fresh")
        rows = _get_tool_fn(server, "execute_sql")(sql="SELECT title FROM conversations")["rows"]
        assert rows[0]["title"] == "Fresh"

    def test_raw_sql_cannot_change_main_connection_state(self, db):
        """Agent SQL runs on its own connection, so a PRAGMA it sets cannot
        weaken the connection the structured writes use."""
        server = create_server(db=db, sql_write=True)
        # execute_sql refuses a PRAGMA that sets anything (contract C12).
        with pytest.raises(ToolError, match="not authorized"):
            _get_tool_fn(server, "execute_sql")(sql="PRAGMA foreign_keys=OFF")
        _get_tool_fn(server, "execute_sql_write")(sql="PRAGMA foreign_keys=OFF")
        assert db.conn.execute("PRAGMA foreign_keys").fetchone()["foreign_keys"] == 1

    def test_sql_write_enables_raw_writes(self, db):
        server = create_server(db=db, sql_write=True)
        result = _get_tool_fn(server, "execute_sql_write")(
            sql="UPDATE conversations SET title='W' WHERE id='c1'")
        assert result["changes"] == 1
        assert db.execute_sql("SELECT title FROM conversations")[0]["title"] == "W"
        # execute_sql itself stays read-only even with sql_write on.
        with pytest.raises(ToolError):
            _get_tool_fn(server, "execute_sql")(sql="UPDATE conversations SET title='X'")

    def test_registry_opens_writable_unless_configured_readonly(self, tmp_path):
        from llm_memex.config import DatabaseRegistry
        Database(str(tmp_path / "b")).close()  # readonly requires an existing DB
        reg = DatabaseRegistry({
            "primary": "a",
            "databases": {"a": {"path": str(tmp_path / "a")},
                          "b": {"path": str(tmp_path / "b"), "readonly": True}},
        })
        try:
            assert reg.sql_write is False
            assert reg.get_db("a").readonly is False
            assert reg.get_db("b").readonly is True
        finally:
            reg.close()

    def test_in_memory_writable_db_refuses_agent_sql(self):
        """An in-memory DB cannot be reopened read-only; fail loudly rather
        than run agent SQL on the writable connection."""
        mem = Database(":memory:")
        with pytest.raises(ValueError):
            mem.execute_agent_sql("SELECT 1")


class TestSqlBoundsAndContract:
    def test_get_conversations_search_no_silent_cap(self, tmp_db_path):
        """get_conversations(search=...) must not silently cap the FTS pre-filter
        at 1000 rows and drop the newest match (ARCH-1)."""
        from datetime import timedelta
        d = Database(tmp_db_path)
        base = datetime(2026, 1, 1, 0, 0, 0)
        for i in range(1001):
            t = base + timedelta(minutes=i)  # i=1000 newest
            conv = Conversation(id=f"c{i:04d}", created_at=t, updated_at=t,
                                title=f"chat {i}", source="test")
            conv.add_message(Message(id="m1", role="user",
                                     content=[text_block("needle here")]))
            # keep updated_at strictly increasing
            conv.updated_at = t
            d.save_conversation(conv)
        server = create_server(db=d, sql_write=False)
        fn = _get_tool_fn(server, "get_conversations")
        rows = fn(search="needle", limit=5)["conversations"]
        ids = [r["id"] for r in rows]
        assert "c1000" in ids
        assert ids[0] == "c1000"

    def test_execute_sql_caps_huge_result(self, db):
        """execute_sql never materializes an unbounded result: it returns the
        first page, marked truncated (contract C12; MCP-5)."""
        server = create_server(db=db, sql_write=False)
        fn = _get_tool_fn(server, "execute_sql")
        huge = ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL "
                "SELECT n+1 FROM r WHERE n < 20000) SELECT n FROM r")
        page = fn(sql=huge)
        assert page["row_count"] == 500 and page["truncated"] is True
        assert page["reason"] == "row_limit"
        assert fn(sql=huge, limit=10**9)["row_count"] == 5000
        assert fn(sql=huge, limit=-5)["row_count"] == 1
        # a small query is whole
        assert fn(sql="SELECT 1 AS x") == {
            "columns": ["x"], "rows": [{"x": 1}], "row_count": 1,
            "truncated": False, "reason": None}

    def test_unknown_db_name_raises_tool_error(self, monkeypatch):
        """An unknown db name must surface as a clean ToolError, not a raw
        ValueError, across the tools (ARCH-3)."""
        from llm_memex.mcp import ToolError
        from llm_memex import mcp as mcp_mod

        class FakeReg:
            def get_db(self, name=None):
                raise ValueError(f"Unknown database: {name}")

        monkeypatch.setattr(mcp_mod, "_get_registry", lambda ctx: FakeReg())
        with pytest.raises(ToolError):
            mcp_mod._get_db_from_ctx(object(), object(), "does-not-exist")




@pytest.fixture(scope="module")
def _many_db_file(tmp_path_factory):
    """Built once: 250 conversations sharing a tag, updated one minute apart
    (c000 oldest)."""
    from datetime import timedelta
    directory = tmp_path_factory.mktemp("many")
    with Database(str(directory)) as d:
        base = datetime(2026, 1, 1)
        for i in range(250):
            t = base + timedelta(minutes=i)
            conv = Conversation(id=f"c{i:03d}", created_at=t, updated_at=t,
                                title=f"chat {i}", source="test", tags=["bulk"])
            conv.add_message(Message(id="m1", role="user", content=[text_block(f"hi {i}")]))
            d.save_conversation(conv)
    return directory / "conversations.db"


@pytest.fixture
def many_db(_many_db_file, tmp_db_path):
    """A private copy of the 250-conversation database."""
    import shutil
    shutil.copyfile(_many_db_file, f"{tmp_db_path}/conversations.db")
    d = Database(tmp_db_path)
    yield d
    d.close()


class TestGetConversationsBounds:
    """llm-B12: limit was unbounded (-1 returned everything), an ids list
    was silently cut to 20, and nothing past the first page was reachable."""

    def _fn(self, d):
        return _get_tool_fn(create_server(db=d), "get_conversations")

    def test_negative_and_huge_limits_are_clamped(self, many_db):
        fn = self._fn(many_db)
        page = fn(tag="bulk", limit=-1)
        assert len(page["conversations"]) == 1 and page["has_more"] is True
        page = fn(tag="bulk", limit=10_000)
        assert len(page["conversations"]) == 200
        assert page["has_more"] is True and page["next_offset"] == 200

    def test_ids_default_to_their_own_count(self, many_db):
        fn = self._fn(many_db)
        wanted = [f"c{i:03d}" for i in range(30)]
        page = fn(ids=wanted)
        assert {c["id"] for c in page["conversations"]} == set(wanted)
        assert page["has_more"] is False and page["next_offset"] is None

    def test_offset_pages_through_every_match_once(self, many_db):
        fn = self._fn(many_db)
        seen, offset = [], 0
        while True:
            page = fn(tag="bulk", limit=64, offset=offset)
            seen += [c["id"] for c in page["conversations"]]
            if not page["has_more"]:
                break
            offset = page["next_offset"]
        assert len(seen) == 250 and len(set(seen)) == 250
        assert seen[0] == "c249"  # newest first

    def test_include_messages_pages_are_smaller_and_parsed(self, many_db):
        fn = self._fn(many_db)
        page = fn(tag="bulk", include_messages=True, limit=100)
        assert len(page["conversations"]) == 20 and page["has_more"] is True
        content = page["conversations"][0]["messages"][0]["content"]
        assert content == [{"type": "text", "text": "hi 249"}]

    def test_negative_offset_is_an_error(self, many_db):
        from llm_memex.mcp import ToolError
        with pytest.raises(ToolError, match="offset"):
            self._fn(many_db)(tag="bulk", offset=-5)

    @staticmethod
    def _long_db(tmp_db_path, sizes):
        """One conversation with a chain of messages whose text has the
        given lengths, oldest first."""
        d = Database(tmp_db_path)
        conv = Conversation("long", datetime(2026, 1, 1), datetime(2026, 1, 2))
        parent = None
        for i, size in enumerate(sizes):
            mid = f"m{i:04d}"
            conv.add_message(Message(
                id=mid, role="user", parent_id=parent,
                content=[text_block(f"{i:04d}" + "x" * size)],
                created_at=datetime(2026, 1, 1) + timedelta(seconds=i)))
            parent = mid
        d.save_conversation(conv)
        return d

    def test_include_messages_caps_a_long_conversation(self, tmp_db_path):
        """llm-B-R3: a session of thousands of messages came back whole."""
        from llm_memex.mcp import _MAX_MESSAGES_PER_CONVERSATION
        d = self._long_db(tmp_db_path, [10] * 1200)
        entry = self._fn(d)(ids=["long"], include_messages=True)["conversations"][0]
        assert entry["message_count"] == 1200
        assert len(entry["messages"]) == _MAX_MESSAGES_PER_CONVERSATION
        assert entry["messages_truncated"] is True
        # The oldest messages, in order.
        assert [m["id"] for m in entry["messages"][:3]] == ["m0000", "m0001", "m0002"]
        d.close()

    def test_include_messages_caps_bytes(self, tmp_db_path):
        from llm_memex.mcp import _MAX_MESSAGE_BYTES_PER_CONVERSATION
        third = _MAX_MESSAGE_BYTES_PER_CONVERSATION // 3
        d = self._long_db(tmp_db_path, [third, third, third, 10])
        entry = self._fn(d)(ids=["long"], include_messages=True)["conversations"][0]
        # Three thirds plus JSON framing overrun the budget: the third stops it.
        assert [m["id"] for m in entry["messages"]] == ["m0000", "m0001"]
        assert entry["messages_truncated"] is True
        d.close()

    def test_one_huge_message_is_not_returned(self, tmp_db_path):
        from llm_memex.mcp import _MAX_MESSAGE_BYTES_PER_CONVERSATION
        d = self._long_db(tmp_db_path, [_MAX_MESSAGE_BYTES_PER_CONVERSATION * 2])
        entry = self._fn(d)(ids=["long"], include_messages=True)["conversations"][0]
        assert entry["messages"] == [] and entry["messages_truncated"] is True
        d.close()

    def test_short_conversation_is_whole(self, multi_db):
        page = self._fn(multi_db)(ids=["c1"], include_messages=True)
        entry = page["conversations"][0]
        assert entry["messages_truncated"] is False
        assert len(entry["messages"]) == entry["message_count"]

    def test_preview_reads_only_first_and_last(self, tmp_db_path):
        d = self._long_db(tmp_db_path, [10] * 5)
        entry = self._fn(d)(ids=["long"])["conversations"][0]
        assert entry["first_message"]["preview"].startswith("0000")
        assert entry["last_message"]["preview"].startswith("0004")
        assert "messages" not in entry
        d.close()

    def test_preview_of_a_single_message(self, tmp_db_path):
        d = self._long_db(tmp_db_path, [10])
        entry = self._fn(d)(ids=["long"])["conversations"][0]
        assert entry["first_message"]["preview"].startswith("0000")
        assert "last_message" not in entry
        d.close()

    def test_empty_search_returns_an_empty_page(self, multi_db):
        page = self._fn(multi_db)(search="!!!")
        assert page == {"conversations": [], "has_more": False, "next_offset": None}

    def test_sql_errors_are_scrubbed(self, multi_db, monkeypatch):
        from llm_memex.mcp import ToolError

        def boom(*a, **k):
            raise sqlite3.OperationalError("unable to open /home/someone/private/x.db")

        monkeypatch.setattr(multi_db, "execute_sql", boom)
        with pytest.raises(ToolError) as info:
            self._fn(multi_db)(tag="python")
        assert "/home/someone" not in str(info.value) and "<path>" in str(info.value)


class TestGetConversationValidation:
    """llm-B18: unknown formats and negative offsets were not rejected."""

    def _fn(self, d):
        return _get_tool_fn(create_server(db=d), "get_conversation")

    def test_unknown_format_is_an_error(self, db):
        from llm_memex.mcp import ToolError
        with pytest.raises(ToolError, match="Unknown format"):
            self._fn(db)(id="c1", format="html")

    @pytest.mark.parametrize("kwargs", [{"offset": -1}, {"limit": -1}])
    def test_negative_offset_or_limit_is_an_error(self, db, kwargs):
        from llm_memex.mcp import ToolError
        with pytest.raises(ToolError, match="0 or more"):
            self._fn(db)(id="c1", path_index=0, **kwargs)

    def test_valid_paging_still_works(self, db):
        result = self._fn(db)(id="c1", path_index=0, offset=1, limit=1)
        assert [m["id"] for m in result["messages"]] == ["m2"]


class TestAppendMessageValidation:
    def _fn(self, d):
        return _get_tool_fn(create_server(db=d), "append_message")

    def test_unknown_role_is_an_error(self, db):
        from llm_memex.mcp import ToolError
        with pytest.raises(ToolError, match="Unknown role"):
            self._fn(db)(conversation_id="c1", role="wizard",
                         content=[text_block("x")], parent_message_id="m2")

    @pytest.mark.parametrize("content", [[], [{"text": "no type"}], [{"type": ""}], ["str"]])
    def test_blocks_need_a_type(self, db, content):
        from llm_memex.mcp import ToolError
        with pytest.raises(ToolError, match="type"):
            self._fn(db)(conversation_id="c1", role="user", content=content,
                         parent_message_id="m2")
        assert db.load_conversation("c1").message_count == 2


class TestAddNoteValidation:
    def test_missing_conversation_is_a_clear_error(self, db):
        from llm_memex.mcp import ToolError
        fn = _get_tool_fn(create_server(db=db), "add_note")
        with pytest.raises(ToolError, match="Conversation not found"):
            fn(conversation_id="nope", text="x")


class TestExecuteSqlBlobs:
    def test_blob_values_are_encoded(self, db):
        """llm-B17: a BLOB in the result crashed the response serializer."""
        fn = _get_tool_fn(create_server(db=db), "execute_sql")
        rows = fn(sql="SELECT x'fffe' AS b, randomblob(4) AS r, 1 AS n")["rows"]
        assert rows == [{"b": {"$blob": 2}, "r": {"$blob": 4}, "n": 1}]
        json.dumps(rows)


_RUNAWAY = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "


class TestExecuteSqlBounds:
    """llm-B11: a runaway query froze every tool (the audit's runaway.py: a
    recursive CTE was still running when a 60 s timeout killed the
    process), and nothing capped the bytes of a result. execute_sql now runs
    through arkiv.kit's bounded runner (contract C12)."""

    @pytest.fixture
    def quick(self, monkeypatch):
        import llm_memex.mcp
        monkeypatch.setattr(llm_memex.mcp, "_SQL_DEADLINE_S", 0.3)
        monkeypatch.setattr(llm_memex.mcp, "_SQL_WRITE_TIMEOUT_SECONDS", 0.3)

    def test_runaway_query_is_stopped(self, multi_db, quick):
        import time
        from llm_memex.mcp import ToolError
        fn = _get_tool_fn(create_server(db=multi_db), "execute_sql")
        start = time.monotonic()
        with pytest.raises(ToolError, match="deadline"):
            fn(sql=_RUNAWAY + "SELECT count(*) FROM c")
        assert time.monotonic() - start < 10
        # The server is usable afterwards.
        assert fn(sql="SELECT COUNT(*) AS n FROM conversations")["rows"] == [{"n": 3}]

    def test_runaway_during_fetch_returns_the_rows_so_far(self, multi_db, quick):
        """Rows stream out while the deadline runs; an endless producer is cut
        after the rows it already gave, marked reason=deadline."""
        fn = _get_tool_fn(create_server(db=multi_db), "execute_sql")
        page = fn(sql=_RUNAWAY + "SELECT x FROM c WHERE x < 100 OR x % 50000000 = 0", limit=500)
        assert page["truncated"] is True and page["reason"] == "deadline"
        assert page["rows"][0]["x"] == 1

    def test_runaway_write_is_stopped_and_rolled_back(self, multi_db, quick):
        from llm_memex.mcp import ToolError
        fn = _get_tool_fn(create_server(db=multi_db, sql_write=True), "execute_sql_write")
        with pytest.raises(ToolError, match="stopped after"):
            fn(sql=_RUNAWAY + "INSERT INTO tags(conversation_id, tag) "
                              "SELECT 'c1', 'runaway-' || x FROM c")
        assert multi_db.execute_sql(
            "SELECT COUNT(*) AS n FROM tags WHERE tag LIKE 'runaway-%'") == [{"n": 0}]
        # Structured writes still work on the same connection.
        update = _get_tool_fn(create_server(db=multi_db), "update_conversations")
        update(ids=["c1"], add_tags=["after"])
        assert multi_db.execute_sql(
            "SELECT COUNT(*) AS n FROM tags WHERE tag = 'after'") == [{"n": 1}]

    def test_large_result_is_cut_at_a_row_boundary(self, multi_db, monkeypatch):
        """A single row of group_concat(content) was 0.9 MB on a tiny DB."""
        import llm_memex.mcp
        from llm_memex.mcp import ToolError
        monkeypatch.setattr(llm_memex.mcp, "_SQL_MAX_BYTES", 1000)
        fn = _get_tool_fn(create_server(db=multi_db), "execute_sql")
        with pytest.raises(ToolError, match="first row is larger"):
            fn(sql="SELECT replace(hex(zeroblob(1000)), '0', 'x') AS pad")
        page = fn(sql=_RUNAWAY + "SELECT x, 'some text' AS t FROM c LIMIT 5000")
        assert page["truncated"] is True and page["reason"] == "byte_limit"
        assert 0 < page["row_count"] < 100
        assert len(json.dumps(page["rows"], separators=(",", ":"))) <= 1000
        # Within the budget, the result is whole.
        assert fn(sql="SELECT id FROM conversations")["row_count"] == 3

    def test_default_budget_allows_a_full_page_of_ids(self, multi_db):
        """The federation pages ids 500 at a time (its keyset LIMIT 500)."""
        fn = _get_tool_fn(create_server(db=multi_db), "execute_sql")
        page = fn(sql=_RUNAWAY + "SELECT printf('%036d', x) AS id FROM c LIMIT 500")
        assert page["row_count"] == 500 and page["truncated"] is False

    def test_bounds_are_server_configurable(self, multi_db, tmp_path):
        from llm_memex.config import DatabaseRegistry
        registry = DatabaseRegistry({
            "primary": "a", "sql_limits": {"default_limit": 7, "max_limit": 9},
            "databases": {"a": {"path": str(tmp_path / "a")}},
        })
        try:
            fn = _get_tool_fn(create_server(registry=registry), "execute_sql")
            assert fn(sql=_RUNAWAY + "SELECT x FROM c LIMIT 50")["row_count"] == 7
            assert fn(sql=_RUNAWAY + "SELECT x FROM c LIMIT 50", limit=100)["row_count"] == 9
        finally:
            registry.close()

    def test_database_level_bounds(self, multi_db):
        from llm_memex.db import QueryLimitError
        with pytest.raises(QueryLimitError):
            multi_db.execute_agent_sql(_RUNAWAY + "SELECT count(*) FROM c", timeout=0.2)
        assert multi_db.execute_agent_sql(
            "SELECT 1 AS one", timeout=0.2, max_bytes=100) == [{"one": 1}]
        # Without bounds, behavior is unchanged.
        assert multi_db.execute_agent_sql("SELECT 2 AS two") == [{"two": 2}]


class TestToolAnnotations:
    """Every tool states readOnlyHint and destructiveHint (contract C19)."""

    EXPECTED = {
        "get_record_kinds": (True, False),
        "get_schema": (True, False),
        "get_record": (True, False),
        "execute_sql": (True, False),
        "search": (True, False),
        "get_context": (True, False),
        "list_conversations": (True, False),
        "list_changes": (True, False),
        "get_conversation": (True, False),
        "get_conversations": (True, False),
        "list_marginalia": (True, False),
        "get_stats": (True, False),
        "get_import_status": (True, False),
        "update_conversations": (False, True),
        "append_message": (False, False),
        "add_marginalia": (False, False),
        "add_note": (False, False),
        "update_marginalia": (False, True),
        "archive_record": (False, True),
        "restore_record": (False, False),
        "execute_sql_write": (False, True),
    }

    def test_hints(self, db):
        server = create_server(db=db, sql_write=True)
        assert set(server._tool_manager._tools) == set(self.EXPECTED)
        for name, (read_only, destructive) in self.EXPECTED.items():
            tool = server._tool_manager._tools[name]
            ann = tool.annotations
            assert ann.readOnlyHint is read_only, name
            assert ann.destructiveHint is destructive, name
            assert ann.openWorldHint is False, name
            assert tool.description and tool.description.strip(), name


class TestInMemoryClient:
    """The tools answer through a real MCP client session as well."""

    @pytest.mark.asyncio
    async def test_blob_and_paging_round_trip(self, many_db):
        from mcp.shared.memory import create_connected_server_and_client_session

        server = create_server(db=many_db)
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            page = await client.call_tool("get_conversations", {"tag": "bulk", "limit": 3})
            assert page.structuredContent["has_more"] is True
            assert len(page.structuredContent["conversations"]) == 3
            blob = await client.call_tool("execute_sql", {"sql": "SELECT x'00' AS b"})
            assert blob.structuredContent["rows"] == [{"b": {"$blob": 1}}]
            # The text block is the same object as compact JSON.
            assert json.loads(blob.content[0].text) == blob.structuredContent
