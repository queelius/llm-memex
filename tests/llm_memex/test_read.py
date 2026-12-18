"""Read-side helpers behind the MCP tools (llm_memex.read, records, schema_info)."""
import random
from datetime import datetime, timedelta, timezone

import pytest

from llm_memex import marginalia, read, records, schema_info
from llm_memex.db import Database
from llm_memex.models import Conversation, Message, text_block


class TestDefaultPath:
    """Tree.default_path must equal Conversation.get_all_paths()[0], the path
    every exporter and the old get_conversation(path_index=0) use, without
    enumerating every path."""

    def _random_conv(self, rng, n):
        when = datetime(2026, 1, 1)
        conv = Conversation(id="g", created_at=when, updated_at=when)
        ids = []
        for i in range(n):
            mid = f"m{i}"
            r = rng.random()
            if not ids or r < 0.1:
                parent = None  # another root
            elif r < 0.18:
                parent = f"gone{i}"  # dangling parent: an orphan root
            else:
                parent = rng.choice(ids[-6:] if rng.random() < 0.7 else ids)
            # Ties and out-of-order timestamps on purpose.
            stamp = when + timedelta(seconds=rng.choice([0, 1, 1, 2, i, n - i]))
            conv.add_message(Message(id=mid, role="user", content=[text_block(mid)],
                                     parent_id=parent, created_at=stamp))
            ids.append(mid)
        return conv

    @pytest.mark.parametrize("seed", range(40))
    def test_matches_get_all_paths(self, tmp_path, seed):
        rng = random.Random(seed)
        d = Database(str(tmp_path / f"t{seed}"))
        try:
            d.save_conversation(self._random_conv(rng, rng.randint(1, 40)))
            loaded = d.load_conversation("g")
            expected = [m.id for m in loaded.get_all_paths()[0]]
            assert read.Tree.load(d, "g").default_path() == expected
        finally:
            d.close()

    def test_cycle_without_root_is_empty(self):
        tree = read.Tree([{"id": "a", "parent_id": "b"}, {"id": "b", "parent_id": "a"}])
        assert tree.default_path() == []

    def test_cycle_below_a_root_terminates(self):
        tree = read.Tree([{"id": "r", "parent_id": None}, {"id": "a", "parent_id": "r"},
                          {"id": "b", "parent_id": "a"}, {"id": "a", "parent_id": "b"}])
        assert tree.default_path()[:2] == ["r", "a"]


class TestTimes:
    @pytest.mark.parametrize("value,expected", [
        ("2026-03-01", "2026-03-01 00:00:00"),
        ("2026-03-01T05:06:07Z", "2026-03-01 05:06:07"),
        ("2026-03-01T05:06:07+02:00", "2026-03-01 03:06:07"),
        ("2026-03-01 05:06:07", "2026-03-01 05:06:07"),
        ("2026-03-01T05:06:07.123456Z", "2026-03-01 05:06:07"),
    ])
    def test_utc_columns(self, value, expected):
        assert read.to_column_time(value, "utc-naive") == expected

    def test_local_columns_convert_aware_values(self):
        aware = datetime(2026, 3, 1, 5, 6, 7, tzinfo=timezone.utc)
        expected = aware.astimezone().replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
        assert read.to_column_time("2026-03-01T05:06:07Z", "local-naive") == expected

    @pytest.mark.parametrize("value", ["yesterday", "", "2026-13-01", "1/2/2026"])
    def test_bad_values(self, value):
        with pytest.raises(read.ReadError):
            read.to_column_time(value, "utc-naive", "after")


class TestCursors:
    def test_round_trip_and_binding(self):
        token = read.encode_cursor({"f": "abc", "o": 20})
        assert read.decode_cursor(token, "abc")["o"] == 20
        with pytest.raises(read.ReadError):
            read.decode_cursor(token, "other")
        for junk in ("", "%%%", "bm90IGpzb24", read.encode_cursor({"o": 1})):
            with pytest.raises(read.ReadError):
                read.decode_cursor(junk, "abc")

    def test_clamp(self):
        assert read.clamp(None, 20, 100) == 20
        assert read.clamp(0, 20, 100) == 1
        assert read.clamp(-3, 20, 100) == 1
        assert read.clamp(10**9, 20, 100) == 100


class TestRenderText:
    def test_blocks(self):
        content = [
            {"type": "text", "text": "hi"},
            {"type": "thinking", "text": "hmm"},
            {"type": "tool_use", "name": "grep", "input": {"q": "x"}},
            {"type": "tool_result", "content": "found"},
            {"type": "image", "media_type": "image/png"},
        ]
        text, cut = read.render_text(content, 1000)
        assert "hi" in text and "[thinking]" in text and "[tool_use grep]" in text
        assert "[tool_result] found" in text and "[image]" in text and cut is False
        short, cut = read.render_text(content, 3)
        assert len(short) <= 3 and cut is True

    def test_stored_json_string(self):
        assert read.render_text('[{"type": "text", "text": "x"}]', 10)[0] == "x"


class TestResolutionOrder:
    def test_full_copies_first(self):
        dbs = dict.fromkeys(["openai", "claude_code", "codex", "claude_code_full", "codex_full"])
        assert records.resolution_order(dbs) == [
            "openai", "claude_code_full", "codex_full", "claude_code", "codex"]

    def test_configured_order(self):
        dbs = dict.fromkeys(["a", "b", "c"])
        assert records.resolution_order(dbs, ["c", "missing"]) == ["c", "a", "b"]


class TestWriteOrder:
    """llmB-3: notes are written to the primary, then indexes, and to a
    rebuildable <name>_full copy last."""

    def test_primary_then_indexes_then_full_copies(self):
        dbs = dict.fromkeys(["claude_code_full", "codex", "conversations", "codex_full",
                             "claude_code", "lone_full"])
        assert records.write_order(dbs, primary="conversations") == [
            "conversations", "codex", "claude_code", "lone_full",
            "claude_code_full", "codex_full"]

    def test_configured_order(self):
        dbs = dict.fromkeys(["a", "a_full", "b"])
        assert records.write_order(dbs, ["a_full", "missing"], primary="b") == ["a_full", "a", "b"]

    def test_unknown_primary(self):
        assert records.write_order(dict.fromkeys(["x_full", "x"]), primary="gone") == ["x", "x_full"]


class TestSchemaInfo:
    def test_every_documented_column_exists(self, tmp_path):
        """COLUMN_NOTES must describe real columns, so a schema change that
        renames one fails here rather than shipping stale prose."""
        d = Database(str(tmp_path / "s"))
        try:
            described = schema_info.describe(d)["tables"]
            # Every writable open adds modified_at, the authored-state columns,
            # source_fingerprint and tombstones; only notes.archived_at waits
            # for a writable server's first start (or an archived note).
            optional = {("notes", "archived_at")}
            for table, columns in schema_info.COLUMN_NOTES.items():
                for column in columns:
                    if (table, column) in optional or table not in described:
                        assert (table, column) in optional, (table, column)
                        continue
                    names = {c["name"] for c in described[table]["columns"]}
                    assert column in names, (table, column)
            for table, column in schema_info._SET_TIMES:
                assert column in {c["name"] for c in described[table]["columns"]}
        finally:
            d.close()

    def test_track_a_columns_and_the_fts_id_index_are_described(self, tmp_path):
        """The columns the import policy (ingest.py) relies on say what they
        are, and the v9 id index on the FTS content table is named in the
        messages_fts note while the shadow tables stay hidden."""
        d = Database(str(tmp_path / "s"))
        try:
            tables = schema_info.describe(d)["tables"]
            conv = {c["name"]: c for c in tables["conversations"]["columns"]}
            for column in ("title_user", "metadata_user", "tags_removed"):
                assert "re-import" in conv[column]["note"], column
            assert conv["modified_at"]["change_cursor"] is True
            assert "change cursor" in conv["updated_at"]["note"]
            prov = {c["name"]: c for c in tables["provenance"]["columns"]}
            assert prov["source_fingerprint"]["note"].startswith("stat1:")
            assert "messages_fts_content_ids" in tables["messages_fts"]["note"]
            assert "messages_fts_content" not in tables
            d.conn.execute("DROP INDEX messages_fts_content_ids")
            assert "indexed by id" not in schema_info.describe(d)["tables"]["messages_fts"]["note"]
        finally:
            d.close()

    def test_times_llm_memex_sets_follow_utc_since(self, tmp_path):
        """llmB-5: get_schema gives the zone the server writes and compares
        in. Notes are UTC (marginalia.TIME_TZ, which list_marginalia converts
        `since` with); other set times are UTC once schema_version.utc_since
        says a UTC-writing version opened the database, local before."""
        d = Database(str(tmp_path / "s"))
        try:
            columns = {r["name"] for r in d.execute_sql(
                "SELECT name FROM pragma_table_info('schema_version')")}
            if "utc_since" not in columns:  # track llm-A adds it on open
                d.execute_sql("ALTER TABLE schema_version ADD COLUMN utc_since TEXT")
            d.execute_sql("UPDATE schema_version SET utc_since = NULL")

            def cols(table):
                return {c["name"]: c for c in schema_info.describe(d)["tables"][table]["columns"]}

            notes, conv = cols("notes"), cols("conversations")
            assert notes["updated_at"]["tz"] == marginalia.TIME_TZ == "utc-naive"
            assert "change_cursor" not in notes["updated_at"]  # a merge keeps old times
            assert notes["modified_at"]["change_cursor"] is True
            assert notes["modified_at"]["tz"] == "utc"
            assert notes["created_at"]["tz"] == "utc-naive"
            assert conv["starred_at"]["tz"] == "local-naive"
            assert cols("provenance")["imported_at"]["tz"] == "local-naive"
            assert "local time" in conv["updated_at"]["note"]
            # Times the source gave are UTC either way.
            assert conv["created_at"]["tz"] == cols("messages")["created_at"]["tz"] == "utc-naive"

            since = "2026-12-18T03:00:00.000000Z"
            d.execute_sql("UPDATE schema_version SET utc_since = ?", (since,))
            notes, conv = cols("notes"), cols("conversations")
            for table, column in schema_info._SET_TIMES:
                described = cols(table)[column]
                assert described["tz"] == "utc-naive", (table, column)
                assert since in described["note"], (table, column)
            assert conv["archived_at"]["soft_delete"] is True
            assert conv["archived_at"]["note"].startswith("NULL = no")
            assert f"UTC since {since}" in conv["updated_at"]["note"]
            assert "{" not in conv["updated_at"]["note"]
        finally:
            d.close()
