"""Import policy (llm_memex.ingest): skip checks, ownership, transactions.

Synthetic sources only. The CLI runs in-process through ``_cli``.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

from llm_memex.db import Database


def _cli(*argv):
    """Run ``llm-memex <argv>`` in-process. Returns (exit code, stdout, stderr)."""
    from llm_memex import cli

    out, err = io.StringIO(), io.StringIO()
    old = sys.argv
    sys.argv = ["llm-memex", *map(str, argv)]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv = old
    return code, out.getvalue(), err.getvalue()


def _session(path: Path, sid: str, n_turns: int = 2, *, start: int = 0) -> Path:
    """A Claude Code session file with *n_turns* user/assistant pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    records, parent = [], None
    for i in range(start, start + 2 * n_turns):
        uuid = f"{sid}-m{i}"
        role = "user" if i % 2 == 0 else "assistant"
        message = (
            {"role": "user", "content": f"synthetic question {i}"}
            if role == "user"
            else {"role": "assistant", "model": "m",
                  "content": [{"type": "text", "text": f"synthetic answer {i}"}]}
        )
        records.append({
            "type": role, "uuid": uuid, "parentUuid": parent, "sessionId": sid,
            "timestamp": f"2026-02-18T10:00:{i:02d}Z", "userType": "external",
            "isSidechain": False, "message": message,
        })
        parent = uuid
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture
def projects(tmp_path):
    root = tmp_path / "projects"
    for k in range(3):
        _session(root / "-w-proj" / f"sess-{k}.jsonl", f"sess-{k}")
    return root


class TestSkipBeforeFold:
    """llm-A-P2: an unchanged source is skipped before the stored copy loads."""

    def test_unchanged_rerun_never_loads_a_stored_conversation(
        self, projects, tmp_path, monkeypatch
    ):
        db_dir = tmp_path / "db"
        code, out, _ = _cli("import", projects, "--format", "claude_code_full",
                            "--db", db_dir)
        assert code == 0 and "Imported 3 conversation(s)" in out

        def no_load(self, *a, **k):
            raise AssertionError("load_conversation on an unchanged source")

        monkeypatch.setattr(Database, "load_conversation", no_load)
        code, out, err = _cli("import", projects, "--format", "claude_code_full",
                              "--db", db_dir)
        assert code == 0, err
        assert "Imported 0 conversation(s) (3 unchanged)" in out

    def test_a_changed_source_is_still_folded_and_saved(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--format", "claude_code_full", "--db", db_dir)
        _session(projects / "-w-proj" / "sess-1.jsonl", "sess-1", 1, start=4)
        code, out, _ = _cli("import", projects, "--format", "claude_code_full",
                            "--db", db_dir)
        assert code == 0 and "Imported 1 conversation(s) (2 unchanged)" in out
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("sess-1").message_count == 6

    def test_force_bypasses_the_hash_skip(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--format", "claude_code_full", "--db", db_dir)
        code, out, _ = _cli("import", projects, "--format", "claude_code_full",
                            "--db", db_dir, "--force")
        assert code == 0 and "Imported 3 conversation(s)" in out

    def test_a_new_importer_revision_is_not_skipped(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--format", "claude_code_full", "--db", db_dir)
        with Database(str(db_dir)) as db:
            db.conn.execute("UPDATE provenance SET importer_version='claude_code_full@0'")
            db.conn.commit()
        code, out, _ = _cli("import", projects, "--format", "claude_code_full",
                            "--db", db_dir)
        assert code == 0 and "Imported 3 conversation(s)" in out


def _codex_thread(root: Path, tid: str, *, parent: str | None = None,
                  turns: int = 1) -> Path:
    """A layout-2 Codex rollout for thread *tid* under *root* (a Codex home)."""
    day = root / "sessions" / "2026" / "07" / "01"
    day.mkdir(parents=True, exist_ok=True)
    source = (
        {"subagent": {"thread_spawn": {"parent_thread_id": parent, "depth": 1}}}
        if parent else "cli"
    )
    records = [{
        "timestamp": "2026-07-01T10:00:00Z", "type": "session_meta", "ordinal": 0,
        "payload": {"id": tid, "timestamp": "2026-07-01T10:00:00Z", "cwd": "/w",
                    "originator": "codex-tui", "cli_version": "0.150.0",
                    "source": source, "instructions": "x" * 2000},
    }]
    for i in range(turns):
        for role, kind in (("user", "input_text"), ("assistant", "output_text")):
            records.append({
                "timestamp": f"2026-07-01T10:00:{len(records):02d}Z",
                "type": "response_item", "ordinal": len(records),
                "payload": {"type": "message", "role": role,
                            "content": [{"type": kind, "text": f"synthetic {role} {i}"}]},
            })
    path = day / f"rollout-2026-07-01T10-00-00-{tid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


class TestSkipBeforeParse:
    """llm-A-P1: an unchanged source file is not read at all."""

    def _forbid(self, monkeypatch, module, *names):
        def boom(*a, **k):
            raise AssertionError("parsed an unchanged source")
        for name in names:
            monkeypatch.setattr(module, name, boom)

    def test_claude_code_unchanged_rerun_does_not_parse(self, projects, tmp_path,
                                                         monkeypatch):
        from llm_memex.importers import claude_code_full as ccf

        db_dir = tmp_path / "db"
        sub = projects / "-w-proj" / "sess-0" / "subagents" / "agent-a1.jsonl"
        _session(sub, "sess-0")  # a subagent transcript of sess-0
        code, out, _ = _cli("import", projects, "--db", db_dir)
        assert code == 0 and "Imported 4 conversation(s)" in out
        self._forbid(monkeypatch, ccf, "_import_single", "_import_subagent")
        code, out, err = _cli("import", projects, "--db", db_dir)
        assert code == 0, err
        assert "Imported 0 conversation(s) (4 unchanged)" in out
        assert "4 unchanged source(s) skipped without parsing" in err

    def test_a_touched_file_is_parsed_once_then_skipped(self, projects, tmp_path,
                                                        monkeypatch):
        import os
        from llm_memex.importers import claude_code_full as ccf

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        f = projects / "-w-proj" / "sess-2.jsonl"
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

        # The touched file is parsed (new mtime), but its bytes are the same:
        # the hash check (llm-A-P2) skips it before its stored copy is loaded
        # and folded (review llmA-4: nothing else exercises that check).
        def no_load(self, *a, **k):
            raise AssertionError("load_conversation for a touched, unchanged file")

        with monkeypatch.context() as m:
            m.setattr(Database, "load_conversation", no_load)
            code, out, err = _cli("import", projects, "--db", db_dir)
        assert code == 0, err
        assert "Imported 0 conversation(s) (3 unchanged)" in out
        assert "2 unchanged source(s) skipped without parsing" in err
        self._forbid(monkeypatch, ccf, "_import_single")
        code, out, err = _cli("import", projects, "--db", db_dir)
        assert code == 0 and "3 unchanged source(s) skipped without parsing" in err

    def test_fingerprints_backfill_on_a_db_from_before_them(self, projects, tmp_path,
                                                            monkeypatch):
        from llm_memex.importers import claude_code_full as ccf

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            db.conn.execute("UPDATE provenance SET source_fingerprint=NULL")
            db.conn.commit()
        code, out, err = _cli("import", projects, "--db", db_dir)
        assert "(3 unchanged)" in out and "skipped without parsing" not in err
        self._forbid(monkeypatch, ccf, "_import_single")
        code, out, err = _cli("import", projects, "--db", db_dir)
        assert code == 0 and "3 unchanged source(s) skipped without parsing" in err

    def test_force_parses_everything(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        code, out, err = _cli("import", projects, "--db", db_dir, "--force")
        assert "Imported 3 conversation(s)" in out
        assert "skipped without parsing" not in err

    def test_codex_unchanged_threads_are_not_read(self, tmp_path, monkeypatch):
        from llm_memex.importers import codex as codex_mod

        home = tmp_path / ".codex"
        _codex_thread(home, "th-parent")
        _codex_thread(home, "th-child", parent="th-parent")
        db_dir = tmp_path / "db"
        code, out, err = _cli("import", home, "--format", "codex_full", "--db", db_dir)
        assert code == 0 and "Imported 2 conversation(s)" in out, err
        with Database(str(db_dir), readonly=True) as db:
            child = db.load_conversation("th-child")
            assert child.parent_conversation_id == "th-parent"
        self._forbid(monkeypatch, codex_mod, "_import_thread")
        code, out, err = _cli("import", home, "--format", "codex_full", "--db", db_dir)
        assert code == 0 and "(2 unchanged)" in out
        assert "2 unchanged source(s) skipped without parsing" in err

    def test_codex_index_title_change_reimports(self, tmp_path):
        home = tmp_path / ".codex"
        _codex_thread(home, "th-a")
        db_dir = tmp_path / "db"
        _cli("import", home, "--format", "codex_full", "--db", db_dir)
        (home / "session_index.jsonl").write_text(
            json.dumps({"id": "th-a", "thread_name": "Renamed thread"}) + "\n"
        )
        code, out, _ = _cli("import", home, "--format", "codex_full", "--db", db_dir)
        assert "Imported 1 conversation(s)" in out
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("th-a").title == "Renamed thread"

    def test_a_child_saved_before_its_parent_is_left_unlinked_then_linked(
        self, tmp_path
    ):
        home = tmp_path / ".codex"
        _codex_thread(home, "th-child", parent="th-parent")
        db_dir = tmp_path / "db"
        _cli("import", home, "--format", "codex_full", "--db", db_dir)
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("th-child").parent_conversation_id is None
        _codex_thread(home, "th-parent")
        _cli("import", home, "--format", "codex_full", "--db", db_dir, "--force")
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("th-child").parent_conversation_id == "th-parent"


class TestItemHelpers:
    def test_stat_fingerprint_changes_with_size_mtime_and_side_inputs(self, tmp_path):
        import os
        from llm_memex.importers import stat_fingerprint

        f = tmp_path / "a.jsonl"
        f.write_text("x")
        fp = stat_fingerprint([f], "t")
        assert fp.startswith("stat1:") and fp == stat_fingerprint([f], "t")
        assert stat_fingerprint([f], "t", "title") != fp
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
        assert stat_fingerprint([f], "t") != fp
        assert stat_fingerprint([tmp_path / "missing"], "t") is None

    def test_parents_first_is_iterative_and_breaks_cycles(self):
        from llm_memex.importers import parents_first

        n = 20_000  # deeper than the recursion limit
        nodes = [{"id": f"n{i}", "parent": f"n{i - 1}" if i else None}
                 for i in reversed(range(n))]
        ordered = parents_first(nodes, key=lambda d: d["id"],
                                parent=lambda d: d["parent"],
                                drop_parent=lambda d: d.update(parent=None))
        assert [d["id"] for d in ordered] == [f"n{i}" for i in range(n)]

        a = {"id": "a", "parent": "b"}
        b = {"id": "b", "parent": "a"}
        ordered = parents_first([a, b], key=lambda d: d["id"],
                                parent=lambda d: d["parent"],
                                drop_parent=lambda d: d.update(parent=None))
        assert [d["id"] for d in ordered] == ["b", "a"]
        assert b["parent"] is None and a["parent"] == "b"


class TestAdditiveColumns:
    def test_opening_an_old_db_adds_the_fingerprint_column(self, tmp_path):
        db_dir = tmp_path / "db"
        with Database(str(db_dir)) as db:
            db.conn.execute("ALTER TABLE provenance DROP COLUMN source_fingerprint")
            db.conn.commit()
        with Database(str(db_dir), readonly=True) as db:  # read-only: no change
            cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(provenance)")}
            assert "source_fingerprint" not in cols
        with Database(str(db_dir)) as db:
            cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(provenance)")}
            assert "source_fingerprint" in cols


class TestOneTransactionPerConversation:
    """llm-A-B9, P4: a conversation, its provenance and its notes commit together."""

    def test_a_failed_provenance_write_leaves_no_conversation(self, projects, tmp_path,
                                                              monkeypatch):
        db_dir = tmp_path / "db"

        def broken(self, *a, **k):
            raise RuntimeError("disk said no")

        monkeypatch.setattr(Database, "save_provenance", broken)
        with pytest.raises(RuntimeError, match="disk said no"):
            _cli("import", projects / "-w-proj" / "sess-0.jsonl", "--db", db_dir)
        monkeypatch.undo()
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("sess-0") is None
            n = db.conn.execute("SELECT COUNT(*) AS n FROM messages_fts").fetchone()["n"]
            assert n == 0

    def test_transaction_commits_once_and_rolls_back_as_a_group(self, tmp_db_path):
        from llm_memex.models import Conversation
        from datetime import datetime, timezone

        db = Database(tmp_db_path)
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with pytest.raises(RuntimeError):
            with db.transaction():
                db.save_conversation(Conversation(id="t1", title="t", created_at=now,
                                                  updated_at=now))
                db.save_provenance("t1", source_type="x")
                raise RuntimeError("boom")
        assert db.load_conversation("t1") is None
        with db.transaction():
            with db.transaction():  # nested blocks join the outer one
                db.save_conversation(Conversation(id="t2", title="t", created_at=now,
                                                  updated_at=now))
            assert db.conn.in_transaction
        assert not db.conn.in_transaction
        assert db.load_conversation("t2") is not None
        db.close()

    def test_import_session_restores_connection_settings(self, tmp_db_path):
        db = Database(tmp_db_path)

        def pragma(name):
            return next(iter(db.conn.execute(f"PRAGMA {name}").fetchone().values()))

        before = {n: pragma(n) for n in ("synchronous", "busy_timeout",
                                         "wal_autocheckpoint")}
        with db.import_session():
            assert pragma("synchronous") == 1  # NORMAL
            assert pragma("busy_timeout") == 60000
            assert pragma("wal_autocheckpoint") == 10000
        assert {n: pragma(n) for n in before} == before
        db.close()

    def test_reimport_keeps_enrichments_and_other_sources_provenance(
        self, projects, tmp_path
    ):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            db.save_enrichment("sess-0", "topic", "synthetic", "user")
            db.save_provenance("sess-0", source_type="other", source_hash="h",
                               importer_version="other@1")
        _cli("import", projects, "--db", db_dir, "--force")
        with Database(str(db_dir), readonly=True) as db:
            assert [e["value"] for e in db.get_enrichments("sess-0")] == ["synthetic"]
            prov = {p["source_type"]: p for p in db.get_provenance("sess-0")}
            assert set(prov) == {"claude_code_full", "other"}
            # The other source no longer describes what is stored.
            assert prov["other"]["source_hash"] is None
            assert prov["claude_code_full"]["source_hash"]


def _v8_db(db_dir: Path, n: int = 3) -> None:
    """A database as schema v8 left it: no FTS map, version 8."""
    from llm_memex.models import Conversation, Message, text_block
    from datetime import datetime, timezone

    with Database(str(db_dir)) as db:
        db.conn.execute("DROP INDEX messages_fts_content_ids")
        db.conn.execute("UPDATE schema_version SET version=8")
        db.conn.commit()
    with Database(str(db_dir)) as db:
        assert db.schema_version == 8
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for i in range(n):
            conv = Conversation(id=f"c{i}", title=f"t{i}", created_at=t, updated_at=t)
            conv.add_message(Message(id="m1", role="user",
                                     content=[text_block(f"alpha{i} common")]))
            conv.add_message(Message(id="m2", role="assistant", parent_id="m1",
                                     content=[text_block(f"beta{i} common")]))
            db.save_conversation(conv)


def _fts_rows(db, conv_id=None):
    sql = "SELECT COUNT(*) AS n FROM messages_fts"
    if conv_id is None:
        return db.conn.execute(sql).fetchone()["n"]
    return db.conn.execute(sql + " WHERE conversation_id=?", (conv_id,)).fetchone()["n"]


def _has_ids_index(db) -> bool:
    return db.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='messages_fts_content_ids'"
    ).fetchone() is not None


class TestFtsV9:
    """llm-A-P3: FTS rows are found by key through an index on their ids."""

    def test_opening_a_v8_db_does_not_migrate_it_and_v8_paths_work(self, tmp_path):
        db_dir = tmp_path / "db"
        _v8_db(db_dir)
        with Database(str(db_dir)) as db:
            assert db.schema_version == 8 and db.pending_migrations() == [9]
            assert not _has_ids_index(db)
            db.update_message_content("c0", "m1", [{"type": "text", "text": "gamma"}])
            assert db.search_messages("gamma")
            db.delete_conversation("c1")
            assert _fts_rows(db, "c1") == 0 and _fts_rows(db) == 4

    def test_migrate_snapshots_then_maps_every_fts_row(self, tmp_path):
        db_dir = tmp_path / "db"
        _v8_db(db_dir)
        code, out, err = _cli("migrate", "--db", db_dir)
        assert code == 0, err
        assert "Migrated to v9" in out
        snaps = list((db_dir / "backups").glob("conversations-pre-v9-*.db"))
        assert len(snaps) == 1
        with _raw(snaps[0]) as raw:
            assert raw.execute("SELECT version FROM schema_version").fetchone()[0] == 8
        assert not snaps[0].with_name(snaps[0].name + "-wal").exists()
        with Database(str(db_dir)) as db:
            assert db.schema_version == 9 and db.pending_migrations() == []
            assert _has_ids_index(db) and _fts_rows(db) == 6
            plan = db.conn.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM messages_fts_content WHERE c0=?",
                ("c0",)).fetchall()
            assert "messages_fts_content_ids" in str(plan)
            db.update_message_content("c0", "m1", [{"type": "text", "text": "gamma"}])
            assert _fts_rows(db, "c0") == 2 and db.search_messages("gamma")
            assert not db.search_messages("alpha0")
            db.delete_conversation("c2")
            assert _fts_rows(db, "c2") == 0 and _fts_rows(db) == 4
            db.conn.execute("INSERT INTO messages_fts(messages_fts) "
                            "VALUES('integrity-check')")
        code, out, _ = _cli("migrate", "--db", db_dir)
        assert code == 0 and "Nothing to migrate." in out

    def test_dry_run_and_no_backup(self, tmp_path):
        db_dir = tmp_path / "db"
        _v8_db(db_dir)
        code, out, _ = _cli("migrate", "--db", db_dir, "--dry-run")
        assert code == 0 and "Dry run: nothing was changed." in out
        with Database(str(db_dir)) as db:
            assert db.schema_version == 8
        assert not (db_dir / "backups").exists()
        code, out, _ = _cli("migrate", "--db", db_dir, "--no-backup")
        assert code == 0 and "Migrated to v9" in out
        assert not (db_dir / "backups").exists()

    def test_refuses_without_free_space(self, tmp_path, monkeypatch):
        import shutil
        from collections import namedtuple

        db_dir = tmp_path / "db"
        _v8_db(db_dir)
        usage = namedtuple("usage", "total used free")
        monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(1, 1, 1024))
        code, _, err = _cli("migrate", "--db", db_dir)
        assert code == 1 and "not enough free disk space" in err
        monkeypatch.undo()
        with Database(str(db_dir)) as db:
            assert db.schema_version == 8
        assert not list(db_dir.glob("backups/*.db"))

    def test_fresh_db_keeps_map_and_fts_in_step(self, tmp_path, projects):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        _cli("import", projects, "--db", db_dir, "--force")  # re-save every conversation
        with Database(str(db_dir)) as db:
            assert db.schema_version == 9 and _has_ids_index(db)
            n_msgs = db.conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            assert _fts_rows(db) == n_msgs > 0  # no stale rows after re-saves
            db.conn.execute("INSERT INTO messages_fts(messages_fts) "
                            "VALUES('integrity-check')")
            assert "messages_fts_content_ids" not in db.get_schema()

    def test_dropping_the_fts_table_drops_the_index(self, tmp_db_path):
        """An export copy drops messages_fts; nothing of the index remains."""
        db = Database(tmp_db_path)
        db.conn.execute("DROP TABLE messages_fts")
        names = [r["name"] for r in db.conn.execute("SELECT name FROM sqlite_master")]
        assert not [n for n in names if n.startswith("messages_fts")]
        db.close()


def _raw(path):
    import contextlib
    import sqlite3
    return contextlib.closing(sqlite3.connect(str(path)))


C17 = r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z$"


def _texts(db, conv_id):
    conv = db.load_conversation(conv_id)
    return {m.id: m.get_text() for m in conv.messages.values()}


class TestAuthoredDataSurvives:
    """Contract C21: re-import, merge and restore never erase authored data."""

    def _authored(self, db_dir):
        from llm_memex.models import Message, text_block

        with Database(str(db_dir)) as db:
            db.update_conversation("sess-0", title="My title",
                                   metadata={"project": "mine"},
                                   add_tags=["keep-me"], remove_tags=["claude-code"],
                                   summary="my summary", starred=True)
            db.save_enrichment("sess-0", "topic", "synthetic", "user")
            db.add_note(conversation_id="sess-0", text="a note")
            db.append_message("sess-0", Message(
                id="appended-1", role="user", parent_id="sess-0-m3",
                content=[text_block("zebracontinuation")]))
            db.update_message_content("sess-0", "sess-0-m0",
                                      [text_block("[REDACTED]")])

    def _check(self, db_dir):
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("sess-0")
            assert conv.title == "My title"
            assert conv.metadata["project"] == "mine"
            assert set(conv.metadata) - {"project"}  # importer keys still there
            assert "keep-me" in conv.tags and "claude-code" not in conv.tags
            assert conv.summary == "my summary" and conv.starred_at is not None
            assert [e["value"] for e in db.get_enrichments("sess-0")] == ["synthetic"]
            assert [n["text"] for n in db.get_notes(conversation_id="sess-0")] == ["a note"]
            texts = _texts(db, "sess-0")
            assert texts["appended-1"] == "zebracontinuation"
            assert texts["sess-0-m0"] == "[REDACTED]"
            assert conv.messages["appended-1"].metadata["origin"] == "user"
            assert conv.message_count == 5
            hits = {h["conversation_id"] for h in db.search_messages("zebracontinuation")}
            assert hits == {"sess-0"}
            fts = [r["text"] for r in db.conn.execute(
                "SELECT text FROM messages_fts WHERE conversation_id='sess-0' "
                "AND message_id='sess-0-m0'")]
            assert fts == ["[REDACTED]"]  # the source's text never re-indexed

    def test_reimport_keeps_authored_data(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            assert "claude-code" in db.load_conversation("sess-0").tags
        self._authored(db_dir)
        self._check(db_dir)
        _cli("import", projects, "--db", db_dir, "--force")
        self._check(db_dir)
        # A changed source (one more turn) is also re-read without loss.
        _session(projects / "-w-proj" / "sess-0.jsonl", "sess-0", 1, start=4)
        code, out, _ = _cli("import", projects, "--db", db_dir)
        assert "Imported 1 conversation(s)" in out
        with Database(str(db_dir)) as db:
            assert "sess-0-m5" in db.load_conversation("sess-0").messages
        # The appended message is kept; its parent is still stored.
        self._check_after_growth(db_dir)

    def _check_after_growth(self, db_dir):
        with Database(str(db_dir)) as db:
            texts = _texts(db, "sess-0")
            assert texts["appended-1"] == "zebracontinuation"
            assert texts["sess-0-m0"] == "[REDACTED]"
            assert db.load_conversation("sess-0").title == "My title"

    def test_a_redaction_from_before_the_mark_survives_a_changed_source(
        self, projects, tmp_path
    ):
        """A redaction `run redact` made before content_edited_at and
        title_user existed has no mark: only the original_content enrichment
        it always stored, and the [REDACTED] mark in a title. A re-import of
        a changed source must not bring the secret back."""
        from llm_memex.models import text_block

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            original = db.load_conversation("sess-0").messages["sess-0-m0"].content
            db.conn.execute(
                "INSERT INTO enrichments (conversation_id,type,value,source,created_at) "
                "VALUES ('sess-0','original_content',?,'redact','2026-06-01 09:00:00')",
                (json.dumps({"message_id": "sess-0-m0", "content": original}),))
            db.update_message_content("sess-0", "sess-0-m0", [text_block("[REDACTED]")])
            db.conn.execute(  # as the code before the mark left it
                "UPDATE messages SET metadata=json_remove(metadata, '$.content_edited_at') "
                "WHERE conversation_id='sess-0' AND id='sess-0-m0'")
            # ... and a title it redacted in place (no title_user).
            db.conn.execute("UPDATE conversations SET title='about [REDACTED]' "
                            "WHERE id='sess-0'")
            db.conn.commit()
        _session(projects / "-w-proj" / "sess-0.jsonl", "sess-0", 1, start=4)
        code, out, _ = _cli("import", projects, "--db", db_dir)
        assert "Imported 1 conversation(s)" in out
        with Database(str(db_dir)) as db:
            msg = db.load_conversation("sess-0").messages["sess-0-m0"]
            assert _texts(db, "sess-0")["sess-0-m0"] == "[REDACTED]"
            assert msg.metadata["content_edited_at"] == "2026-06-01T09:00:00.000000Z"
            assert db.load_conversation("sess-0").title == "about [REDACTED]"
            fts = [r["text"] for r in db.conn.execute(
                "SELECT text FROM messages_fts WHERE conversation_id='sess-0' "
                "AND message_id='sess-0-m0'")]
            assert fts == ["[REDACTED]"]
            assert "sess-0-m5" in _texts(db, "sess-0")

    def test_readding_a_removed_tag_forgets_the_removal(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            db.update_conversation("sess-1", remove_tags=["claude-code"])
            db.update_conversation("sess-1", add_tags=["claude-code"])
            row = db.conn.execute(
                "SELECT tags_removed FROM conversations WHERE id='sess-1'").fetchone()
            assert row["tags_removed"] is None

    def test_merge_keeps_archive_state_and_newer_note(self, projects, tmp_path):
        from llm_memex.exporters.arkiv_export import export as arkiv_export

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            note = db.add_note(conversation_id="sess-2", text="old text")
            bundle = tmp_path / "bundle"
            arkiv_export([db.load_conversation("sess-2")], str(bundle), db=db)
            db.update_conversation("sess-2", archived=True)
            db.update_note(note, "newer local text")
        code, _, err = _cli("import", bundle, "--db", db_dir, "--merge")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("sess-2")
            assert conv.archived_at is not None
            notes = db.get_notes(conversation_id="sess-2")
            assert [n["text"] for n in notes] == ["newer local text"]
            # A newer incoming edit wins.
            later = dict(notes[0], text="from the bundle", updated_at="2999-01-01 00:00:00")
            db.merge_notes([later])
            assert [n["text"] for n in db.get_notes(conversation_id="sess-2")] == \
                ["from the bundle"]
            assert db.search_notes("bundle")

    def test_import_merge_takes_the_newer_note_edit(self, projects, tmp_path):
        """llmA-1: the note rules hold end to end, through ``import --merge``
        of an edited bundle, not only through ``Database.merge_notes``."""
        from llm_memex.exporters.arkiv_export import export as arkiv_export

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            edited = db.add_note(conversation_id="sess-2", message_id="sess-2-m1",
                                 text="old text")
            kept = db.add_note(conversation_id="sess-2", text="local conversation note")
            gone = db.add_note(conversation_id="sess-2", text="deleted here")
            bundle = tmp_path / "bundle"
            arkiv_export([db.load_conversation("sess-2")], str(bundle), db=db)
            assert db.delete_note(gone)
            stored_kept = db.conn.execute(
                "SELECT updated_at FROM notes WHERE id=?", (kept,)).fetchone()["updated_at"]

        jsonl = bundle / "conversations.jsonl"
        records = [json.loads(line) for line in jsonl.read_text().splitlines()]
        for rec in records:
            meta = rec["metadata"]
            for note in meta.get("notes", []):
                if note["id"] == edited:
                    note.update(text="NEW text edited later",
                                updated_at="2099-01-01T00:00:00.000Z")
            if meta.get("message_id") == "sess-2-m1":
                meta.setdefault("notes", []).append({
                    "id": "reply-1", "text": "a reply from the copy", "kind": "question",
                    "anchor_start": 2, "anchor_end": 7, "parent_note_id": edited,
                    "created_at": "2026-03-01T12:00:00+02:00",
                    "updated_at": "2026-03-01T12:30:00.250+02:00",
                })
            for note in meta.get("conversation_notes", []):
                if note["id"] == kept:  # an older edit loses
                    note.update(text="stale copy", updated_at="2000-01-01T00:00:00Z")
                if note["id"] == gone:  # carried by the copy: stays deleted
                    note.update(updated_at="2099-01-01T00:00:00Z")
        jsonl.write_text("".join(json.dumps(r) + "\n" for r in records))

        code, _, err = _cli("import", bundle, "--db", db_dir, "--merge")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            rows = {r["id"]: r for r in db.conn.execute(
                "SELECT * FROM notes WHERE conversation_id='sess-2'")}
            assert set(rows) == {edited, kept, "reply-1"}
            assert rows[edited]["text"] == "NEW text edited later"
            assert rows[edited]["updated_at"] == "2099-01-01 00:00:00"
            assert rows[kept]["text"] == "local conversation note"
            assert rows[kept]["updated_at"] == stored_kept
            reply = rows["reply-1"]
            assert (reply["kind"], reply["anchor_start"], reply["anchor_end"],
                    reply["parent_note_id"], reply["message_id"]) == \
                ("question", 2, 7, edited, "sess-2-m1")
            # One form per column: the legacy form, in UTC, whole seconds.
            assert (reply["created_at"], reply["updated_at"]) == \
                ("2026-03-01 10:00:00", "2026-03-01 10:30:00")
            assert [h["id"] for h in db.search_notes("edited later")] == [edited]
            assert not db.search_notes("stale")

    def test_a_note_archived_in_a_copy_is_not_stored_live(self, projects, tmp_path):
        """A note deleted in a copy arrives archived (notes.archived_at),
        never as a live note."""
        from llm_memex import marginalia

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            assert db.merge_notes([{
                "id": "n-arch", "conversation_id": "sess-0", "text": "deleted in the viewer",
                "updated_at": "2099-01-01T00:00:00Z",
                "archived_at": "2099-01-01T00:00:00.000000Z"}]) == 1
            assert marginalia.get_row(db, "n-arch")["archived_at"] == \
                "2099-01-01T00:00:00.000000Z"
            assert marginalia.list_rows(db, conversation_id="sess-0") == ([], False)

    def test_import_merge_archives_a_note_the_copy_deleted(self, projects, tmp_path):
        """``import --merge`` goes through marginalia.merge_notes: a note
        deleted (archived) in the copy after its stored edit is archived
        here; one deleted in an older copy stays live."""
        from llm_memex import marginalia
        from llm_memex.exporters.arkiv_export import export as arkiv_export

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            newer = db.add_note(conversation_id="sess-2", text="deleted in the viewer")
            older = db.add_note(conversation_id="sess-2", text="edited here since")
            bundle = tmp_path / "bundle"
            arkiv_export([db.load_conversation("sess-2")], str(bundle), db=db)
        jsonl = bundle / "conversations.jsonl"
        records = [json.loads(line) for line in jsonl.read_text().splitlines()]
        for rec in records:
            for note in rec["metadata"].get("conversation_notes", []):
                stamp = ("2099-01-01T00:00:00Z" if note["id"] == newer
                         else "2000-01-01T00:00:00Z")
                note.update(archived_at=stamp.replace("Z", ".000000Z"), updated_at=stamp)
        jsonl.write_text("".join(json.dumps(r) + "\n" for r in records))

        code, _, err = _cli("import", bundle, "--db", db_dir, "--merge")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            assert marginalia.get_row(db, newer)["archived_at"] == \
                "2099-01-01T00:00:00.000000Z"
            assert marginalia.get_row(db, older)["archived_at"] is None
            rows, _ = marginalia.list_rows(db, conversation_id="sess-2")
            assert [r["id"] for r in rows] == [older]

    def test_a_rolled_back_import_forgets_the_archive_column(self, projects, tmp_path):
        """marginalia adds notes.archived_at inside the import's transaction;
        when that transaction rolls back, the column is gone again and must
        not be remembered (reads would select a missing column)."""
        from llm_memex import marginalia

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            _without_note_columns(db)  # a connection from before the column
            assert not marginalia.has_archived_column(db)
            with pytest.raises(RuntimeError):
                with db.transaction():
                    db.update_conversation("sess-0", title="in the rolled-back tx")
                    db.merge_notes([{
                        "id": "n-arch", "conversation_id": "sess-0", "text": "x",
                        "archived_at": "2099-01-01T00:00:00Z"}])
                    raise RuntimeError("the import fails after the notes")
            assert not marginalia.has_archived_column(db)
            assert marginalia.get_row(db, "n-arch") is None
            live = db.add_note(conversation_id="sess-0", text="still readable")
            assert marginalia.get_row(db, live)["archived_at"] is None

    def test_an_archived_note_is_skipped_when_the_column_cannot_be_added(
            self, projects, tmp_path, monkeypatch):
        """A database that cannot take notes.archived_at yet (locked) skips
        a new note that arrives archived instead of storing it live."""
        from llm_memex import marginalia

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        monkeypatch.setattr(marginalia, "ensure_archived_column", lambda database: False)
        with Database(str(db_dir)) as db:
            counts = marginalia.merge_notes(db, [{
                "id": "n-arch", "conversation_id": "sess-0", "text": "x",
                "archived_at": "2099-01-01T00:00:00Z"}])
            assert (counts["added"], counts["skipped"]) == (0, 1)
            assert db.get_notes(conversation_id="sess-0") == []

    def test_only_the_round_trip_marks_merged_messages_authored(self, projects,
                                                                tmp_path):
        """llmA-5: a platform importer's --merge adds the source's messages;
        only the arkiv/SPA round trip adds a person's (origin = user)."""
        from llm_memex.exporters.arkiv_export import export as arkiv_export

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        _session(projects / "-w-proj" / "sess-1.jsonl", "sess-1", 1, start=4)
        code, out, err = _cli("import", projects, "--db", db_dir, "--merge")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("sess-1")
            assert {"sess-1-m4", "sess-1-m5"} <= set(conv.messages)
            assert all("origin" not in m.metadata for m in conv.messages.values())
            bundle = tmp_path / "bundle"
            arkiv_export([conv], str(bundle), db=db)
        jsonl = bundle / "conversations.jsonl"
        jsonl.write_text(jsonl.read_text() + json.dumps({
            "mimetype": "text/plain", "content": "typed in the viewer",
            "timestamp": "2026-02-18T10:00:30Z",
            "metadata": {"conversation_id": "sess-1", "role": "user",
                         "message_id": "spa-9", "parent_id": "sess-1-m5"}}) + "\n")
        code, _, err = _cli("import", bundle, "--db", db_dir, "--merge")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("sess-1")
            assert conv.messages["spa-9"].metadata.get("origin") == "user"
            assert "origin" not in conv.messages["sess-1-m5"].metadata

    def test_messages_added_by_a_merge_survive_reimport(self, projects, tmp_path):
        from llm_memex.models import Message, text_block

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("sess-1")
        conv.add_message(Message(id="spa-1", role="user", parent_id="sess-1-m3",
                                 content=[text_block("from the bundle chat")]))
        with Database(str(db_dir)) as db:
            stats = db.merge_conversation(conv)
            assert stats["added_messages"] == 1
        _cli("import", projects, "--db", db_dir, "--force")
        with Database(str(db_dir)) as db:
            assert _texts(db, "sess-1")["spa-1"] == "from the bundle chat"

    def test_archive_and_restore_keep_everything_and_bump_modified_at(
        self, projects, tmp_path
    ):
        import re

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        self._authored(db_dir)
        with Database(str(db_dir)) as db:
            def stamps():
                r = db.conn.execute("SELECT updated_at, modified_at FROM conversations "
                                    "WHERE id='sess-0'").fetchone()
                return r["updated_at"], r["modified_at"]
            updated, before = stamps()
            assert re.match(C17, before)
            db.update_conversation("sess-0", archived=True)
            _, archived = stamps()
            db.update_conversation("sess-0", archived=False)
            u2, restored = stamps()
            assert before < archived < restored and u2 == updated
        self._check(db_dir)


class TestTombstones:
    def test_a_deleted_conversation_stays_deleted_until_force(self, projects, tmp_path):
        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            assert db.delete_conversation("sess-1")
            row = db.conn.execute("SELECT * FROM tombstones").fetchone()
            assert row["uri"] == "llm-memex://conversation/sess-1"
            assert row["kind"] == "conversation"
        code, out, err = _cli("import", projects, "--db", db_dir)
        assert "1 conversation(s) skipped: deleted" in err
        with Database(str(db_dir)) as db:
            assert db.load_conversation("sess-1") is None
        # List mode (a single file) skips it too.
        code, out, err = _cli("import", projects / "-w-proj" / "sess-1.jsonl",
                              "--format", "claude_code", "--db", db_dir)
        assert "skipped: deleted" in err
        code, out, err = _cli("import", projects, "--db", db_dir, "--force")
        with Database(str(db_dir)) as db:
            assert db.load_conversation("sess-1") is not None
            assert not db.is_tombstoned("sess-1")

    def test_note_delete_and_uri_escaping(self, tmp_db_path):
        from datetime import datetime, timezone
        from llm_memex.models import Conversation

        db = Database(tmp_db_path)
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        db.save_conversation(Conversation(id="a#b%c", title="t", created_at=t,
                                          updated_at=t))
        note = db.add_note(conversation_id="a#b%c", text="x")
        assert db.delete_note(note)
        assert db.delete_conversation("a#b%c")
        uris = {r["uri"]: r["kind"] for r in db.conn.execute("SELECT * FROM tombstones")}
        assert uris == {f"llm-memex://marginalia/{note}": "marginalia",
                        "llm-memex://conversation/a%23b%25c": "conversation"}
        assert db.is_tombstoned("a#b%c")
        db.close()


class TestListChanges:
    def test_upserts_and_tombstones_in_order_with_paging(self, projects, tmp_path):
        import re
        import time

        db_dir = tmp_path / "db"
        _cli("import", projects, "--db", db_dir)
        with Database(str(db_dir)) as db:
            first = db.list_changes()
            assert len(first["upserts"]) == 3 and first["tombstones"] == []
            assert all(re.match(C17, u["updated_at"]) for u in first["upserts"])
            mark = first["upserts"][-1]["updated_at"]
            time.sleep(0.002)
            db.update_conversation("sess-0", archived=True)
            db.delete_conversation("sess-2")
            since = db.list_changes(since=mark.replace("Z", "+00:00"))
            assert [u["uri"] for u in since["upserts"]][-1] == \
                "llm-memex://conversation/sess-0"
            assert since["upserts"][-1]["archived_at"] is not None
            assert [t["uri"] for t in since["tombstones"]] == \
                ["llm-memex://conversation/sess-2"]
            pages, cursor = [], None
            while True:
                page = db.list_changes(limit=1, cursor=cursor)
                pages.append(page["upserts"] + page["tombstones"])
                if not page["has_more"]:
                    break
                cursor = page["next_cursor"]
            assert len(pages) == 3 and all(len(p) == 1 for p in pages)
            with pytest.raises(ValueError):
                db.list_changes(cursor="not-a-cursor")

    def test_a_read_only_open_of_an_older_db_says_the_cursor_is_unavailable(
        self, tmp_path
    ):
        """llmA-3: a database no writable open of this version has upgraded
        has no change cursor; list_changes says so (C16: fall back to full
        discovery) instead of failing with a raw SQL error."""
        from llm_memex.db import ChangesUnavailable

        db_dir = tmp_path / "db"
        _base_v8_db(db_dir)
        with Database(str(db_dir), readonly=True) as db:
            with pytest.raises(ChangesUnavailable, match="full discovery"):
                db.list_changes()
        with Database(str(db_dir)) as db:  # writable: the additive steps run
            changes = db.list_changes()
            assert len(changes["upserts"]) == 3 and changes["tombstones"] == []


class TestNoteChanges:
    """Notes are in the change feed by notes.modified_at, the time this
    database changed the row; notes.updated_at is the note's own edit time,
    which a merge keeps from the bundle."""

    def _conv(self, db, cid="c"):
        from datetime import datetime, timezone
        from llm_memex.models import Conversation

        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        db.save_conversation(Conversation(id=cid, title="t", created_at=t, updated_at=t))

    def _marks(self, db):
        return {u["uri"]: u for u in db.list_changes()["upserts"]}

    def test_every_note_write_moves_the_cursor(self, tmp_db_path):
        import re
        import time
        from llm_memex import marginalia

        with Database(tmp_db_path) as db:
            self._conv(db)
            nid = db.add_note(conversation_id="c", text="one")
            uri = marginalia.note_uri(nid)
            first = self._marks(db)[uri]
            assert first["kind"] == "marginalia" and re.match(C17, first["updated_at"])
            stamps = [first["updated_at"]]
            for step in (lambda: db.update_note(nid, "two"),
                         lambda: marginalia.set_archived(db, nid, True),
                         lambda: marginalia.set_archived(db, nid, False),
                         lambda: db.delete_conversation("c")):
                time.sleep(0.002)
                step()
                stamps.append(self._marks(db)[uri]["updated_at"])
            assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)

    def test_a_merged_note_is_listed_at_merge_time_not_its_edit_time(self, tmp_db_path):
        from datetime import datetime, timezone
        from llm_memex import marginalia

        with Database(tmp_db_path) as db:
            self._conv(db)
            since = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            counts = marginalia.merge_notes(db, [
                {"id": "old-edit", "conversation_id": "c", "text": "x",
                 "created_at": "2020-01-01T00:00:00Z", "updated_at": "2020-01-02T00:00:00Z"}])
            assert counts["added"] == 1
            assert marginalia.get_row(db, "old-edit")["updated_at"] == "2020-01-02 00:00:00"
            listed = db.list_changes(since=since)["upserts"]
            assert [u["uri"] for u in listed] == ["llm-memex://marginalia/old-edit"]
            # A later edit from elsewhere that is still older than `since`.
            marginalia.merge_notes(db, [
                {"id": "old-edit", "conversation_id": "c", "text": "y",
                 "updated_at": "2020-01-03T00:00:00Z"}])
            again = db.list_changes(since=since)["upserts"]
            assert again[0]["updated_at"] > listed[0]["updated_at"]

    def test_hard_deleted_replies_each_leave_a_tombstone(self, tmp_db_path):
        """Database.delete_note is marginalia.hard_delete: the replies the
        database would cascade to go with their own tombstones and FTS rows."""
        with Database(tmp_db_path) as db:
            self._conv(db)
            top = db.add_note(conversation_id="c", text="top")
            reply = db.add_note(conversation_id="c", text="reply", parent_note_id=top)
            assert db.delete_note(top) is True
            assert db.delete_note(top) is False
            uris = {t["uri"] for t in db.list_changes()["tombstones"]}
            assert uris == {f"llm-memex://marginalia/{top}", f"llm-memex://marginalia/{reply}"}
            assert db.conn.execute("SELECT COUNT(*) AS n FROM notes_fts").fetchone()["n"] == 0

    def test_migrate_backfills_the_note_cursor(self, tmp_path):
        db_dir = tmp_path / "db"
        _v8_db(db_dir, n=1)
        with Database(str(db_dir)) as db:
            nid = db.add_note(conversation_id="c0", text="n")
            db.conn.execute("UPDATE notes SET modified_at = NULL, "
                            "updated_at = '2026-02-03 04:05:06'")
            db.conn.commit()
            assert db.list_changes(since="2000-01-01T00:00:00Z")["upserts"][-1]["uri"] != \
                f"llm-memex://marginalia/{nid}"
        code, _, err = _cli("migrate", "--db", db_dir, "--no-backup")
        assert code == 0, err
        with Database(str(db_dir)) as db:
            row = db.conn.execute("SELECT modified_at FROM notes").fetchone()
            assert row["modified_at"] == "2026-02-03T04:05:06.000000Z"


def _base_v8_db(db_dir: Path) -> None:
    """A v8 database as the code before this branch left it: no ownership
    columns, no change cursor, no tombstones."""
    _v8_db(db_dir)
    with Database(str(db_dir)) as db:
        db.conn.execute("DROP INDEX idx_conversations_modified")
        for col in ("title_user", "metadata_user", "tags_removed", "modified_at"):
            db.conn.execute(f"ALTER TABLE conversations DROP COLUMN {col}")
        db.conn.execute("DROP TABLE tombstones")
        db.conn.commit()
        _without_note_columns(db)


class TestMigrateOrder:
    """llmA-7: ``migrate`` snapshots before anything opens the database
    writable (a writable open already adds columns, and upgrades an older
    database to v8), and ``--dry-run`` changes nothing at all."""

    def _shape(self, path: Path):
        with _raw(path) as raw:
            cols = {r[1] for r in raw.execute("PRAGMA table_info(conversations)")}
            tables = {r[0] for r in raw.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        return "modified_at" in cols, "tombstones" in tables

    def test_the_snapshot_is_the_database_as_it_was(self, tmp_path):
        db_dir = tmp_path / "db"
        _base_v8_db(db_dir)
        code, out, err = _cli("migrate", "--db", db_dir)
        assert code == 0, err
        (snap,) = (db_dir / "backups").glob("conversations-pre-v9-*.db")
        assert self._shape(snap) == (False, False)
        assert self._shape(db_dir / "conversations.db") == (True, True)
        assert "Migrated to v9" in out

    def test_dry_run_leaves_an_older_database_untouched(self, tmp_path):
        db_dir = tmp_path / "db"
        _base_v8_db(db_dir)
        db_file = db_dir / "conversations.db"
        before = db_file.read_bytes()
        code, out, _ = _cli("migrate", "--db", db_dir, "--dry-run")
        assert code == 0 and "Pending: v9." in out
        assert self._shape(db_file) == (False, False)
        assert db_file.read_bytes() == before

    def test_an_empty_file_is_not_a_database_to_migrate(self, tmp_path):
        db_dir = tmp_path / "db"
        db_dir.mkdir()
        (db_dir / "conversations.db").touch()
        code, out, _ = _cli("migrate", "--db", db_dir)
        assert code == 0 and "Nothing to migrate." in out


class TestOwnershipSchema:
    def test_old_db_gains_columns_on_writable_open_and_migrate_backfills(self, tmp_path):
        import re
        db_dir = tmp_path / "db"
        _base_v8_db(db_dir)
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("c0").title == "t0"
            assert not db.is_tombstoned("c0")
        with Database(str(db_dir)) as db:
            cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(conversations)")}
            assert {"title_user", "metadata_user", "tags_removed", "modified_at"} <= cols
            assert db.conn.execute("SELECT COUNT(*) AS n FROM conversations "
                                   "WHERE modified_at IS NULL").fetchone()["n"] == 3
        _cli("migrate", "--db", db_dir, "--no-backup")
        with Database(str(db_dir)) as db:
            vals = [r["modified_at"] for r in db.conn.execute(
                "SELECT modified_at FROM conversations")]
            assert all(re.match(C17, v) for v in vals)


@pytest.fixture
def chicago(monkeypatch):
    """Run in a UTC-6 local zone, so local and UTC clocks differ."""
    import time
    monkeypatch.setenv("TZ", "America/Chicago")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class TestUtc:
    """llm-A-B7, B14: every time llm-memex writes is UTC."""

    def _close_to_utc_now(self, value: str) -> bool:
        from datetime import datetime, timezone
        stored = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return abs((datetime.now(timezone.utc) - stored).total_seconds()) < 120

    def test_get_schema_names_when_utc_writes_began(self, tmp_path):
        """llmA-6: UTC writes start with the first writable open by this
        version, whatever the schema version; get_schema quotes that time
        rather than a schema version."""
        import re

        db_dir = tmp_path / "db"
        _base_v8_db(db_dir)
        with Database(str(db_dir)) as db:  # _base_v8_db opened it writable
            db.conn.execute("ALTER TABLE schema_version DROP COLUMN utc_since")
            db.conn.commit()
        with Database(str(db_dir), readonly=True) as db:
            assert "are local time: no version that writes UTC" in db.get_schema()
        with Database(str(db_dir)) as db:
            assert db.schema_version == 8
            (since,) = db.conn.execute("SELECT utc_since FROM schema_version").fetchone().values()
            assert re.match(C17, since)
            schema = db.get_schema()
            assert f"UTC if set at or after\n--   {since}" in schema
            assert "schema v9" not in schema
        with Database(str(db_dir)) as db:  # stamped once
            assert db.conn.execute("SELECT utc_since FROM schema_version"
                                   ).fetchone()["utc_since"] == since

    def test_flags_notes_and_provenance_are_utc(self, chicago, tmp_db_path):
        from datetime import datetime, timezone
        from llm_memex.models import Conversation

        db = Database(tmp_db_path)
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        db.save_conversation(Conversation(id="c1", title="t", created_at=t, updated_at=t))
        db.update_conversation("c1", starred=True, archived=True)
        note = db.add_note(conversation_id="c1", text="n")
        db.save_provenance("c1", source_type="x")
        db.save_enrichment("c1", "topic", "v", "user")
        row = db.conn.execute("SELECT * FROM conversations").fetchone()
        assert self._close_to_utc_now(row["starred_at"])
        assert self._close_to_utc_now(row["archived_at"])
        n = db.conn.execute("SELECT * FROM notes WHERE id=?", (note,)).fetchone()
        assert self._close_to_utc_now(n["created_at"])
        assert self._close_to_utc_now(db.get_provenance("c1")[0]["imported_at"])
        assert self._close_to_utc_now(db.get_enrichments("c1")[0]["created_at"])
        db.close()

    def test_aware_times_are_stored_in_utc(self, tmp_db_path):
        from datetime import datetime, timedelta, timezone
        from llm_memex.db import _fmt_dt

        plus2 = timezone(timedelta(hours=2))
        assert _fmt_dt(datetime(2026, 1, 1, 12, 0, tzinfo=plus2)) == "2026-01-01 10:00:00"
        assert _fmt_dt(datetime(2026, 1, 1, 12, 0)) == "2026-01-01 12:00:00"

    def test_arkiv_keeps_offsets_order_and_parents(self, tmp_path):
        from llm_memex.importers import arkiv

        bundle = tmp_path / "b"
        bundle.mkdir()
        recs = [
            {"content": "second", "timestamp": "2026-01-01T12:30:00+02:00",
             "metadata": {"conversation_id": "a", "message_id": "m2", "role": "assistant",
                          "parent_id": "m1"}},
            {"content": "first", "timestamp": "2026-01-01T10:00:00Z",
             "metadata": {"conversation_id": "a", "message_id": "m1", "role": "user",
                          "parent_id": None}},
            {"content": "branch", "timestamp": "2026-01-01T11:00:00Z",
             "metadata": {"conversation_id": "a", "message_id": "m3", "role": "assistant",
                          "parent_id": "m1"}},
        ]
        (bundle / "conversations.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs))
        conv = arkiv.import_path(str(bundle))[0]
        assert [m.id for m in conv.messages.values()] == ["m1", "m2", "m3"]  # 10:00, 10:30, 11:00 UTC
        assert conv.messages["m2"].parent_id == "m1" and conv.messages["m3"].parent_id == "m1"
        assert conv.created_at.isoformat() == "2026-01-01T10:00:00+00:00"
        assert conv.updated_at.isoformat() == "2026-01-01T11:00:00+00:00"
        assert len(conv.get_all_paths()) == 2  # the branch survives

    def test_missing_conversation_times_come_from_messages(self, tmp_path, chicago):
        from llm_memex.importers import openai

        export = [{
            "id": "o1", "title": "t",
            "mapping": {
                "root": {"id": "root", "parent": None, "children": ["u"], "message": None},
                "u": {"id": "u", "parent": "root", "children": [], "message": {
                    "id": "u", "author": {"role": "user"}, "create_time": 1767225600,
                    "content": {"content_type": "text", "parts": ["hi"]}}},
            },
        }]
        f = tmp_path / "conversations.json"
        f.write_text(json.dumps(export))
        a = openai.import_path(str(f))[0]
        b = openai.import_path(str(f))[0]
        assert a.created_at == b.created_at == a.updated_at
        assert a.created_at.isoformat() == "2026-01-01T00:00:00+00:00"


class TestCodexHome:
    def test_a_codex_home_reads_only_its_two_session_trees(self, tmp_path):
        from llm_memex.importers import codex

        home = tmp_path / ".codex"
        _codex_thread(home, "th-live")
        archived = _codex_thread(home, "th-arch")
        (home / "archived_sessions").mkdir()
        archived.rename(home / "archived_sessions" / archived.name)
        stray = _codex_thread(tmp_path / "elsewhere", "th-stray")
        (home / "log").mkdir()
        stray.rename(home / "log" / stray.name)  # a rollout outside the trees
        assert codex.detect(str(home))
        ids = sorted(c.id for c in codex.import_path(str(home)))
        assert ids == ["th-arch", "th-live"]


class TestRefusalMessage:
    def test_an_importer_without_lossy_copy_gets_a_plain_message(self, tmp_db_path):
        import types
        from datetime import datetime, timezone
        from llm_memex.ingest import ImportRefused, refuse_lossy_overwrite
        from llm_memex.models import Conversation

        db = Database(tmp_db_path)
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        conv = Conversation(id="c1", created_at=t, updated_at=t)
        db.save_conversation(conv)
        mod = types.SimpleNamespace(__name__="pkg.thin", REPLACES_EXISTING=False)
        with pytest.raises(ImportRefused) as exc:
            refuse_lossy_overwrite([conv], db, mod)
        msg = str(exc.value)
        assert "The thin format is a lossy copy, so" in msg
        assert "no branches" not in msg
        db.close()


def _allowlist_publication() -> bool:
    """True once the exporters build published databases from an allowlist
    (track llm-B's exporters/_snapshot.py, PUBLICATION_SCHEMA)."""
    from llm_memex.exporters import _snapshot
    return hasattr(_snapshot, "PUBLICATION_SCHEMA")


class TestAuthoredStateInPublications:
    """Three things this branch stores are not for publication: a tombstone
    names a conversation or note the user hard-deleted,
    ``conversations.tags_removed`` names importer tags the user removed, and
    ``provenance.source_fingerprint`` is derived from host paths. The
    publication pipeline here (exporters/_snapshot.py, track llm-B's file)
    copies the database and drops what it knows, so a published bundle
    carries them (review llmA-2).

    Merge gate: this branch reaches the live tree only together with, or
    after, llm-B's allowlist projection. Until then each case is a strict
    xfail; once the allowlist is present the cases run and must pass, so a
    merge that still leaks fails here."""

    @pytest.mark.xfail(condition=not _allowlist_publication(), strict=True,
                       reason="needs llm-B's allowlist publication (merge gate)")
    @pytest.mark.parametrize("fmt", ["html", "longecho"])
    @pytest.mark.parametrize("leak", ["tombstone", "removed_tag", "fingerprint"])
    def test_private_authored_state_does_not_travel(self, tmp_path, fmt, leak):
        kit = pytest.importorskip("arkiv.kit.testing")
        from datetime import datetime, timezone
        from llm_memex.models import Conversation, Message, text_block

        private, kept = kit.new_sentinel(), kit.new_sentinel()
        db_dir = tmp_path / "db"
        db = Database(str(db_dir))
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        ids = [kept, private] if leak == "tombstone" else [kept]
        for cid in ids:
            conv = Conversation(id=cid, title="t", created_at=t, updated_at=t,
                                tags=[private] if leak == "removed_tag" else [])
            conv.add_message(Message(id="m1", role="user", content=[text_block("hi")]))
            db.save_conversation(conv)
        if leak == "tombstone":
            db.delete_conversation(private)
            assert db.is_tombstoned(private)
        elif leak == "removed_tag":
            db.update_conversation(kept, remove_tags=[private])
            assert private not in db.load_conversation(kept).tags
        else:
            db.save_provenance(kept, source_type="claude_code_full",
                               source_fingerprint=private)
        db.close()

        out = tmp_path / "out"
        extra = ["--owner", "Test"] if fmt == "longecho" else []
        code, _, err = _cli("export", out, "--format", fmt, "--db", db_dir, *extra)
        assert code == 0, err
        kit.assert_sentinels_present(out, [kept])  # the scan sees the bundle
        kit.assert_no_sentinels(out, [private])


def _without_note_columns(db):
    """Drop the additive notes columns on an open writable connection: the
    state of a connection that predates them (every writable open adds them)."""
    db.conn.execute("DROP INDEX IF EXISTS idx_notes_modified")
    for col in ("modified_at", "archived_at"):
        db.conn.execute(f"ALTER TABLE notes DROP COLUMN {col}")
    db.conn.commit()
