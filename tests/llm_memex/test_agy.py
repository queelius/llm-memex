"""Synthetic tests for the native Antigravity CLI (agy) importer."""
from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pytest

from llm_memex.cli import _auto_import, _discover_importers, _save_convs
from llm_memex.db import Database
from llm_memex.importers import agy
from llm_memex.importers.anthropic import detect as anthropic_detect
from llm_memex.importers.arkiv import detect as arkiv_detect
from llm_memex.importers.claude_code import detect as claude_code_detect
from llm_memex.importers.claude_code_full import detect as claude_code_full_detect
from llm_memex.importers.claude_code_history import detect as claude_code_history_detect
from llm_memex.importers.codex import detect as codex_detect
from llm_memex.importers.codex_full import detect as codex_full_detect
from llm_memex.importers.copilot_chat import detect as copilot_chat_detect
from llm_memex.importers.gemini import detect as gemini_detect
from llm_memex.importers.openai import detect as openai_detect


def _write_jsonl(path: Path, records: Iterable[Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        rec if isinstance(rec, str) else json.dumps(rec)
        for rec in records
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _agy_step(
    step_index: int,
    *,
    source: str = "USER_EXPLICIT",
    rec_type: str = "USER_INPUT",
    status: str = "DONE",
    created_at: str = "2026-11-25T13:44:55Z",
    **extra: Any,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "step_index": step_index,
        "source": source,
        "type": rec_type,
        "status": status,
        "created_at": created_at,
    }
    rec.update(extra)
    return rec


def _make_agy_tree(
    root: Path,
    conv_id: str,
    full_records: Optional[List[Any]] = None,
    truncated_records: Optional[List[Any]] = None,
) -> Path:
    logs_dir = root / "brain" / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if full_records is not None:
        _write_jsonl(logs_dir / "transcript_full.jsonl", full_records)
    if truncated_records is not None:
        _write_jsonl(logs_dir / "transcript.jsonl", truncated_records)
    return logs_dir


def _make_summaries_db(root: Path, rows: List[Dict[str, Any]]) -> Path:
    db_file = root / "conversation_summaries.db"
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE conversation_summaries ("
            "conversation_id TEXT PRIMARY KEY, "
            "title TEXT, "
            "parent_conversation_id TEXT, "
            "agent_name TEXT, "
            "nesting_depth INTEGER, "
            "project_id TEXT, "
            "workspace_uris TEXT, "
            "step_count INTEGER"
            ")"
        )
        for row in rows:
            conn.execute(
                "INSERT INTO conversation_summaries ("
                "conversation_id, title, parent_conversation_id, agent_name, "
                "nesting_depth, project_id, workspace_uris, step_count"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row.get("conversation_id"),
                    row.get("title"),
                    row.get("parent_conversation_id"),
                    row.get("agent_name"),
                    row.get("nesting_depth"),
                    row.get("project_id"),
                    row.get("workspace_uris"),
                    row.get("step_count"),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return db_file


def _sample_full_records() -> List[Dict[str, Any]]:
    return [
        _agy_step(
            0,
            source="USER_EXPLICIT",
            rec_type="USER_INPUT",
            created_at="2026-11-25T13:44:55Z",
            content="Inspect the build failure",
            media=[{"mime_type": "image/png", "uri": "file:///synthetic/shot.png", "caption": "err"}],
            custom_flag="user-extra",
        ),
        _agy_step(
            1,
            source="MODEL",
            rec_type="PLANNER_RESPONSE",
            created_at="2026-11-25T13:44:57Z",
            model="gemini-3-pro",
            thinking="Checking test output first.",
            content="Running diagnostics.",
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"path": "/workspace/app.py", "range": [1, 40]},
                    "call_meta": {"priority": 1},
                }
            ],
            token_counts={"input_tokens": 120, "output_tokens": 45},
            unknown_nested={"alpha": [1, 2, 3]},
        ),
        _agy_step(
            2,
            source="SYSTEM",
            rec_type="GENERIC",
            created_at="2026-11-25T13:44:58Z",
            content="Tool output: AssertionError at line 12",
        ),
        _agy_step(
            3,
            source="SYSTEM",
            rec_type="CHECKPOINT",
            created_at="2026-11-25T13:44:59Z",
            checkpoint_id="cp-1",
        ),
        _agy_step(
            4,
            source="SYSTEM",
            rec_type="SYSTEM_MESSAGE",
            created_at="2026-11-25T13:45:00Z",
            content="Context compacted",
        ),
        _agy_step(
            5,
            source="SYSTEM",
            rec_type="ERROR_MESSAGE",
            created_at="2026-11-25T13:45:01Z",
            status="ERROR",
            content="Transient timeout",
        ),
        _agy_step(
            6,
            source="SYSTEM",
            rec_type="EPHEMERAL_MESSAGE",
            created_at="2026-11-25T13:45:02Z",
            content="Reminder: stay concise",
        ),
    ]


class TestAgyDetect:
    def test_detects_all_entry_levels(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = _make_agy_tree(root, "uuid-1111", full_records=_sample_full_records())
        assert agy.detect(str(root)) is True
        assert agy.detect(str(root / "brain")) is True
        assert agy.detect(str(root / "brain" / "uuid-1111")) is True
        assert agy.detect(str(root / "brain" / "uuid-1111" / ".system_generated")) is True
        assert agy.detect(str(logs)) is True
        assert agy.detect(str(logs / "transcript_full.jsonl")) is True

    def test_detects_truncated_only(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = _make_agy_tree(
            root,
            "uuid-2222",
            truncated_records=[
                _agy_step(0, content="short", truncated_fields=["content"]),
            ],
        )
        assert agy.detect(str(root)) is True
        assert agy.detect(str(logs / "transcript.jsonl")) is True

    def test_rejects_non_agy_files_and_empty_dir(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert agy.detect(str(empty)) is False

        cc = _write_jsonl(
            tmp_path / "cc.jsonl",
            [{"type": "user", "sessionId": "s1", "message": {"role": "user", "content": "hi"}}],
        )
        cx = _write_jsonl(
            tmp_path / "cx.jsonl",
            [{"timestamp": "2026-07-01T10:00:00Z", "type": "session_meta", "payload": {"id": "t1"}}],
        )
        other = _write_jsonl(tmp_path / "other.jsonl", [{"hello": "world"}])
        assert agy.detect(str(cc)) is False
        assert agy.detect(str(cx)) is False
        assert agy.detect(str(other)) is False

    def test_other_detectors_do_not_claim_agy(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = _make_agy_tree(root, "uuid-3333", full_records=_sample_full_records())
        full_file = logs / "transcript_full.jsonl"
        for target in (root, root / "brain", full_file):
            for det in (
                openai_detect,
                anthropic_detect,
                gemini_detect,
                claude_code_detect,
                claude_code_full_detect,
                codex_detect,
                codex_full_detect,
                copilot_chat_detect,
                claude_code_history_detect,
                arkiv_detect,
            ):
                assert det(str(target)) is False, f"{det} falsely claimed {target}"

    def test_discovered_as_builtin_importer_with_revision(self):
        importers = _discover_importers()
        assert "agy" in importers
        assert importers["agy"]["description"]
        assert isinstance(agy.IMPORTER_REVISION, int) and agy.IMPORTER_REVISION >= 1


class TestAgyImportCore:
    def test_preserves_all_types_blocks_timestamps_and_unknown_fields(self, tmp_path):
        root = tmp_path / "agy_root"
        _make_agy_tree(root, "uuid-full", full_records=_sample_full_records())

        convs = agy.import_path(str(root))
        assert len(convs) == 1
        conv = convs[0]

        assert conv.id == "uuid-full"
        assert conv.source == "agy"
        assert conv.title == "Inspect the build failure"
        assert conv.model == "gemini-3-pro"
        assert conv.tags == ["agy"]
        assert conv.message_count == 7
        assert conv.metadata["importer_mode"] == "full"
        assert conv.metadata["transcript_variant"] == "full"

        prov = conv.metadata["_provenance"]
        assert prov["source_type"] == "agy"
        assert prov["source_id"] == "uuid-full"
        assert prov["source_format"] == agy.LAYOUT_FULL
        assert prov["source_hash"].startswith("sha256:")
        assert prov["keep_missing_messages"] is True
        assert prov["copy_assets"] is False

        path = conv.get_all_paths()[0]
        assert len(path) == 7
        assert [m.role for m in path] == [
            "user", "assistant", "system", "system", "system", "system", "system"
        ]

        # Step 0: user text + media reference (not fetched) + unknown field
        m0 = path[0]
        assert m0.id == "uuid-full:s0"
        assert m0.content[0] == {"type": "text", "text": "Inspect the build failure"}
        assert m0.content[1]["type"] == "media"
        assert m0.content[1]["media_type"] == "image/png"
        assert m0.content[1]["url"] == "file:///synthetic/shot.png"
        assert m0.content[1]["caption"] == "err"
        assert m0.metadata["agy_source"] == "USER_EXPLICIT"
        assert m0.metadata["agy_type"] == "USER_INPUT"
        assert m0.metadata["status"] == "DONE"
        assert m0.metadata["created_at_raw"] == "2026-11-25T13:44:55Z"
        assert m0.metadata["extra"] == {"custom_flag": "user-extra"}

        # Step 1: thinking + text + tool_calls with nested args + token_counts + unknown
        m1 = path[1]
        assert m1.model == "gemini-3-pro"
        assert [b["type"] for b in m1.content] == ["thinking", "text", "tool_use"]
        assert m1.content[0]["text"] == "Checking test output first."
        assert m1.content[1]["text"] == "Running diagnostics."
        assert m1.content[2]["name"] == "read_file"
        assert m1.content[2]["input"] == {"path": "/workspace/app.py", "range": [1, 40]}
        assert m1.content[2]["call_meta"] == {"priority": 1}
        assert m1.metadata["token_counts"] == {"input_tokens": 120, "output_tokens": 45}
        assert m1.metadata["extra"] == {"unknown_nested": {"alpha": [1, 2, 3]}}

        # Step 3: CHECKPOINT with no content still preserved with metadata & extra
        m3 = path[3]
        assert m3.content == []
        assert m3.metadata["agy_type"] == "CHECKPOINT"
        assert m3.metadata["extra"] == {"checkpoint_id": "cp-1"}

    def test_repeated_and_out_of_order_step_index_preserves_order_and_unique_ids(self, tmp_path):
        root = tmp_path / "agy_root"
        records = [
            _agy_step(5, created_at="2026-11-25T13:45:05Z", content="first line (step 5)"),
            _agy_step(2, created_at="2026-11-25T13:45:02Z", content="second line (step 2)"),
            _agy_step(5, created_at="2026-11-25T13:45:06Z", content="third line (step 5 repeat)"),
            _agy_step(2, created_at="2026-11-25T13:45:01Z", content="fourth line (step 2 repeat)"),
            _agy_step(5, created_at="2026-11-25T13:45:07Z", content="fifth line (step 5 third)"),
        ]
        _make_agy_tree(root, "uuid-order", full_records=records)

        conv = agy.import_path(str(root))[0]
        path = conv.get_all_paths()[0]
        assert len(path) == 5
        assert [m.id for m in path] == [
            "uuid-order:s5",
            "uuid-order:s2",
            "uuid-order:s5~2",
            "uuid-order:s2~2",
            "uuid-order:s5~3",
        ]
        assert [m.get_text() for m in path] == [
            "first line (step 5)",
            "second line (step 2)",
            "third line (step 5 repeat)",
            "fourth line (step 2 repeat)",
            "fifth line (step 5 third)",
        ]
        assert [m.metadata["line_index"] for m in path] == [1, 2, 3, 4, 5]
        assert [m.metadata["step_index"] for m in path] == [5, 2, 5, 2, 5]
        assert conv.created_at <= conv.updated_at

    def test_prefers_full_and_never_imports_both(self, tmp_path):
        root = tmp_path / "agy_root"
        full = [_agy_step(0, content="full untruncated body")]
        trunc = [_agy_step(0, content="full...", truncated_fields=["content"])]
        logs = _make_agy_tree(root, "uuid-both", full_records=full, truncated_records=trunc)

        for entry in (root, root / "brain", root / "brain" / "uuid-both", logs):
            convs = agy.import_path(str(entry))
            assert len(convs) == 1
            assert convs[0].id == "uuid-both"
            assert convs[0].messages["uuid-both:s0"].get_text() == "full untruncated body"
            assert convs[0].metadata["_provenance"]["source_format"] == agy.LAYOUT_FULL

    def test_falls_back_to_truncated_when_full_missing_or_empty(self, tmp_path):
        root = tmp_path / "agy_root"
        trunc = [_agy_step(0, content="trunc...", truncated_fields=["content"])]
        logs = _make_agy_tree(root, "uuid-fallback", full_records=[], truncated_records=trunc)
        # Make transcript_full.jsonl genuinely 0 bytes
        (logs / "transcript_full.jsonl").write_text("", encoding="utf-8")

        convs = agy.import_path(str(root))
        assert len(convs) == 1
        conv = convs[0]
        assert conv.metadata["transcript_variant"] == "truncated"
        assert conv.metadata["_provenance"]["source_format"] == agy.LAYOUT_TRUNCATED
        msg = conv.messages["uuid-fallback:s0"]
        assert msg.metadata["truncated_fields"] == ["content"]
        assert msg.metadata["is_truncated"] is True


class TestAgySummariesAndParents:
    def test_reads_summaries_db_and_orders_parents_first(self, tmp_path):
        root = tmp_path / "agy_root"
        # Child UUID sorts alphabetically BEFORE parent UUID.
        _make_agy_tree(root, "aaaa-child", full_records=[_agy_step(0, content="child task")])
        _make_agy_tree(root, "zzzz-parent", full_records=[_agy_step(0, content="parent task")])
        _make_agy_tree(root, "mmmm-orphan", full_records=[_agy_step(0, content="orphan task")])
        _make_summaries_db(
            root,
            [
                {
                    "conversation_id": "zzzz-parent",
                    "title": "Root Investigation",
                    "parent_conversation_id": None,
                    "agent_name": "coordinator",
                    "nesting_depth": 0,
                    "project_id": "proj-1",
                    "workspace_uris": json.dumps(["file:///work/my%20repo"]),
                    "step_count": 12,
                },
                {
                    "conversation_id": "aaaa-child",
                    "title": "Subagent Audit",
                    "parent_conversation_id": "zzzz-parent",
                    "agent_name": "auditor",
                    "nesting_depth": 1,
                    "project_id": "proj-1",
                    "workspace_uris": json.dumps(["file:///work/my%20repo"]),
                    "step_count": 4,
                },
                {
                    "conversation_id": "mmmm-orphan",
                    "title": "Orphan Subagent",
                    "parent_conversation_id": "deleted-parent-uuid",
                    "agent_name": "helper",
                    "nesting_depth": 2,
                    "project_id": "proj-2",
                    "workspace_uris": None,
                    "step_count": 2,
                },
            ],
        )

        convs = agy.import_path(str(root))
        ids = [c.id for c in convs]
        assert ids.index("zzzz-parent") < ids.index("aaaa-child")

        by_id = {c.id: c for c in convs}
        parent = by_id["zzzz-parent"]
        child = by_id["aaaa-child"]
        orphan = by_id["mmmm-orphan"]

        assert parent.title == "Root Investigation"
        assert parent.parent_conversation_id is None
        assert parent.metadata["agent_name"] == "coordinator"
        assert parent.metadata["nesting_depth"] == 0
        assert parent.metadata["project_id"] == "proj-1"
        assert parent.metadata["workspace_uris"] == ["file:///work/my%20repo"]
        assert parent.metadata["cwd"] == "/work/my repo"
        assert parent.metadata["summary_step_count"] == 12
        assert "agy-subagent" not in parent.tags

        assert child.title == "Subagent Audit"
        assert child.parent_conversation_id == "zzzz-parent"
        assert child.metadata["parent_conversation_id"] == "zzzz-parent"
        assert "agy-subagent" in child.tags

        # Missing parent: FK column stays None (FK-safe), metadata preserves parent ID.
        assert orphan.parent_conversation_id is None
        assert orphan.metadata["parent_conversation_id"] == "deleted-parent-uuid"
        assert "agy-subagent" in orphan.tags

    def test_parent_cycle_is_broken_safely(self, tmp_path):
        root = tmp_path / "agy_root"
        _make_agy_tree(root, "cyc-a", full_records=[_agy_step(0, content="a")])
        _make_agy_tree(root, "cyc-b", full_records=[_agy_step(0, content="b")])
        _make_summaries_db(
            root,
            [
                {"conversation_id": "cyc-a", "parent_conversation_id": "cyc-b"},
                {"conversation_id": "cyc-b", "parent_conversation_id": "cyc-a"},
            ],
        )

        convs = agy.import_path(str(root))
        assert len(convs) == 2
        # Both preserve metadata, and saving in returned order satisfies FKs.
        db_dir = tmp_path / "db"
        with Database(str(db_dir)) as db:
            for c in convs:
                c.metadata.pop("_provenance", None)
                db.save_conversation(c)
            assert db.load_conversation("cyc-a").metadata["parent_conversation_id"] == "cyc-b"
            assert db.load_conversation("cyc-b").metadata["parent_conversation_id"] == "cyc-a"

    def test_corrupt_summaries_db_is_tolerated(self, tmp_path):
        root = tmp_path / "agy_root"
        _make_agy_tree(root, "uuid-ok", full_records=[_agy_step(0, content="still works")])
        (root / "conversation_summaries.db").write_bytes(b"not a valid sqlite file")

        convs = agy.import_path(str(root))
        assert len(convs) == 1
        assert convs[0].id == "uuid-ok"
        assert convs[0].title == "still works"


class TestAgyResilienceAndPrivacy:
    def test_damaged_and_partial_transcript_lines_are_handled_safely(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = root / "brain" / "uuid-damaged" / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        good_1 = json.dumps(_agy_step(0, content="first valid")).encode("utf-8")
        good_2 = json.dumps(_agy_step(1, content="second valid")).encode("utf-8")
        raw = (
            good_1 + b"\n"
            + b"{broken json middle line\n"
            + b"\xff\xfe invalid utf8 line\n"
            + b"[1, 2, 3]\n"
            + b"\x00\x00\x00\n"
            + good_2 + b"\n"
            + b'{"step_index": 2, "type": "USER_INPUT", "content": "torn last'
        )
        (logs / "transcript_full.jsonl").write_bytes(raw)

        convs = agy.import_path(str(root))
        assert len(convs) == 1
        conv = convs[0]
        assert conv.message_count == 2
        assert [m.get_text() for m in conv.get_all_paths()[0]] == ["first valid", "second valid"]
        assert conv.metadata["skipped_lines"] == 4

    def test_logs_only_counts_never_payloads(self, tmp_path, caplog):
        secret_text = "TOP_SECRET_PAYLOAD_999111"
        secret_arg = "SECRET_TOOL_ARG_888222"
        root = tmp_path / "agy_root"
        _make_agy_tree(
            root,
            "uuid-log",
            full_records=[
                _agy_step(
                    0,
                    content=secret_text,
                    tool_calls=[{"name": "run", "args": {"token": secret_arg}}],
                )
            ],
        )

        with caplog.at_level(logging.DEBUG, logger="llm_memex.importers.agy"):
            convs = agy.import_path(str(root))
        assert len(convs) == 1
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert secret_text not in logged
        assert secret_arg not in logged
        assert "1 conversation(s)" in logged

    def test_does_not_fetch_or_copy_media_attachments(self, tmp_path):
        root = tmp_path / "agy_root"
        local_secret = tmp_path / "external_secret.png"
        local_secret.write_bytes(b"\x89PNG\r\n\x1a\nFAKE")

        _make_agy_tree(
            root,
            "uuid-media",
            full_records=[
                _agy_step(
                    0,
                    content="see attachments",
                    media=[
                        {"mime_type": "image/png", "uri": str(local_secret)},
                        {"mime_type": "image/jpeg", "uri": "http://127.0.0.1:1/unreachable.jpg"},
                    ],
                )
            ],
        )

        db_dir = tmp_path / "db"
        args = types.SimpleNamespace(
            db=str(db_dir), merge=False, force=False, no_copy_assets=False
        )
        convs = _auto_import(str(root))
        with Database(str(db_dir)) as db:
            _save_convs(convs, root, args, db)
            loaded = db.load_conversation("uuid-media")

        assert not (db_dir / "assets").exists()
        media_blocks = [b for b in loaded.messages["uuid-media:s0"].content if b["type"] == "media"]
        assert [b["url"] for b in media_blocks] == [
            str(local_secret),
            "http://127.0.0.1:1/unreachable.jpg",
        ]


class TestAgyCLIEndToEndAndRefresh:
    def _cli_import(self, target: Path, db_dir: Path, *extra: str):
        return subprocess.run(
            [sys.executable, "-m", "llm_memex", "import", str(target), "--db", str(db_dir), *extra],
            capture_output=True,
            text=True,
        )

    def test_idempotence_and_same_size_edit_detection_via_source_hash(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = _make_agy_tree(
            root,
            "uuid-edit",
            full_records=[
                _agy_step(0, created_at="2026-11-25T13:44:55Z", content="AAAA"),
                _agy_step(1, source="MODEL", rec_type="PLANNER_RESPONSE",
                          created_at="2026-11-25T13:44:56Z", content="1111"),
            ],
        )
        db_dir = tmp_path / "db"

        r1 = self._cli_import(root, db_dir)
        assert r1.returncode == 0, r1.stderr
        assert "Imported 1 conversation(s)" in r1.stdout

        # Second identical run is strictly unchanged.
        r2 = self._cli_import(root, db_dir)
        assert r2.returncode == 0, r2.stderr
        assert "Imported 0 conversation(s)" in r2.stdout
        assert "1 unchanged" in r2.stdout

        # Same-size, same-timestamp, same-message-count in-place edit MUST be detected.
        _write_jsonl(
            logs / "transcript_full.jsonl",
            [
                _agy_step(0, created_at="2026-11-25T13:44:55Z", content="BBBB"),
                _agy_step(1, source="MODEL", rec_type="PLANNER_RESPONSE",
                          created_at="2026-11-25T13:44:56Z", content="1111"),
            ],
        )
        r3 = self._cli_import(root, db_dir)
        assert r3.returncode == 0, r3.stderr
        assert "Imported 1 conversation(s)" in r3.stdout
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("uuid-edit")
            prov = db.get_provenance("uuid-edit")[0]
        assert conv.messages["uuid-edit:s0"].get_text() == "BBBB"
        assert prov["source_hash"].startswith("sha256:")
        assert prov["importer_version"] == f"agy@{agy.IMPORTER_REVISION}"

    def test_shorter_snapshot_and_truncated_downgrade_never_lose_data(self, tmp_path):
        root = tmp_path / "agy_root"
        full_records = [
            _agy_step(0, created_at="2026-11-25T13:44:55Z", content="turn zero full"),
            _agy_step(1, source="MODEL", rec_type="PLANNER_RESPONSE",
                      created_at="2026-11-25T13:44:56Z", content="turn one full"),
            _agy_step(2, created_at="2026-11-25T13:44:57Z", content="turn two full"),
            _agy_step(3, source="MODEL", rec_type="PLANNER_RESPONSE",
                      created_at="2026-11-25T13:44:58Z", content="turn three full"),
        ]
        logs = _make_agy_tree(root, "uuid-keep", full_records=full_records)
        db_dir = tmp_path / "db"

        assert self._cli_import(root, db_dir).returncode == 0
        with Database(str(db_dir)) as db:
            orig_prov = db.get_provenance("uuid-keep")[0]

        # Re-import a shorter 2-message snapshot from another folder.
        shorter_root = tmp_path / "shorter_root"
        _make_agy_tree(shorter_root, "uuid-keep", full_records=full_records[:2])
        r_short = self._cli_import(shorter_root, db_dir)
        assert r_short.returncode == 0, r_short.stderr
        assert "1 unchanged" in r_short.stdout
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("uuid-keep")
            prov = db.get_provenance("uuid-keep")[0]
        assert conv.message_count == 4
        assert [m.get_text() for m in conv.get_all_paths()[0]] == [
            "turn zero full", "turn one full", "turn two full", "turn three full"
        ]
        assert prov["source_hash"] == orig_prov["source_hash"]
        assert prov["source_format"] == agy.LAYOUT_FULL

        # Re-import a truncated transcript.jsonl sibling directly: must NOT downgrade!
        trunc_file = _write_jsonl(
            logs / "transcript.jsonl",
            [
                _agy_step(0, created_at="2026-11-25T13:44:55Z", content="turn...", truncated_fields=["content"]),
                _agy_step(1, source="MODEL", rec_type="PLANNER_RESPONSE",
                          created_at="2026-11-25T13:44:56Z", content="turn...", truncated_fields=["content"]),
                _agy_step(2, created_at="2026-11-25T13:44:57Z", content="turn...", truncated_fields=["content"]),
                _agy_step(3, source="MODEL", rec_type="PLANNER_RESPONSE",
                          created_at="2026-11-25T13:44:58Z", content="turn...", truncated_fields=["content"]),
            ],
        )
        r_trunc = self._cli_import(trunc_file, db_dir)
        assert r_trunc.returncode == 0, r_trunc.stderr
        assert "1 unchanged" in r_trunc.stdout
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("uuid-keep")
            prov = db.get_provenance("uuid-keep")[0]
        assert conv.messages["uuid-keep:s0"].get_text() == "turn zero full"
        assert "truncated_fields" not in conv.messages["uuid-keep:s0"].metadata
        assert prov["source_format"] == agy.LAYOUT_FULL

    def test_truncated_to_full_upgrade_replaces_truncated_content(self, tmp_path):
        root = tmp_path / "agy_root"
        logs = _make_agy_tree(
            root,
            "uuid-upg",
            truncated_records=[
                _agy_step(0, created_at="2026-11-25T13:44:55Z", content="short...", truncated_fields=["content"]),
            ],
        )
        db_dir = tmp_path / "db"
        assert self._cli_import(root, db_dir).returncode == 0
        with Database(str(db_dir)) as db:
            assert db.get_provenance("uuid-upg")[0]["source_format"] == agy.LAYOUT_TRUNCATED

        # Now transcript_full.jsonl appears with the full content and same timestamp/count.
        _write_jsonl(
            logs / "transcript_full.jsonl",
            [
                _agy_step(0, created_at="2026-11-25T13:44:55Z", content="complete untruncated message"),
            ],
        )
        r_full = self._cli_import(root, db_dir)
        assert r_full.returncode == 0, r_full.stderr
        assert "Imported 1 conversation(s)" in r_full.stdout
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("uuid-upg")
            prov = db.get_provenance("uuid-upg")[0]
        assert conv.messages["uuid-upg:s0"].get_text() == "complete untruncated message"
        assert "is_truncated" not in conv.messages["uuid-upg:s0"].metadata
        assert prov["source_format"] == agy.LAYOUT_FULL

    def test_incremental_single_file_child_links_to_existing_parent_in_db(self, tmp_path):
        root = tmp_path / "agy_root"
        p_logs = _make_agy_tree(root, "parent-u", full_records=[_agy_step(0, content="parent")])
        c_logs = _make_agy_tree(root, "child-u", full_records=[_agy_step(0, content="child")])
        _make_summaries_db(
            root,
            [
                {"conversation_id": "parent-u", "title": "Parent"},
                {"conversation_id": "child-u", "title": "Child", "parent_conversation_id": "parent-u"},
            ],
        )
        db_dir = tmp_path / "db"
        assert self._cli_import(p_logs / "transcript_full.jsonl", db_dir).returncode == 0
        assert self._cli_import(c_logs / "transcript_full.jsonl", db_dir).returncode == 0
        with Database(str(db_dir)) as db:
            child = db.load_conversation("child-u")
        assert child.parent_conversation_id == "parent-u"
        assert child.metadata["parent_conversation_id"] == "parent-u"
