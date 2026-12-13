"""Focused tests for import refresh fidelity, source_hash, and full-importer fixes."""
from __future__ import annotations

import json
import types
from datetime import datetime, timezone
from pathlib import Path

from llm_memex.cli import _save_convs
from llm_memex.db import Database
from llm_memex.importers import claude_code, claude_code_full, codex, codex_full
from llm_memex.models import Conversation, Message, text_block


def _write_jsonl(path: Path, records) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


class TestSourceHashAndOrdering:
    def test_conversation_unchanged_checks_source_hash_when_provided(self, tmp_db_path):
        ts = datetime(2026, 11, 25, 13, 44, 55, tzinfo=timezone.utc)
        with Database(tmp_db_path) as db:
            conv = Conversation(id="c1", title="T", created_at=ts, updated_at=ts, source="agy")
            conv.add_message(Message(id="m1", role="user", content=[text_block("hi")], created_at=ts))
            db.save_conversation(conv)
            db.save_provenance(
                "c1",
                source_type="agy",
                source_hash="sha256:aaa",
                importer_version="agy@1",
            )

            assert db.conversation_unchanged(
                "c1", ts, 1, source_type="agy", importer_version="agy@1", source_hash="sha256:aaa"
            ) is True
            assert db.conversation_unchanged(
                "c1", ts, 1, source_type="agy", importer_version="agy@1", source_hash="sha256:bbb"
            ) is False
            # Without source_hash, legacy callers still pass when revision matches.
            assert db.conversation_unchanged(
                "c1", ts, 1, source_type="agy", importer_version="agy@1"
            ) is True

    def test_conversation_unchanged_treats_null_stored_hash_as_stale_when_hash_given(self, tmp_db_path):
        ts = datetime(2026, 11, 25, 13, 44, 55, tzinfo=timezone.utc)
        with Database(tmp_db_path) as db:
            conv = Conversation(id="c1", title="T", created_at=ts, updated_at=ts, source="agy")
            conv.add_message(Message(id="m1", role="user", content=[text_block("hi")], created_at=ts))
            db.save_conversation(conv)
            db.save_provenance("c1", source_type="agy", source_hash=None, importer_version="agy@1")

            assert db.conversation_unchanged(
                "c1", ts, 1, source_type="agy", importer_version="agy@1", source_hash="sha256:aaa"
            ) is False

    def test_load_conversation_preserves_insertion_order_for_equal_timestamps(self, tmp_db_path):
        ts = datetime(2026, 11, 25, 13, 44, 55, tzinfo=timezone.utc)
        with Database(tmp_db_path) as db:
            conv = Conversation(id="c-tie", title="T", created_at=ts, updated_at=ts)
            prev = None
            for i in range(5):
                mid = f"m-{4 - i}"  # deliberately reverse-sorted IDs
                conv.add_message(
                    Message(id=mid, role="user", content=[text_block(str(i))], parent_id=prev, created_at=ts)
                )
                prev = mid
            db.save_conversation(conv)
            loaded = db.load_conversation("c-tie")
            assert list(loaded.messages.keys()) == ["m-4", "m-3", "m-2", "m-1", "m-0"]

    def test_save_conversation_skips_fts_delete_for_new_and_cleans_on_refresh(self, tmp_db_path):
        ts = datetime(2026, 11, 25, 13, 44, 55, tzinfo=timezone.utc)
        with Database(tmp_db_path) as db:
            traced: list[str] = []
            db.conn.set_trace_callback(traced.append)
            try:
                conv = Conversation(id="c-fts", title="T", created_at=ts, updated_at=ts)
                conv.add_message(
                    Message(id="m1", role="user", content=[text_block("alpha_unique_token")], created_at=ts)
                )
                db.save_conversation(conv)
                assert not any("DELETE FROM messages_fts" in sql for sql in traced)

                traced.clear()
                refreshed = Conversation(id="c-fts", title="T", created_at=ts, updated_at=ts)
                refreshed.add_message(
                    Message(id="m1", role="user", content=[text_block("beta_unique_token")], created_at=ts)
                )
                db.save_conversation(refreshed)
                assert any("DELETE FROM messages_fts" in sql for sql in traced)
            finally:
                db.conn.set_trace_callback(None)

            assert db.query_conversations(query="alpha_unique_token")["items"] == []
            assert [r["id"] for r in db.query_conversations(query="beta_unique_token")["items"]] == ["c-fts"]


class TestClaudeCodeFullFidelity:
    def _event(self, event_type, **kw):
        base = {
            "type": event_type,
            "uuid": kw.pop("uuid", "u1"),
            "parentUuid": kw.pop("parent_uuid", None),
            "sessionId": kw.pop("session_id", "sess-fid"),
            "slug": kw.pop("slug", "fidelity-test"),
            "timestamp": kw.pop("timestamp", "2026-11-25T10:00:00Z"),
            "userType": kw.pop("user_type", "external"),
            "isSidechain": kw.pop("is_sidechain", False),
        }
        base.update(kw)
        return base

    def test_preserves_multimodal_user_list_and_unknown_blocks_and_metadata(self, tmp_path):
        events = [
            self._event(
                "user",
                uuid="u1",
                message={
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look at this screenshot and PDF"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgo=",
                            },
                        },
                        {
                            "type": "document",
                            "title": "spec.pdf",
                            "source": {
                                "type": "url",
                                "media_type": "application/pdf",
                                "url": "https://example.test/spec.pdf",
                            },
                        },
                    ],
                },
            ),
            self._event(
                "assistant",
                uuid="a1",
                parent_uuid="u1",
                requestId="req-123",
                message={
                    "id": "msg-abc",
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 200, "output_tokens": 50},
                    "content": [
                        {"type": "thinking", "thinking": "Inspecting image", "signature": "sig-1"},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "server_tool_use", "id": "st1", "name": "web_search", "input": {"q": "x"}},
                        {"type": "text", "text": "Checking now."},
                    ],
                },
            ),
            self._event(
                "user",
                uuid="u2",
                parent_uuid="a1",
                user_type="internal",
                toolUseResult={"exitCode": 0, "stdout": "ok"},
                message={
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "st1", "content": "result"},
                        {"type": "text", "text": "User follow-up alongside tool result"},
                    ],
                },
            ),
        ]
        f = _write_jsonl(tmp_path / "session.jsonl", events)

        conv = claude_code_full.import_path(str(f))[0]
        assert conv.message_count == 3

        u1 = conv.messages["u1"]
        assert [b["type"] for b in u1.content] == ["text", "media", "media"]
        assert u1.content[0]["text"] == "Look at this screenshot and PDF"
        assert u1.content[1]["media_type"] == "image/png"
        assert u1.content[1]["data"] == "iVBORw0KGgo="
        assert u1.content[2]["filename"] == "spec.pdf"
        assert u1.content[2]["url"] == "https://example.test/spec.pdf"

        a1 = conv.messages["a1"]
        assert [b["type"] for b in a1.content] == [
            "thinking", "redacted_thinking", "server_tool_use", "text"
        ]
        assert a1.content[0]["signature"] == "sig-1"
        assert a1.metadata == {
            "usage": {"input_tokens": 200, "output_tokens": 50},
            "stop_reason": "tool_use",
            "message_id": "msg-abc",
            "request_id": "req-123",
        }

        u2 = conv.messages["u2"]
        assert [b["type"] for b in u2.content] == ["tool_result", "text"]
        assert u2.metadata == {"tool_use_result": {"exitCode": 0, "stdout": "ok"}}

        # Conversation-only view stays lean and does not include tool_result/thinking bloat.
        skel = claude_code.import_path(str(f))[0]
        assert list(skel.messages.keys()) == ["a1"]
        assert skel.messages["a1"].content == [{"type": "text", "text": "Checking now."}]

    def test_duplicate_and_null_uuids_do_not_overwrite(self, tmp_path):
        events = [
            self._event("user", uuid="dup", message={"role": "user", "content": "first"}),
            self._event("user", uuid="dup", parent_uuid="dup", message={"role": "user", "content": "second"}),
            self._event("user", uuid=None, parent_uuid="dup", message={"role": "user", "content": "third"}),
        ]
        f = _write_jsonl(tmp_path / "session.jsonl", events)
        conv = claude_code_full.import_path(str(f))[0]
        assert conv.message_count == 3
        assert [m.get_text() for m in conv.messages.values()] == ["first", "second", "third"]

    def test_same_size_edit_detected_and_shorter_snapshot_preserved(self, tmp_path):
        f = _write_jsonl(
            tmp_path / "session.jsonl",
            [
                self._event("user", uuid="u1", message={"role": "user", "content": "AAAA"}),
                self._event("assistant", uuid="a1", parent_uuid="u1",
                            message={"role": "assistant", "model": "m",
                                     "content": [{"type": "text", "text": "BBBB"}]}),
            ],
        )
        db_dir = tmp_path / "db"
        args = types.SimpleNamespace(db=str(db_dir), merge=False, force=False, no_copy_assets=True)
        with Database(str(db_dir)) as db:
            c1 = claude_code_full.import_path(str(f))
            c1[0].metadata["_provenance"]["importer_version"] = f"claude_code_full@{claude_code_full.IMPORTER_REVISION}"
            assert _save_convs(c1, f, args, db) == (1, 0)

            # Same-size edit with identical timestamp and message_count.
            _write_jsonl(
                f,
                [
                    self._event("user", uuid="u1", message={"role": "user", "content": "CCCC"}),
                    self._event("assistant", uuid="a1", parent_uuid="u1",
                                message={"role": "assistant", "model": "m",
                                         "content": [{"type": "text", "text": "BBBB"}]}),
                ],
            )
            c2 = claude_code_full.import_path(str(f))
            c2[0].metadata["_provenance"]["importer_version"] = f"claude_code_full@{claude_code_full.IMPORTER_REVISION}"
            assert _save_convs(c2, f, args, db) == (1, 0)
            assert db.load_conversation("sess-fid").messages["u1"].get_text() == "CCCC"

            # Shorter snapshot (only u1) must NOT silently drop a1.
            _write_jsonl(
                f,
                [self._event("user", uuid="u1", message={"role": "user", "content": "CCCC"})],
            )
            c3 = claude_code_full.import_path(str(f))
            c3[0].metadata["_provenance"]["importer_version"] = f"claude_code_full@{claude_code_full.IMPORTER_REVISION}"
            assert _save_convs(c3, f, args, db) == (0, 1)
            loaded = db.load_conversation("sess-fid")
            assert set(loaded.messages) == {"u1", "a1"}


class TestCodexFullFidelity:
    def _rec(self, rtype, payload, ordinal, ts="2026-07-01T10:00:00Z"):
        return {"timestamp": ts, "type": rtype, "payload": payload, "ordinal": ordinal}

    def test_preserves_local_shell_web_search_and_non_data_images(self, tmp_path):
        records = [
            self._rec("session_meta", {"id": "th-fid", "timestamp": "2026-07-01T10:00:00Z", "cwd": "/w"}, 0),
            self._rec("turn_context", {"model": "gpt-5.5"}, 1),
            self._rec("response_item", {"type": "message", "role": "user",
                                        "content": [{"type": "input_text", "text": "check"}]}, 2),
            self._rec("response_item", {
                "type": "local_shell_call",
                "call_id": "sh1",
                "status": "completed",
                "action": {"type": "exec", "command": ["pytest", "-q"]},
            }, 3),
            self._rec("response_item", {
                "type": "web_search_call",
                "call_id": "ws1",
                "status": "completed",
                "action": {"type": "search", "query": "sqlite fts5"},
            }, 4),
            self._rec("response_item", {
                "type": "function_call_output",
                "call_id": "sh1",
                "output": [
                    {"type": "text", "text": "passed"},
                    {"type": "input_image", "image_url": "https://example.test/chart.png"},
                ],
            }, 5),
        ]
        f = _write_jsonl(tmp_path / "rollout-th-fid.jsonl", records)

        full_conv = codex_full.import_path(str(f))[0]
        path = full_conv.get_all_paths()[0]
        assert [(m.role, [b["type"] for b in m.content]) for m in path] == [
            ("user", ["text"]),
            ("assistant", ["tool_use"]),
            ("assistant", ["tool_use"]),
            ("user", ["tool_result"]),
        ]
        assert path[1].content[0]["name"] == "local_shell_call"
        assert path[1].content[0]["input"] == {"type": "exec", "command": ["pytest", "-q"]}
        assert path[1].metadata["status"] == "completed"
        assert path[2].content[0]["name"] == "web_search_call"
        assert path[2].content[0]["input"] == {"type": "search", "query": "sqlite fts5"}
        assert path[3].content[0]["content"] == [
            {"type": "text", "text": "passed"},
            {"type": "media", "media_type": "image/png", "url": "https://example.test/chart.png"},
        ]

        # Conversation-only codex stays lean (no tool calls).
        skel_conv = codex.import_path(str(f))[0]
        assert skel_conv.message_count == 1

    def test_source_hash_detects_title_rename_and_shorter_snapshot_is_preserved(self, tmp_path):
        sessions = tmp_path / ".codex" / "sessions" / "2026" / "07" / "01"
        r1 = [
            self._rec("session_meta", {"id": "th-r", "timestamp": "2026-07-01T10:00:00Z", "cwd": "/w"}, 0),
            self._rec("response_item", {"type": "message", "role": "user",
                                        "content": [{"type": "input_text", "text": "hello"}]}, 1,
                      ts="2026-07-01T10:00:01Z"),
            self._rec("response_item", {"type": "message", "role": "assistant",
                                        "content": [{"type": "output_text", "text": "world"}]}, 2,
                      ts="2026-07-01T10:00:02Z"),
        ]
        f = _write_jsonl(sessions / "rollout-2026-07-01T10-00-00-th-r.jsonl", r1)
        idx = tmp_path / ".codex" / "session_index.jsonl"
        idx.write_text(json.dumps({"id": "th-r", "thread_name": "Title A"}) + "\n", encoding="utf-8")

        db_dir = tmp_path / "db"
        args = types.SimpleNamespace(db=str(db_dir), merge=False, force=False, no_copy_assets=True)
        with Database(str(db_dir)) as db:
            c1 = codex_full.import_path(str(f))
            c1[0].metadata["_provenance"]["importer_version"] = f"codex_full@{codex_full.IMPORTER_REVISION}"
            assert _save_convs(c1, f, args, db) == (1, 0)
            assert db.load_conversation("th-r").title == "Title A"

            # Rename in session_index.jsonl (same file, same timestamp, same count).
            idx.write_text(json.dumps({"id": "th-r", "thread_name": "Title B"}) + "\n", encoding="utf-8")
            # Bump mtime to avoid coarse filesystem mtime cache collision in _thread_names.
            import os
            st = idx.stat()
            os.utime(idx, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            c2 = codex_full.import_path(str(f))
            c2[0].metadata["_provenance"]["importer_version"] = f"codex_full@{codex_full.IMPORTER_REVISION}"
            assert _save_convs(c2, f, args, db) == (1, 0)
            assert db.load_conversation("th-r").title == "Title B"

            # Shorter snapshot (only 1 message) keeps both messages.
            _write_jsonl(f, r1[:2])
            c3 = codex_full.import_path(str(f))
            c3[0].metadata["_provenance"]["importer_version"] = f"codex_full@{codex_full.IMPORTER_REVISION}"
            assert _save_convs(c3, f, args, db) == (0, 1)
            assert db.load_conversation("th-r").message_count == 2
