"""Synthetic tests for zstd-compressed Codex rollouts (*.jsonl.zst)."""
import hashlib
import json
import subprocess
from pathlib import Path

from llm_memex.importers import codex as codex_mod
from llm_memex.importers import codex_full
from llm_memex.importers.codex import detect as codex_detect
from llm_memex.importers.codex import import_path as codex_import


def _cx(rtype, payload, ordinal, ts="2026-07-01T10:00:00Z"):
    return {"timestamp": ts, "type": rtype, "payload": payload, "ordinal": ordinal}


def _cx_meta(thread="th-1", ordinal=0, source="cli", cli_version="0.150.0", **extra):
    payload = {
        "id": thread,
        "session_id": thread,
        "timestamp": "2026-07-01T10:00:00Z",
        "cwd": "/work/proj",
        "originator": "codex-tui",
        "cli_version": cli_version,
        "source": source,
        "git": {"branch": "main", "commit_hash": "abc", "repository_url": "x"},
    }
    payload.update(extra)
    return _cx("session_meta", payload, ordinal)


def _cx_msg(role, text, ordinal, ts="2026-07-01T10:00:01Z"):
    ptype = "output_text" if role == "assistant" else "input_text"
    return _cx(
        "response_item",
        {"type": "message", "role": role, "content": [{"type": ptype, "text": text}]},
        ordinal,
        ts,
    )


def _cx_v2_session(thread="th-1"):
    return [
        _cx_meta(thread),
        _cx("turn_context", {"model": "gpt-5.5", "cwd": "/work/proj"}, 1),
        _cx(
            "response_item",
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<environment_context>\n  <cwd>/work/proj</cwd>\n</environment_context>",
                    }
                ],
            },
            2,
        ),
        _cx_msg("user", "Fix the failing test please", 3),
        _cx(
            "response_item",
            {
                "type": "reasoning",
                "encrypted_content": "gAAA",
                "summary": [{"type": "summary_text", "text": "**Planning** check zstd"}],
            },
            4,
        ),
        _cx(
            "response_item",
            {
                "type": "function_call",
                "name": "exec_command",
                "arguments": '{"cmd": "pytest -q"}',
                "call_id": "c1",
            },
            5,
        ),
        _cx(
            "response_item",
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            6,
        ),
        _cx(
            "response_item",
            {
                "type": "agent_message",
                "author": "/root/ada",
                "recipient": "/root",
                "content": [{"type": "input_text", "text": "audit done"}],
            },
            7,
        ),
        _cx(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": "Fixed and green."}],
            },
            8,
            ts="2026-07-01T10:05:00Z",
        ),
    ]


def _cx_v1_session(thread="old-1"):
    return [
        {
            "id": thread,
            "timestamp": "2025-08-07T23:15:55Z",
            "instructions": None,
            "git": {"branch": "dev", "commit_hash": "c", "repository_url": "u"},
        },
        {"record_type": "state"},
        {
            "type": "message",
            "id": None,
            "role": "user",
            "content": [{"type": "input_text", "text": "hello compressed v1"}],
        },
        {
            "type": "message",
            "id": None,
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello back"}],
        },
    ]


def _jsonl_bytes(records) -> bytes:
    return ("\n".join(json.dumps(r) for r in records) + "\n").encode("utf-8")


def _compress_zst(data: bytes) -> bytes:
    proc = subprocess.run(
        ["zstd", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _write_plain(path: Path, records) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_jsonl_bytes(records))
    return path


def _write_zst(path: Path, records) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_compress_zst(_jsonl_bytes(records)))
    return path


def _write_multiframe_zst(path: Path, chunks) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_compress_zst(_jsonl_bytes(chunk)) for chunk in chunks)
    path.write_bytes(payload)
    return path


class TestCodexZstdDetect:
    def test_detects_single_multiframe_v2_v1_and_directories(self, tmp_path):
        sessions = tmp_path / ".codex" / "sessions" / "2025" / "09" / "01"
        archived = tmp_path / ".codex" / "archived_sessions"
        recs = _cx_v2_session("th-1")

        single = _write_zst(sessions / "rollout-2025-09-01T10-00-00-th-1.jsonl.zst", recs)
        multi = _write_multiframe_zst(
            archived / "rollout-2025-09-01T11-00-00-th-2.jsonl.zst",
            [recs[:3], recs[3:6], recs[6:]],
        )
        v1 = _write_zst(
            archived / "rollout-2025-08-07T23-15-55-old-1.jsonl.zst",
            _cx_v1_session("old-1"),
        )

        for target in (single, multi, v1, sessions, archived, tmp_path / ".codex"):
            assert codex_detect(str(target)) is True
            assert codex_full.detect(str(target)) is True

    def test_rejects_non_codex_other_suffixes_and_corrupt(self, tmp_path, monkeypatch):
        other_jsonl = _write_zst(
            tmp_path / "other.jsonl.zst",
            [{"type": "user", "sessionId": "cc-1", "message": {"role": "user", "content": "hi"}}],
        )
        corrupt = tmp_path / "corrupt.jsonl.zst"
        corrupt.write_bytes(b"not valid zstd bytes at all")
        empty = tmp_path / "empty.jsonl.zst"
        empty.write_bytes(b"")
        dir_like = tmp_path / "dir.jsonl.zst"
        dir_like.mkdir()

        assert codex_detect(str(other_jsonl)) is False
        assert codex_detect(str(corrupt)) is False
        assert codex_detect(str(empty)) is False
        assert codex_detect(str(dir_like)) is False
        assert codex_detect(str(tmp_path / "missing.jsonl.zst")) is False
        assert codex_detect(str(tmp_path)) is False

        # Non-.jsonl.zst suffixes must never spawn zstd.
        wrong_suffix = tmp_path / "archive.tar.zst"
        wrong_suffix.write_bytes(_compress_zst(_jsonl_bytes(_cx_v2_session())))

        def fail_popen(*args, **kwargs):
            raise AssertionError(f"zstd should not be invoked for {args}")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", fail_popen)
        assert codex_detect(str(wrong_suffix)) is False

    def test_safe_argv_and_leading_dash_filename(self, tmp_path, monkeypatch):
        f = _write_zst(tmp_path / "-weird-name.jsonl.zst", _cx_v2_session("dash"))
        real_popen = subprocess.Popen
        calls = []

        def spy_popen(argv, *args, **kwargs):
            calls.append((argv, kwargs.get("shell", False)))
            return real_popen(argv, *args, **kwargs)

        monkeypatch.setattr(codex_mod.subprocess, "Popen", spy_popen)
        assert codex_detect(str(f)) is True
        assert calls == [(["zstd", "-dc", "--", str(f)], False)]

    def test_first_record_closes_and_reaps_large_stream(self, tmp_path, monkeypatch):
        # >300KB uncompressed exceeds typical pipe buffers so zstd is still
        # running when _first_record stops after the opening line.
        records = [_cx_meta("big")] + [
            _cx_msg("user", f"line-{i} " + ("x" * 240), i + 1) for i in range(1500)
        ]
        f = _write_zst(tmp_path / "rollout-2026-07-01T10-00-00-big.jsonl.zst", records)
        real_popen = subprocess.Popen
        procs = []

        def tracking_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            procs.append(proc)
            return proc

        monkeypatch.setattr(codex_mod.subprocess, "Popen", tracking_popen)
        assert codex_detect(str(f)) is True
        assert len(procs) == 1
        assert procs[0].stdout.closed
        assert procs[0].poll() is not None

    def test_detect_directory_prefers_plain_without_running_zstd(self, tmp_path, monkeypatch):
        _write_plain(tmp_path / "rollout-2026-07-01T10-00-00-plain.jsonl", _cx_v2_session("plain"))
        _write_zst(tmp_path / "rollout-2026-07-01T10-00-00-z.jsonl.zst", _cx_v2_session("z"))

        def fail_popen(*args, **kwargs):
            raise AssertionError("zstd should not be called when plain .jsonl already matches")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", fail_popen)
        assert codex_detect(str(tmp_path)) is True


class TestCodexZstdImport:
    def test_regular_import_matches_uncompressed(self, tmp_path):
        recs = _cx_v2_session("th-eq")
        plain = _write_plain(tmp_path / "plain" / "rollout-2026-07-01T10-00-00-th-eq.jsonl", recs)
        single = _write_zst(tmp_path / "zst" / "rollout-2026-07-01T10-00-00-th-eq.jsonl.zst", recs)
        multi = _write_multiframe_zst(
            tmp_path / "multi" / "rollout-2026-07-01T10-00-00-th-eq.jsonl.zst",
            [recs[:2], recs[2:5], recs[5:]],
        )

        c_plain = codex_import(str(plain))[0]
        for target in (single, multi):
            c_zst = codex_import(str(target))[0]
            assert c_zst.id == c_plain.id
            assert c_zst.title == c_plain.title
            assert c_zst.model == c_plain.model == "gpt-5.5"
            assert c_zst.created_at == c_plain.created_at
            assert c_zst.updated_at == c_plain.updated_at
            assert list(c_zst.messages) == list(c_plain.messages)
            assert [(m.role, m.parent_id, m.content) for m in c_zst.messages.values()] == [
                (m.role, m.parent_id, m.content) for m in c_plain.messages.values()
            ]
            assert c_zst.metadata["_provenance"]["source_format"] == "codex-rollout/2"

    def test_full_import_multiframe_zst(self, tmp_path):
        recs = _cx_v2_session("th-full")
        f = _write_multiframe_zst(
            tmp_path / "rollout-2026-07-01T10-00-00-th-full.jsonl.zst",
            [recs[:3], recs[3:7], recs[7:]],
        )
        full_conv = codex_full.import_path(str(f))[0]
        reg_conv = codex_import(str(f))[0]

        path = full_conv.get_all_paths()[0]
        kinds = [(m.role, [b["type"] for b in m.content]) for m in path]
        assert kinds == [
            ("user", ["text"]),
            ("assistant", ["thinking"]),
            ("assistant", ["tool_use"]),
            ("user", ["tool_result"]),
            ("user", ["text"]),
            ("assistant", ["text"]),
        ]
        assert path[-1].metadata == {"phase": "final_answer"}
        assert full_conv.metadata["importer_mode"] == "full"
        assert full_conv.metadata["_provenance"]["source_type"] == "codex_full"
        assert set(reg_conv.messages) < set(full_conv.messages)

    def test_v1_layout_in_archived_sessions_reads_session_index_title(self, tmp_path):
        home = tmp_path / ".codex"
        archived = home / "archived_sessions"
        _write_zst(
            archived / "rollout-2025-08-07T23-15-55-old-1.jsonl.zst",
            _cx_v1_session("old-1"),
        )
        (home / "session_index.jsonl").write_text(
            json.dumps({"id": "old-1", "thread_name": "Archived Title"}) + "\n"
        )

        convs = codex_import(str(archived))
        assert len(convs) == 1
        conv = convs[0]
        assert conv.id == "old-1"
        assert conv.title == "Archived Title"
        assert conv.metadata["_provenance"]["source_format"] == "codex-rollout/1"
        assert [m.get_text() for m in conv.messages.values()] == [
            "hello compressed v1",
            "hello back",
        ]

    def test_uncompressed_import_never_invokes_zstd(self, tmp_path, monkeypatch):
        f = _write_plain(tmp_path / "rollout-2026-07-01T10-00-00-th-1.jsonl", _cx_v2_session("th-1"))

        def fail_popen(*args, **kwargs):
            raise AssertionError("zstd should not be invoked for plain .jsonl")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", fail_popen)
        assert codex_detect(str(f)) is True
        convs = codex_import(str(f))
        assert len(convs) == 1 and convs[0].id == "th-1"


class TestCodexZstdBranchesAndDedupe:
    def _split_home(self, tmp_path):
        home = tmp_path / ".codex"
        first = [
            _cx_meta("th-s", cli_version="0.159.0"),
            _cx_msg("user", "q1", 1),
            _cx_msg("assistant", "a1", 2),
            _cx_msg("user", "q2 (abandoned)", 3),
            _cx_msg("assistant", "a2 (abandoned)", 4),
        ]
        second = [
            _cx_meta(
                "th-s",
                ordinal=3,
                cli_version="0.163.0",
                timestamp="2026-10-15T00:00:00Z",
            ),
            _cx_msg("user", "q2 (resumed)", 4),
            _cx_msg("assistant", "a2 (resumed)", 5),
        ]
        seg1 = _write_multiframe_zst(
            home / "archived_sessions" / "rollout-2026-10-13T00-00-00-th-s.jsonl.zst",
            [first[:3], first[3:]],
        )
        seg2 = _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T00-00-00-th-s.jsonl",
            second,
        )
        return home, seg1, seg2

    def test_split_thread_across_zst_and_plain_preserves_branches(self, tmp_path):
        home, seg1, seg2 = self._split_home(tmp_path)
        s0, s1 = "th-s:2026-07-01T10:00:00Z", "th-s:2026-10-15T00:00:00Z"

        for target in (home, home / "sessions", home / "archived_sessions", seg1, seg2):
            convs = codex_import(str(target))
            assert len(convs) == 1
            conv = convs[0]
            msgs = conv.messages
            assert len(msgs) == 6
            assert msgs[f"{s1}:o4"].parent_id == f"{s0}:o2"
            assert msgs[f"{s0}:o3"].parent_id == f"{s0}:o2"
            assert msgs[f"{s1}:o5"].parent_id == f"{s1}:o4"
            assert conv.metadata["client_version"] == "0.163.0"
            assert len(conv.metadata["source_files"]) == 2

    def test_sibling_assembly_does_not_decompress_unrelated_sessions(self, tmp_path, monkeypatch):
        home, seg1, seg2 = self._split_home(tmp_path)
        u1 = _write_zst(
            home / "sessions" / "2025" / "01" / "01" / "rollout-2025-01-01T00-00-00-other-1.jsonl.zst",
            _cx_v2_session("other-1"),
        )
        u2 = _write_zst(
            home / "archived_sessions" / "rollout-2025-02-01T00-00-00-other-2.jsonl.zst",
            _cx_v2_session("other-2"),
        )
        u3 = _write_zst(
            home / "archived_sessions" / "unrelated.jsonl.zst",
            _cx_v2_session("other-3"),
        )

        real_popen = subprocess.Popen
        touched = []

        def spy_popen(argv, *args, **kwargs):
            touched.append(Path(argv[-1]).resolve())
            return real_popen(argv, *args, **kwargs)

        monkeypatch.setattr(codex_mod.subprocess, "Popen", spy_popen)

        # Single plain file import gathers seg1 (.zst) without touching unrelated .zst files.
        convs = codex_import(str(seg2))
        assert len(convs) == 1 and len(convs[0].messages) == 6
        assert seg1.resolve() in touched
        for unrelated in (u1, u2, u3):
            assert unrelated.resolve() not in touched

        # Importing sessions/ gathers seg1 from archived_sessions/ without touching u2 or u3.
        touched.clear()
        convs = codex_import(str(home / "sessions"))
        assert {c.id for c in convs} == {"th-s", "other-1"}
        assert u2.resolve() not in touched
        assert u3.resolve() not in touched

    def test_duplicate_plain_and_zst_same_base_prefers_plain_without_zstd(self, tmp_path, monkeypatch):
        recs = _cx_v2_session("th-dup")
        plain = _write_plain(tmp_path / "rollout-2026-07-01T10-00-00-th-dup.jsonl", recs)
        _write_zst(tmp_path / "rollout-2026-07-01T10-00-00-th-dup.jsonl.zst", recs)

        def fail_popen(*args, **kwargs):
            raise AssertionError("zstd should not be invoked when plain twin is readable")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", fail_popen)
        convs = codex_import(str(tmp_path))
        assert len(convs) == 1
        conv = convs[0]
        assert len(conv.messages) == 2
        assert "source_files" not in conv.metadata
        assert conv.metadata["_provenance"]["source_file"] == str(plain)

    def test_duplicate_valid_plain_ignores_corrupt_zst_twin(self, tmp_path, monkeypatch):
        recs = _cx_v2_session("th-dup")
        _write_plain(tmp_path / "rollout-2026-07-01T10-00-00-th-dup.jsonl", recs)
        (tmp_path / "rollout-2026-07-01T10-00-00-th-dup.jsonl.zst").write_bytes(b"corrupt")

        def fail_popen(*args, **kwargs):
            raise AssertionError("corrupt .zst twin should not be touched")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", fail_popen)
        convs = codex_import(str(tmp_path))
        assert len(convs) == 1 and len(convs[0].messages) == 2

    def test_duplicate_empty_plain_falls_back_to_valid_zst(self, tmp_path):
        recs = _cx_v2_session("th-fb")
        (tmp_path / "rollout-2026-07-01T10-00-00-th-fb.jsonl").write_bytes(b"")
        zst = _write_zst(tmp_path / "rollout-2026-07-01T10-00-00-th-fb.jsonl.zst", recs)

        convs = codex_import(str(tmp_path))
        assert len(convs) == 1
        assert len(convs[0].messages) == 2
        assert convs[0].metadata["_provenance"]["source_file"] == str(zst)

    def test_single_zst_file_inside_home_dedupes_against_plain_twin(self, tmp_path):
        day = tmp_path / ".codex" / "sessions" / "2026" / "10" / "13"
        recs = _cx_v2_session("th-twin")
        plain = _write_plain(day / "rollout-2026-10-13T00-00-00-th-twin.jsonl", recs)
        zst = _write_zst(day / "rollout-2026-10-13T00-00-00-th-twin.jsonl.zst", recs)

        convs = codex_import(str(zst))
        assert len(convs) == 1
        assert len(convs[0].messages) == 2
        assert "source_files" not in convs[0].metadata
        assert convs[0].metadata["_provenance"]["source_file"] == str(plain)


class TestCodexZstdFailures:
    def test_corrupt_second_frame_rejected_not_partial_and_does_not_sink_batch(self, tmp_path):
        frame1 = _compress_zst(_jsonl_bytes(_cx_v2_session("bad-frame")))
        # Valid zstd magic followed by corrupted frame payload.
        corrupt_frame2 = b"\x28\xb5\x2f\xfd\xff\xff\xff\x00\x01"
        bad = tmp_path / "rollout-2026-07-01T10-00-00-bad-frame.jsonl.zst"
        bad.write_bytes(frame1 + corrupt_frame2)
        _write_zst(
            tmp_path / "rollout-2026-07-01T10-00-00-good.jsonl.zst",
            _cx_v2_session("good"),
        )

        # Header is valid so detect succeeds, but full read must check zstd exit status.
        assert codex_detect(str(bad)) is True
        assert codex_import(str(bad)) == []
        assert codex_full.import_path(str(bad)) == []
        assert [c.id for c in codex_import(str(tmp_path))] == ["good"]

    def test_truncated_single_frame_stream_rejected_not_partial(self, tmp_path):
        records = [_cx_meta("trunc")] + [
            _cx_msg(
                "user",
                f"turn-{i} " + hashlib.sha256(str(i).encode()).hexdigest() * 6,
                i + 1,
            )
            for i in range(1500)
        ]
        compressed = _compress_zst(_jsonl_bytes(records))
        trunc = tmp_path / "rollout-2026-07-01T10-00-00-trunc.jsonl.zst"
        trunc.write_bytes(compressed[:-32])

        assert codex_import(str(trunc)) == []

    def test_split_thread_with_corrupt_header_zst_segment_skips_whole_thread(self, tmp_path):
        home = tmp_path / ".codex"
        bad_seg1 = home / "archived_sessions" / "rollout-2026-10-13T00-00-00-th-s.jsonl.zst"
        bad_seg1.parent.mkdir(parents=True, exist_ok=True)
        bad_seg1.write_bytes(b"corrupt header bytes")

        seg2 = _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T00-00-00-th-s.jsonl",
            [
                _cx_meta("th-s", ordinal=3, timestamp="2026-10-15T00:00:00Z"),
                _cx_msg("user", "q2 (resumed)", 4),
            ],
        )
        _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T01-00-00-healthy.jsonl",
            _cx_v2_session("healthy"),
        )

        # Never emit a partial thread that would overwrite an existing saved thread.
        assert codex_import(str(seg2)) == []
        assert [c.id for c in codex_import(str(home / "sessions"))] == ["healthy"]
        assert [c.id for c in codex_import(str(home))] == ["healthy"]

    def test_split_thread_with_corrupt_body_zst_segment_skips_whole_thread(self, tmp_path):
        home = tmp_path / ".codex"
        bad_seg1 = home / "archived_sessions" / "rollout-2026-10-13T00-00-00-th-s.jsonl.zst"
        bad_seg1.parent.mkdir(parents=True, exist_ok=True)
        frame1 = _compress_zst(_jsonl_bytes([_cx_meta("th-s"), _cx_msg("user", "q1", 1)]))
        bad_seg1.write_bytes(frame1 + b"\x28\xb5\x2f\xfd\xff\xff\xff")

        seg2 = _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T00-00-00-th-s.jsonl",
            [
                _cx_meta("th-s", ordinal=3, timestamp="2026-10-15T00:00:00Z"),
                _cx_msg("user", "q2 (resumed)", 4),
            ],
        )

        assert codex_import(str(seg2)) == []
        assert codex_import(str(home)) == []

    def test_missing_zstd_binary_handled_safely(self, tmp_path, monkeypatch):
        home = tmp_path / ".codex"
        zst = _write_zst(
            home / "archived_sessions" / "rollout-2026-10-13T00-00-00-th-split.jsonl.zst",
            _cx_v2_session("th-split"),
        )
        _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T00-00-00-th-split.jsonl",
            [
                _cx_meta("th-split", ordinal=3, timestamp="2026-10-15T00:00:00Z"),
                _cx_msg("user", "q2", 4),
            ],
        )
        _write_plain(
            home / "sessions" / "2026" / "10" / "15" / "rollout-2026-10-15T01-00-00-plain-only.jsonl",
            _cx_v2_session("plain-only"),
        )

        def missing_zstd(*args, **kwargs):
            raise FileNotFoundError("zstd")

        monkeypatch.setattr(codex_mod.subprocess, "Popen", missing_zstd)

        assert codex_detect(str(zst)) is False
        assert codex_import(str(zst)) == []
        # Plain-only thread still imports; split thread with unreadable .zst segment is skipped.
        assert [c.id for c in codex_import(str(home))] == ["plain-only"]


class TestZstdSpawnsPerFile:
    """llm-A-P7: each compressed segment used to spawn zstd three times
    (header while grouping, header again while loading, then the body)."""

    def _spy(self, monkeypatch):
        real_popen = subprocess.Popen
        calls = []

        def spy_popen(argv, *args, **kwargs):
            calls.append(argv[-1])
            return real_popen(argv, *args, **kwargs)

        monkeypatch.setattr(codex_mod.subprocess, "Popen", spy_popen)
        return calls

    def test_import_spawns_zstd_twice_per_compressed_file(self, tmp_path, monkeypatch):
        day = tmp_path / ".codex" / "sessions" / "2026" / "07" / "01"
        a = _write_zst(day / "rollout-2026-07-01T10-00-00-th-a.jsonl.zst",
                       _cx_v2_session("th-a"))
        b = _write_zst(day / "rollout-2026-07-01T11-00-00-th-b.jsonl.zst",
                       _cx_v2_session("th-b"))
        calls = self._spy(monkeypatch)
        convs = codex_full.import_path(str(tmp_path / ".codex" / "sessions"))
        assert sorted(c.id for c in convs) == ["th-a", "th-b"]
        assert sorted(calls) == sorted([str(a), str(a), str(b), str(b)])

    def test_same_result_with_and_without_header_cache(self, tmp_path):
        day = tmp_path / ".codex" / "sessions" / "2026" / "07" / "01"
        _write_zst(day / "rollout-2026-07-01T10-00-00-th-a.jsonl.zst",
                   _cx_v2_session("th-a"))
        cached = codex_full.import_path(str(tmp_path / ".codex" / "sessions"))[0]
        skipped = __import__("collections").Counter()
        paths = [str(p) for p in sorted(day.glob("*.zst"))]
        uncached = codex_mod._import_thread(paths, skipped, True)
        assert [(m.id, m.parent_id, m.content) for m in cached.messages.values()] == \
            [(m.id, m.parent_id, m.content) for m in uncached.messages.values()]
        assert cached.metadata == uncached.metadata
