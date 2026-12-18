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
