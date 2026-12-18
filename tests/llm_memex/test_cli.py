"""Tests for memex CLI: import, export, mcp, version, show."""
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import traceback

_CLI_PREFIX = [sys.executable, "-m", "llm_memex"]


def _run_cli(argv, *, capture_output=True, text=True, check=False):
    """Run ``python -m llm_memex ...`` in-process and return a CompletedProcess.

    Mirrors the subset of ``subprocess.run`` these tests use. In-process runs
    are much faster than a subprocess per call and let coverage see
    ``_cmd_import``. Importer log lines go to the captured stderr, as they
    do in a real process; an uncaught exception becomes exit status 1 with
    its traceback on stderr.
    """
    from llm_memex import cli

    argv = list(argv)
    assert argv[:3] == _CLI_PREFIX, argv
    out, err = io.StringIO(), io.StringIO()
    handler = logging.StreamHandler(err)
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    old_argv = sys.argv
    sys.argv = ["llm-memex", *argv[3:]]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main()
            except SystemExit as e:
                if e.code is None:
                    code = 0
                elif isinstance(e.code, int):
                    code = e.code
                else:
                    err.write(f"{e.code}\n")
                    code = 1
            except Exception:
                err.write(traceback.format_exc())
                code = 1
    finally:
        sys.argv = old_argv
        root.removeHandler(handler)
        root.setLevel(old_level)
    result = subprocess.CompletedProcess(argv, code, out.getvalue(), err.getvalue())
    if check:
        result.check_returncode()
    return result


class TestCLIVersion:
    def test_version_flag(self):
        # Read version from the installed package metadata to avoid
        # pytest's tests/llm_memex/__init__.py shadowing the real llm_memex package.
        from importlib.metadata import version
        pkg_version = version("llm-memex")
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "--version"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert pkg_version in result.stdout

    def test_version_without_installed_metadata(self, monkeypatch):
        """An uninstalled checkout has no package metadata; every command
        builds the parser (and so reads the version), so it must not raise."""
        import importlib.metadata

        from llm_memex.cli import _get_version

        def missing(name):
            raise importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(importlib.metadata, "version", missing)
        assert _get_version() == "unknown"

    def test_include_archived_help_names_longecho(self):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        help_text = " ".join(result.stdout.split())
        assert "every format, HTML and longecho included, excludes them by default" \
            in help_text


class TestCLIImport:
    def test_import_openai(self, tmp_path):
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation" in result.stdout

    def test_import_forced_format(self, tmp_path):
        db_dir = tmp_path / "db"
        export_file = tmp_path / "data.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--format", "openai", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation" in result.stdout

    def test_import_no_importer(self, tmp_path):
        db_dir = tmp_path / "db"
        export_file = tmp_path / "unknown.json"
        export_file.write_text(json.dumps({"random": "data"}))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "no importer found" in result.stderr


class TestCLIImportClaudeCode:
    def test_import_claude_code(self, tmp_path):
        from llm_memex.db import Database
        db_dir = tmp_path / "db"
        export_file = tmp_path / "session.jsonl"
        events = [
            {
                "type": "user", "uuid": "u1", "parentUuid": None,
                "sessionId": "sess-cli-test", "slug": "cli-test-session",
                "timestamp": "2026-02-18T10:00:00Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "user", "content": "Hello from CLI test"},
            },
            {
                "type": "assistant", "uuid": "a1", "parentUuid": "u1",
                "sessionId": "sess-cli-test", "slug": "cli-test-session",
                "timestamp": "2026-02-18T10:00:01Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "assistant", "model": "claude-opus-4-6",
                            "content": [{"type": "text", "text": "Hello!"}]},
            },
        ]
        export_file.write_text("\n".join(json.dumps(e) for e in events))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation" in result.stdout
        # Verify provenance was saved. Auto-import prefers claude_code_full
        # when both detect the same file, so accept either source_type.
        db = Database(str(db_dir))
        prov = db.get_provenance("sess-cli-test")
        assert len(prov) == 1
        assert prov[0]["source_type"] in ("claude_code", "claude_code_full")
        db.close()


class TestCLIImportProvenance:
    def test_import_persists_provenance(self, tmp_path):
        from llm_memex.db import Database
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        # Verify provenance was saved to DB
        db = Database(str(db_dir))
        prov = db.get_provenance("c1")
        assert len(prov) == 1
        assert prov[0]["source_type"] == "openai"
        assert prov[0]["source_id"] == "c1"
        assert str(export_file) in prov[0]["source_file"]
        db.close()


class TestCLIImporterRevision:
    """importer_version records which importer revision read each conversation,
    so an importer fix re-imports exactly what it would now read differently."""

    def _openai_file(self, path):
        path.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {"m1": {
                "id": "m1", "parent": None, "children": [],
                "message": {"id": "m1", "author": {"role": "user"},
                            "content": {"parts": ["hello"]},
                            "create_time": 1700000000},
            }},
        }]))

    def _import(self, export_file, db_dir):
        return _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )

    def test_every_builtin_importer_declares_a_revision(self):
        from llm_memex.cli import _discover_importers
        for name, info in _discover_importers().items():
            rev = getattr(info["module"], "IMPORTER_REVISION", None)
            assert isinstance(rev, int) and rev >= 1, name

    def test_import_records_importer_version(self, tmp_path):
        from llm_memex.db import Database
        from llm_memex.importers import openai
        export_file, db_dir = tmp_path / "export.json", tmp_path / "db"
        self._openai_file(export_file)
        self._import(export_file, db_dir)
        with Database(str(db_dir)) as db:
            prov = db.get_provenance("c1")
        assert prov[0]["importer_version"] == f"openai@{openai.IMPORTER_REVISION}"

    def test_older_importer_revision_is_reimported(self, tmp_path):
        from llm_memex.db import Database
        export_file, db_dir = tmp_path / "export.json", tmp_path / "db"
        self._openai_file(export_file)
        self._import(export_file, db_dir)
        with Database(str(db_dir)) as db:
            db.conn.execute("UPDATE provenance SET importer_version='openai@0'")
            db.conn.commit()
        result = self._import(export_file, db_dir)
        assert "Imported 1 conversation(s)" in result.stdout
        # ...and the re-import brings the row up to date, so the next is a no-op.
        assert "1 unchanged" in self._import(export_file, db_dir).stdout


class TestCLIImportCodex:
    def _sessions(self, tmp_path):
        day = tmp_path / ".codex" / "sessions" / "2026" / "07" / "01"
        day.mkdir(parents=True)

        def rec(t, payload, n):
            return json.dumps({"timestamp": "2026-07-01T10:00:00Z", "type": t,
                               "payload": payload, "ordinal": n})

        def thread(tid, source="cli"):
            return "\n".join([
                rec("session_meta", {"id": tid, "timestamp": "2026-07-01T10:00:00Z",
                                     "cwd": "/w", "cli_version": "0.1",
                                     "source": source}, 0),
                rec("response_item", {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": f"hi from {tid}"}]}, 1),
                rec("response_item", {"type": "message", "role": "assistant",
                                      "content": [{"type": "output_text",
                                                   "text": "hello"}]}, 2),
            ]) + "\n"
        # The child's file sorts first; saving it first would violate the
        # parent_conversation_id foreign key.
        (day / "rollout-a-child.jsonl").write_text(thread("child", {"subagent": {
            "thread_spawn": {"parent_thread_id": "parent", "depth": 1}}}))
        (day / "rollout-b-parent.jsonl").write_text(thread("parent"))
        return tmp_path / ".codex" / "sessions"

    def test_autodetect_import_and_noop_reimport(self, tmp_path):
        from llm_memex.db import Database
        sessions, db_dir = self._sessions(tmp_path), tmp_path / "db"
        cmd = [sys.executable, "-m", "llm_memex", "import", str(sessions),
               "--db", str(db_dir)]
        first = _run_cli(cmd, capture_output=True, text=True, check=True)
        assert "Imported 2 conversation(s)" in first.stdout
        with Database(str(db_dir)) as db:
            row = db.conn.execute(
                "SELECT parent_conversation_id FROM conversations WHERE id='child'"
            ).fetchone()
            prov = db.get_provenance("parent")[0]
        assert row["parent_conversation_id"] == "parent"
        assert prov["source_format"] == "codex-rollout/2"
        # Like Claude Code, autodetect prefers the full-fidelity importer.
        assert prov["importer_version"].startswith("codex_full@")
        assert prov["source_type"] == "codex_full"
        second = _run_cli(cmd, capture_output=True, text=True, check=True)
        assert "Imported 0 conversation(s)" in second.stdout
        assert "2 unchanged" in second.stdout



class TestCLIImportCopilotAndHistory:
    """Both new importers end to end: autodetected, saved, a no-op re-import."""

    def _run(self, src, db_dir):
        return _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src), "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        ).stdout

    def test_copilot_chat_workspace_storage(self, tmp_path):
        from llm_memex.db import Database
        sessions = tmp_path / "User" / "workspaceStorage" / "h1" / "chatSessions"
        sessions.mkdir(parents=True)
        (sessions / "s1.json").write_text(json.dumps({
            "version": 3, "sessionId": "s1", "creationDate": 1751385600000,
            "lastMessageDate": 1751385660000, "requests": [{
                "requestId": "r1", "responseId": "p1", "timestamp": 1751385600000,
                "message": {"text": "hello copilot"}, "response": [{"value": "hi"}],
            }],
        }))
        db_dir = tmp_path / "db"
        assert "Imported 1 conversation(s)" in self._run(tmp_path / "User", db_dir)
        assert "1 unchanged" in self._run(tmp_path / "User", db_dir)
        with Database(str(db_dir)) as db:
            prov = db.get_provenance("s1")[0]
            assert db.load_conversation("s1").source == "copilot"
        assert prov["importer_version"].startswith("copilot_chat@")
        assert prov["source_format"] == "vscode-chat-session/1"

    def test_claude_code_history_file(self, tmp_path):
        from llm_memex.db import Database
        hist = tmp_path / "history.jsonl"
        hist.write_text(json.dumps({
            "display": "fix the test", "pastedContents": {},
            "timestamp": 1762024328263, "project": "/w", "sessionId": "abc",
        }) + "\n")
        db_dir = tmp_path / "db"
        assert "Imported 1 conversation(s)" in self._run(hist, db_dir)
        assert "1 unchanged" in self._run(hist, db_dir)
        with Database(str(db_dir)) as db:
            prov = db.get_provenance("history:abc")[0]
        assert prov["importer_version"].startswith("claude_code_history@")
        assert prov["source_format"] == "claude-code-history/2"


class TestCLIImportRecursive:
    """Tests for memex import --recursive directory import."""

    def _make_openai_file(self, path, conv_id="c1", title="Test"):
        """Write a minimal OpenAI export JSON file."""
        path.write_text(json.dumps([{
            "id": conv_id, "title": title,
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))

    def _make_claude_code_file(self, path, session_id="sess-1"):
        """Write a minimal Claude Code JSONL file."""
        events = [
            {
                "type": "user", "uuid": "u1", "parentUuid": None,
                "sessionId": session_id, "slug": "test-session",
                "timestamp": "2026-02-18T10:00:00Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "user", "content": "hello"},
            },
            {
                "type": "assistant", "uuid": "a1", "parentUuid": "u1",
                "sessionId": session_id, "slug": "test-session",
                "timestamp": "2026-02-18T10:00:01Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "assistant", "model": "claude-opus-4-6",
                            "content": [{"type": "text", "text": "hi"}]},
            },
        ]
        path.write_text("\n".join(json.dumps(e) for e in events))

    def test_recursive_single_file(self, tmp_path):
        """Directory with one importable file imports successfully via recursive walk."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        # Use a named file (not conversations.json) so OpenAI dir detection doesn't claim it
        self._make_openai_file(src_dir / "export.json")

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "1 conversation(s) from 1 file(s)" in result.stdout

    def test_recursive_mixed_files(self, tmp_path):
        """Directory with importable and non-importable files imports only matching."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        # Use a named file (not conversations.json) so OpenAI dir detection doesn't claim it
        self._make_openai_file(src_dir / "export.json", conv_id="c1")
        (src_dir / "README.md").write_text("# Not importable")
        (src_dir / "config.yaml").write_text("key: value")

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "1 conversation(s) from 1 file(s)" in result.stdout
        assert "2 skipped" in result.stdout

    def test_recursive_required_for_unrecognized_directory(self, tmp_path):
        """Passing an unrecognized directory without --recursive errors."""
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        # Files that no importer claims as a directory structure
        (src_dir / "random.txt").write_text("hello")

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--db", str(tmp_path / "db")],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "is a directory" in result.stderr
        assert "--recursive" in result.stderr

    def test_recursive_nested_subdirectories(self, tmp_path):
        """Files in nested subdirectories are all found."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "sources"
        sub1 = src_dir / "project-a"
        sub2 = src_dir / "project-b" / "deep"
        sub1.mkdir(parents=True)
        sub2.mkdir(parents=True)
        self._make_openai_file(sub1 / "conv1.json", conv_id="c1")
        self._make_openai_file(sub2 / "conv2.json", conv_id="c2")
        # Non-importable at root level
        (src_dir / "notes.txt").write_text("just notes")

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "2 conversation(s) from 2 file(s)" in result.stdout
        assert "1 skipped" in result.stdout

        # Verify both conversations are in the database
        from llm_memex.db import Database
        with Database(str(db_dir), readonly=True) as db:
            c1 = db.load_conversation("c1")
            c2 = db.load_conversation("c2")
            assert c1 is not None
            assert c2 is not None

    def test_recursive_with_format_flag(self, tmp_path):
        """--format works with --recursive to force a specific importer."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        # Write OpenAI data with a non-standard extension
        self._make_openai_file(src_dir / "data.txt", conv_id="forced")

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--format", "openai", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "1 conversation(s) from 1 file(s)" in result.stdout


class TestCLIImportDirectory:
    """Tests for directory import without --recursive (importer claims directory)."""

    def test_openai_directory_import(self, tmp_path):
        """OpenAI export directory with conversations.json imports without --recursive."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "openai_export"
        src_dir.mkdir()
        (src_dir / "conversations.json").write_text(json.dumps([{
            "id": "c1", "title": "OpenAI Chat",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation(s)" in result.stdout

    def test_claude_code_directory_import(self, tmp_path):
        """Claude Code project directory imports without --recursive."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "claude_sessions"
        src_dir.mkdir()
        events = [
            {
                "type": "user", "uuid": "u1", "parentUuid": None,
                "sessionId": "sess-dir", "slug": "dir-test",
                "timestamp": "2026-02-18T10:00:00Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "user", "content": "hello from dir"},
            },
            {
                "type": "assistant", "uuid": "a1", "parentUuid": "u1",
                "sessionId": "sess-dir", "slug": "dir-test",
                "timestamp": "2026-02-18T10:00:01Z",
                "userType": "external", "isSidechain": False,
                "message": {"role": "assistant", "model": "claude-opus-4-6",
                            "content": [{"type": "text", "text": "hi"}]},
            },
        ]
        (src_dir / "session.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events)
        )

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation(s)" in result.stdout


class TestCLIImportSkipUnchanged:
    """Tests for skip-if-unchanged optimization and --force flag."""

    def _make_openai_file(self, path, conv_id="c1", title="Test",
                          update_time=1700000001):
        """Write a minimal OpenAI export JSON file."""
        path.write_text(json.dumps([{
            "id": conv_id, "title": title,
            "create_time": 1700000000, "update_time": update_time,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))

    def test_reimport_unchanged_skips(self, tmp_path):
        """Re-importing identical data reports conversations as unchanged."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        self._make_openai_file(export_file)

        # First import
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        # Second import — should skip
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 0 conversation(s)" in result.stdout
        assert "1 unchanged" in result.stdout

    def test_force_reimports_unchanged(self, tmp_path):
        """--force re-imports even if unchanged."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        self._make_openai_file(export_file)

        # First import
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        # Second import with --force
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--force", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation(s)" in result.stdout
        # With --force, no "N unchanged" count should appear
        assert " unchanged)" not in result.stdout

    def test_modified_conversation_reimported(self, tmp_path):
        """Conversation with changed update_time gets re-imported."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"

        # First import
        self._make_openai_file(export_file, update_time=1700000001)
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        # Update the file with a new update_time
        self._make_openai_file(export_file, update_time=1700099999)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation(s)" in result.stdout
        assert " unchanged)" not in result.stdout

    def test_recursive_with_unchanged(self, tmp_path):
        """Recursive import shows unchanged count in summary."""
        db_dir = tmp_path / "db"
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        self._make_openai_file(src_dir / "conv1.json", conv_id="c1")
        self._make_openai_file(src_dir / "conv2.json", conv_id="c2")

        # First import
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        # Re-import — both should be unchanged
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(src_dir),
             "--recursive", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 0 conversation(s)" in result.stdout
        assert "2 unchanged" in result.stdout


class TestCLIImportSkipUnchangedUnit:
    """Unit tests for Database.conversation_unchanged()."""

    def test_conversation_unchanged_true(self, tmp_db_path):
        from llm_memex.db import Database
        from llm_memex.models import Conversation
        from datetime import datetime

        with Database(tmp_db_path) as db:
            conv = Conversation(
                id="c1", title="Test",
                created_at=datetime(2023, 1, 1),
                updated_at=datetime(2023, 1, 2),
                message_count=5,
            )
            db.save_conversation(conv)
            assert db.conversation_unchanged("c1", datetime(2023, 1, 2), 5) is True

    def test_conversation_unchanged_false_different_time(self, tmp_db_path):
        from llm_memex.db import Database
        from llm_memex.models import Conversation
        from datetime import datetime

        with Database(tmp_db_path) as db:
            conv = Conversation(
                id="c1", title="Test",
                created_at=datetime(2023, 1, 1),
                updated_at=datetime(2023, 1, 2),
                message_count=5,
            )
            db.save_conversation(conv)
            assert db.conversation_unchanged("c1", datetime(2023, 6, 1), 5) is False

    def test_conversation_unchanged_false_different_count(self, tmp_db_path):
        from llm_memex.db import Database
        from llm_memex.models import Conversation
        from datetime import datetime

        with Database(tmp_db_path) as db:
            conv = Conversation(
                id="c1", title="Test",
                created_at=datetime(2023, 1, 1),
                updated_at=datetime(2023, 1, 2),
                message_count=5,
            )
            db.save_conversation(conv)
            assert db.conversation_unchanged("c1", datetime(2023, 1, 2), 10) is False

    def test_conversation_unchanged_nonexistent(self, tmp_db_path):
        from llm_memex.db import Database
        from datetime import datetime

        with Database(tmp_db_path) as db:
            assert db.conversation_unchanged("nope", datetime(2023, 1, 1), 0) is False

    def test_reimport_preserves_enrichments_and_summary(self, tmp_path):
        """CF1: re-importing a CHANGED conversation must not wipe user
        enrichments or a user-set summary. The importer carries neither, so
        the default re-import path was silently destroying both."""
        import types
        from datetime import datetime

        from llm_memex.cli import _save_convs
        from llm_memex.db import Database
        from llm_memex.models import Conversation

        db_dir = tmp_path / "db"
        args = types.SimpleNamespace(
            db=str(db_dir), merge=False, force=False, no_copy_assets=True
        )
        with Database(str(db_dir)) as db:
            v1 = Conversation(
                id="c1", title="Topic", source="openai",
                created_at=datetime(2023, 1, 1), updated_at=datetime(2023, 1, 2),
            )
            v1.message_count = 3  # __post_init__ resets to len(messages)
            _save_convs([v1], tmp_path, args, db)

            # User enriches + sets a summary post-import.
            db.save_enrichment("c1", "summary", "hand-written summary", "user")
            db.save_enrichment("c1", "importance", "high", "user")
            db.conn.execute(
                "UPDATE conversations SET summary=? WHERE id=?",
                ("user summary", "c1"),
            )
            db.conn.commit()

            # Re-import a CHANGED version (more messages); importer carries
            # no summary and no enrichments.
            v2 = Conversation(
                id="c1", title="Topic", source="openai",
                created_at=datetime(2023, 1, 1), updated_at=datetime(2023, 1, 3),
                summary=None,
            )
            v2.message_count = 5
            imported, unchanged = _save_convs([v2], tmp_path, args, db)
            assert (imported, unchanged) == (1, 0)  # changed -> re-saved

            enr = {(e["type"], e["value"]) for e in db.get_enrichments("c1")}
            assert ("summary", "hand-written summary") in enr
            assert ("importance", "high") in enr

            row = db.execute_sql(
                "SELECT summary FROM conversations WHERE id=?", ("c1",)
            )
            assert row[0]["summary"] == "user summary"

    def test_merge_writes_provenance_and_strips_it_from_metadata(self, tmp_path):
        """LLM-6: --merge with a platform importer must write the provenance
        table for a newly created conversation and must not serialize the
        internal _provenance dict into the conversation metadata JSON."""
        import json as _json
        import types
        from datetime import datetime

        from llm_memex.cli import _save_convs
        from llm_memex.db import Database
        from llm_memex.models import Conversation

        db_dir = tmp_path / "db"
        args = types.SimpleNamespace(
            db=str(db_dir), merge=True, force=False, no_copy_assets=True
        )
        with Database(str(db_dir)) as db:
            conv = Conversation(
                id="c1", title="T", source="openai",
                created_at=datetime(2023, 1, 1), updated_at=datetime(2023, 1, 2),
            )
            conv.metadata["_provenance"] = {
                "source_type": "openai",
                "source_file": "/x/conv.json",
                "source_id": "src-1",
                "source_hash": "abc",
            }
            _save_convs([conv], tmp_path, args, db)

            prov_rows = db.get_provenance("c1")
            assert prov_rows, "merge did not write the provenance table"
            assert prov_rows[0]["source_type"] == "openai"

            stored = db.execute_sql(
                "SELECT metadata FROM conversations WHERE id=?", ("c1",)
            )
            meta = _json.loads(stored[0]["metadata"] or "{}")
            assert "_provenance" not in meta


class TestCLIExport:
    def test_export_markdown(self, tmp_path):
        # First import, then export
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Exported Chat",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello world"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        # Import
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        # Export
        out_file = tmp_path / "out.md"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_file),
             "--format", "markdown", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Exported 1 conversation" in result.stdout
        content = out_file.read_text()
        assert "hello world" in content

    def test_export_json(self, tmp_path):
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hi"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        out_file = tmp_path / "out.json"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_file),
             "--format", "json", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        data = json.loads(out_file.read_text())
        assert len(data) == 1
        assert data[0]["id"] == "c1"


class TestCLIExportArkiv:
    """Tests for the arkiv exporter (JSONL + README.md + schema.yaml)."""

    def _import_conversation(self, tmp_path, *, conv_id="c1", title="My Chat",
                              source="chatgpt", model="gpt-4", text="hello world"):
        """Import a single conversation and return db_dir."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": conv_id, "title": title,
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": ["m2"],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": [text]},
                        "create_time": 1700000000,
                    },
                },
                "m2": {
                    "id": "m2", "parent": "m1", "children": [],
                    "message": {
                        "id": "m2", "author": {"role": "assistant"},
                        "content": {"parts": ["hi there"]},
                        "create_time": 1700000001,
                        "metadata": {"model_slug": model},
                    },
                },
            },
        }]))
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        return db_dir

    def test_export_creates_directory_with_files(self, tmp_path):
        db_dir = self._import_conversation(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Exported 1 conversation" in result.stdout
        assert (out_dir / "conversations.jsonl").exists()
        assert (out_dir / "README.md").exists()
        assert (out_dir / "schema.yaml").exists()

    def test_jsonl_records_have_correct_fields(self, tmp_path):
        db_dir = self._import_conversation(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        records = []
        with open(out_dir / "conversations.jsonl") as f:
            for line in f:
                records.append(json.loads(line))

        assert len(records) == 2  # user + assistant messages

        # Check first record (user message)
        rec = records[0]
        assert rec["mimetype"] == "text/plain"
        assert rec["content"] == "hello world"
        assert "timestamp" in rec
        meta = rec["metadata"]
        assert meta["conversation_id"] == "c1"
        assert meta["conversation_title"] == "My Chat"
        assert meta["role"] == "user"
        assert meta["source"] == "openai"
        assert meta["message_id"] == "m1"

        # Check second record (assistant message)
        rec2 = records[1]
        assert rec2["content"] == "hi there"
        assert rec2["metadata"]["role"] == "assistant"
        assert rec2["metadata"]["model"] == "gpt-4"

    def test_readme_has_yaml_frontmatter(self, tmp_path):
        db_dir = self._import_conversation(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        content = (out_dir / "README.md").read_text()
        assert content.startswith("---\n")
        assert "name: llm-memex conversations archive" in content
        assert "1 conversations exported from llm-memex" in content
        assert "generator: llm-memex" in content
        assert "conversations.jsonl" in content

    def test_schema_yaml_has_metadata_keys(self, tmp_path):
        db_dir = self._import_conversation(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        content = (out_dir / "schema.yaml").read_text()
        assert "conversations:" in content
        assert "record_count: 2" in content
        assert "metadata_keys:" in content
        assert "role:" in content
        assert "type: string" in content
        assert "values:" in content

    def test_empty_export_produces_valid_output(self, tmp_path):
        """Exporting with no conversations should still produce valid files."""
        db_dir = tmp_path / "db"
        # Create an empty database by importing nothing — just init via export
        os.makedirs(db_dir, exist_ok=True)
        # Initialize DB with an import that we'll ignore — use direct DB
        from llm_memex.db import Database
        with Database(str(db_dir)) as db:
            pass  # just creates schema

        out_dir = tmp_path / "arkiv_out"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert (out_dir / "conversations.jsonl").exists()
        # JSONL should be empty
        content = (out_dir / "conversations.jsonl").read_text()
        assert content == ""


class TestCLIExportArchivedExclusion:
    """Soft-deleted (archived) conversations must not travel in a published
    export by default. This is the privacy contract: archiving is the user's
    soft delete, and a published bundle (arkiv, json, markdown) must deny
    archived conversations unless the caller explicitly opts in with
    ``--include-archived``. The HTML exporter already enforces this at the DB
    copy; these tests cover the record-emitting exporters via the shared load
    step in the export command.
    """

    def _import_two(self, tmp_path):
        """Import two conversations (one kept, one to be archived).

        The kept conversation's text is ``VISIBLE_TEXT`` and the archived
        one's is ``SECRET_DELETED_TEXT`` so leakage is easy to assert on.
        """
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([
            {
                "id": "keep", "title": "Keep Me",
                "create_time": 1700000000, "update_time": 1700000001,
                "mapping": {
                    "m1": {
                        "id": "m1", "parent": None, "children": [],
                        "message": {
                            "id": "m1", "author": {"role": "user"},
                            "content": {"parts": ["VISIBLE_TEXT"]},
                            "create_time": 1700000000,
                        },
                    },
                },
            },
            {
                "id": "arch", "title": "Archived One",
                "create_time": 1700000000, "update_time": 1700000002,
                "mapping": {
                    "m1": {
                        "id": "m1", "parent": None, "children": [],
                        "message": {
                            "id": "m1", "author": {"role": "user"},
                            "content": {"parts": ["SECRET_DELETED_TEXT"]},
                            "create_time": 1700000000,
                        },
                    },
                },
            },
        ]))
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--db", str(db_dir)],
            capture_output=True, text=True, check=True,
        )
        # Soft-delete (archive) the second conversation.
        from llm_memex.db import Database
        with Database(str(db_dir)) as db:
            db.update_conversation("arch", archived=True)
        return db_dir

    def test_arkiv_excludes_archived_by_default(self, tmp_path):
        db_dir = self._import_two(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        content = (out_dir / "conversations.jsonl").read_text()
        assert "VISIBLE_TEXT" in content
        assert "SECRET_DELETED_TEXT" not in content

    def test_arkiv_includes_archived_with_opt_in(self, tmp_path):
        db_dir = self._import_two(tmp_path)
        out_dir = tmp_path / "arkiv_out"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_dir),
             "--format", "arkiv", "--db", str(db_dir), "--include-archived"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        content = (out_dir / "conversations.jsonl").read_text()
        assert "VISIBLE_TEXT" in content
        assert "SECRET_DELETED_TEXT" in content

    def test_json_excludes_archived_by_default(self, tmp_path):
        db_dir = self._import_two(tmp_path)
        out_file = tmp_path / "out.json"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_file),
             "--format", "json", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        data = json.loads(out_file.read_text())
        ids = {c["id"] for c in data}
        assert "keep" in ids
        assert "arch" not in ids

    def test_markdown_excludes_archived_by_default(self, tmp_path):
        db_dir = self._import_two(tmp_path)
        out_file = tmp_path / "out.md"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out_file),
             "--format", "markdown", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        content = out_file.read_text()
        assert "VISIBLE_TEXT" in content
        assert "SECRET_DELETED_TEXT" not in content


class TestCLIExportLongecho:
    """``export --format longecho``: the exporter reads the database itself."""

    def _make_db(self, tmp_path):
        from datetime import datetime
        from llm_memex.db import Database
        from llm_memex.models import Conversation, Message, text_block
        db_dir = tmp_path / "db"
        when = datetime(2025, 6, 3, 8, 0)
        conv = Conversation("c1", when, when, title="Hello there", source="openai")
        conv.add_message(Message(id="m1", role="user", parent_id=None,
                                 content=[text_block("hi")]))
        with Database(str(db_dir)) as db:
            db.save_conversation(conv)
        return db_dir

    def test_export_longecho_end_to_end(self, tmp_path):
        db_dir = self._make_db(tmp_path)
        out = tmp_path / "out"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out),
             "--format", "longecho", "--db", str(db_dir), "--owner", "Ada"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "Exported 1 conversation(s)" in result.stdout
        assert "Ada" in (out / "README.md").read_text()

    def test_export_longecho_does_not_load_conversations(self, tmp_path, monkeypatch):
        import llm_memex.cli
        import llm_memex.db

        db_dir = self._make_db(tmp_path)
        out = tmp_path / "out"

        def boom(*args, **kwargs):
            raise AssertionError("the CLI must not load conversations for longecho")

        monkeypatch.setattr(llm_memex.db.Database, "query_conversations", boom)
        monkeypatch.setattr(sys, "argv", [
            "llm-memex", "export", str(out), "--format", "longecho",
            "--db", str(db_dir)])
        llm_memex.cli.main()
        assert (out / "SHA256SUMS").is_file()

    def test_export_longecho_refuses_foreign_dir(self, tmp_path):
        db_dir = self._make_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        (out / "README.md").write_text("# my own notes\n")
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(out),
             "--format", "longecho", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert result.stderr.startswith("Error: ")
        assert "generator" in result.stderr
        assert sorted(p.name for p in out.iterdir()) == ["README.md"]
        assert (out / "README.md").read_text() == "# my own notes\n"


class TestCLIShow:
    def _import_one(self, tmp_path):
        """Helper: import one conversation, return db_dir."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Show Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": ["m2"],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello world"]},
                        "create_time": 1700000000,
                    },
                },
                "m2": {
                    "id": "m2", "parent": "m1", "children": [],
                    "message": {
                        "id": "m2", "author": {"role": "assistant"},
                        "content": {"parts": ["hi there"]},
                        "create_time": 1700000001,
                        "metadata": {"model_slug": "gpt-4"},
                    },
                },
            },
        }]))
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        return db_dir

    def test_show_list(self, tmp_path):
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "c1" in result.stdout
        assert "Show Test" in result.stdout

    def test_show_conversation(self, tmp_path):
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "c1", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "# Show Test" in result.stdout
        assert "hello world" in result.stdout
        assert "hi there" in result.stdout

    def test_show_not_found(self, tmp_path):
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "nope", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "not found" in result.stderr


class TestCLIShowSearch:
    """Tests for memex show --search and empty-state messaging."""

    def _import_one(self, tmp_path):
        """Helper: import one conversation with searchable content, return db_dir."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Quantum Computing Chat",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["Tell me about quantum entanglement"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        return db_dir

    def test_empty_db_message(self, tmp_path):
        """Empty database shows 'No conversations found.' message."""
        db_dir = tmp_path / "empty_db"
        # Create an empty database first (show requires an existing DB)
        from llm_memex.db import Database
        with Database(str(db_dir)) as _db:
            pass
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "No conversations found." in result.stdout

    def test_search_with_match(self, tmp_path):
        """--search with matching term shows the conversation."""
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "--search", "quantum", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "c1" in result.stdout
        assert "Quantum Computing Chat" in result.stdout

    def test_search_no_match(self, tmp_path):
        """--search with no matching term shows appropriate message."""
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "--search", "xyznonexistent", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "No conversations matching 'xyznonexistent'." in result.stdout

    def test_search_ignored_when_id_given(self, tmp_path):
        """--search is ignored when a conversation ID is provided."""
        db_dir = self._import_one(tmp_path)
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "c1", "--search", "quantum", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        # Shows the specific conversation, not a search listing
        assert "# Quantum Computing Chat" in result.stdout


class TestCLIImportAssets:
    def test_import_with_assets(self, tmp_path):
        """Import OpenAI file with an image asset, verify it's copied and rendered."""
        from llm_memex.db import Database

        db_dir = tmp_path / "db"
        source_dir = tmp_path / "source"
        source_dir.mkdir()

        # Create a fake image file matching the asset_pointer
        img_file = source_dir / "file-img001-photo.png"
        img_file.write_bytes(b"\x89PNG fake image data")

        # Create OpenAI export with an image asset_pointer
        export_file = source_dir / "conversations.json"
        export_file.write_text(json.dumps([{
            "id": "c-media", "title": "Media Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": ["m2"],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["check out this image"]},
                        "create_time": 1700000000,
                    },
                },
                "m2": {
                    "id": "m2", "parent": "m1", "children": [],
                    "message": {
                        "id": "m2", "author": {"role": "assistant"},
                        "content": {"parts": [
                            {"asset_pointer": "file-service://file-img001",
                             "content_type": "image_asset_pointer"},
                        ]},
                        "create_time": 1700000001,
                    },
                },
            },
        }]))

        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import",
             str(export_file), "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Imported 1 conversation" in result.stdout

        # Verify assets directory was created with the image
        assets_dir = db_dir / "assets"
        assert assets_dir.exists()
        asset_files = list(assets_dir.iterdir())
        assert len(asset_files) == 1
        assert asset_files[0].read_bytes() == b"\x89PNG fake image data"

        # Verify `memex show` renders the image as markdown
        show_result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show", "c-media", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert show_result.returncode == 0
        assert "![" in show_result.stdout

    def test_import_no_copy_assets_flag(self, tmp_path):
        """--no-copy-assets skips asset copying."""
        db_dir = tmp_path / "db"
        export_file = tmp_path / "export.json"
        export_file.write_text(json.dumps([{
            "id": "c1", "title": "Test",
            "create_time": 1700000000, "update_time": 1700000001,
            "mapping": {
                "m1": {
                    "id": "m1", "parent": None, "children": [],
                    "message": {
                        "id": "m1", "author": {"role": "user"},
                        "content": {"parts": ["hello"]},
                        "create_time": 1700000000,
                    },
                },
            },
        }]))
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", str(export_file),
             "--no-copy-assets", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        # Assets directory should not exist (no media to copy, but flag works)
        assert not (db_dir / "assets").exists()


class TestCLIListFormats:
    def test_import_list_formats(self):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", "--list-formats"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Available import formats:" in result.stdout
        # Check all built-in importers are listed
        for name in ("openai", "anthropic", "gemini", "claude_code"):
            assert name in result.stdout

    def test_export_list_formats(self):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", "--list-formats"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Available export formats:" in result.stdout
        # Check all built-in exporters are listed (json_export.py → json)
        for name in ("json", "markdown", "html"):
            assert name in result.stdout

    def test_import_unknown_format_shows_available(self):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", "/dev/null",
             "--format", "nonexistent"],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "unknown format" in result.stderr
        assert "openai" in result.stderr  # lists available formats

    def test_import_unknown_format_without_file(self):
        """Bad --format should error about the format, not about missing file."""
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", "--format", "bogus"],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "unknown format" in result.stderr
        assert "file" not in result.stderr.lower()  # not a "missing file" error

    def test_export_unknown_format_shows_available(self, tmp_path):
        db_dir = tmp_path / "db"
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(tmp_path / "out.txt"),
             "--format", "nonexistent", "--db", str(db_dir)],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "unknown export format" in result.stderr
        assert "json" in result.stderr  # lists available formats

    def test_import_list_formats_without_file(self):
        """--list-formats should work without providing a file argument."""
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "import", "--list-formats"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Available import formats:" in result.stdout

    def test_export_list_formats_without_output(self):
        """--list-formats should work without providing an output argument."""
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", "--list-formats"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "Available export formats:" in result.stdout


class TestDiscoverFormats:
    """Unit tests for _discover_formats, _discover_importers, _discover_exporters."""

    def test_discover_importers_returns_all_builtins(self):
        from llm_memex.cli import _discover_importers
        importers = _discover_importers()
        assert "openai" in importers
        assert "anthropic" in importers
        assert "gemini" in importers
        assert "claude_code" in importers

    def test_discover_importers_have_descriptions(self):
        from llm_memex.cli import _discover_importers
        importers = _discover_importers()
        for name, info in importers.items():
            assert info["description"], f"Importer {name} has no description"

    def test_discover_exporters_returns_all_builtins(self):
        from llm_memex.cli import _discover_exporters
        exporters = _discover_exporters()
        assert "json" in exporters
        assert "markdown" in exporters
        assert "html" in exporters

    def test_discover_exporters_strips_suffix(self):
        """json_export.py should be discovered as 'json', not 'json_export'."""
        from llm_memex.cli import _discover_exporters
        exporters = _discover_exporters()
        assert "json" in exporters
        assert "json_export" not in exporters

    def test_discover_exporters_have_descriptions(self):
        from llm_memex.cli import _discover_exporters
        exporters = _discover_exporters()
        for name, info in exporters.items():
            assert info["description"], f"Exporter {name} has no description"

    def test_discover_formats_skips_underscored_files(self):
        from llm_memex.cli import _discover_importers
        importers = _discover_importers()
        # __init__.py should not appear
        assert "__init__" not in importers

    def test_user_plugin_directory(self, tmp_path, monkeypatch):
        """User plugins from ~/.memex/importers/ are discovered."""
        from llm_memex.cli import _discover_formats
        user_dir = tmp_path / "user_importers"
        user_dir.mkdir()
        # Write a minimal importer plugin
        plugin = user_dir / "custom.py"
        plugin.write_text(
            '"""Custom test importer."""\n'
            'def detect(f): return False\n'
            'def import_path(f): return []\n'
        )
        builtin_dir = tmp_path / "empty_builtins"
        builtin_dir.mkdir()
        formats = _discover_formats(builtin_dir, user_dir, ("detect", "import_path"))
        assert "custom" in formats
        assert "Custom test importer." in formats["custom"]["description"]

    def test_builtins_are_the_imported_modules(self):
        """Built-in importers are imported by name (llm-A item 7), so the
        module the CLI runs is the one ``import`` gives (one IMPORTER_REVISION,
        one set of module globals)."""
        from llm_memex.cli import _discover_importers
        from llm_memex.importers import codex, openai
        importers = _discover_importers()
        assert importers["openai"]["module"] is openai
        assert importers["codex"]["module"] is codex

    def test_a_plugin_that_fails_to_load_is_reported(self, tmp_path, capsys):
        from llm_memex.cli import _discover_formats
        user_dir = tmp_path / "user_importers"
        user_dir.mkdir()
        (user_dir / "broken.py").write_text("raise ImportError('needs foo')\n")
        (user_dir / "fine.py").write_text(
            "def detect(f): return False\ndef import_path(f): return []\n")
        builtin_dir = tmp_path / "empty_builtins"
        builtin_dir.mkdir()
        formats = _discover_formats(builtin_dir, user_dir, ("detect", "import_path"))
        assert set(formats) == {"fine"}
        err = capsys.readouterr().err
        assert "could not load plugin" in err and "broken.py" in err
        assert "ImportError: needs foo" in err


class TestCLIMissingDb:
    """Test that mistyped --db paths produce clear errors, not silent no-ops."""

    def test_show_missing_db_errors(self, tmp_path):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "show",
             "--db", str(tmp_path / "nonexistent")],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "database not found" in result.stderr.lower()

    def test_export_missing_db_errors(self, tmp_path):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "export", str(tmp_path / "out.md"),
             "--format", "markdown", "--db", str(tmp_path / "nonexistent")],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "database not found" in result.stderr.lower()

    def test_run_missing_db_errors(self, tmp_path):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex", "run", "enrich_trivial",
             "--db", str(tmp_path / "nonexistent")],
            capture_output=True, text=True,
        )
        assert result.returncode == 1
        assert "database not found" in result.stderr.lower()


class TestCLIHelp:
    def test_no_command_shows_help(self):
        result = _run_cli(
            [sys.executable, "-m", "llm_memex"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "usage:" in result.stdout.lower() or "llm-memex" in result.stdout.lower()


class TestCliConfigCache:
    def test_load_cli_config_is_env_aware(self, tmp_path, monkeypatch):
        """_load_cli_config must not serve a stale config after MEMEX_CONFIG
        changes within the process (ARCH-7)."""
        from llm_memex import cli
        if hasattr(cli._load_cli_config, "_cache"):
            del cli._load_cli_config._cache
        try:
            a = tmp_path / "a.yaml"
            a.write_text("primary: aaa\ndatabases: {aaa: {path: /tmp/a}}\n")
            b = tmp_path / "b.yaml"
            b.write_text("primary: bbb\ndatabases: {bbb: {path: /tmp/b}}\n")
            monkeypatch.setenv("MEMEX_CONFIG", str(a))
            cfg_a = cli._load_cli_config()
            monkeypatch.setenv("MEMEX_CONFIG", str(b))
            cfg_b = cli._load_cli_config()
            assert cfg_a["primary"] == "aaa"
            assert cfg_b["primary"] == "bbb"
        finally:
            if hasattr(cli._load_cli_config, "_cache"):
                del cli._load_cli_config._cache


def _gpt_node(node_id, parent, role, text):
    return {"id": node_id, "parent": parent, "children": [], "message": {
        "id": node_id, "author": {"role": role},
        "content": {"content_type": "text", "parts": [text]}, "create_time": 1700000000,
    }}


def _gpt_export(conv_id, nodes, update_time=1700000100):
    mapping = {"root": {"id": "root", "parent": None, "children": [], "message": None}}
    mapping.update({n["id"]: n for n in nodes})
    return [{"id": conv_id, "title": conv_id, "create_time": 1700000000,
             "update_time": update_time, "mapping": mapping}]


def _run_import(*args):
    return _run_cli([sys.executable, "-m", "llm_memex", "import", *map(str, args)],
                          capture_output=True, text=True)


class TestOpenAIReimportKeepsHistory:
    """The current ChatGPT export omits system and tool nodes and re-links the
    tree around them. Importing it must not delete what an earlier export held."""

    def _older_then_newer(self, tmp_path):
        db_dir = tmp_path / "db"
        older = tmp_path / "older.json"
        older.write_text(json.dumps(_gpt_export("c", [
            _gpt_node("u1", "root", "user", "question"),
            _gpt_node("t1", "u1", "tool", "tool output"),
            _gpt_node("a1", "t1", "assistant", "answer"),
        ])))
        assert _run_import(older, "--db", db_dir).returncode == 0
        newer = tmp_path / "newer.json"
        newer.write_text(json.dumps(_gpt_export("c", [
            _gpt_node("u1", "root", "user", "question"),
            _gpt_node("a1", "u1", "assistant", "answer"),  # re-linked past t1
            _gpt_node("u2", "a1", "user", "follow up"),
        ], update_time=1700000200)))
        return db_dir, newer

    def test_missing_messages_stay_and_tree_stays_whole(self, tmp_path):
        from llm_memex.db import Database
        db_dir, newer = self._older_then_newer(tmp_path)
        assert _run_import(newer, "--db", db_dir).returncode == 0
        with Database(str(db_dir)) as db:
            conv = db.load_conversation("c")
        assert set(conv.messages) == {"u1", "t1", "a1", "u2"}
        assert conv.messages["a1"].parent_id == "t1"
        assert conv.messages["u2"].parent_id == "a1"
        assert [m.id for m in conv.get_all_paths()[0]] == ["u1", "t1", "a1", "u2"]
        assert len(conv.get_all_paths()) == 1
        assert conv.message_count == 4

    def test_second_import_of_same_export_is_unchanged(self, tmp_path):
        db_dir, newer = self._older_then_newer(tmp_path)
        assert _run_import(newer, "--db", db_dir).returncode == 0
        again = _run_import(newer, "--db", db_dir)
        assert "1 unchanged" in again.stdout or "(1 unchanged)" in again.stdout

    def test_notes_on_kept_messages_survive(self, tmp_path):
        from llm_memex.db import Database
        db_dir, newer = self._older_then_newer(tmp_path)
        with Database(str(db_dir)) as db:
            db.add_note(conversation_id="c", message_id="t1", text="on the tool output")
        assert _run_import(newer, "--db", db_dir).returncode == 0
        with Database(str(db_dir)) as db:
            rows = db.execute_sql("SELECT message_id, conversation_id FROM notes")
        assert rows == [{"message_id": "t1", "conversation_id": "c"}]


class TestImportExportZip:
    def test_zip_and_directory_import_the_same(self, tmp_path):
        import zipfile
        from llm_memex.db import Database
        bundle = tmp_path / "chatgpt-export-data.zip"
        with zipfile.ZipFile(bundle, "w") as z:
            for index in range(2):
                z.writestr(f"conversations-00{index}.json", json.dumps(_gpt_export(
                    f"c{index}", [_gpt_node("m", "root", "user", "hi")])))
            z.writestr("export_manifest.json", "{}")
            z.writestr("shared_conversations.json", json.dumps(
                [{"conversation_id": "c0", "id": "s", "title": "t", "is_anonymous": True}]))
            z.writestr("file_a.dat", b"x")
        db_dir = tmp_path / "db"
        result = _run_import(bundle, "--db", db_dir)
        assert result.returncode == 0, result.stderr
        with Database(str(db_dir)) as db:
            rows = db.execute_sql(
                "SELECT c.id, c.source, p.source_file, p.source_format FROM conversations c "
                "JOIN provenance p ON p.conversation_id = c.id ORDER BY c.id")
        assert [r["id"] for r in rows] == ["c0", "c1"]
        assert {r["source"] for r in rows} == {"openai"}
        assert {r["source_file"] for r in rows} == {str(bundle)}
        assert {r["source_format"] for r in rows} == {"openai-export/2"}

    def test_zip_without_a_platform_export_is_refused(self, tmp_path):
        import zipfile
        bundle = tmp_path / "other.zip"
        with zipfile.ZipFile(bundle, "w") as z:
            z.writestr("README.md", "not an export")
        result = _run_import(bundle, "--db", tmp_path / "db")
        assert result.returncode == 1
        assert "no importer found" in result.stderr


def _write_openai_export(path, conv_id="c1", text="hello"):
    path.write_text(json.dumps([{
        "id": conv_id, "title": "T",
        "create_time": 1700000000, "update_time": 1700000001,
        "mapping": {"m1": {
            "id": "m1", "parent": None, "children": [],
            "message": {"id": "m1", "author": {"role": "user"},
                        "content": {"parts": [text]}, "create_time": 1700000000},
        }},
    }]))
    return path


class TestCLIDbResolution:
    """llm-A-B14: an unknown bare --db name is an error, never a new database
    under the current directory (under cron, cwd is $HOME)."""

    def test_unknown_bare_name_is_an_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        export_file = _write_openai_export(tmp_path / "export.json")
        result = _run_cli([*_CLI_PREFIX, "import", str(export_file),
                           "--db", "claude_code"])
        assert result.returncode == 1
        assert "unknown database 'claude_code'" in result.stderr
        assert "./claude_code" in result.stderr
        assert not (tmp_path / "claude_code").exists()

    def test_hostile_name_is_quoted_in_the_suggested_path(self, tmp_path, monkeypatch):
        """D13: the suggested ./NAME is shell-quoted, so pasting it runs no
        part of the name. D15: the line is then made terminal-safe (the
        newline becomes U+FFFD), and the shown form is still one word."""
        import shlex

        from llm_memex._display import display

        monkeypatch.chdir(tmp_path)
        hostile = "x'; touch pwned; $(id)\nrm -rf ~\x1b[2J"
        result = _run_cli([*_CLI_PREFIX, "show", "--db", hostile])
        assert result.returncode == 1
        shown = display(shlex.quote("./" + hostile))
        assert f"such as {shown} to create" in result.stderr
        assert shlex.split(shown) == [display("./" + hostile)]
        assert "\x1b" not in result.stderr
        assert result.stderr.count("\n") == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == []

    def test_unknown_bare_name_errors_for_show_and_export(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        for argv in (["show", "--db", "nosuch"],
                     ["export", str(tmp_path / "out.md"), "--db", "nosuch"]):
            result = _run_cli([*_CLI_PREFIX, *argv])
            assert result.returncode == 1
            assert "unknown database 'nosuch'" in result.stderr
        assert not (tmp_path / "nosuch").exists()

    def test_configured_name_resolves(self, tmp_path, _isolated_home):
        db_dir = tmp_path / "named-db"
        cfg = _isolated_home / ".memex" / "config.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(f"databases:\n  work:\n    path: {db_dir}\n")
        export_file = _write_openai_export(tmp_path / "export.json")
        result = _run_cli([*_CLI_PREFIX, "import", str(export_file), "--db", "work"])
        assert result.returncode == 0, result.stderr
        assert (db_dir / "conversations.db").exists()

    def test_explicit_relative_path_creates_a_database(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        export_file = _write_openai_export(tmp_path / "export.json")
        result = _run_cli([*_CLI_PREFIX, "import", str(export_file), "--db", "./newdb"])
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "newdb" / "conversations.db").exists()

    def test_existing_directory_by_bare_name(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "mydb").mkdir()
        export_file = _write_openai_export(tmp_path / "export.json")
        result = _run_cli([*_CLI_PREFIX, "import", str(export_file), "--db", "mydb"])
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "mydb" / "conversations.db").exists()

    def test_config_edit_is_seen_within_one_process(self, tmp_path, _isolated_home):
        from llm_memex import cli
        cfg = _isolated_home / ".memex" / "config.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("databases:\n  a:\n    path: /tmp/a\n")
        assert "a" in cli._load_cli_config()["databases"]
        cfg.write_text("databases:\n  b:\n    path: /tmp/b\n")
        os.utime(cfg, ns=(1, 1))  # a different mtime even on coarse clocks
        assert "b" in cli._load_cli_config()["databases"]


class TestCLIUnknownArguments:
    """llm-B10: misspelled flags are errors; `run` still forwards its flags."""

    def _db_with_conv(self, tmp_path):
        db_dir = tmp_path / "db"
        export_file = _write_openai_export(tmp_path / "export.json")
        _run_cli([*_CLI_PREFIX, "import", str(export_file), "--db", str(db_dir)],
                 check=True)
        return db_dir

    def test_export_typo_is_an_error_and_writes_nothing(self, tmp_path):
        db_dir = self._db_with_conv(tmp_path)
        out = tmp_path / "site"
        result = _run_cli([*_CLI_PREFIX, "export", str(out), "--format", "html",
                           "--no_notes", "--db", str(db_dir)])
        assert result.returncode == 2
        assert "unrecognized arguments: --no_notes" in result.stderr
        assert not out.exists()

    def test_import_extra_positional_is_an_error(self, tmp_path):
        export_file = _write_openai_export(tmp_path / "export.json")
        db_dir = tmp_path / "db"
        result = _run_cli([*_CLI_PREFIX, "import", str(export_file), "extra",
                           "--db", str(db_dir)])
        assert result.returncode == 2
        assert "unrecognized arguments: extra" in result.stderr
        assert not db_dir.exists()

    def test_top_level_db_before_command_is_an_error(self, tmp_path):
        result = _run_cli([*_CLI_PREFIX, "show", "--db", str(tmp_path), "--bogus"])
        assert result.returncode == 2
        assert "--bogus" in result.stderr

    def test_run_without_script_rejects_leftovers(self):
        result = _run_cli([*_CLI_PREFIX, "run", "--bogus"])
        assert result.returncode == 2

    def test_run_forwards_flags_after_the_script_name(self, tmp_path):
        from llm_memex.db import Database
        db_dir = self._db_with_conv(tmp_path)
        result = _run_cli([*_CLI_PREFIX, "run", "note", "add", "--conv", "c1",
                           "margin", "words", "--apply", "--db", str(db_dir)])
        assert result.returncode == 0, result.stderr
        with Database(str(db_dir), readonly=True) as db:
            notes = db.get_notes(conversation_id="c1")
        assert [n["text"] for n in notes] == ["margin words"]

    def test_run_script_parser_still_rejects_its_own_typos(self, tmp_path):
        db_dir = self._db_with_conv(tmp_path)
        result = _run_cli([*_CLI_PREFIX, "run", "note", "list", "--conv", "c1",
                           "--bogus", "--db", str(db_dir)])
        assert result.returncode == 2


# ── arkiv import safety (llm-B1, llm-A-B5, llm-A-M1, llm-B-M1) ──────────


def _seed_full_fidelity_db(db_dir):
    """A conversation an arkiv bundle cannot represent: thinking and tool
    blocks, a branch, provenance, plus a message note and a conversation
    note. Returns nothing; the DB is closed."""
    from datetime import datetime, timezone

    from llm_memex.db import Database
    from llm_memex.models import (
        Conversation, Message, text_block, thinking_block, tool_use_block,
    )

    def t(minute):
        return datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc)

    conv = Conversation(id="c1", created_at=t(0), updated_at=t(3), title="t",
                        source="claude_code")
    conv.add_message(Message(id="a", role="user", content=[text_block("q")],
                             created_at=t(1)))
    conv.add_message(Message(
        id="b", role="assistant", parent_id="a", created_at=t(2),
        content=[thinking_block("hmm"), text_block("ans"),
                 tool_use_block("t1", "Bash", {"cmd": "ls"})]))
    conv.add_message(Message(id="b2", role="assistant", parent_id="a",
                             content=[text_block("alt branch")], created_at=t(3)))
    with Database(str(db_dir)) as db:
        db.save_conversation(conv)
        db.save_provenance("c1", source_type="claude_code_full",
                           source_file="/synthetic/s.jsonl")
        db.add_note(conversation_id="c1", message_id="b", text="message note")
        db.add_note(conversation_id="c1", text="conversation note")


def _shape(db_dir):
    from llm_memex.db import Database
    with Database(str(db_dir), readonly=True) as db:
        conv = db.load_conversation("c1")
        return {
            "messages": {m.id: (m.parent_id, [b["type"] for b in m.content])
                         for m in conv.messages.values()},
            "paths": len(conv.get_all_paths()),
            "provenance": [p["source_type"] for p in db.get_provenance("c1")],
        }


def _internal_metadata_keys(db_dir):
    """Every stored metadata key that starts with ``_arkiv``."""
    from llm_memex.db import Database
    keys = []
    with Database(str(db_dir), readonly=True) as db:
        for table in ("conversations", "messages"):
            for row in db.conn.execute(f"SELECT metadata FROM {table}"):
                meta = json.loads(row["metadata"] or "{}")
                keys += [k for k in meta if k.startswith("_arkiv")]
    return keys


def _note_texts(db_dir):
    from llm_memex.db import Database
    with Database(str(db_dir), readonly=True) as db:
        return sorted(n["text"] for n in db.get_notes())


class TestArkivImportSafety:
    def _bundle(self, tmp_path):
        db_dir = tmp_path / "db"
        _seed_full_fidelity_db(db_dir)
        bundle = tmp_path / "bundle"
        _run_cli([*_CLI_PREFIX, "export", str(bundle), "--format", "arkiv",
                  "--db", str(db_dir)], check=True)
        return db_dir, bundle

    def test_import_without_merge_onto_existing_ids_is_refused(self, tmp_path):
        """What the bundle README used to tell readers to run: it flattened
        the stored conversation and dropped its provenance."""
        db_dir, bundle = self._bundle(tmp_path)
        before = _shape(db_dir)
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--db", str(db_dir)])
        assert result.returncode == 1
        assert "already exist" in result.stderr
        assert "--merge" in result.stderr and "--force" in result.stderr
        assert "lossy copy (text only: no tool calls" in result.stderr
        assert _shape(db_dir) == before
        assert before["paths"] == 2
        assert before["provenance"] == ["claude_code_full"]
        assert _internal_metadata_keys(db_dir) == []

    def test_refusal_writes_nothing_even_for_new_ids(self, tmp_path):
        from llm_memex.db import Database
        from llm_memex.importers.arkiv import import_path
        db_dir, bundle = self._bundle(tmp_path)
        # A second bundle conversation the DB does not have yet.
        lines = (bundle / "conversations.jsonl").read_text().splitlines()
        extra = json.loads(lines[0])
        extra["metadata"]["conversation_id"] = "c-new"
        extra["metadata"]["message_id"] = "x"
        (bundle / "conversations.jsonl").write_text(
            "\n".join(lines + [json.dumps(extra)]) + "\n")
        assert {c.id for c in import_path(str(bundle))} == {"c1", "c-new"}
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--db", str(db_dir)])
        assert result.returncode == 1
        assert "1 of 2 conversation(s)" in result.stderr
        with Database(str(db_dir), readonly=True) as db:
            assert db.load_conversation("c-new") is None

    def test_force_replaces_without_leaking_side_channels(self, tmp_path):
        db_dir, bundle = self._bundle(tmp_path)
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--force",
                           "--db", str(db_dir)])
        assert result.returncode == 0, result.stderr
        assert _internal_metadata_keys(db_dir) == []
        assert _note_texts(db_dir) == ["conversation note", "message note"]

    def test_merge_onto_source_keeps_it_whole(self, tmp_path):
        db_dir, bundle = self._bundle(tmp_path)
        before = _shape(db_dir)
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--merge",
                           "--db", str(db_dir)])
        assert result.returncode == 0, result.stderr
        assert _shape(db_dir) == before
        assert _internal_metadata_keys(db_dir) == []

    def test_merge_into_fresh_db_materializes_notes_without_keys(self, tmp_path):
        _, bundle = self._bundle(tmp_path)
        fresh = tmp_path / "fresh"
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--merge",
                           "--db", str(fresh)])
        assert result.returncode == 0, result.stderr
        assert _note_texts(fresh) == ["conversation note", "message note"]
        assert _internal_metadata_keys(fresh) == []

    def test_plain_import_into_fresh_db_materializes_notes(self, tmp_path):
        """Without --merge the notes used to stay in metadata only."""
        _, bundle = self._bundle(tmp_path)
        fresh = tmp_path / "fresh"
        result = _run_cli([*_CLI_PREFIX, "import", str(bundle), "--db", str(fresh)])
        assert result.returncode == 0, result.stderr
        assert _note_texts(fresh) == ["conversation note", "message note"]
        assert _internal_metadata_keys(fresh) == []

    def test_deleted_note_text_does_not_survive_in_metadata(self, tmp_path):
        from llm_memex.db import Database
        _, bundle = self._bundle(tmp_path)
        fresh = tmp_path / "fresh"
        _run_cli([*_CLI_PREFIX, "import", str(bundle), "--merge",
                  "--db", str(fresh)], check=True)
        with Database(str(fresh)) as db:
            for note in db.get_notes():
                db.delete_note(note["id"])
        with Database(str(fresh), readonly=True) as db:
            stored = [r["metadata"] for t in ("conversations", "messages")
                      for r in db.conn.execute(f"SELECT metadata FROM {t}")]
        assert not any("note" in (m or "") for m in stored)

    def test_recursive_import_skips_a_refused_file_and_exits_1(self, tmp_path):
        db_dir, bundle = self._bundle(tmp_path)
        walk = tmp_path / "walk"
        (walk / "sub").mkdir(parents=True)
        (walk / "sub" / "copy.jsonl").write_text(
            (bundle / "conversations.jsonl").read_text())
        _write_openai_export(walk / "other.json", conv_id="c-other")
        before = _shape(db_dir)
        result = _run_cli([*_CLI_PREFIX, "import", str(walk), "-r",
                           "--db", str(db_dir)])
        assert result.returncode == 1
        assert "skipped" in result.stderr and "copy.jsonl" in result.stderr
        assert "Imported 1 conversation(s)" in result.stdout
        assert _shape(db_dir) == before


class TestImporterDiscoveryOnce:
    def test_recursive_import_discovers_importers_once(self, tmp_path, monkeypatch):
        """llm-A-P9: discovery executes every importer module; a recursive
        import used to repeat it for every file."""
        from llm_memex import cli
        calls = []
        real = cli._discover_importers
        monkeypatch.setattr(cli, "_discover_importers",
                            lambda: calls.append(1) or real())
        walk = tmp_path / "walk"
        walk.mkdir()
        for i in range(4):
            _write_openai_export(walk / f"e{i}.json", conv_id=f"c{i}")
            (walk / f"junk{i}.txt").write_text("not an export")
        result = _run_cli([*_CLI_PREFIX, "import", str(walk), "-r",
                           "--db", str(tmp_path / "db")])
        assert result.returncode == 0, result.stderr
        assert "Imported 4 conversation(s) from 4 file(s)" in result.stdout
        assert len(calls) == 1


# ── keep_missing_messages: corrected parents (llm-A-B6) ─────────────────


def _tree_conv(parents, rev, conv_id="t1", source_hash=None):
    """A conversation with messages ``{id: parent}`` in insertion order,
    provenance stamped with importer revision *rev* and *source_hash*
    (default ``h<rev>``), accumulating."""
    from datetime import datetime, timezone

    from llm_memex.models import Conversation, Message, text_block
    conv = Conversation(id=conv_id, title="x",
                        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                        updated_at=datetime(2026, 1, 1, 0, 9, tzinfo=timezone.utc))
    for i, (mid, parent) in enumerate(parents.items()):
        conv.add_message(Message(
            id=mid, role="user" if i % 2 == 0 else "assistant",
            content=[text_block(mid)], parent_id=parent,
            created_at=datetime(2026, 1, 1, 0, i, tzinfo=timezone.utc)))
    conv.metadata["_provenance"] = {
        "source_type": "x", "importer_version": f"x@{rev}",
        "source_hash": source_hash or f"h{rev}", "keep_missing_messages": True,
    }
    return conv


class TestKeepMissingParents:
    def _save(self, tmp_path, db, conv):
        import types

        from llm_memex.cli import _save_convs
        args = types.SimpleNamespace(db=str(tmp_path / "db"), merge=False,
                                     force=False, no_copy_assets=True)
        return _save_convs([conv], tmp_path, args, db)

    def _parents(self, db, conv_id="t1"):
        conv = db.load_conversation(conv_id)
        return {m.id: m.parent_id for m in conv.messages.values()}, conv

    def test_importer_fix_corrects_a_stored_parent(self, tmp_path):
        """The audit repro: rev 1 parented c on b; rev 2 says c branches off a."""
        from llm_memex.db import Database
        with Database(str(tmp_path / "db")) as db:
            self._save(tmp_path, db, _tree_conv({"a": None, "b": "a", "c": "b"}, 1))
            result = self._save(tmp_path, db,
                                _tree_conv({"a": None, "b": "a", "c": "a"}, 2))
            parents, conv = self._parents(db)
        assert result == (1, 0)
        assert parents == {"a": None, "b": "a", "c": "a"}
        assert len(conv.get_all_paths()) == 2

    def test_parent_change_counts_as_change_for_a_subset(self, tmp_path):
        """A shorter read that also moves a parent is not a 'preserved
        superset' to skip: the correction must be saved.

        Same importer revision, new source hash: only the change count can
        tell this read from a preserved superset (a new revision alone
        already defeats both unchanged checks)."""
        from llm_memex.db import Database
        with Database(str(tmp_path / "db")) as db:
            self._save(tmp_path, db,
                       _tree_conv({"a": None, "b": "a", "c": "b", "d": "c"}, 1,
                                  source_hash="h1"))
            result = self._save(tmp_path, db,
                                _tree_conv({"a": None, "b": "a", "c": "a"}, 1,
                                           source_hash="h2"))
            parents, _ = self._parents(db)
        assert result == (1, 0)
        assert parents == {"a": None, "b": "a", "c": "a", "d": "c"}

    def test_truncated_read_keeps_stored_parents(self, tmp_path):
        """Incoming parent missing from the read (pruned head) or None: the
        stored parent stays."""
        from llm_memex.db import Database
        with Database(str(tmp_path / "db")) as db:
            self._save(tmp_path, db, _tree_conv({"a": None, "b": "a", "c": "b"}, 1))
            self._save(tmp_path, db, _tree_conv({"c": "b", "e": "c"}, 2))
            self._save(tmp_path, db, _tree_conv({"b": None, "f": "b"}, 3))
            parents, conv = self._parents(db)
        assert parents == {"a": None, "b": "a", "c": "b", "e": "c", "f": "b"}
        assert {m.id for p in conv.get_all_paths() for m in p} == set(parents)

    def test_relinked_around_omitted_node_keeps_tree_whole(self, tmp_path):
        """openai-export/2 drops system/tool nodes and re-links around them;
        the preserved node keeps its place instead of becoming a stray leaf."""
        from llm_memex.db import Database
        with Database(str(tmp_path / "db")) as db:
            self._save(tmp_path, db,
                       _tree_conv({"r": None, "sys": "r", "u": "sys", "a": "u"}, 1))
            self._save(tmp_path, db, _tree_conv({"r": None, "u": "r", "a": "u"}, 2))
            parents, conv = self._parents(db)
        assert parents == {"r": None, "sys": "r", "u": "sys", "a": "u"}
        assert len(conv.get_all_paths()) == 1

    def test_mixed_readings_never_close_a_cycle(self, tmp_path):
        from llm_memex.db import Database
        with Database(str(tmp_path / "db")) as db:
            self._save(tmp_path, db, _tree_conv({"a": None, "b": "a"}, 1))
            # Contradictory read: a under b, b a root. Taking a's incoming
            # parent while b keeps its stored one would loop a <-> b.
            self._save(tmp_path, db, _tree_conv({"a": "b", "b": None}, 2))
            parents, conv = self._parents(db)
        assert parents == {"a": None, "b": "a"}
        assert {m.id for p in conv.get_all_paths() for m in p} == {"a", "b"}


class TestUndoParentCycles:
    """The cycle guard on its own: *messages* holds the merged parents,
    *retaken* the stored parent of every message whose incoming parent won."""

    @staticmethod
    def _run(parents, retaken):
        import types

        from llm_memex.cli import _undo_parent_cycles
        messages = {mid: types.SimpleNamespace(parent_id=p) for mid, p in parents.items()}
        _undo_parent_cycles(messages, retaken)
        return {mid: m.parent_id for mid, m in messages.items()}

    def test_a_corrected_parent_leading_into_a_loop_is_kept(self):
        """Only the loop's own incoming parents are reverted. d's corrected
        parent a closes no loop, so it stays, even when d is walked first."""
        retaken = {"d": "b", "a": None}
        parents = self._run({"d": "a", "a": "b", "b": "a"}, retaken)
        assert parents == {"d": "a", "a": None, "b": "a"}
        assert retaken == {"d": "b"}

    def test_a_loop_formed_by_a_revert_is_undone_too(self):
        """Reverting a to its stored parent c meets c's incoming parent a:
        that second loop is found on the same walk and undone."""
        retaken = {"a": "c", "c": None}
        parents = self._run({"a": "b", "b": "a", "c": "a"}, retaken)
        assert parents == {"a": "c", "b": "a", "c": None}
        assert retaken == {}

    def test_a_loop_without_incoming_parents_is_left_alone(self):
        retaken = {"x": "a"}
        parents = self._run({"a": "b", "b": "a", "x": "b"}, retaken)
        assert parents == {"a": "b", "b": "a", "x": "b"}
        assert retaken == {"x": "a"}

    def test_a_long_reparented_chain_is_checked_in_linear_time(self):
        """An IMPORTER_REVISION bump that moves every parent of a long thread
        (live Codex threads exceed 50k messages). The old guard walked to the
        root from every moved message: about 36 s at 20k."""
        import time
        n = 20_000
        ids = [f"m{i}" for i in range(n)]
        parents = {ids[0]: None, **{ids[i]: ids[i - 1] for i in range(1, n)}}
        retaken = {mid: None for mid in reversed(ids[1:])}
        start = time.perf_counter()
        result = self._run(parents, retaken)
        assert time.perf_counter() - start < 1.0
        assert result == parents and len(retaken) == n - 1


# ── claude_code_history: pastes whose cache file is gone (llm-A-B3) ─────


class TestHistoryPasteCacheLoss:
    T0 = 1767225600000

    def _entry(self, display, ts, pasted=None):
        return {"display": display, "pastedContents": pasted or {},
                "timestamp": ts, "project": "/p", "sessionId": "s1"}

    def _setup(self, tmp_path, pastes):
        home = tmp_path / "claude"
        (home / "paste-cache").mkdir(parents=True)
        pasted = {}
        for n, (digest, text) in enumerate(pastes.items(), start=1):
            (home / "paste-cache" / f"{digest}.txt").write_text(text)
            pasted[str(n)] = {"id": n, "type": "text", "contentHash": digest}
        hist = home / "history.jsonl"
        hist.write_text(json.dumps(self._entry("look at [Pasted text #1]", self.T0,
                                               pasted)) + "\n")
        return home, hist

    def _import(self, hist, db_dir, *extra):
        return _run_cli([*_CLI_PREFIX, "import", str(hist), "--format",
                         "claude_code_history", "--db", str(db_dir), *extra])

    def _blocks(self, db_dir):
        from llm_memex.db import Database
        with Database(str(db_dir), readonly=True) as db:
            conv = db.load_conversation("history:s1")
            return [[b["text"] for b in m.content] for m in conv.messages.values()]

    def test_resumed_session_keeps_paste_whose_cache_was_cleaned(self, tmp_path):
        """The audit repro: the cache file is cleaned, then the session
        resumes, so the conversation is re-imported."""
        home, hist = self._setup(tmp_path, {"abc": "PASTED SYNTHETIC TEXT"})
        db_dir = tmp_path / "db"
        assert self._import(hist, db_dir).returncode == 0
        assert self._blocks(db_dir) == [["look at [Pasted text #1]",
                                         "PASTED SYNTHETIC TEXT"]]
        (home / "paste-cache" / "abc.txt").unlink()
        with hist.open("a") as f:
            f.write(json.dumps(self._entry("follow-up prompt", self.T0 + 60000)) + "\n")
        result = self._import(hist, db_dir)
        assert result.returncode == 0, result.stderr
        assert "Imported 1 conversation(s)" in result.stdout
        assert self._blocks(db_dir) == [
            ["look at [Pasted text #1]", "PASTED SYNTHETIC TEXT"],
            ["follow-up prompt"],
        ]
        # A forced re-import (as after an IMPORTER_REVISION bump) too.
        assert self._import(hist, db_dir, "--force").returncode == 0
        assert self._blocks(db_dir)[0][1] == "PASTED SYNTHETIC TEXT"

    def test_only_the_missing_parts_are_kept(self, tmp_path):
        """Not 'whichever copy has more blocks': with one paste gone, a
        stored copy holding two blocks more than the read is not kept."""
        from llm_memex.db import Database
        home, hist = self._setup(tmp_path, {"p1": "first paste", "p2": "second paste"})
        db_dir = tmp_path / "db"
        assert self._import(hist, db_dir).returncode == 0
        with Database(str(db_dir)) as db:  # a stored copy with a junk block
            db.conn.execute(
                "UPDATE messages SET content=? WHERE conversation_id='history:s1'",
                (json.dumps([{"type": "text", "text": t} for t in
                             ["look at [Pasted text #1]", "first paste",
                              "junk", "second paste"]]),))
            db.conn.commit()
        (home / "paste-cache" / "p2.txt").unlink()
        assert self._import(hist, db_dir, "--force").returncode == 0
        assert self._blocks(db_dir) == [["look at [Pasted text #1]", "first paste"]]

    def test_side_channel_is_not_stored(self, tmp_path):
        from llm_memex.db import Database
        from llm_memex.importers.claude_code_history import import_path
        home, hist = self._setup(tmp_path, {"abc": "x"})
        (home / "paste-cache" / "abc.txt").unlink()
        conv = import_path(str(hist))[0]
        msg_id = next(iter(conv.messages))
        assert conv.metadata["_provenance"]["unreadable_parts"] == {msg_id: 1}
        db_dir = tmp_path / "db"
        assert self._import(hist, db_dir).returncode == 0
        with Database(str(db_dir), readonly=True) as db:
            rows = db.conn.execute(
                "SELECT metadata FROM conversations UNION ALL "
                "SELECT metadata FROM messages").fetchall()
        assert not any("unreadable_parts" in (r["metadata"] or "") for r in rows)
