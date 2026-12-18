"""Tests for memex exporters: Markdown, JSON."""
import json
from datetime import datetime
import pytest

from llm_memex.models import Conversation, Message, text_block, media_block
from llm_memex.exporters.markdown import export as md_export
from llm_memex.exporters.json_export import export as json_export


def _make_conv(id="c1", title="Test Chat"):
    now = datetime(2024, 6, 15)
    conv = Conversation(id=id, created_at=now, updated_at=now, title=title, source="test")
    conv.add_message(Message(id="m1", role="user", content=[text_block("hello")]))
    conv.add_message(Message(id="m2", role="assistant", content=[text_block("hi there")], parent_id="m1"))
    return conv


# ---------- Markdown ----------

class TestMarkdownExporter:
    def test_single_conversation(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([_make_conv()], str(out))
        content = out.read_text()
        assert "# Test Chat" in content
        assert "hello" in content
        assert "hi there" in content

    def test_multiple_conversations(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([_make_conv("c1", "First"), _make_conv("c2", "Second")], str(out))
        content = out.read_text()
        assert "# First" in content
        assert "# Second" in content

    def test_source_included(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([_make_conv()], str(out))
        content = out.read_text()
        assert "*Source: test*" in content

    def test_roles_in_output(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([_make_conv()], str(out))
        content = out.read_text()
        assert "**user**:" in content
        assert "**assistant**:" in content

    def test_no_title_uses_id(self, tmp_path):
        conv = _make_conv()
        conv.title = None
        out = tmp_path / "out.md"
        md_export([conv], str(out))
        content = out.read_text()
        assert "# c1" in content

    def test_empty_list(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([], str(out))
        assert out.read_text() == ""

    def test_branching_conversation(self, tmp_path):
        now = datetime(2024, 6, 15)
        conv = Conversation(id="c1", created_at=now, updated_at=now, title="Branch")
        conv.add_message(Message(id="m1", role="user", content=[text_block("start")]))
        conv.add_message(Message(id="m2a", role="assistant", content=[text_block("reply A")], parent_id="m1"))
        conv.add_message(Message(id="m2b", role="assistant", content=[text_block("reply B")], parent_id="m1"))
        out = tmp_path / "out.md"
        md_export([conv], str(out))
        content = out.read_text()
        assert "reply A" in content
        assert "reply B" in content
        # Should have separator between paths
        assert content.count("---") >= 2


# ---------- JSON ----------

class TestJSONExporter:
    def test_single_conversation(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([_make_conv()], str(out))
        data = json.loads(out.read_text())
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["id"] == "c1"
        assert data[0]["title"] == "Test Chat"
        assert len(data[0]["messages"]) == 2

    def test_messages_structure(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([_make_conv()], str(out))
        data = json.loads(out.read_text())
        msg = data[0]["messages"][0]
        assert "id" in msg
        assert "role" in msg
        assert "content" in msg
        assert "parent_id" in msg

    def test_content_blocks_preserved(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([_make_conv()], str(out))
        data = json.loads(out.read_text())
        msg = data[0]["messages"][0]
        assert msg["content"][0]["type"] == "text"
        assert msg["content"][0]["text"] == "hello"

    def test_metadata_fields(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([_make_conv()], str(out))
        data = json.loads(out.read_text())
        assert data[0]["source"] == "test"
        assert "created_at" in data[0]
        assert "updated_at" in data[0]
        assert "tags" in data[0]

    def test_multiple_conversations(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([_make_conv("c1"), _make_conv("c2")], str(out))
        data = json.loads(out.read_text())
        assert len(data) == 2

    def test_empty_list(self, tmp_path):
        out = tmp_path / "out.json"
        json_export([], str(out))
        data = json.loads(out.read_text())
        assert data == []

    def test_roundtrip_content(self, tmp_path):
        """Content blocks should be valid JSON after export."""
        now = datetime(2024, 6, 15)
        conv = Conversation(id="c1", created_at=now, updated_at=now, title="Multi")
        conv.add_message(Message(id="m1", role="user", content=[
            text_block("hello"),
            media_block("image/png", url="http://example.com/img.png"),
        ]))
        out = tmp_path / "out.json"
        json_export([conv], str(out))
        data = json.loads(out.read_text())
        msg = data[0]["messages"][0]
        assert msg["content"][0]["type"] == "text"
        assert msg["content"][1]["type"] == "media"
        assert msg["content"][1]["url"] == "http://example.com/img.png"


class TestArkivReadme:
    def test_readme_links_correct_arkiv_org(self):
        """LLM-8: the generated bundle README must point at the real arkiv
        repository (queelius/arkiv), not a nonexistent org."""
        from llm_memex.exporters.arkiv_export import _readme_bytes

        readme = _readme_bytes(num_conversations=3).decode("utf-8")
        assert "https://github.com/queelius/arkiv" in readme
        assert "alonzo-church" not in readme

    def test_readme_round_trip_command_merges(self):
        """llm-B1: following the bundle README without --merge replaced the
        source conversations with this text-only linear copy. Every
        llm-memex import command the README shows must carry --merge."""
        from llm_memex.exporters.arkiv_export import _readme_bytes

        readme = _readme_bytes(num_conversations=3).decode("utf-8")
        commands = [
            line for line in readme.splitlines()
            if line.strip().startswith("llm-memex import")
        ]
        assert commands
        assert all("--merge" in line.split() for line in commands)

    def test_spa_round_trip_help_merges(self):
        """The HTML viewer's download-arkiv help names the same command."""
        from llm_memex.exporters.html_template import get_template

        page = get_template()
        assert "<code>llm-memex import &lt;file&gt; --merge</code>" in page


class TestExportEncoding:
    """R2: text exporters must write UTF-8 regardless of the locale default.

    On a non-UTF-8 default locale, ``open(path, "w")`` (with no explicit
    ``encoding``) uses the locale codec; exporting non-ASCII content then
    raises UnicodeEncodeError and aborts. We simulate that locale by wrapping
    ``builtins.open`` so any text-mode call left at ``encoding=None`` falls
    back to ASCII (as a non-UTF-8 locale would). With the fix the exporters
    pass ``encoding='utf-8'`` explicitly, so the wrapper never substitutes.
    """

    @staticmethod
    def _force_ascii_locale_open(monkeypatch):
        import builtins

        real_open = builtins.open

        def patched_open(file, mode="r", *args, **kwargs):
            if "b" not in mode and kwargs.get("encoding") is None and len(args) < 1:
                kwargs["encoding"] = "ascii"
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", patched_open)

    def _make_unicode_conv(self):
        now = datetime(2024, 6, 15)
        conv = Conversation(
            id="c1", created_at=now, updated_at=now,
            title="Cafe resume naive", source="test",
        )
        # Non-ASCII content: accented Latin, em dash, CJK, emoji.
        unicode_text = "Cafe é — 你好 \U0001f600"
        conv.add_message(Message(id="m1", role="user", content=[text_block(unicode_text)]))
        return conv, unicode_text

    def test_markdown_exports_non_ascii_under_non_utf8_locale(self, tmp_path, monkeypatch):
        conv, unicode_text = self._make_unicode_conv()
        out = tmp_path / "out.md"
        self._force_ascii_locale_open(monkeypatch)
        md_export([conv], str(out))
        content = out.read_bytes().decode("utf-8")
        assert unicode_text in content

    def test_json_opens_output_with_explicit_utf8(self, tmp_path, monkeypatch):
        """The JSON exporter does not crash today only because json.dump
        defaults to ensure_ascii=True (ASCII-safe bytes). The open() call is
        still locale-dependent, so for robustness it must request UTF-8
        explicitly. Assert the encoding argument rather than content, since
        content alone cannot distinguish the bug from the fix here."""
        import builtins

        conv, _ = self._make_unicode_conv()
        out = tmp_path / "out.json"
        real_open = builtins.open
        captured = {}

        def spy_open(file, mode="r", *args, **kwargs):
            if str(file) == str(out) and "w" in mode:
                captured["encoding"] = kwargs.get("encoding")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", spy_open)
        json_export([conv], str(out))
        assert captured.get("encoding") == "utf-8"
        data = json.loads(out.read_bytes().decode("utf-8"))
        assert data[0]["id"] == "c1"


class TestHtmlExportEncoding:
    def test_index_html_written_as_utf8(self, tmp_path, monkeypatch):
        """LLM-9: index.html must be written with encoding='utf-8'. The
        template carries non-ASCII characters, so relying on the locale
        default breaks export under a non-UTF-8 locale."""
        import pathlib

        from llm_memex.exporters import html as html_exporter

        captured = {}
        orig_write_text = pathlib.Path.write_text

        def spy_write_text(self, data, encoding=None, *args, **kwargs):
            if self.name == "index.html":
                captured["encoding"] = encoding
            return orig_write_text(self, data, encoding=encoding, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "write_text", spy_write_text)
        html_exporter.export([], str(tmp_path / "site"))
        assert captured.get("encoding") == "utf-8"


class TestArkivStreaming:
    """write_directory streams conversations and matches export() byte for byte."""

    NAMES = ("conversations.jsonl", "schema.yaml", "README.md")

    def _convs(self):
        return [_make_conv(f"c{i}", f"Chat {i}") for i in range(3)]

    def _assert_same(self, a, b):
        for name in self.NAMES:
            assert (a / name).read_bytes() == (b / name).read_bytes(), name

    def test_write_directory_matches_export(self, tmp_path):
        from llm_memex.exporters.arkiv_export import export, write_directory

        convs = self._convs()
        a, b = tmp_path / "a", tmp_path / "b"
        n = write_directory(iter(convs), a)
        export(convs, str(b))
        assert n == 3
        self._assert_same(a, b)

    def test_write_directory_matches_export_with_notes(self, tmp_path):
        from llm_memex.db import Database
        from llm_memex.exporters.arkiv_export import export, write_directory

        db = Database(str(tmp_path / "db"))
        convs = self._convs()
        for c in convs:
            db.save_conversation(c)
        db.add_note(conversation_id="c1", message_id="m1", text="msg note")
        db.add_note(conversation_id="c2", text="conversation note")
        a, b = tmp_path / "a", tmp_path / "b"
        write_directory(iter(convs), a, db=db)
        export(convs, str(b), db=db)
        self._assert_same(a, b)
        assert b"msg note" in (a / "conversations.jsonl").read_bytes()
        assert b"conversation note" in (a / "conversations.jsonl").read_bytes()
        db.close()

    def test_write_directory_without_notes(self, tmp_path):
        from llm_memex.db import Database
        from llm_memex.exporters.arkiv_export import export, write_directory

        db = Database(str(tmp_path / "db"))
        convs = self._convs()
        for c in convs:
            db.save_conversation(c)
        db.add_note(conversation_id="c1", message_id="m1", text="msg note")
        a, b = tmp_path / "a", tmp_path / "b"
        write_directory(iter(convs), a, include_notes=False, db=db)
        export(convs, str(b), include_notes=False, db=db)
        self._assert_same(a, b)
        assert b"msg note" not in (a / "conversations.jsonl").read_bytes()
        db.close()

    def test_empty_iterable(self, tmp_path):
        from llm_memex.exporters.arkiv_export import export, write_directory

        a, b = tmp_path / "a", tmp_path / "b"
        assert write_directory(iter([]), a) == 0
        export([], str(b))
        self._assert_same(a, b)
        assert (a / "conversations.jsonl").read_bytes() == b""

    def test_consumes_lazily_one_conversation_at_a_time(self, tmp_path):
        """The writer never pulls ahead: each conversation is on disk before the
        next one is requested."""
        from llm_memex.exporters.arkiv_export import write_directory

        out = tmp_path / "nested" / "out"
        sizes = []

        def gen():
            for c in self._convs():
                sizes.append((out / "conversations.jsonl").stat().st_size
                             if (out / "conversations.jsonl").exists() else 0)
                yield c

        write_directory(gen(), out)
        assert sizes[0] == 0
        assert sizes[0] < sizes[1] < sizes[2]


class TestSensitiveInterchange:
    """llm-B5: arkiv, json and markdown are the owner's own copies, so they
    keep sensitive rows, but they say how many they carry."""

    @staticmethod
    def _convs():
        from llm_memex.models import Conversation, Message, text_block

        now = datetime(2025, 1, 1)
        plain = Conversation(id="plain", created_at=now, updated_at=now)
        plain.add_message(Message(id="m1", role="user", content=[text_block("hi")]))
        secret = Conversation(id="secret", created_at=now, updated_at=now, sensitive=True)
        secret.add_message(Message(id="m1", role="user", content=[text_block("SECRET-X")]))
        return [plain, secret]

    @pytest.mark.parametrize("module, name", [
        ("arkiv_export", "out-arkiv"), ("json_export", "out.json"), ("markdown", "out.md"),
    ])
    def test_kept_and_counted(self, tmp_path, capsys, module, name):
        import importlib

        exporter = importlib.import_module(f"llm_memex.exporters.{module}")
        out = tmp_path / name
        exporter.export(self._convs(), str(out))
        blob = b"".join(p.read_bytes() for p in ([out] if out.is_file() else out.rglob("*")))
        assert b"SECRET-X" in blob
        err = capsys.readouterr().err
        assert "includes 1 conversation(s) and 0 message(s) marked sensitive" in err
        assert "SECRET-X" not in err

    def test_silent_without_sensitive_rows(self, tmp_path, capsys):
        from llm_memex.exporters import json_export

        json_export.export(self._convs()[:1], str(tmp_path / "out.json"))
        assert capsys.readouterr().err == ""


def test_markdown_branches_show_shared_messages_once(tmp_path):
    from llm_memex.exporters.markdown import export as md_export

    now = datetime(2024, 6, 15)
    conv = Conversation(id="c1", created_at=now, updated_at=now, title="Branch")
    conv.add_message(Message(id="m1", role="user", content=[text_block("start here")]))
    conv.add_message(Message(id="m2a", role="assistant", content=[text_block("reply A")], parent_id="m1"))
    conv.add_message(Message(id="m3a", role="user", content=[text_block("follow A")], parent_id="m2a"))
    conv.add_message(Message(id="m3b", role="user", content=[text_block("follow B")], parent_id="m2a"))
    out = tmp_path / "out.md"
    md_export([conv], str(out))
    content = out.read_text()
    assert content.count("start here") == 1 and content.count("**assistant**: reply A") == 1
    assert "## Branch 2" in content
    assert "*Continues after assistant message m2a: reply A*" in content
    assert content.index("follow A") < content.index("## Branch 2") < content.index("follow B")


class TestArchivedNotesInExports:
    """merge-llm: markdown and json read notes through Database.get_notes,
    which used to return archived notes too; a note deleted in the HTML
    viewer arrives archived, so it still showed up in these exports."""

    def _db(self, tmp_path):
        from llm_memex import marginalia
        from llm_memex.db import Database

        db = Database(str(tmp_path / "db"))
        conv = _make_conv()
        db.save_conversation(conv)
        db.add_note(conversation_id="c1", text="KEPT-NOTE")
        gone = db.add_note(conversation_id="c1", text="ARCHIVED-NOTE")
        marginalia.set_archived(db, gone, True)
        return db, conv

    @pytest.mark.parametrize("module", ["markdown", "json_export"])
    def test_archived_notes_stay_out_unless_asked(self, tmp_path, module):
        import importlib

        exporter = importlib.import_module(f"llm_memex.exporters.{module}")
        db, conv = self._db(tmp_path)
        try:
            exporter.export([conv], str(tmp_path / "out"), db=db)
            text = (tmp_path / "out").read_text()
            assert "KEPT-NOTE" in text and "ARCHIVED-NOTE" not in text
            exporter.export([conv], str(tmp_path / "all"), db=db, include_archived=True)
            assert "ARCHIVED-NOTE" in (tmp_path / "all").read_text()
        finally:
            db.close()

    def test_json_marks_an_archived_note(self, tmp_path):
        from llm_memex.exporters.json_export import export

        db, conv = self._db(tmp_path)
        try:
            export([conv], str(tmp_path / "out.json"), db=db, include_archived=True)
            notes = json.loads((tmp_path / "out.json").read_text())[0]["notes"]
            by_text = {n["text"]: n for n in notes}
            assert "archived_at" not in by_text["KEPT-NOTE"]
            assert by_text["ARCHIVED-NOTE"]["archived_at"].endswith("Z")
        finally:
            db.close()

    def test_get_notes_filters_and_reports_archived(self, tmp_path):
        db, _ = self._db(tmp_path)
        try:
            every = db.get_notes(conversation_id="c1")
            assert [n["archived_at"] is None for n in every] == [True, False]
            active = db.get_notes(conversation_id="c1", include_archived=False)
            assert [n["text"] for n in active] == ["KEPT-NOTE"]
        finally:
            db.close()


class TestStreamedJsonAndMarkdown:
    """llm-B:s2: json and markdown read the database one conversation at a
    time (READS_DATABASE), and write what the list-building versions wrote."""

    def _db(self, tmp_path):
        from llm_memex.db import Database

        db = Database(str(tmp_path / "db"))
        for i in range(3):
            conv = _make_conv(f"c{i}", f"Chat {i} \u00e9")
            db.save_conversation(conv)
        db.add_note(conversation_id="c1", message_id="m1", text="a note")
        db.update_conversation("c2", archived=True)
        return db

    def test_json_bytes_are_those_of_json_dump(self, tmp_path):
        db = self._db(tmp_path)
        try:
            convs = [db.load_conversation(f"c{i}") for i in range(3)]
            for kwargs in ({}, {"db": db}):
                out = tmp_path / "out.json"
                assert json_export(convs, str(out), **kwargs) == 3
                text = out.read_text()
                assert text == json.dumps(json.loads(text), indent=2)
            json_export([], str(tmp_path / "empty.json"))
            assert (tmp_path / "empty.json").read_text() == "[]"
        finally:
            db.close()

    @pytest.mark.parametrize("module", ["markdown", "json_export"])
    def test_database_mode_matches_the_list_in_cli_order(self, tmp_path, module):
        import importlib

        from llm_memex.exporters.arkiv_export import iter_conversations

        exporter = importlib.import_module(f"llm_memex.exporters.{module}")
        assert exporter.READS_DATABASE is True
        db = self._db(tmp_path)
        try:
            listed = list(iter_conversations(db, include_archived=False))
            assert [c.id for c in listed] and "c2" not in {c.id for c in listed}
            exporter.export(listed, str(tmp_path / "list"), db=db)
            n = exporter.export([], str(tmp_path / "from-db"), db=db, db_path=db.db_path)
            assert n == len(listed)
            assert (tmp_path / "list").read_bytes() == (tmp_path / "from-db").read_bytes()
            n_all = exporter.export([], str(tmp_path / "all"), db=db, db_path=db.db_path,
                                    include_archived=True)
            assert n_all == 3
        finally:
            db.close()

    def test_markdown_separates_conversations_as_before(self, tmp_path):
        out = tmp_path / "out.md"
        md_export([_make_conv("a", "A"), _make_conv("b", "B")], str(out))
        assert out.read_text() == (
            "# A\n\n*Source: test*\n\n**user**: hello\n\n**assistant**: hi there\n\n---\n"
            "\n# B\n\n*Source: test*\n\n**user**: hello\n\n**assistant**: hi there\n\n---\n"
        )

    def test_cli_export_streams_and_counts(self, tmp_path, monkeypatch, capsys):
        import sys

        import llm_memex.cli

        db = self._db(tmp_path)
        db.close()
        for fmt, name in (("json", "out.json"), ("markdown", "out.md")):
            monkeypatch.setattr(sys, "argv", [
                "llm-memex", "export", str(tmp_path / name), "--format", fmt,
                "--db", str(tmp_path / "db")])
            llm_memex.cli.main()
            assert "Exported 2 conversation(s)" in capsys.readouterr().out
        exported = json.loads((tmp_path / "out.json").read_text())
        assert sorted(c["id"] for c in exported) == ["c0", "c1"]  # c2 is archived
        assert (tmp_path / "out.md").read_text().count("\n---\n") == 2
