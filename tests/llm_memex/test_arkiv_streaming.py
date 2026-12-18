"""The arkiv exporter reads the database itself, one conversation at a time
(READS_DATABASE), and writes the same bytes as the list API."""
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from llm_memex.db import Database
from llm_memex.exporters import arkiv_export
from llm_memex.models import Conversation, Message, text_block

T0 = datetime(2026, 3, 1, 9, 0, 0)


def _seed(path, n=5):
    with Database(str(path)) as db:
        for i in range(n):
            conv = Conversation(f"c{i}", T0 + timedelta(minutes=i), T0 + timedelta(minutes=i),
                                title=f"conversation {i}",
                                archived_at=T0 if i == 0 else None)
            conv.add_message(Message(id="m1", role="user", content=[text_block(f"hello {i}")],
                                     created_at=T0, sensitive=(i == 2)))
            conv.add_message(Message(id="m2", role="assistant", parent_id="m1",
                                     content=[text_block(f"reply {i}")], created_at=T0))
            conv.tags = ["t"]
            db.save_conversation(conv)
            db.add_note(conversation_id=conv.id, message_id="m2", text=f"note {i}")
    return Path(path)


def _listed(db, include_archived):
    return list(arkiv_export.iter_conversations(db, include_archived=include_archived))


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


@pytest.mark.parametrize("name", ["out", "out.zip", "out.tar.gz"])
def test_database_mode_matches_the_list_api(tmp_path, name):
    src = _seed(tmp_path / "db")
    with Database(str(src)) as db:
        count = arkiv_export.export([], str(tmp_path / "a" / name), db=db,
                                    db_path=db.db_path)
        arkiv_export.export(_listed(db, False), str(tmp_path / "b" / name), db=db)
    assert count == 4
    a, b = tmp_path / "a" / name, tmp_path / "b" / name
    if a.is_dir():
        assert _tree(a) == _tree(b)
    else:
        assert a.read_bytes() == b.read_bytes()


def test_packed_bundles_are_reproducible(tmp_path):
    src = _seed(tmp_path / "db")
    with Database(str(src)) as db:
        for run in ("1", "2"):
            arkiv_export.export([], str(tmp_path / run / "x.zip"), db=db, db_path=db.db_path)
    assert (tmp_path / "1" / "x.zip").read_bytes() == (tmp_path / "2" / "x.zip").read_bytes()


def test_archived_conversations_need_include_archived(tmp_path):
    src = _seed(tmp_path / "db")
    with Database(str(src)) as db:
        assert arkiv_export.export([], str(tmp_path / "a"), db=db, db_path=db.db_path) == 4
        assert arkiv_export.export([], str(tmp_path / "b"), db=db, db_path=db.db_path,
                                   include_archived=True) == 5
    assert b'"c0"' not in (tmp_path / "a" / "conversations.jsonl").read_bytes()
    assert b'"c0"' in (tmp_path / "b" / "conversations.jsonl").read_bytes()


def test_sensitive_rows_are_counted_while_streaming(tmp_path, capsys):
    src = _seed(tmp_path / "db")
    with Database(str(src)) as db:
        arkiv_export.export([], str(tmp_path / "a"), db=db, db_path=db.db_path)
    assert "includes 0 conversation(s) and 1 message(s) marked sensitive" in capsys.readouterr().err


def test_conversations_are_written_as_they_are_loaded(tmp_path, monkeypatch):
    """Only one conversation is held at a time: each is on disk before the
    next is loaded."""
    src = _seed(tmp_path / "db")
    out = tmp_path / "out"
    sizes = []
    with Database(str(src)) as db:
        real = db.load_conversation

        def load(cid):
            jsonl = out / "conversations.jsonl"
            sizes.append(jsonl.stat().st_size if jsonl.exists() else 0)
            return real(cid)

        monkeypatch.setattr(db, "load_conversation", load)
        arkiv_export.export([], str(out), db=db, db_path=db.db_path)
    assert len(sizes) == 4 and sizes == sorted(sizes) and sizes[0] < sizes[-1]
    assert len(set(sizes)) == 4


def test_a_symlinked_member_is_refused(tmp_path):
    src = _seed(tmp_path / "db")
    out = tmp_path / "out"
    out.mkdir()
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep me")
    os.symlink(target, out / "README.md")
    with Database(str(src)) as db, pytest.raises(ValueError, match="symbolic link"):
        arkiv_export.export([], str(out), db=db, db_path=db.db_path)
    assert target.read_text() == "keep me"


def test_cli_streams_arkiv(tmp_path, capsys, monkeypatch):
    from llm_memex.cli import main

    src = _seed(tmp_path / "db")
    monkeypatch.setattr("sys.argv", ["llm-memex", "export", str(tmp_path / "out.zip"),
                                     "--format", "arkiv", "--db", str(src)])
    main()
    assert "Exported 4 conversation(s)" in capsys.readouterr().out
    assert (tmp_path / "out.zip").stat().st_size > 0
