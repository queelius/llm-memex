"""The shared publication snapshot used by the HTML and longecho exporters."""
import gzip
import json
import sqlite3
from datetime import datetime

import pytest

from llm_memex.db import Database
from llm_memex.exporters._snapshot import (
    SnapshotReport,
    check_destination,
    copy_retained_assets,
    gzip_file,
    report_left_out,
    take_snapshot,
)
from llm_memex.models import Conversation, Message


def _conversation(identifier, *, archived=False):
    now = datetime(2026, 10, 29)
    conv = Conversation(identifier, now, now, archived_at=now if archived else None)
    conv.add_message(Message(id="m", role="user", content=[{"type": "text", "text": "hi"}]))
    return conv


def _seed(tmp_path):
    source = tmp_path / "source"
    with Database(str(source)) as db:
        db.save_conversation(_conversation("live"))
        db.save_conversation(_conversation("gone", archived=True))
    return source / "conversations.db"


def test_take_snapshot_drops_archived_and_fts(tmp_path):
    db_path = _seed(tmp_path)
    dest = tmp_path / "snap.db"
    take_snapshot(db_path, dest, include_notes=True, include_archived=False)
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT id FROM conversations").fetchall() == [("live",)]
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master")]
        assert not [n for n in names if "_fts" in n]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


def test_take_snapshot_no_notes_keeps_an_empty_table(tmp_path):
    """llm-B9: --no-notes used to drop the notes table, which broke saving a
    note and downloading arkiv in the published viewer. The rows go; the
    table stays."""
    db_path = _seed(tmp_path)
    with Database(str(db_path.parent)) as db:
        db.add_note(conversation_id="live", text="PRIVATE-NOTE-MARKER")
    kept = tmp_path / "kept.db"
    emptied = tmp_path / "emptied.db"
    take_snapshot(db_path, kept, include_notes=True, include_archived=False)
    take_snapshot(db_path, emptied, include_notes=False, include_archived=False)
    with sqlite3.connect(kept) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
    with sqlite3.connect(emptied) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
    assert b"PRIVATE-NOTE-MARKER" not in emptied.read_bytes()


def test_snapshot_scrubs_arkiv_note_side_channels(tmp_path):
    """llm-B-M1: older arkiv imports left note text in message and
    conversation metadata (_arkiv_notes, _arkiv_conversation_notes); a
    --no-notes bundle then published it. Every snapshot removes both keys,
    with or without host paths, and keeps the metadata it may publish."""
    source = tmp_path / "source"
    now = datetime(2026, 10, 29)
    conv = Conversation("c", now, now, metadata={
        "_arkiv_conversation_notes": [{"id": "n1", "text": "SIDE-CONV-NOTE"}],
        "importer_mode": "full", "cwd": "/home/someone/project",
    })
    conv.add_message(Message(
        id="m", role="user", content=[{"type": "text", "text": "hi"}],
        metadata={"_arkiv_notes": [{"id": "n2", "text": "SIDE-MSG-NOTE"}],
                  "is_meta": True, "tool_use_result": {"filePath": "/home/someone/x"}},
    ))
    conv.add_message(Message(id="plain", role="user", parent_id="m",
                             content=[{"type": "text", "text": "x"}]))
    with Database(str(source)) as db:
        db.save_conversation(conv)
        db.conn.execute("UPDATE messages SET metadata = 'not json' WHERE id = 'plain'")
        db.conn.commit()
    for include_notes in (True, False):
        dest = tmp_path / f"snap-{include_notes}.db"
        take_snapshot(source / "conversations.db", dest, include_notes=include_notes,
                      include_archived=False)
        blob = dest.read_bytes()
        assert b"SIDE-CONV-NOTE" not in blob and b"SIDE-MSG-NOTE" not in blob
        assert b"/home/someone" not in blob
        with sqlite3.connect(dest) as conn:
            assert conn.execute(
                "SELECT metadata FROM conversations").fetchone() == ('{"importer_mode":"full"}',)
            assert dict(conn.execute("SELECT id, metadata FROM messages")) == {
                "m": '{"is_meta":true}', "plain": "{}"}
    dest = tmp_path / "snap-host.db"
    take_snapshot(source / "conversations.db", dest, include_notes=True,
                  include_archived=False, include_host_paths=True)
    blob = dest.read_bytes()
    assert b"SIDE-CONV-NOTE" not in blob and b"SIDE-MSG-NOTE" not in blob
    with sqlite3.connect(dest) as conn:
        assert json.loads(conn.execute("SELECT metadata FROM conversations").fetchone()[0]) == {
            "importer_mode": "full", "cwd": "/home/someone/project"}
        meta = dict(conn.execute("SELECT id, metadata FROM messages"))
        assert json.loads(meta["m"]) == {
            "is_meta": True, "tool_use_result": {"filePath": "/home/someone/x"}}
        assert meta["plain"] == "not json"


def test_check_destination_refuses_source_dir_ancestor_and_assets(tmp_path):
    db_path = _seed(tmp_path)
    source = db_path.parent
    (source / "assets").mkdir()
    for bad in (source, tmp_path, source / "assets", source / "assets" / "deep"):
        with pytest.raises(ValueError, match="source"):
            check_destination(db_path, bad)
    check_destination(db_path, tmp_path / "sibling")


def test_gzip_file_keep_source(tmp_path):
    src = tmp_path / "data.bin"
    src.write_bytes(b"payload" * 1000)
    dst = tmp_path / "data.bin.gz"
    gzip_file(src, dst, keep_source=True)
    assert src.exists()
    assert gzip.decompress(dst.read_bytes()) == src.read_bytes()


def test_gzip_file_deletes_source_by_default(tmp_path):
    src = tmp_path / "data.bin"
    src.write_bytes(b"payload")
    gzip_file(src, tmp_path / "data.bin.gz")
    assert not src.exists()


def test_check_destination_resolves_symlinked_source_assets(tmp_path):
    """A source assets/ that leads into the destination is judged by its target."""
    db_path = _seed(tmp_path)
    out = tmp_path / "out"
    (out / "data" / "assets").mkdir(parents=True)
    (db_path.parent / "assets").symlink_to(out / "data" / "assets")
    with pytest.raises(ValueError, match="must not overwrite the source"):
        check_destination(db_path, out)


def test_snapshot_drops_descendants_of_archived(tmp_path):
    source = tmp_path / "source"
    with Database(str(source)) as db:
        db.save_conversation(_conversation("parent", archived=True))
        for child, parent in (("sub", "parent"), ("subsub", "sub")):
            conv = _conversation(child)
            conv.parent_conversation_id = parent
            db.save_conversation(conv)
        db.save_conversation(_conversation("live"))
    dest = tmp_path / "snap.db"
    take_snapshot(source / "conversations.db", dest, include_notes=True, include_archived=False)
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT id FROM conversations").fetchall() == [("live",)]
        assert conn.execute("SELECT DISTINCT conversation_id FROM messages").fetchall() == [("live",)]


def test_snapshot_keeps_descendants_with_include_archived(tmp_path):
    source = tmp_path / "source"
    with Database(str(source)) as db:
        db.save_conversation(_conversation("parent", archived=True))
        conv = _conversation("sub")
        conv.parent_conversation_id = "parent"
        db.save_conversation(conv)
    dest = tmp_path / "snap.db"
    take_snapshot(source / "conversations.db", dest, include_notes=True, include_archived=True)
    with sqlite3.connect(dest) as conn:
        assert {r[0] for r in conn.execute("SELECT id FROM conversations")} == {"parent", "sub"}


@pytest.mark.parametrize("include_archived", [False, True])
def test_snapshot_drops_orphaned_notes(tmp_path, include_archived):
    source = tmp_path / "source"
    with Database(str(source)) as db:
        db.save_conversation(_conversation("kept"))
        db.save_conversation(_conversation("deleted"))
        db.add_note(conversation_id="deleted", text="ORPHAN-TEXT")
        db.add_note(conversation_id="kept", text="KEPT-TEXT")
        db.delete_conversation("deleted")
    dest = tmp_path / "snap.db"
    take_snapshot(source / "conversations.db", dest, include_notes=True,
                  include_archived=include_archived)
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT text FROM notes").fetchall() == [("KEPT-TEXT",)]


@pytest.mark.parametrize("bad_url", [
    "https://[broken/x.png", "assets/a%00b.png", "assets/" + "a" * 300 + ".png",
])
def test_malformed_media_url_is_skipped_not_fatal(tmp_path, bad_url):
    source = tmp_path / "source"
    (source / "assets").mkdir(parents=True)
    (source / "assets" / "real.png").write_bytes(b"x")
    now = datetime(2026, 10, 29)
    conv = Conversation("c", now, now)
    conv.add_message(Message(id="m", role="user", content=[
        {"type": "media", "url": bad_url},
        {"type": "media", "url": "assets/real.png"},
    ]))
    with Database(str(source)) as db:
        db.save_conversation(conv)
    dest = tmp_path / "out"
    copy_retained_assets(source / "conversations.db", source / "assets", dest)
    assert [p.name for p in dest.iterdir()] == ["real.png"]


def _seed_sensitive(tmp_path):
    source = tmp_path / "source"
    with Database(str(source)) as db:
        db.save_conversation(_conversation("live"))
        db.save_conversation(_conversation("secret"))
        db.update_conversation("secret", sensitive=True)
        child = _conversation("secret-sub")
        child.parent_conversation_id = "secret"
        db.save_conversation(child)
        db.save_conversation(_conversation("gone", archived=True))
        db.update_conversation("gone", sensitive=True)
        now = datetime(2026, 10, 29)
        mixed = Conversation("mixed", now, now)
        mixed.add_message(Message(id="a", role="user", content=[{"type": "text", "text": "open"}]))
        mixed.add_message(Message(
            id="b", role="assistant", parent_id="a", sensitive=True,
            content=[{"type": "text", "text": "SENSITIVE-MSG"},
                     {"type": "media", "url": "assets/secret.png"}],
            metadata={"cwd": "/home/someone"},
        ))
        db.save_conversation(mixed)
        hidden_note = db.add_note(conversation_id="secret", text="NOTE-ON-SENSITIVE")
        # Replies live wherever their author put them; one to a note that
        # goes with a hidden conversation must go too.
        db.add_note(conversation_id="live", text="REPLY-TO-HIDDEN-NOTE",
                    parent_note_id=hidden_note)
        quoting = db.add_note(conversation_id="mixed", message_id="b",
                              text="NOTE-QUOTING-SENSITIVE-MSG")
        db.add_note(conversation_id="mixed", text="REPLY-QUOTING-SENSITIVE-MSG",
                    parent_note_id=quoting)
        db.add_note(conversation_id="mixed", message_id="a", text="NOTE-ON-OPEN-MSG")
    return source / "conversations.db"


_SENSITIVE_NOTE_TEXTS = (
    b"NOTE-ON-SENSITIVE", b"REPLY-TO-HIDDEN-NOTE",
    b"NOTE-QUOTING-SENSITIVE-MSG", b"REPLY-QUOTING-SENSITIVE-MSG",
)


def test_snapshot_leaves_out_sensitive_by_default(tmp_path):
    """llm-B5: sensitive conversations (and their subagent threads) never
    reach a published copy unless asked for; sensitive messages keep their
    place in the tree but lose content and metadata."""
    db_path = _seed_sensitive(tmp_path)
    dest = tmp_path / "snap.db"
    report = take_snapshot(db_path, dest, include_notes=True, include_archived=False)
    # "gone" is archived and sensitive: counted once, as archived.
    assert report.sensitive_conversations == 2
    assert report.sensitive_messages == 1
    # The note on sensitive message "b" and the reply to it.
    assert report.sensitive_message_notes == 2
    with sqlite3.connect(dest) as conn:
        assert {r[0] for r in conn.execute("SELECT id FROM conversations")} == {"live", "mixed"}
        assert conn.execute(
            "SELECT content, metadata, parent_id FROM messages WHERE id = 'b'"
        ).fetchone() == ("[]", "{}", "a")
        assert [r[0] for r in conn.execute("SELECT text FROM notes")] == ["NOTE-ON-OPEN-MSG"]
    raw = dest.read_bytes()
    assert b"SENSITIVE-MSG" not in raw
    for leak in _SENSITIVE_NOTE_TEXTS:
        assert leak not in raw, leak


def test_snapshot_no_notes_does_not_count_sensitive_message_notes(tmp_path):
    """Under --no-notes every note goes, so none is reported as sensitive."""
    db_path = _seed_sensitive(tmp_path)
    dest = tmp_path / "snap.db"
    report = take_snapshot(db_path, dest, include_notes=False, include_archived=False)
    assert report.sensitive_message_notes == 0
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0


def test_snapshot_include_sensitive_keeps_everything(tmp_path):
    db_path = _seed_sensitive(tmp_path)
    dest = tmp_path / "snap.db"
    report = take_snapshot(db_path, dest, include_notes=True, include_archived=True,
                           include_sensitive=True)
    assert report == SnapshotReport()
    with sqlite3.connect(dest) as conn:
        assert {r[0] for r in conn.execute("SELECT id FROM conversations")} == {
            "live", "secret", "secret-sub", "gone", "mixed"}
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 5
    assert b"SENSITIVE-MSG" in dest.read_bytes()


def test_report_left_out_counts_only(capsys):
    report_left_out(SnapshotReport(sensitive_conversations=3, sensitive_messages=2,
                                   sensitive_message_notes=4))
    err = capsys.readouterr().err
    assert "Left out 3 conversation(s) marked sensitive" in err
    assert "--include-sensitive" in err
    assert "Withheld the content of 2 message(s)" in err
    assert "Left out 4 note(s) on messages marked sensitive" in err
    report_left_out(SnapshotReport())
    assert capsys.readouterr().err == ""
