"""Notes survive the arkiv round trip with every field (llm-B2/B4).

The exporter writes each note's kind, times, anchors, reply link and
archived_at; ``marginalia.merge_notes`` merges them back by id with last
writer wins, archives what was deleted elsewhere, and never restores.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from llm_memex import marginalia
from llm_memex.db import Database
from llm_memex.exporters.arkiv_export import export as arkiv_export
from llm_memex.models import Conversation, Message, text_block

T0 = datetime(2026, 5, 1, 12, 0, 0)


def _conv(cid="c1"):
    conv = Conversation(cid, T0, T0, title=f"title {cid}")
    conv.add_message(Message(id="m1", role="user", content=[text_block("hello")],
                             created_at=T0))
    conv.add_message(Message(id="m2", role="assistant", parent_id="m1",
                             content=[text_block("hi there")], created_at=T0))
    return conv


@pytest.fixture
def db(tmp_path):
    with Database(str(tmp_path / "db")) as database:
        database.save_conversation(_conv())
        marginalia.ensure_archived_column(database)
        yield database


def _records(path):
    return [json.loads(line) for line in (path / "conversations.jsonl").read_text().splitlines()]


def _notes_in(records):
    found = {}
    for rec in records:
        meta = rec["metadata"]
        for note in meta.get("notes", []) + meta.get("conversation_notes", []):
            found[note["id"]] = note
    return found


def _utc(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


# ------------------------------------------------------------------ export

def test_export_carries_every_note_field(db, tmp_path):
    top = db.add_note(conversation_id="c1", message_id="m2", text="a highlight",
                      kind="highlight", anchor_start=0, anchor_end=2, anchor_hash="h1")
    reply = db.add_note(conversation_id="c1", message_id="m2", text="a reply",
                        parent_note_id=top)
    db.add_note(conversation_id="c1", text="on the conversation")
    arkiv_export([_conv()], str(tmp_path / "out"), db=db)
    notes = _notes_in(_records(tmp_path / "out"))
    assert list(notes[top]) == ["id", "text", "kind", "created_at", "updated_at",
                                "anchor_start", "anchor_end", "anchor_hash"]
    assert notes[top]["kind"] == "highlight" and notes[top]["anchor_end"] == 2
    assert notes[reply]["parent_note_id"] == top
    assert "archived_at" not in notes[reply]


def test_archived_notes_travel_only_with_include_archived(db, tmp_path):
    gone = db.add_note(conversation_id="c1", text="deleted later")
    marginalia.set_archived(db, gone, True)
    arkiv_export([_conv()], str(tmp_path / "a"), db=db)
    assert gone not in _notes_in(_records(tmp_path / "a"))
    arkiv_export([_conv()], str(tmp_path / "b"), db=db, include_archived=True)
    note = _notes_in(_records(tmp_path / "b"))[gone]
    assert note["archived_at"].endswith("Z")


# ------------------------------------------------------------------ merge

def _row(db, note_id):
    return marginalia.get_row(db, note_id)


def test_merge_inserts_with_every_field(db):
    counts = marginalia.merge_notes(db, [
        {"id": "p", "conversation_id": "c1", "message_id": "m1", "text": "parent",
         "kind": "highlight", "anchor_start": 1, "anchor_end": 3, "anchor_hash": "x",
         "created_at": "2026-05-02T10:00:00.000Z", "updated_at": "2026-05-02T10:00:00.000Z"},
        # The reply arrives first: it is inserted after its parent anyway.
    ][::-1] + [{"id": "r", "conversation_id": "c1", "message_id": "m1", "text": "reply",
                "parent_note_id": "p"}])
    assert counts["added"] == 2
    row = _row(db, "p")
    assert (row["target_kind"], row["kind"], row["anchor_start"], row["anchor_end"],
            row["anchor_hash"]) == ("message", "highlight", 1, 3, "x")
    # Stored in the column's legacy form, UTC, whole seconds.
    assert row["created_at"] == "2026-05-02 10:00:00"
    assert _row(db, "r")["parent_note_id"] == "p"




def test_newer_edit_wins_and_older_is_ignored(db):
    nid = db.add_note(conversation_id="c1", text="original")
    stored = _row(db, nid)["updated_at"]
    later = datetime.now() + timedelta(days=2)
    counts = marginalia.merge_notes(db, [
        {"id": nid, "conversation_id": "c1", "text": "edited elsewhere",
         "updated_at": _utc(later)}])
    assert counts["updated"] == 1
    row = _row(db, nid)
    assert row["text"] == "edited elsewhere" and row["updated_at"] > stored
    assert db.search_notes("elsewhere")[0]["id"] == nid  # notes_fts follows
    counts = marginalia.merge_notes(db, [
        {"id": nid, "conversation_id": "c1", "text": "stale copy",
         "updated_at": _utc(later - timedelta(days=4))}])
    assert counts == {**counts, "unchanged": 1, "updated": 0}
    assert _row(db, nid)["text"] == "edited elsewhere"


def test_merge_is_idempotent(db):
    later = _utc(datetime.now() + timedelta(hours=1))
    note = {"id": "n", "conversation_id": "c1", "text": "x", "created_at": later,
            "updated_at": later}
    assert marginalia.merge_notes(db, [note])["added"] == 1
    again = marginalia.merge_notes(db, [dict(note), dict(note, text="x")])
    assert again["unchanged"] == 2 and again["added"] == again["updated"] == 0




def test_a_newer_delete_archives_and_nothing_restores(db):
    nid = db.add_note(conversation_id="c1", text="to delete")
    later = datetime.now() + timedelta(days=2)
    counts = marginalia.merge_notes(db, [
        {"id": nid, "conversation_id": "c1", "text": "to delete",
         "updated_at": _utc(later), "archived_at": _utc(later)}])
    assert counts["archived"] == 1 and counts["updated"] == 0
    archived_at = _row(db, nid)["archived_at"]
    assert archived_at.endswith("Z")
    # A still newer copy without archived_at (an older bundle edited later,
    # say) changes the text but does not bring the note back.
    marginalia.merge_notes(db, [
        {"id": nid, "conversation_id": "c1", "text": "edited",
         "updated_at": _utc(later + timedelta(hours=1))}])
    row = _row(db, nid)
    assert row["archived_at"] == archived_at and row["text"] == "edited"


def test_an_older_delete_loses_to_a_newer_edit(db):
    nid = db.add_note(conversation_id="c1", text="kept")
    earlier = datetime.now() - timedelta(days=2)
    marginalia.merge_notes(db, [
        {"id": nid, "conversation_id": "c1", "text": "kept",
         "updated_at": _utc(earlier), "archived_at": _utc(earlier)}])
    assert _row(db, nid)["archived_at"] is None




def test_reply_to_a_missing_parent_is_kept_detached(db):
    counts = marginalia.merge_notes(db, [
        {"id": "r", "conversation_id": "c1", "text": "orphan reply",
         "parent_note_id": "hard-deleted"}])
    assert counts["added"] == 1 and counts["detached"] == 1
    assert _row(db, "r")["parent_note_id"] is None




def test_round_trip_through_arkiv(db, tmp_path):
    """Export, merge into a fresh database, export again: same notes."""
    top = db.add_note(conversation_id="c1", message_id="m1", text="top",
                      kind="question", anchor_start=0, anchor_end=5)
    db.add_note(conversation_id="c1", message_id="m1", text="reply", parent_note_id=top)
    gone = db.add_note(conversation_id="c1", text="gone")
    marginalia.set_archived(db, gone, True)
    arkiv_export([_conv()], str(tmp_path / "one"), db=db, include_archived=True)
    first = _notes_in(_records(tmp_path / "one"))

    with Database(str(tmp_path / "fresh")) as fresh:
        fresh.save_conversation(_conv())
        incoming = []
        for rec in _records(tmp_path / "one"):
            meta = rec["metadata"]
            for note in meta.get("notes", []):
                incoming.append({**note, "conversation_id": meta["conversation_id"],
                                 "message_id": meta["message_id"]})
            for note in meta.get("conversation_notes", []):
                incoming.append({**note, "conversation_id": meta["conversation_id"]})
        assert marginalia.merge_notes(fresh, incoming)["added"] == 3
        arkiv_export([_conv()], str(tmp_path / "two"), db=fresh, include_archived=True)
    second = _notes_in(_records(tmp_path / "two"))
    assert second == first


# ------------------------------------------------------------ tombstones

def test_a_hard_deleted_note_stays_deleted(db):
    """llmB-1: re-importing a bundle made before a hard delete (the viewer
    round trip) must not bring the note back."""
    nid = db.add_note(conversation_id="c1", message_id="m1", text="deleted on purpose")
    old_copy = {**marginalia.export_payload(_row(db, nid)),
                "conversation_id": "c1", "message_id": "m1"}
    marginalia.hard_delete(db, nid)
    counts = marginalia.merge_notes(db, [old_copy])
    assert counts["added"] == 0 and counts["tombstoned"] == 1
    assert _row(db, nid) is None
    assert db.search_notes("purpose") == []




def test_a_failed_tombstone_write_keeps_the_note(db):
    """llmB-9: the delete and its tombstone are one transaction."""
    nid = db.add_note(conversation_id="c1", text="still here")
    reply = db.add_note(conversation_id="c1", text="a reply", parent_note_id=nid)
    db.execute_sql(
        "CREATE TABLE IF NOT EXISTS tombstones (uri TEXT PRIMARY KEY, "
        "kind TEXT NOT NULL, deleted_at TEXT NOT NULL)")
    db.execute_sql(
        "CREATE TRIGGER no_tombstones BEFORE INSERT ON tombstones "
        "BEGIN SELECT RAISE(ABORT, 'locked'); END")
    with pytest.raises(Exception, match="locked"):
        marginalia.hard_delete(db, nid, with_replies=True)
    assert _row(db, nid)["text"] == "still here" and _row(db, reply) is not None
    assert len(db.search_notes("still")) == 1  # the full-text entry too
    assert db.execute_sql("SELECT COUNT(*) AS n FROM tombstones") == [{"n": 0}]


def test_hard_delete_refuses_replies_unless_asked(db):
    parent = db.add_note(conversation_id="c1", text="parent")
    child = db.add_note(conversation_id="c1", text="child", parent_note_id=parent)
    with pytest.raises(marginalia.MarginaliaError, match="1 reply"):
        marginalia.hard_delete(db, parent)
    marginalia.hard_delete(db, parent, with_replies=True)
    assert _row(db, parent) is None and _row(db, child) is None
    uris = {r["uri"] for r in db.execute_sql("SELECT uri FROM tombstones")}
    assert uris == {marginalia.note_uri(parent), marginalia.note_uri(child)}


# ------------------------------------------------- the caller's transaction





# --------------------------------------------------------------- edit times









