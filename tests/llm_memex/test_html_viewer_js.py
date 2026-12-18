"""The HTML viewer's note and arkiv JavaScript, run in Node against a real
exported database (vm + DOM stub in data/viewer_harness.js).

The database reaches the page the way a longecho site ships it (gzip split
into db/NNN.js scripts), which loads in Node without a server.
"""
import gzip
import json
import shutil
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from llm_memex.db import Database
from llm_memex.exporters._longecho_site import (
    copy_sql_js,
    write_db_chunks,
    write_wasm_script,
)
from llm_memex.exporters.html import export as html_export
from llm_memex.exporters.html_template import get_template
from llm_memex.models import Conversation, Message, text_block

DATA = Path(__file__).parent / "data"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

NOTE_TEXT = "PRIVATE-NOTE-MARKER"

# Run after the page's DB is open: the boot path (onDbLoaded) needs a real
# DOM, so tests replace it and call what they exercise directly.
OPEN = """
    ctx.onDbLoaded = () => {};
    ctx.crypto = { randomUUID: () => "fresh-note-id" };
    await ctx.initApp();
"""


def _site_for(db_gz: Path, tmp_path: Path) -> tuple[Path, int]:
    site = tmp_path / "site"
    count = len(write_db_chunks(db_gz, site, chunk_bytes=1 << 20))
    write_wasm_script(site)
    copy_sql_js(site)
    return site, count


def _run(tmp_path: Path, db_gz: Path, program: str):
    """Open ``db_gz`` in the viewer and run ``program`` (an async function
    body with ``ctx``, the page's global scope); return its JSON result."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    site, count = _site_for(db_gz, tmp_path)
    page = get_template("SCHEMA", media_base="../data/assets/",
                        strict_network=True, db_chunks=count)
    inline = page.split("<script>\n", 1)[1].rsplit("</script>", 1)[0]
    script = tmp_path / "inline.js"
    script.write_text(inline, encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(DATA / "viewer_harness.js"), str(script), str(site)],
        input=OPEN + program, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _conv(cid, *messages):
    now = datetime(2025, 3, 1)
    conv = Conversation(cid, now, now, title=f"title {cid}")
    for message in messages:
        conv.add_message(message)
    return conv


def _no_notes_bundle(tmp_path: Path) -> Path:
    """An HTML export made with --no-notes from a DB that has a note."""
    src = tmp_path / "src"
    with Database(str(src)) as db:
        db.save_conversation(_conv("c1", Message(id="m1", role="user",
                                                 content=[text_block("hello")])))
        db.add_note(conversation_id="c1", text=NOTE_TEXT)
    out = tmp_path / "bundle"
    html_export([], str(out), db_path=str(src / "conversations.db"), include_notes=False)
    return out / "conversations.db.gz"


SAVE_AND_PACK = """
    ctx.saveNote("conversation", "c1", null, "a note written in the viewer");
    const records = ctx._buildArkivRecords();
    return {
      notes: ctx.query("SELECT id, text FROM notes"),
      carriers: records.filter(r => r.metadata.target_kind === "conversation")
                       .map(r => r.metadata.conversation_notes),
    };
"""


def test_no_notes_bundle_can_save_and_download(tmp_path):
    """llm-B9: a --no-notes bundle dropped the notes table, so saving a note
    and downloading arkiv both failed with "no such table: notes"."""
    db_gz = _no_notes_bundle(tmp_path)
    assert NOTE_TEXT.encode() not in gzip.decompress(db_gz.read_bytes())
    result = _run(tmp_path, db_gz, SAVE_AND_PACK)
    assert result["notes"] == [{"id": "fresh-note-id", "text": "a note written in the viewer"}]
    [[carried]] = result["carriers"]
    assert {k: carried[k] for k in ("id", "text", "kind")} == {
        "id": "fresh-note-id", "text": "a note written in the viewer", "kind": "freeform"}
    assert carried["created_at"] == carried["updated_at"]


def test_viewer_recreates_a_missing_notes_table(tmp_path):
    """A bundle made before the empty table was kept (or a pre-notes DB
    opened from disk) has no notes table at all: the viewer creates one."""
    db_gz = _no_notes_bundle(tmp_path)
    raw = tmp_path / "legacy.db"
    raw.write_bytes(gzip.decompress(db_gz.read_bytes()))
    with sqlite3.connect(raw) as conn:
        conn.execute("DROP TABLE notes")
    legacy_gz = tmp_path / "legacy.db.gz"
    legacy_gz.write_bytes(gzip.compress(raw.read_bytes()))

    before = _run(tmp_path / "a", legacy_gz, """
        const records = ctx._buildArkivRecords();
        return records.length;
    """)
    assert before == 1  # the download works even before the table exists
    result = _run(tmp_path / "b", legacy_gz, "ctx.ensureNotesTable();\n" + SAVE_AND_PACK)
    assert result["notes"] == [{"id": "fresh-note-id", "text": "a note written in the viewer"}]


def test_on_db_loaded_ensures_the_notes_table():
    page = get_template()
    body = page.split("function onDbLoaded() {", 1)[1].split("\n}\n", 1)[0]
    assert "ensureNotesTable();" in body


def test_arkiv_download_keeps_notes_on_their_own_conversation(tmp_path):
    """llm-B4: notes were grouped by message id alone, and message ids repeat
    across conversations (msg_0, msg_1, ...), so a note on one conversation
    was attached to every conversation sharing the id."""
    src = tmp_path / "src"
    with Database(str(src)) as db:
        for cid in ("conv-g1", "conv-g2"):
            db.save_conversation(_conv(cid, Message(
                id="msg_0", role="user", content=[text_block(f"hello from {cid}")])))
        db.add_note(conversation_id="conv-g2", message_id="msg_0", text="note on g2")
    out = tmp_path / "bundle"
    html_export([], str(out), db_path=str(src / "conversations.db"))
    result = _run(tmp_path / "run", out / "conversations.db.gz", """
        return ctx._buildArkivRecords().map(r => [r.metadata.conversation_id,
                                                  r.metadata.notes || []]);
    """)
    by_conv = {cid: [n["text"] for n in notes] for cid, notes in result}
    assert by_conv == {"conv-g1": [], "conv-g2": ["note on g2"]}


def _run_page(tmp_path: Path, program: str):
    """Run ``program`` against the default page's script, with no database."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    inline = get_template().split("<script>\n", 1)[1].rsplit("</script>", 1)[0]
    script = tmp_path / "inline.js"
    script.write_text(inline, encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(DATA / "viewer_harness.js"), str(script)],
        input=program, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


# Each of these resolves to https://evil.example/x.db under the WHATWG URL
# parser that fetch() uses; the old string check let the first five through.
CROSS_ORIGIN = [
    " https://evil.example/x.db", "\thttps://evil.example/x.db",
    " //evil.example/x.db", "/\\evil.example/x.db", "\\\\evil.example/x.db",
    "https://evil.example/x.db", "//evil.example/x.db", "HTTPS://evil.example/x.db",
    "data:application/octet-stream;base64,AAAA", "javascript:alert(1)",
    "blob:https://evil.example/0f0f", "http://archive.example/site/x.db",
]


def _resolve(tmp_path, href, values):
    origin = href.split("/", 3)
    location = {"href": href, "protocol": href.split(":", 1)[0] + ":",
                "origin": "null" if href.startswith("file:") else "/".join(origin[:3]),
                "search": ""}
    return _run_page(tmp_path, f"""
        ctx.location = {json.dumps(location)};
        return {json.dumps(values)}.map(ctx.sameOriginDbUrl);
    """)


def test_db_param_cross_origin_values_are_refused(tmp_path):
    """llm-B7: ?db= must not load a database from another origin."""
    got = _resolve(tmp_path, "https://archive.example/site/index.html", CROSS_ORIGIN)
    assert got == [None] * len(CROSS_ORIGIN), dict(zip(CROSS_ORIGIN, got))


def test_db_param_same_origin_values_resolve(tmp_path):
    got = _resolve(tmp_path, "https://archive.example/site/index.html", [
        "conversations.db.gz", "../other/x.db", "/root.db",
        "https://archive.example/a.db", "", None,
    ])
    assert got == [
        "https://archive.example/site/conversations.db.gz",
        "https://archive.example/other/x.db",
        "https://archive.example/root.db",
        "https://archive.example/a.db",
        None, None,
    ]


def test_db_param_on_a_file_page_stays_local(tmp_path):
    got = _resolve(tmp_path, "file:///home/reader/site/index.html", [
        "x.db.gz", "data:application/octet-stream;base64,AAAA",
        "//evil.example/x.db", "https://evil.example/x.db", "file://evil.example/x.db",
    ])
    assert got == ["file:///home/reader/site/x.db.gz", None, None, None, None]


def test_init_app_fetches_only_the_checked_url():
    page = get_template()
    body = page.split("async function initApp() {", 1)[1].split("\n}\n", 1)[0]
    assert "var dbUrl = sameOriginDbUrl(dbParam);" in body
    assert "fetchDb(dbUrl)" in body and "fetchDb(dbParam)" not in body


# -- note round trip (llm-B2/B4) ------------------------------------------------


def _annotated_bundle(tmp_path: Path):
    """A source DB with notes using every field, and its HTML bundle."""
    from llm_memex import marginalia

    src = tmp_path / "src"
    with Database(str(src)) as db:
        db.save_conversation(_conv("c1",
            Message(id="m1", role="user", content=[text_block("hello")]),
            Message(id="m2", role="assistant", parent_id="m1",
                    content=[text_block("hi there")])))
        top = db.add_note(conversation_id="c1", message_id="m2", text="a highlight",
                          kind="highlight", anchor_start=0, anchor_end=2, anchor_hash="h")
        db.add_note(conversation_id="c1", message_id="m2", text="a reply",
                    parent_note_id=top)
        db.add_note(conversation_id="c1", text="on the conversation")
        gone = db.add_note(conversation_id="c1", text="archived already")
        marginalia.ensure_archived_column(db)
        marginalia.set_archived(db, gone, True)
    out = tmp_path / "bundle"
    html_export([], str(out), db_path=str(src / "conversations.db"), include_archived=True,
                compress_db=False)
    gz = tmp_path / "published.db.gz"
    gz.write_bytes(gzip.compress((out / "conversations.db").read_bytes()))
    return src, out / "conversations.db", gz


def _notes_of(records):
    found = {}
    for rec in records:
        meta = rec["metadata"]
        for note in meta.get("notes", []) + meta.get("conversation_notes", []):
            found[note["id"]] = dict(note, conversation_id=meta["conversation_id"],
                                     **({"message_id": meta["message_id"]}
                                        if "message_id" in meta and "notes" in meta
                                        and note in meta["notes"] else {}))
    return found


def test_viewer_and_python_emit_the_same_notes(tmp_path):
    """The viewer's arkiv download and the Python exporter write each note
    with the same keys, in the same order, from the same database."""
    from llm_memex.exporters import arkiv_export

    _src, published, gz = _annotated_bundle(tmp_path)
    js = _run(tmp_path / "run", gz, "return ctx._buildArkivRecords();")
    with Database(str(published.parent), readonly=True) as db:
        arkiv_export.export([db.load_conversation("c1")], str(tmp_path / "py"), db=db,
                            include_archived=True)
    py = [json.loads(line) for line in
          (tmp_path / "py" / "conversations.jsonl").read_text().splitlines()]
    js_notes = [n for r in js for n in r["metadata"].get("notes", []) +
                r["metadata"].get("conversation_notes", [])]
    py_notes = [n for r in py for n in r["metadata"].get("notes", []) +
                r["metadata"].get("conversation_notes", [])]
    assert len(js_notes) == 4
    assert [list(n.items()) for n in js_notes] == [list(n.items()) for n in py_notes]


def test_viewer_edits_and_deletes_merge_back(tmp_path):
    """Edit one note and delete another in the viewer, download arkiv, and
    merge it into the owner's database: the edit and the delete arrive."""
    from llm_memex import marginalia

    src, _published, gz = _annotated_bundle(tmp_path)
    with Database(str(src)) as db:
        ids = {r["text"]: r["id"] for r in db.execute_sql("SELECT id, text FROM notes")}
        # Older than any edit the viewer makes.
        db.execute_sql("UPDATE notes SET updated_at = '2020-01-01 00:00:00'")
    edited, deleted = ids["on the conversation"], ids["a reply"]
    result = _run(tmp_path / "run", gz, f"""
        ctx.saveNote("conversation", "c1", null, "edited in the viewer", {json.dumps(edited)});
        ctx.archiveNote({json.dumps(deleted)});
        return {{
          shown: ctx.loadNotesForConversation("c1").map(n => n.id),
          records: ctx._buildArkivRecords(),
        }};
    """)
    assert deleted not in result["shown"] and edited in result["shown"]
    notes = _notes_of(result["records"])
    assert notes[deleted]["archived_at"].endswith("Z")
    with Database(str(src)) as db:
        counts = marginalia.merge_notes(db, list(notes.values()))
        assert counts["updated"] == 1 and counts["archived"] == 1
        assert marginalia.get_row(db, edited)["text"] == "edited in the viewer"
        assert marginalia.get_row(db, deleted)["archived_at"] is not None
        # Merging the same download again changes nothing.
        again = marginalia.merge_notes(db, list(notes.values()))
        assert again["updated"] == again["archived"] == again["added"] == 0


def test_viewer_adds_archived_at_to_an_older_notes_table(tmp_path):
    db_gz = _no_notes_bundle(tmp_path)
    raw = tmp_path / "old.db"
    raw.write_bytes(gzip.decompress(db_gz.read_bytes()))
    with sqlite3.connect(raw) as conn:
        conn.execute("DROP TABLE notes")
        conn.execute("CREATE TABLE notes (id TEXT PRIMARY KEY, target_kind TEXT NOT NULL, "
                     "conversation_id TEXT, message_id TEXT, text TEXT NOT NULL, "
                     "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, "
                     "kind TEXT NOT NULL DEFAULT 'freeform', anchor_start INTEGER, "
                     "anchor_end INTEGER, anchor_hash TEXT, parent_note_id TEXT)")
    old_gz = tmp_path / "old.db.gz"
    old_gz.write_bytes(gzip.compress(raw.read_bytes()))
    result = _run(tmp_path / "run", old_gz, """
        ctx.ensureNotesTable();
        ctx.saveNote("conversation", "c1", null, "x");
        ctx.archiveNote("fresh-note-id");
        return ctx.query("SELECT archived_at IS NOT NULL AS gone FROM notes");
    """)
    assert result == [{"gone": 1}]
