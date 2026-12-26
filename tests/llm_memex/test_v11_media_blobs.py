"""Tests for schema v11: lossless binary media/image/document offloading in
messages.content and messages.metadata, v10 -> v11 migration, and opt-in
WebP image transcoding via ``llm-memex compact --transcode-images webp``."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import sqlite3
import subprocess
import sys
import zlib
from datetime import datetime, timezone

from PIL import Image, ImageFilter

from llm_memex.blobs import BLOB_KEY, ENCODING_RAW, ENCODING_ZLIB
from llm_memex.cli import main as cli_main
from llm_memex.db import Database, SCHEMA_VERSION
from llm_memex.exporters._snapshot import take_snapshot
from llm_memex.models import Conversation, Message, text_block
from llm_memex.read import fetch_messages, first_message_preview


def _make_png_bytes(
    width: int = 240,
    height: int = 180,
    *,
    mode: str = "RGB",
    seed: int = 0,
) -> bytes:
    """Create a realistic photo-like PNG (>20 KiB) that lossy WebP shrinks well."""
    rng = random.Random(seed)
    n = width * height
    if mode == "RGBA":
        raw = bytes(rng.getrandbits(8) for _ in range(n * 4))
        img = Image.frombytes("RGBA", (width, height), raw).filter(ImageFilter.GaussianBlur(1.5))
    elif mode == "L":
        raw = bytes(rng.getrandbits(8) for _ in range(n))
        img = Image.frombytes("L", (width, height), raw).filter(ImageFilter.GaussianBlur(1.5))
    elif mode == "P":
        rgb = Image.open(io.BytesIO(_make_png_bytes(width, height, mode="RGB", seed=seed)))
        img = rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
    else:
        raw = bytes(rng.getrandbits(8) for _ in range(n * 3))
        img = Image.frombytes("RGB", (width, height), raw).filter(ImageFilter.GaussianBlur(1.5))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_solid_png_bytes(width: int = 400, height: int = 400) -> bytes:
    """A flat-color PNG compresses to <1 KiB, smaller than WebP (for not-smaller guard)."""
    img = Image.new("RGB", (width, height), (12, 34, 56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_animated_png_bytes() -> bytes:
    rng = random.Random(99)
    f1 = Image.frombytes("RGB", (96, 96), bytes(rng.getrandbits(8) for _ in range(96 * 96 * 3)))
    f2 = Image.frombytes("RGB", (96, 96), bytes(rng.getrandbits(8) for _ in range(96 * 96 * 3)))
    buf = io.BytesIO()
    f1.save(buf, format="PNG", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 240, height: int = 180, seed: int = 1) -> bytes:
    img = Image.open(io.BytesIO(_make_png_bytes(width, height, mode="RGB", seed=seed)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=98)
    return buf.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _make_conv(
    conv_id: str,
    blocks: list[dict],
    metadata: dict | None = None,
) -> Conversation:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    conv = Conversation(id=conv_id, title=f"Title {conv_id}", created_at=now, updated_at=now)
    conv.add_message(
        Message(id="m1", role="user", content=blocks, created_at=now, metadata=metadata or {})
    )
    return conv


def test_v11_lossless_media_image_document_and_metadata_roundtrip(tmp_path, monkeypatch):
    """All v11 base64 shapes offload losslessly, deduplicate across content & metadata,
    hydrate across every read/snapshot/redact surface, and survive prune_orphan_blobs."""
    db_dir = tmp_path / "v11"
    png_raw = _make_png_bytes(seed=1)
    png_b64 = _b64(png_raw)
    pdf_raw = b"%PDF-1.4\n" + (b"0123456789abcdef" * 350)
    pdf_b64 = _b64(pdf_raw)
    non_canonical_b64 = "\n".join(png_b64[i : i + 76] for i in range(0, len(png_b64), 76))
    tiny_b64 = _b64(b"tiny")

    blocks_c1 = [
        text_block("Inspect screenshot and secret_token_xyz"),
        {"type": "media", "media_type": "image/png", "data": png_b64},
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": [
                {"type": "media", "media_type": "image/png", "data": png_b64},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                },
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                },
                # Non-canonical whitespace b64 + tiny b64 stay inline losslessly.
                {"type": "media", "media_type": "image/png", "data": non_canonical_b64},
                {"type": "media", "media_type": "image/png", "data": tiny_b64},
            ],
        },
    ]
    meta_c1 = {
        "tool_use_result": {
            "type": "image",
            "file": {"base64": png_b64, "type": "image/png", "originalSize": len(png_raw)},
        }
    }
    meta_c2 = {
        "tool_use_result": [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
            }
        ]
    }

    with Database(str(db_dir)) as db:
        assert db.schema_version == SCHEMA_VERSION == 11
        db.save_conversation(_make_conv("c1", blocks_c1, metadata=meta_c1))
        db.save_conversation(_make_conv("c2", [text_block("metadata only ref")], metadata=meta_c2))

        # Only 2 unique raw blobs stored (1 PNG deduped across 5 refs + 1 PDF).
        blobs = {
            r["sha256"]: (r["raw_bytes"], r["encoding"])
            for r in db.execute_sql("SELECT sha256, raw_bytes, encoding FROM content_blobs")
        }
        png_sha = hashlib.sha256(png_raw).hexdigest()
        pdf_sha = hashlib.sha256(pdf_raw).hexdigest()
        assert blobs == {
            png_sha: (len(png_raw), ENCODING_RAW),
            pdf_sha: (len(pdf_raw), ENCODING_RAW),
        }

        # Raw DB rows hold compact refs for canonical >=4 KiB payloads, inline for non-canonical/tiny.
        raw_row = db.conn.execute(
            "SELECT content, metadata FROM messages WHERE conversation_id='c1' AND id='m1'"
        ).fetchone()
        raw_blocks = json.loads(raw_row["content"])
        assert raw_blocks[1]["data"][BLOB_KEY] == png_sha
        assert raw_blocks[1]["data"]["encoding"] == "base64"
        assert raw_blocks[2]["content"][3]["data"] == non_canonical_b64
        assert raw_blocks[2]["content"][4]["data"] == tiny_b64
        raw_meta = json.loads(raw_row["metadata"])
        assert raw_meta["tool_use_result"]["file"]["base64"][BLOB_KEY] == png_sha

        # All Python read surfaces hydrate losslessly.
        loaded = db.load_conversation("c1")
        assert loaded.messages["m1"].content == blocks_c1
        assert loaded.messages["m1"].metadata == meta_c1
        assert db.load_conversation("c2").messages["m1"].metadata == meta_c2
        assert db.get_message_content("c1", "m1") == blocks_c1
        fetched = fetch_messages(db, "c1", ["m1"])
        assert json.loads(fetched["m1"]["content"]) == blocks_c1
        preview = first_message_preview(db, "c1", 200)
        assert "Inspect screenshot" in preview["text"]

        # Snapshot hydrates both content and (with include_host_paths) metadata.
        snap_host = tmp_path / "snap_host.db"
        take_snapshot(
            db.db_path, snap_host, include_notes=True, include_archived=False, include_host_paths=True
        )
        sconn = sqlite3.connect(str(snap_host))
        scontent, smeta = sconn.execute(
            "SELECT content, metadata FROM messages WHERE conversation_id='c1'"
        ).fetchone()
        sconn.close()
        assert json.loads(scontent) == blocks_c1
        assert json.loads(smeta)["tool_use_result"]["file"]["base64"] == png_b64

        # Redact script works cleanly on media-bearing messages and preserves media blocks.
        from types import SimpleNamespace
        from llm_memex.scripts.redact import run as redact_run

        redact_args = SimpleNamespace(
            words="secret_token_xyz", patterns=None, pattern_file=None,
            level="word", match_mode="any", yes=True,
        )
        stats = redact_run(db, redact_args, apply=True)
        assert stats["word_redactions"] == 1
        after_redact = db.load_conversation("c1").messages["m1"].content
        assert "[REDACTED]" in after_redact[0]["text"]
        assert after_redact[1]["data"] == png_b64

        # Deleting c1 leaves c2's metadata referencing png_sha; compact must keep png_sha and prune pdf_sha.
        db.delete_conversation("c1")

    monkeypatch.setattr(sys, "argv", ["llm-memex", "compact", "--db", str(db_dir)])
    cli_main()
    with Database(str(db_dir), readonly=True) as db:
        remaining = {r["sha256"] for r in db.execute_sql("SELECT sha256 FROM content_blobs")}
        assert remaining == {png_sha}
        assert db.load_conversation("c2").messages["m1"].metadata == meta_c2


def test_readonly_v10_db_without_encoding_column_hydrates_cleanly(tmp_path):
    """A read-only v10 DB whose content_blobs lacks the v11 encoding column still hydrates."""
    db_dir = tmp_path / "ro_v10"
    db_dir.mkdir()
    db_file = db_dir / "conversations.db"
    big_text = "compiler output line\n" * 400
    raw = big_text.encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    gz = zlib.compress(raw, 6)

    conn = sqlite3.connect(str(db_file))
    conn.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT, source TEXT, model TEXT, summary TEXT,
            message_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
            starred_at DATETIME, pinned_at DATETIME, archived_at DATETIME,
            parent_conversation_id TEXT, sensitive BOOLEAN NOT NULL DEFAULT 0,
            metadata JSON NOT NULL DEFAULT '{}',
            title_user TEXT, metadata_user JSON, tags_removed JSON, modified_at TEXT
        );
        CREATE TABLE messages (
            conversation_id TEXT NOT NULL, id TEXT NOT NULL, role TEXT NOT NULL,
            parent_id TEXT, model TEXT, created_at DATETIME,
            sensitive BOOLEAN NOT NULL DEFAULT 0, content JSON NOT NULL,
            metadata JSON NOT NULL DEFAULT '{}',
            PRIMARY KEY (conversation_id, id)
        );
        CREATE TABLE tags (conversation_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (conversation_id, tag));
        CREATE TABLE content_blobs (sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, data BLOB NOT NULL);
        CREATE TABLE messages_fts_map (fts_id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL, message_id TEXT NOT NULL, UNIQUE(conversation_id, message_id));
        CREATE VIRTUAL TABLE messages_fts USING fts5(text, content='', contentless_delete=1, tokenize='porter unicode61');
        CREATE TABLE schema_version (version INTEGER NOT NULL, utc_since TEXT);
        INSERT INTO schema_version (version, utc_since) VALUES (10, '2026-06-01T00:00:00.000000Z');
    """)
    conn.execute("INSERT INTO content_blobs (sha256, raw_bytes, data) VALUES (?, ?, ?)", (sha, len(raw), gz))
    conn.execute(
        "INSERT INTO conversations (id, title, message_count, created_at, updated_at, modified_at) "
        "VALUES ('c1', 'v10', 1, '2026-06-01 00:00:00', '2026-06-01 00:00:00', '2026-06-01T00:00:00.000000Z')"
    )
    ref_blocks = [{"type": "tool_result", "tool_use_id": "t", "content": {BLOB_KEY: sha, "raw_bytes": len(raw), "preview": big_text[:200]}}]
    conn.execute(
        "INSERT INTO messages (conversation_id, id, role, content) VALUES ('c1', 'm1', 'user', ?)",
        (json.dumps(ref_blocks),),
    )
    conn.commit()
    conn.close()

    with Database(str(db_dir), readonly=True) as db:
        assert db.schema_version == 10
        assert db.load_conversation("c1").messages["m1"].content[0]["content"] == big_text


def test_migrate_v10_to_v11_offloads_media_and_preserves_zlib_blobs(tmp_path, monkeypatch):
    """Build a synthetic v10 DB with a zlib text blob + repeated inline PNGs in content
    and metadata, migrate to v11 via CLI, and verify size shrinks + 100% lossless roundtrip."""
    db_dir = tmp_path / "legacy_v10"
    db_dir.mkdir()
    db_file = db_dir / "conversations.db"
    png_raw = _make_png_bytes(seed=7)
    png_b64 = _b64(png_raw)
    big_text = "v10 existing tool output\n" * 300
    text_raw = big_text.encode("utf-8")
    text_sha = hashlib.sha256(text_raw).hexdigest()

    conn = sqlite3.connect(str(db_file))
    conn.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT, source TEXT, model TEXT, summary TEXT,
            message_count INTEGER NOT NULL DEFAULT 0,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
            starred_at DATETIME, pinned_at DATETIME, archived_at DATETIME,
            parent_conversation_id TEXT, sensitive BOOLEAN NOT NULL DEFAULT 0,
            metadata JSON NOT NULL DEFAULT '{}',
            title_user TEXT, metadata_user JSON, tags_removed JSON, modified_at TEXT
        );
        CREATE TABLE messages (
            conversation_id TEXT NOT NULL, id TEXT NOT NULL, role TEXT NOT NULL,
            parent_id TEXT, model TEXT, created_at DATETIME,
            sensitive BOOLEAN NOT NULL DEFAULT 0, content JSON NOT NULL,
            metadata JSON NOT NULL DEFAULT '{}',
            PRIMARY KEY (conversation_id, id)
        );
        CREATE TABLE tags (conversation_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (conversation_id, tag));
        CREATE TABLE enrichments (conversation_id TEXT NOT NULL, type TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL, confidence REAL, created_at DATETIME NOT NULL, PRIMARY KEY (conversation_id, type, value));
        CREATE TABLE provenance (conversation_id TEXT NOT NULL, source_type TEXT NOT NULL, source_file TEXT, source_id TEXT, source_hash TEXT, imported_at DATETIME NOT NULL, importer_version TEXT, source_format TEXT, source_fingerprint TEXT, PRIMARY KEY (conversation_id, source_type));
        CREATE TABLE notes (id TEXT PRIMARY KEY, target_kind TEXT NOT NULL, conversation_id TEXT, message_id TEXT, text TEXT NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, kind TEXT NOT NULL DEFAULT 'freeform', anchor_start INTEGER, anchor_end INTEGER, anchor_hash TEXT, parent_note_id TEXT, archived_at DATETIME, modified_at TEXT);
        CREATE TABLE tombstones (uri TEXT PRIMARY KEY, kind TEXT NOT NULL, deleted_at TEXT NOT NULL);
        CREATE TABLE content_blobs (sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, data BLOB NOT NULL);
        CREATE TABLE messages_fts_map (fts_id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL, message_id TEXT NOT NULL, UNIQUE(conversation_id, message_id));
        CREATE VIRTUAL TABLE messages_fts USING fts5(text, content='', contentless_delete=1, tokenize='porter unicode61');
        CREATE VIRTUAL TABLE notes_fts USING fts5(note_id UNINDEXED, conversation_id UNINDEXED, message_id UNINDEXED, text, tokenize='porter unicode61');
        CREATE TABLE schema_version (version INTEGER NOT NULL, utc_since TEXT);
        INSERT INTO schema_version (version, utc_since) VALUES (10, '2026-06-01T00:00:00.000000Z');
    """)
    conn.execute(
        "INSERT INTO content_blobs (sha256, raw_bytes, data) VALUES (?, ?, ?)",
        (text_sha, len(text_raw), zlib.compress(text_raw, 6)),
    )
    for i in range(8):
        blocks = [
            {"type": "text", "text": f"conv {i}"},
            {"type": "tool_result", "tool_use_id": "t1", "content": {BLOB_KEY: text_sha, "raw_bytes": len(text_raw), "preview": big_text[:200]}},
            {
                "type": "tool_result",
                "tool_use_id": "t2",
                "content": [
                    {"type": "media", "media_type": "image/png", "data": png_b64},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                ],
            },
        ]
        meta = {"tool_use_result": {"type": "image", "file": {"base64": png_b64, "type": "image/png"}}}
        conn.execute(
            "INSERT INTO conversations (id, title, message_count, created_at, updated_at, modified_at) "
            "VALUES (?, ?, 1, '2026-06-01 00:00:00', '2026-06-01 00:00:00', '2026-06-01T00:00:00.000000Z')",
            (f"c{i}", f"Chat {i}"),
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, id, role, content, metadata) VALUES (?, 'm1', 'user', ?, ?)",
            (f"c{i}", json.dumps(blocks), json.dumps(meta)),
        )
    conn.commit()
    conn.close()

    size_before = db_file.stat().st_size
    monkeypatch.setattr(sys, "argv", ["llm-memex", "migrate", "--db", str(db_dir), "--no-backup", "--vacuum"])
    cli_main()
    size_after = db_file.stat().st_size

    assert size_after < size_before * 0.35
    with Database(str(db_dir), readonly=True) as db:
        assert db.schema_version == 11
        by_enc = {
            r["encoding"]: r["n"]
            for r in db.execute_sql("SELECT encoding, COUNT(*) AS n FROM content_blobs GROUP BY encoding")
        }
        assert by_enc == {ENCODING_ZLIB: 1, ENCODING_RAW: 1}
        msg = db.load_conversation("c3").messages["m1"]
        assert msg.content[1]["content"] == big_text
        assert msg.content[2]["content"][0]["data"] == png_b64
        assert msg.content[2]["content"][1]["source"]["data"] == png_b64
        assert msg.metadata["tool_use_result"]["file"]["base64"] == png_b64


def test_compact_webp_transcoding_and_default_lossless(tmp_path, monkeypatch):
    """Default compact stays lossless; compact --transcode-images webp shrinks PNG/JPEG
    blobs (RGB, RGBA, L, P) and inline images, skips animated/corrupt/PDFs, updates
    media_type to image/webp, prunes old blobs, and hydrates valid WebP images."""
    db_dir = tmp_path / "webp_test"
    rgb_png = _make_png_bytes(mode="RGB", seed=2)
    rgba_png = _make_png_bytes(mode="RGBA", seed=3)
    gray_png = _make_png_bytes(mode="L", seed=4)
    pal_png = _make_png_bytes(mode="P", seed=5)
    jpg_raw = _make_jpeg_bytes(seed=6)
    anim_png = _make_animated_png_bytes()
    corrupt_png = b"\x89PNG\r\n\x1a\n" + (b"\x00\xff" * 2500)
    pdf_raw = b"%PDF-1.4\n" + (b"pdfdata" * 700)
    inline_png = _make_png_bytes(width=120, height=90, mode="RGB", seed=11)

    with Database(str(db_dir)) as db:
        db.save_conversation(_make_conv(
            "c1",
            [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "media", "media_type": "image/png", "data": _b64(rgb_png)},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(rgba_png)}},
                    {"type": "media", "media_type": "image/png", "data": _b64(gray_png)},
                    {"type": "media", "media_type": "image/png", "data": _b64(pal_png)},
                    {"type": "media", "media_type": "image/jpeg", "data": _b64(jpg_raw)},
                    {"type": "media", "media_type": "image/png", "data": _b64(anim_png)},
                    {"type": "media", "media_type": "image/png", "data": _b64(corrupt_png)},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _b64(pdf_raw)}},
                ]},
            ],
            metadata={"tool_use_result": {"type": "image", "file": {"base64": _b64(rgb_png), "type": "image/png"}}},
        ))
        # Also insert an inline (un-offloaded) PNG directly into messages to cover inline transcoding.
        db.save_conversation(_make_conv("c2", [text_block("placeholder")]))
        db.conn.execute(
            "UPDATE messages SET content=? WHERE conversation_id='c2' AND id='m1'",
            (json.dumps([{"type": "media", "media_type": "image/png", "data": _b64(inline_png)}]),),
        )
        db.conn.commit()

    # Default compact must remain 100% lossless (no transcoding).
    monkeypatch.setattr(sys, "argv", ["llm-memex", "compact", "--db", str(db_dir)])
    cli_main()
    with Database(str(db_dir), readonly=True) as db:
        items = db.load_conversation("c1").messages["m1"].content[0]["content"]
        assert items[0]["media_type"] == "image/png"
        assert base64.b64decode(items[0]["data"]) == rgb_png

    # Dry-run with --transcode-images webp must not modify anything.
    monkeypatch.setattr(
        sys, "argv", ["llm-memex", "compact", "--db", str(db_dir), "--transcode-images", "webp", "--dry-run"]
    )
    cli_main()
    with Database(str(db_dir), readonly=True) as db:
        assert db.load_conversation("c1").messages["m1"].content[0]["content"][0]["media_type"] == "image/png"

    # Real opt-in WebP transcoding.
    db_file = db_dir / "conversations.db"
    size_before = db_file.stat().st_size
    monkeypatch.setattr(
        sys, "argv", ["llm-memex", "compact", "--db", str(db_dir), "--transcode-images", "webp", "--image-quality", "80"]
    )
    cli_main()
    size_after = db_file.stat().st_size
    assert size_after < size_before

    with Database(str(db_dir), readonly=True) as db:
        msg = db.load_conversation("c1").messages["m1"]
        items = msg.content[0]["content"]

        # RGB, RGBA, L, P PNGs and JPEG converted to valid smaller WebP images.
        for idx, orig_raw in ((0, rgb_png), (2, gray_png), (3, pal_png), (4, jpg_raw)):
            assert items[idx]["media_type"] == "image/webp"
            decoded = base64.b64decode(items[idx]["data"])
            assert len(decoded) < len(orig_raw)
            with Image.open(io.BytesIO(decoded)) as im:
                assert im.format == "WEBP"

        # RGBA image block preserves alpha and updates source.media_type.
        assert items[1]["source"]["media_type"] == "image/webp"
        rgba_decoded = base64.b64decode(items[1]["source"]["data"])
        assert len(rgba_decoded) < len(rgba_png)
        with Image.open(io.BytesIO(rgba_decoded)) as im:
            assert im.format == "WEBP"
            assert im.mode == "RGBA"

        # Metadata tool_use_result updated to image/webp and matches deduped WebP bytes.
        assert msg.metadata["tool_use_result"]["file"]["type"] == "image/webp"
        assert msg.metadata["tool_use_result"]["file"]["base64"] == items[0]["data"]

        # Animated PNG, corrupt PNG, and PDF untouched losslessly.
        assert items[5]["media_type"] == "image/png"
        assert base64.b64decode(items[5]["data"]) == anim_png
        assert items[6]["media_type"] == "image/png"
        assert base64.b64decode(items[6]["data"]) == corrupt_png
        assert items[7]["source"]["media_type"] == "application/pdf"
        assert base64.b64decode(items[7]["source"]["data"]) == pdf_raw

        # Inline un-offloaded PNG in c2 was also transcoded to valid smaller WebP.
        c2_block = db.load_conversation("c2").messages["m1"].content[0]
        assert c2_block["media_type"] == "image/webp"
        c2_decoded = base64.b64decode(c2_block["data"])
        assert len(c2_decoded) < len(inline_png)
        with Image.open(io.BytesIO(c2_decoded)) as im:
            assert im.format == "WEBP"

        # Old replaced PNG/JPEG blobs were pruned.
        shas = {r["sha256"] for r in db.execute_sql("SELECT sha256 FROM content_blobs")}
        for replaced in (rgb_png, rgba_png, gray_png, pal_png, jpg_raw):
            assert hashlib.sha256(replaced).hexdigest() not in shas
        for kept in (anim_png, corrupt_png, pdf_raw):
            assert hashlib.sha256(kept).hexdigest() in shas


def test_transcode_skips_when_webp_not_smaller():
    """Not-smaller guard: PNGs where WebP is >= original size return None."""
    from llm_memex.transcode import transcode_image_bytes_to_webp

    # Sharp 2-color checkerboard compresses to a few hundred bytes in PNG deflate,
    # whereas lossy WebP at high quality is significantly larger.
    img = Image.new("RGB", (256, 256))
    px = img.load()
    for y in range(256):
        for x in range(256):
            px[x, y] = (255, 0, 0) if (x + y) % 2 == 0 else (0, 255, 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    checker_png = buf.getvalue()
    assert transcode_image_bytes_to_webp(checker_png, quality=95, method=2) is None


def test_cli_help_does_not_import_pillow():
    """Pillow must be imported lazily only when transcoding images."""
    code = (
        "import sys\n"
        "from llm_memex.cli import main\n"
        "sys.argv = ['llm-memex', '--help']\n"
        "try:\n"
        "    main()\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert 'PIL' not in sys.modules, 'PIL imported eagerly on --help'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
