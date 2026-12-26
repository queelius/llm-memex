"""Opt-in image transcoding (PNG/JPEG -> WebP) for ``llm-memex compact``.

Pillow is imported lazily inside this module so normal CLI and MCP startup
incurs zero image-library import cost.

Transcoding is crash-safe and resumable:
1. New WebP blobs are inserted into ``content_blobs`` in bounded chunks while
   the original PNG/JPEG blobs remain intact.
2. ``messages.content`` and ``messages.metadata`` references (and any inline
   PNG/JPEG payloads) are rewritten in batched commits.
3. Callers then prune orphaned old blobs and ``VACUUM``.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from llm_memex.blobs import (
    BLOB_KEY,
    BLOB_THRESHOLD,
    ENCODING_RAW,
    _is_blob_ref,
    store_blobs,
)

TRANSCODABLE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/jpg"})
_METADATA_MIME_KEYS = ("type", "media_type", "mimeType", "mime_type")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

_CHUNK_MAX_BLOBS = 64
_CHUNK_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB raw input per worker batch
_MSG_BATCH_SIZE = 200


def _ensure_webp_support() -> None:
    try:
        from PIL import Image, features  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for --transcode-images webp (install `Pillow`)."
        ) from exc
    if not features.check("webp"):
        raise RuntimeError(
            "Installed Pillow build lacks WebP encoder support (features.check('webp') is False)."
        )


def _normalize_media_type(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.split(";", 1)[0].strip().lower()


def _is_png_or_jpeg_bytes(raw: bytes) -> bool:
    return raw.startswith(_PNG_MAGIC) or raw.startswith(_JPEG_MAGIC)


def transcode_image_bytes_to_webp(
    raw_bytes: bytes, *, quality: int = 80, method: int = 2
) -> Optional[bytes]:
    """Decode PNG/JPEG *raw_bytes* and return smaller WebP bytes, or ``None``.

    Skips animated images, non-PNG/JPEG formats, corrupt/truncated payloads,
    and outputs that are not strictly smaller than *raw_bytes*.
    """
    if not raw_bytes or not _is_png_or_jpeg_bytes(raw_bytes):
        return None
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in ("PNG", "JPEG"):
                return None
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None
            img.load()
            if img.format == "JPEG":
                img = ImageOps.exif_transpose(img)
            mode = img.mode
            has_transparency = "transparency" in img.info
            if mode == "P":
                img = img.convert("RGBA" if has_transparency else "RGB")
            elif mode in ("LA", "PA", "RGBA") or has_transparency:
                if mode != "RGBA":
                    img = img.convert("RGBA")
            elif mode != "RGB":
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=quality, method=method)
            webp_bytes = buf.getvalue()
    except Exception:
        return None
    if not webp_bytes or len(webp_bytes) >= len(raw_bytes):
        return None
    return webp_bytes


def _ensure_content_blobs_v11(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS content_blobs ("
        "sha256 TEXT PRIMARY KEY, raw_bytes INTEGER NOT NULL, "
        "data BLOB NOT NULL, encoding TEXT NOT NULL DEFAULT 'zlib')"
    )
    cols = {
        (r["name"] if isinstance(r, dict) else r[1])
        for r in conn.execute("PRAGMA table_info(content_blobs)")
    }
    if "encoding" not in cols:
        conn.execute(
            "ALTER TABLE content_blobs ADD COLUMN encoding TEXT NOT NULL DEFAULT 'zlib'"
        )


def count_transcode_candidates(conn: sqlite3.Connection) -> Dict[str, int]:
    """Count candidate PNG/JPEG blobs and inline message rows (read-only)."""
    tables = {
        (r["name"] if isinstance(r, dict) else r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    blob_count = 0
    blob_bytes = 0
    if "content_blobs" in tables:
        cols = {
            (r["name"] if isinstance(r, dict) else r[1])
            for r in conn.execute("PRAGMA table_info(content_blobs)")
        }
        if "encoding" in cols:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(raw_bytes), 0) FROM content_blobs "
                "WHERE encoding = 'raw' AND ("
                "  substr(data, 1, 8) = X'89504E470D0A1A0A' "
                "  OR substr(data, 1, 3) = X'FFD8FF'"
                ")"
            ).fetchone()
            blob_count = row[0] if not isinstance(row, dict) else next(iter(row.values()))
            blob_bytes = row[1] if not isinstance(row, dict) else list(row.values())[1]
    inline_row = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE "
        "(content LIKE '%\"image/png\"%' OR content LIKE '%\"image/jpeg\"%' "
        " OR metadata LIKE '%\"image/png\"%' OR metadata LIKE '%\"image/jpeg\"%')"
    ).fetchone()
    msg_rows = inline_row[0] if not isinstance(inline_row, dict) else next(iter(inline_row.values()))
    return {
        "candidate_blobs": int(blob_count),
        "candidate_blob_bytes": int(blob_bytes),
        "candidate_message_rows": int(msg_rows),
    }


def _transcode_inline_b64(
    b64_text: str,
    *,
    quality: int,
    method: int,
    inline_cache: Dict[str, Optional[Tuple[str, bytes]]],
    pending_blobs: Dict[str, Tuple[int, bytes, str]],
) -> Optional[Tuple[Any, int, int]]:
    """Transcode an inline base64 PNG/JPEG string.

    Returns ``(replacement_value, old_raw_len, new_raw_len)`` or ``None``.
    Uses a blob ref if the payload is at least ``BLOB_THRESHOLD``; otherwise
    returns a compact base64 WebP string.
    """
    try:
        raw = base64.b64decode(b64_text, validate=True)
    except (ValueError, TypeError):
        return None
    if not _is_png_or_jpeg_bytes(raw):
        return None
    old_sha = hashlib.sha256(raw).hexdigest()
    if old_sha not in inline_cache:
        webp = transcode_image_bytes_to_webp(raw, quality=quality, method=method)
        if webp is None:
            inline_cache[old_sha] = None
        else:
            new_sha = hashlib.sha256(webp).hexdigest()
            inline_cache[old_sha] = (new_sha, webp)
    hit = inline_cache[old_sha]
    if hit is None:
        return None
    new_sha, webp = hit
    if len(b64_text) >= BLOB_THRESHOLD or len(webp) >= BLOB_THRESHOLD:
        pending_blobs.setdefault(new_sha, (len(webp), webp, ENCODING_RAW))
        return (
            {BLOB_KEY: new_sha, "raw_bytes": len(webp), "encoding": "base64"},
            len(raw),
            len(webp),
        )
    return base64.b64encode(webp).decode("ascii"), len(raw), len(webp)


def _rewrite_media_block(
    block: Dict[str, Any],
    mapping: Dict[str, Tuple[str, int]],
    *,
    quality: int,
    method: int,
    inline_cache: Dict[str, Optional[Tuple[str, bytes]]],
    pending_blobs: Dict[str, Tuple[int, bytes, str]],
    stats: Dict[str, int],
) -> Tuple[Dict[str, Any], bool]:
    btype = block.get("type")
    if btype == "media":
        mt = _normalize_media_type(block.get("media_type"))
        if mt and mt not in TRANSCODABLE_MEDIA_TYPES:
            return block, False
        data = block.get("data")
        if _is_blob_ref(data):
            old_sha = data[BLOB_KEY]
            if old_sha in mapping:
                new_sha, new_len = mapping[old_sha]
                return {
                    **block,
                    "media_type": "image/webp",
                    "data": {BLOB_KEY: new_sha, "raw_bytes": new_len, "encoding": "base64"},
                }, True
        elif isinstance(data, str) and mt in TRANSCODABLE_MEDIA_TYPES:
            res = _transcode_inline_b64(
                data,
                quality=quality,
                method=method,
                inline_cache=inline_cache,
                pending_blobs=pending_blobs,
            )
            if res is not None:
                replacement, old_len, new_len = res
                stats["inline_transcoded"] += 1
                stats["bytes_before"] += old_len
                stats["bytes_after"] += new_len
                return {**block, "media_type": "image/webp", "data": replacement}, True
    elif btype == "image":
        source = block.get("source")
        if not isinstance(source, dict) or source.get("type") != "base64":
            return block, False
        mt = _normalize_media_type(source.get("media_type"))
        if mt and mt not in TRANSCODABLE_MEDIA_TYPES:
            return block, False
        data = source.get("data")
        if _is_blob_ref(data):
            old_sha = data[BLOB_KEY]
            if old_sha in mapping:
                new_sha, new_len = mapping[old_sha]
                return {
                    **block,
                    "source": {
                        **source,
                        "media_type": "image/webp",
                        "data": {BLOB_KEY: new_sha, "raw_bytes": new_len, "encoding": "base64"},
                    },
                }, True
        elif isinstance(data, str) and mt in TRANSCODABLE_MEDIA_TYPES:
            res = _transcode_inline_b64(
                data,
                quality=quality,
                method=method,
                inline_cache=inline_cache,
                pending_blobs=pending_blobs,
            )
            if res is not None:
                replacement, old_len, new_len = res
                stats["inline_transcoded"] += 1
                stats["bytes_before"] += old_len
                stats["bytes_after"] += new_len
                return {
                    **block,
                    "source": {**source, "media_type": "image/webp", "data": replacement},
                }, True
    return block, False


def _rewrite_blocks(
    blocks: Any,
    mapping: Dict[str, Tuple[str, int]],
    *,
    quality: int,
    method: int,
    inline_cache: Dict[str, Optional[Tuple[str, bytes]]],
    pending_blobs: Dict[str, Tuple[int, bytes, str]],
    stats: Dict[str, int],
) -> Tuple[Any, bool]:
    if not isinstance(blocks, list):
        return blocks, False
    out = []
    changed = False
    for block in blocks:
        if not isinstance(block, dict):
            out.append(block)
            continue
        btype = block.get("type")
        if btype == "tool_result" and isinstance(block.get("content"), list):
            new_items = []
            item_changed = False
            for item in block["content"]:
                if isinstance(item, dict) and item.get("type") in ("media", "image"):
                    new_item, m_changed = _rewrite_media_block(
                        item,
                        mapping,
                        quality=quality,
                        method=method,
                        inline_cache=inline_cache,
                        pending_blobs=pending_blobs,
                        stats=stats,
                    )
                    if m_changed:
                        new_items.append(new_item)
                        item_changed = True
                        continue
                new_items.append(item)
            if item_changed:
                out.append({**block, "content": new_items})
                changed = True
                continue
        elif btype in ("media", "image"):
            new_block, m_changed = _rewrite_media_block(
                block,
                mapping,
                quality=quality,
                method=method,
                inline_cache=inline_cache,
                pending_blobs=pending_blobs,
                stats=stats,
            )
            if m_changed:
                out.append(new_block)
                changed = True
                continue
        out.append(block)
    return (out if changed else blocks), changed


def _rewrite_metadata(
    meta: Any,
    mapping: Dict[str, Tuple[str, int]],
    *,
    quality: int,
    method: int,
    inline_cache: Dict[str, Optional[Tuple[str, bytes]]],
    pending_blobs: Dict[str, Tuple[int, bytes, str]],
    stats: Dict[str, int],
) -> Tuple[Any, bool]:
    if not isinstance(meta, dict):
        return meta, False
    tur = meta.get("tool_use_result")
    if isinstance(tur, dict):
        file_obj = tur.get("file")
        if isinstance(file_obj, dict) and "base64" in file_obj:
            b64_val = file_obj["base64"]
            # Check any explicit MIME type on file_obj; leave non-image files (e.g. PDF) untouched.
            mime_key = None
            mime_val = ""
            for k in _METADATA_MIME_KEYS:
                if isinstance(file_obj.get(k), str) and "/" in file_obj[k]:
                    mime_key = k
                    mime_val = _normalize_media_type(file_obj[k])
                    break
            if mime_val and mime_val not in TRANSCODABLE_MEDIA_TYPES:
                return meta, False
            if _is_blob_ref(b64_val):
                old_sha = b64_val[BLOB_KEY]
                if old_sha in mapping:
                    new_sha, new_len = mapping[old_sha]
                    new_file = {
                        **file_obj,
                        "base64": {
                            BLOB_KEY: new_sha,
                            "raw_bytes": new_len,
                            "encoding": "base64",
                        },
                    }
                    if mime_key is not None:
                        new_file[mime_key] = "image/webp"
                    return {**meta, "tool_use_result": {**tur, "file": new_file}}, True
            elif isinstance(b64_val, str) and (
                not mime_val or mime_val in TRANSCODABLE_MEDIA_TYPES
            ):
                res = _transcode_inline_b64(
                    b64_val,
                    quality=quality,
                    method=method,
                    inline_cache=inline_cache,
                    pending_blobs=pending_blobs,
                )
                if res is not None:
                    replacement, old_len, new_len = res
                    stats["inline_transcoded"] += 1
                    stats["bytes_before"] += old_len
                    stats["bytes_after"] += new_len
                    new_file = {**file_obj, "base64": replacement}
                    if mime_key is not None:
                        new_file[mime_key] = "image/webp"
                    return {**meta, "tool_use_result": {**tur, "file": new_file}}, True
    elif isinstance(tur, list):
        new_items = []
        changed = False
        for item in tur:
            if isinstance(item, dict) and item.get("type") in ("media", "image"):
                new_item, item_changed = _rewrite_media_block(
                    item,
                    mapping,
                    quality=quality,
                    method=method,
                    inline_cache=inline_cache,
                    pending_blobs=pending_blobs,
                    stats=stats,
                )
                if item_changed:
                    new_items.append(new_item)
                    changed = True
                    continue
            new_items.append(item)
        if changed:
            return {**meta, "tool_use_result": new_items}, True
    return meta, False


def transcode_db_images(
    conn: sqlite3.Connection,
    *,
    target_format: str = "webp",
    quality: int = 80,
    method: int = 2,
    workers: Optional[int] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, int]:
    """Transcode PNG/JPEG images in ``content_blobs`` and inline messages to WebP.

    Safe to interrupt at any commit boundary: old blobs remain until the caller
    runs ``prune_orphan_blobs`` after this function completes.
    """
    if target_format != "webp":
        raise ValueError(f"Unsupported transcode format: {target_format!r}")
    if not (1 <= quality <= 100):
        raise ValueError(f"image quality must be 1..100, got {quality}")
    if not (0 <= method <= 6):
        raise ValueError(f"image method must be 0..6, got {method}")

    _ensure_webp_support()
    _ensure_content_blobs_v11(conn)
    conn.commit()

    stats: Dict[str, int] = {
        "blobs_scanned": 0,
        "blobs_transcoded": 0,
        "blobs_skipped": 0,
        "inline_transcoded": 0,
        "messages_updated": 0,
        "bytes_before": 0,
        "bytes_after": 0,
    }

    # Step 1: Identify candidate PNG/JPEG raw blobs in content_blobs.
    cand_rows = conn.execute(
        "SELECT sha256, raw_bytes FROM content_blobs "
        "WHERE encoding = 'raw' AND ("
        "  substr(data, 1, 8) = X'89504E470D0A1A0A' "
        "  OR substr(data, 1, 3) = X'FFD8FF'"
        ")"
    ).fetchall()
    candidates: List[Tuple[str, int]] = [
        (r["sha256"], r["raw_bytes"]) if isinstance(r, dict) else (r[0], r[1])
        for r in cand_rows
    ]
    total_candidates = len(candidates)
    mapping: Dict[str, Tuple[str, int]] = {}
    max_workers = workers or min(8, os.cpu_count() or 4)

    def _work(item: Tuple[str, bytes]) -> Tuple[str, int, Optional[bytes]]:
        sha, data = item
        return sha, len(data), transcode_image_bytes_to_webp(
            data, quality=quality, method=method
        )

    if candidates:
        idx = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while idx < total_candidates:
                chunk_shas: List[str] = []
                chunk_bytes = 0
                while idx < total_candidates and len(chunk_shas) < _CHUNK_MAX_BLOBS:
                    sha, rlen = candidates[idx]
                    if chunk_shas and chunk_bytes + rlen > _CHUNK_MAX_BYTES:
                        break
                    chunk_shas.append(sha)
                    chunk_bytes += rlen
                    idx += 1
                marks = ",".join("?" for _ in chunk_shas)
                blob_rows = conn.execute(
                    f"SELECT sha256, data FROM content_blobs WHERE sha256 IN ({marks})",
                    chunk_shas,
                ).fetchall()
                work_items = [
                    (
                        r["sha256"] if isinstance(r, dict) else r[0],
                        bytes(r["data"] if isinstance(r, dict) else r[1]),
                    )
                    for r in blob_rows
                ]
                pending_new: Dict[str, Tuple[int, bytes, str]] = {}
                for old_sha, old_len, webp_bytes in pool.map(_work, work_items):
                    stats["blobs_scanned"] += 1
                    if webp_bytes is None:
                        stats["blobs_skipped"] += 1
                        continue
                    new_sha = hashlib.sha256(webp_bytes).hexdigest()
                    pending_new.setdefault(
                        new_sha, (len(webp_bytes), webp_bytes, ENCODING_RAW)
                    )
                    mapping[old_sha] = (new_sha, len(webp_bytes))
                    stats["blobs_transcoded"] += 1
                    stats["bytes_before"] += old_len
                    stats["bytes_after"] += len(webp_bytes)
                if pending_new:
                    store_blobs(conn, pending_new)
                    conn.commit()
                if progress is not None:
                    progress(stats["blobs_scanned"], total_candidates)

    # Step 2: Rewrite messages.content and messages.metadata in batched commits.
    inline_cache: Dict[str, Optional[Tuple[str, bytes]]] = {}
    last_rowid = 0
    like_params = (
        f'%"{BLOB_KEY}"%',
        '%"image/png"%',
        '%"image/jpeg"%',
        '%"image/jpg"%',
        f'%"{BLOB_KEY}"%',
        '%"base64"%',
        '%"image/png"%',
        '%"image/jpeg"%',
        '%"image/jpg"%',
    )
    while True:
        rows = conn.execute(
            "SELECT rowid, content, metadata FROM messages "
            "WHERE rowid > ? AND ("
            "  content LIKE ? OR content LIKE ? OR content LIKE ? OR content LIKE ? "
            "  OR metadata LIKE ? OR metadata LIKE ? OR metadata LIKE ? "
            "  OR metadata LIKE ? OR metadata LIKE ?"
            ") ORDER BY rowid LIMIT ?",
            (last_rowid, *like_params, _MSG_BATCH_SIZE),
        ).fetchall()
        if not rows:
            break
        pending_inline: Dict[str, Tuple[int, bytes, str]] = {}
        updates: List[Tuple[str, str, int]] = []
        for r in rows:
            if isinstance(r, dict):
                rid, raw_content, raw_meta = r["rowid"], r["content"], r["metadata"]
            else:
                rid, raw_content, raw_meta = r[0], r[1], r[2]
            last_rowid = rid
            new_content = raw_content
            new_meta = raw_meta
            row_changed = False

            if isinstance(raw_content, str) and (
                BLOB_KEY in raw_content or "image/" in raw_content.lower()
            ):
                try:
                    blocks = json.loads(raw_content)
                except (ValueError, TypeError):
                    blocks = None
                if isinstance(blocks, list):
                    rewritten, c_changed = _rewrite_blocks(
                        blocks,
                        mapping,
                        quality=quality,
                        method=method,
                        inline_cache=inline_cache,
                        pending_blobs=pending_inline,
                        stats=stats,
                    )
                    if c_changed:
                        new_content = json.dumps(rewritten)
                        row_changed = True

            if isinstance(raw_meta, str) and "tool_use_result" in raw_meta and (
                BLOB_KEY in raw_meta
                or '"base64"' in raw_meta
                or "image/" in raw_meta.lower()
            ):
                try:
                    meta = json.loads(raw_meta)
                except (ValueError, TypeError):
                    meta = None
                if isinstance(meta, dict):
                    rewritten_m, m_changed = _rewrite_metadata(
                        meta,
                        mapping,
                        quality=quality,
                        method=method,
                        inline_cache=inline_cache,
                        pending_blobs=pending_inline,
                        stats=stats,
                    )
                    if m_changed:
                        new_meta = json.dumps(rewritten_m)
                        row_changed = True

            if row_changed:
                updates.append((new_content, new_meta, rid))

        if pending_inline:
            store_blobs(conn, pending_inline)
        if updates:
            conn.executemany(
                "UPDATE messages SET content = ?, metadata = ? WHERE rowid = ?",
                updates,
            )
            stats["messages_updated"] += len(updates)
        if pending_inline or updates:
            conn.commit()

    return stats
