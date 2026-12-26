"""Content-addressed blob storage for oversized tool_result text and media.

Large ``tool_result`` text payloads (>= BLOB_THRESHOLD UTF-8 bytes) are stored
once in ``content_blobs`` (``encoding='zlib'``) keyed by SHA-256 of the
uncompressed UTF-8 bytes and replaced in ``messages.content`` with:

    {"$blob_sha256": "<hex>", "raw_bytes": <int>, "preview": "<first 200 chars>"}

Large base64 media/image/document payloads (>= BLOB_THRESHOLD base64 chars) in
``messages.content`` and ``messages.metadata`` are decoded to raw bytes,
verified for exact canonical base64 roundtrip, stored once in ``content_blobs``
(``encoding='raw'``) keyed by SHA-256 of the decoded raw bytes, and replaced
with:

    {"$blob_sha256": "<hex>", "raw_bytes": <int>, "encoding": "base64"}

Reads hydrate references back to the exact original strings transparently.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import zlib
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

BLOB_THRESHOLD = 4096
BLOB_KEY = "$blob_sha256"
PREVIEW_CHARS = 200
ENCODING_ZLIB = "zlib"
ENCODING_RAW = "raw"
_ZLIB_LEVEL = 6
_OVERHEAD_MARGIN = 128

BlobPendingValue = Union[Tuple[int, bytes], Tuple[int, bytes, str]]


def _offload_string(
    text: str, pending: Dict[str, BlobPendingValue]
) -> Any:
    raw = text.encode("utf-8")
    if len(raw) < BLOB_THRESHOLD:
        return text
    compressed = zlib.compress(raw, _ZLIB_LEVEL)
    if len(compressed) + _OVERHEAD_MARGIN >= len(raw):
        return text
    sha = hashlib.sha256(raw).hexdigest()
    pending.setdefault(sha, (len(raw), compressed, ENCODING_ZLIB))
    return {
        BLOB_KEY: sha,
        "raw_bytes": len(raw),
        "preview": text[:PREVIEW_CHARS],
    }


def _offload_base64(
    b64_text: str, pending: Dict[str, BlobPendingValue]
) -> Any:
    if len(b64_text) < BLOB_THRESHOLD:
        return b64_text
    try:
        raw = base64.b64decode(b64_text, validate=True)
    except (ValueError, TypeError):
        return b64_text
    if not raw:
        return b64_text
    # Guarantee 100% lossless hydration: non-canonical padding/whitespace stays inline.
    if base64.b64encode(raw).decode("ascii") != b64_text:
        return b64_text
    sha = hashlib.sha256(raw).hexdigest()
    pending.setdefault(sha, (len(raw), raw, ENCODING_RAW))
    return {
        BLOB_KEY: sha,
        "raw_bytes": len(raw),
        "encoding": "base64",
    }


def _offload_media_block(
    block: Dict[str, Any],
    pending: Dict[str, BlobPendingValue],
) -> Tuple[Dict[str, Any], bool]:
    btype = block.get("type")
    if btype == "media" and isinstance(block.get("data"), str):
        replaced = _offload_base64(block["data"], pending)
        if replaced is not block["data"]:
            return {**block, "data": replaced}, True
    elif btype in ("image", "document"):
        source = block.get("source")
        if (
            isinstance(source, dict)
            and source.get("type") == "base64"
            and isinstance(source.get("data"), str)
        ):
            replaced = _offload_base64(source["data"], pending)
            if replaced is not source["data"]:
                return {**block, "source": {**source, "data": replaced}}, True
    return block, False


def offload_blocks(
    blocks: List[Dict[str, Any]],
    pending: Dict[str, BlobPendingValue],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return ``(out_blocks, changed)`` with large ``tool_result`` text and
    base64 media/image/document payloads offloaded.

    Never mutates *blocks* or its nested dicts in place.
    """
    if not isinstance(blocks, list):
        return blocks, False
    out: List[Dict[str, Any]] = []
    changed = False
    for block in blocks:
        if not isinstance(block, dict):
            out.append(block)
            continue
        btype = block.get("type")
        if btype == "tool_result":
            content = block.get("content")
            if isinstance(content, str):
                replaced = _offload_string(content, pending)
                if replaced is not content:
                    out.append({**block, "content": replaced})
                    changed = True
                    continue
            elif isinstance(content, list):
                new_items = []
                item_changed = False
                for item in content:
                    if isinstance(item, dict):
                        itype = item.get("type")
                        if itype == "text" and isinstance(item.get("text"), str):
                            replaced = _offload_string(item["text"], pending)
                            if replaced is not item["text"]:
                                new_items.append({**item, "text": replaced})
                                item_changed = True
                                continue
                        elif itype in ("media", "image", "document"):
                            new_item, m_changed = _offload_media_block(item, pending)
                            if m_changed:
                                new_items.append(new_item)
                                item_changed = True
                                continue
                    new_items.append(item)
                if item_changed:
                    out.append({**block, "content": new_items})
                    changed = True
                    continue
        elif btype in ("media", "image", "document"):
            new_block, m_changed = _offload_media_block(block, pending)
            if m_changed:
                out.append(new_block)
                changed = True
                continue
        out.append(block)
    return (out if changed else blocks), changed


def offload_metadata(
    metadata: Dict[str, Any],
    pending: Dict[str, BlobPendingValue],
) -> Tuple[Dict[str, Any], bool]:
    """Return ``(out_metadata, changed)`` with large base64 payloads inside
    ``tool_use_result`` offloaded into ``content_blobs``.

    Handles:
    - ``metadata["tool_use_result"]["file"]["base64"]``
    - ``metadata["tool_use_result"][][type=image|document|media]``

    Never mutates *metadata* or its nested dicts in place.
    """
    if not isinstance(metadata, dict):
        return metadata, False
    tur = metadata.get("tool_use_result")
    if isinstance(tur, dict):
        file_obj = tur.get("file")
        if isinstance(file_obj, dict) and isinstance(file_obj.get("base64"), str):
            replaced = _offload_base64(file_obj["base64"], pending)
            if replaced is not file_obj["base64"]:
                new_tur = {**tur, "file": {**file_obj, "base64": replaced}}
                return {**metadata, "tool_use_result": new_tur}, True
    elif isinstance(tur, list):
        new_items = []
        changed = False
        for item in tur:
            if isinstance(item, dict) and item.get("type") in ("media", "image", "document"):
                new_item, item_changed = _offload_media_block(item, pending)
                if item_changed:
                    new_items.append(new_item)
                    changed = True
                    continue
            new_items.append(item)
        if changed:
            return {**metadata, "tool_use_result": new_items}, True
    return metadata, False


def _is_blob_ref(val: Any) -> bool:
    return isinstance(val, dict) and isinstance(val.get(BLOB_KEY), str)


def collect_blob_refs(obj: Any, *, include_media: bool = True) -> Set[str]:
    """Recursively collect every ``$blob_sha256`` referenced inside *obj*
    (a content blocks list or a metadata dict)."""
    refs: Set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if _is_blob_ref(node):
                if include_media or node.get("encoding") != "base64":
                    refs.add(node[BLOB_KEY])
                return
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item)

    _walk(obj)
    return refs


def _resolve_blob_ref(
    ref: Dict[str, Any], blob_map: Dict[str, Any]
) -> Optional[str]:
    sha = ref[BLOB_KEY]
    if sha not in blob_map:
        return None
    val = blob_map[sha]
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        if ref.get("encoding") == "base64":
            return base64.b64encode(raw).decode("ascii")
        return raw.decode("utf-8")
    return val


def _hydrate_media_block(
    block: Dict[str, Any], blob_map: Dict[str, Any]
) -> Tuple[Dict[str, Any], bool]:
    btype = block.get("type")
    if btype == "media" and _is_blob_ref(block.get("data")):
        val = _resolve_blob_ref(block["data"], blob_map)
        if val is not None:
            return {**block, "data": val}, True
    elif btype in ("image", "document"):
        source = block.get("source")
        if isinstance(source, dict) and _is_blob_ref(source.get("data")):
            val = _resolve_blob_ref(source["data"], blob_map)
            if val is not None:
                return {**block, "source": {**source, "data": val}}, True
    return block, False


def hydrate_blocks(
    blocks: Any, blob_map: Dict[str, Any]
) -> Any:
    """Replace ``$blob_sha256`` references with their original strings."""
    if not isinstance(blocks, list) or not blob_map:
        return blocks
    out = []
    changed = False
    for block in blocks:
        if not isinstance(block, dict):
            out.append(block)
            continue
        btype = block.get("type")
        if btype == "tool_result":
            content = block.get("content")
            if _is_blob_ref(content):
                val = _resolve_blob_ref(content, blob_map)
                if val is not None:
                    out.append({**block, "content": val})
                    changed = True
                    continue
            elif isinstance(content, list):
                new_items = []
                item_changed = False
                for item in content:
                    if isinstance(item, dict):
                        itype = item.get("type")
                        if _is_blob_ref(item.get("text")):
                            val = _resolve_blob_ref(item["text"], blob_map)
                            if val is not None:
                                new_items.append({**item, "text": val})
                                item_changed = True
                                continue
                        elif itype in ("media", "image", "document"):
                            new_item, m_changed = _hydrate_media_block(item, blob_map)
                            if m_changed:
                                new_items.append(new_item)
                                item_changed = True
                                continue
                    new_items.append(item)
                if item_changed:
                    out.append({**block, "content": new_items})
                    changed = True
                    continue
        elif btype in ("media", "image", "document"):
            new_block, m_changed = _hydrate_media_block(block, blob_map)
            if m_changed:
                out.append(new_block)
                changed = True
                continue
        out.append(block)
    return out if changed else blocks


def hydrate_metadata(
    metadata: Any, blob_map: Dict[str, Any]
) -> Any:
    """Replace ``$blob_sha256`` references inside ``metadata.tool_use_result``."""
    if not isinstance(metadata, dict) or not blob_map:
        return metadata
    tur = metadata.get("tool_use_result")
    if isinstance(tur, dict):
        file_obj = tur.get("file")
        if isinstance(file_obj, dict) and _is_blob_ref(file_obj.get("base64")):
            val = _resolve_blob_ref(file_obj["base64"], blob_map)
            if val is not None:
                new_tur = {**tur, "file": {**file_obj, "base64": val}}
                return {**metadata, "tool_use_result": new_tur}
    elif isinstance(tur, list):
        new_items = []
        changed = False
        for item in tur:
            if isinstance(item, dict) and item.get("type") in ("media", "image", "document"):
                new_item, item_changed = _hydrate_media_block(item, blob_map)
                if item_changed:
                    new_items.append(new_item)
                    changed = True
                    continue
            new_items.append(item)
        if changed:
            return {**metadata, "tool_use_result": new_items}
    return metadata


def store_blobs(
    conn_or_cur: Any, pending: Dict[str, BlobPendingValue]
) -> None:
    """Insert deduplicated blobs into ``content_blobs``."""
    if not pending:
        return
    rows = []
    for sha, entry in pending.items():
        if len(entry) == 2:
            raw_len, data = entry
            encoding = ENCODING_ZLIB
        else:
            raw_len, data, encoding = entry
        rows.append((sha, raw_len, data, encoding))
    try:
        conn_or_cur.executemany(
            "INSERT OR IGNORE INTO content_blobs (sha256, raw_bytes, data, encoding) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )
    except sqlite3.OperationalError as exc:
        if "encoding" in str(exc).lower() and all(r[3] == ENCODING_ZLIB for r in rows):
            conn_or_cur.executemany(
                "INSERT OR IGNORE INTO content_blobs (sha256, raw_bytes, data) "
                "VALUES (?, ?, ?)",
                [(sha, raw_len, data) for sha, raw_len, data, _ in rows],
            )
        else:
            raise


def load_blobs(
    conn: sqlite3.Connection,
    hashes: Iterable[str],
    *,
    table: str = "content_blobs",
) -> Dict[str, bytes]:
    """Batch-fetch and decode blobs by SHA-256 to their original raw bytes.

    Tolerates legacy v10 ``content_blobs`` tables without an ``encoding``
    column (all rows treated as ``zlib``).
    """
    unique = list(dict.fromkeys(hashes))
    if not unique:
        return {}
    out: Dict[str, bytes] = {}
    has_encoding = True
    for i in range(0, len(unique), 500):
        chunk = unique[i : i + 500]
        marks = ",".join("?" for _ in chunk)
        rows = None
        if has_encoding:
            try:
                rows = conn.execute(
                    f"SELECT sha256, data, encoding FROM {table} WHERE sha256 IN ({marks})",
                    chunk,
                ).fetchall()
            except sqlite3.OperationalError as exc:
                if "encoding" in str(exc).lower():
                    has_encoding = False
                else:
                    return out
        if not has_encoding:
            try:
                rows = conn.execute(
                    f"SELECT sha256, data FROM {table} WHERE sha256 IN ({marks})",
                    chunk,
                ).fetchall()
            except sqlite3.OperationalError:
                return out
        for row in rows or ():
            if isinstance(row, dict):
                sha = row["sha256"]
                data = row["data"]
                encoding = row.get("encoding", ENCODING_ZLIB)
            else:
                sha = row[0]
                data = row[1]
                encoding = row[2] if len(row) > 2 else ENCODING_ZLIB
            if encoding == ENCODING_RAW:
                out[sha] = bytes(data)
            else:
                out[sha] = zlib.decompress(data)
    return out


def hydrate_content_json(
    conn: sqlite3.Connection,
    raw_content: Optional[str],
    *,
    include_media: bool = True,
) -> List[Dict[str, Any]]:
    """Parse a stored ``messages.content`` JSON string and hydrate any blobs."""
    if not raw_content:
        return []
    blocks = json.loads(raw_content)
    if BLOB_KEY not in raw_content:
        return blocks
    refs = collect_blob_refs(blocks, include_media=include_media)
    if not refs:
        return blocks
    return hydrate_blocks(blocks, load_blobs(conn, refs))


def hydrate_metadata_json(
    conn: sqlite3.Connection, raw_metadata: Optional[str]
) -> Dict[str, Any]:
    """Parse a stored ``messages.metadata`` JSON string and hydrate any blobs."""
    if not raw_metadata:
        return {}
    meta = json.loads(raw_metadata)
    if BLOB_KEY not in raw_metadata:
        return meta
    refs = collect_blob_refs(meta)
    if not refs:
        return meta
    return hydrate_metadata(meta, load_blobs(conn, refs))


def hydrate_message_rows(
    conn: sqlite3.Connection, rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Batch-hydrate ``content`` and ``metadata`` JSON strings across message rows."""
    parsed_content: List[Tuple[int, Any]] = []
    parsed_meta: List[Tuple[int, Any]] = []
    all_refs: Set[str] = set()
    for idx, row in enumerate(rows):
        raw_content = row.get("content")
        if isinstance(raw_content, str) and BLOB_KEY in raw_content:
            blocks = json.loads(raw_content)
            refs = collect_blob_refs(blocks)
            if refs:
                parsed_content.append((idx, blocks))
                all_refs.update(refs)
        raw_meta = row.get("metadata")
        if isinstance(raw_meta, str) and BLOB_KEY in raw_meta:
            meta = json.loads(raw_meta)
            refs = collect_blob_refs(meta)
            if refs:
                parsed_meta.append((idx, meta))
                all_refs.update(refs)
    if not all_refs:
        return rows
    blob_map = load_blobs(conn, all_refs)
    if not blob_map:
        return rows
    hydrated = list(rows)
    for idx, blocks in parsed_content:
        hydrated[idx] = {
            **hydrated[idx],
            "content": json.dumps(hydrate_blocks(blocks, blob_map)),
        }
    for idx, meta in parsed_meta:
        hydrated[idx] = {
            **hydrated[idx],
            "metadata": json.dumps(hydrate_metadata(meta, blob_map)),
        }
    return hydrated


def prune_orphan_blobs(conn: sqlite3.Connection) -> int:
    """Delete ``content_blobs`` rows not referenced by any stored message
    (checking both ``messages.content`` and ``messages.metadata``)."""
    tables = {
        (r["name"] if isinstance(r, dict) else r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "content_blobs" not in tables:
        return 0
    referenced: Set[str] = set()
    pattern = f'%"{BLOB_KEY}"%'
    for col in ("content", "metadata"):
        cur = conn.execute(
            f"SELECT {col} FROM messages WHERE {col} LIKE ?",
            (pattern,),
        )
        for row in cur:
            raw = row[col] if isinstance(row, dict) else row[0]
            try:
                referenced.update(collect_blob_refs(json.loads(raw)))
            except (ValueError, TypeError):
                continue
    all_shas = [
        (r["sha256"] if isinstance(r, dict) else r[0])
        for r in conn.execute("SELECT sha256 FROM content_blobs").fetchall()
    ]
    orphans = [(sha,) for sha in all_shas if sha not in referenced]
    if not orphans:
        return 0
    conn.executemany("DELETE FROM content_blobs WHERE sha256 = ?", orphans)
    return len(orphans)
