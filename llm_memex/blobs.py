"""Content-addressed zlib blob storage for oversized tool_result blocks.

Large ``tool_result`` payloads (>= BLOB_THRESHOLD UTF-8 bytes) are stored once
in ``content_blobs`` keyed by SHA-256 of the uncompressed UTF-8 bytes and
replaced in ``messages.content`` with a compact JSON reference:

    {"$blob_sha256": "<hex>", "raw_bytes": <int>, "preview": "<first 200 chars>"}

Reads hydrate references back to the exact original string transparently.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

BLOB_THRESHOLD = 4096
BLOB_KEY = "$blob_sha256"
PREVIEW_CHARS = 200
_ZLIB_LEVEL = 6
_OVERHEAD_MARGIN = 128


def _offload_string(
    text: str, pending: Dict[str, Tuple[int, bytes]]
) -> Any:
    raw = text.encode("utf-8")
    if len(raw) < BLOB_THRESHOLD:
        return text
    compressed = zlib.compress(raw, _ZLIB_LEVEL)
    if len(compressed) + _OVERHEAD_MARGIN >= len(raw):
        return text
    sha = hashlib.sha256(raw).hexdigest()
    pending.setdefault(sha, (len(raw), compressed))
    return {
        BLOB_KEY: sha,
        "raw_bytes": len(raw),
        "preview": text[:PREVIEW_CHARS],
    }


def offload_blocks(
    blocks: List[Dict[str, Any]],
    pending: Dict[str, Tuple[int, bytes]],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return ``(out_blocks, changed)`` with large ``tool_result`` strings offloaded.

    Never mutates *blocks* or its nested dicts in place.
    """
    if not isinstance(blocks, list):
        return blocks, False
    out: List[Dict[str, Any]] = []
    changed = False
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "tool_result":
            out.append(block)
            continue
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
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    replaced = _offload_string(item["text"], pending)
                    if replaced is not item["text"]:
                        new_items.append({**item, "text": replaced})
                        item_changed = True
                        continue
                new_items.append(item)
            if item_changed:
                out.append({**block, "content": new_items})
                changed = True
                continue
        out.append(block)
    return (out if changed else blocks), changed


def _is_blob_ref(val: Any) -> bool:
    return isinstance(val, dict) and isinstance(val.get(BLOB_KEY), str)


def collect_blob_refs(blocks: Any) -> Set[str]:
    """Collect every ``$blob_sha256`` referenced inside *blocks*."""
    refs: Set[str] = set()
    if not isinstance(blocks, list):
        return refs
    for block in blocks:
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if _is_blob_ref(content):
            refs.add(content[BLOB_KEY])
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and _is_blob_ref(item.get("text")):
                    refs.add(item["text"][BLOB_KEY])
    return refs


def hydrate_blocks(
    blocks: Any, blob_map: Dict[str, str]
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
        content = block.get("content")
        if _is_blob_ref(content) and content[BLOB_KEY] in blob_map:
            out.append({**block, "content": blob_map[content[BLOB_KEY]]})
            changed = True
            continue
        if isinstance(content, list):
            new_items = []
            item_changed = False
            for item in content:
                if isinstance(item, dict) and _is_blob_ref(item.get("text")):
                    sha = item["text"][BLOB_KEY]
                    if sha in blob_map:
                        new_items.append({**item, "text": blob_map[sha]})
                        item_changed = True
                        continue
                new_items.append(item)
            if item_changed:
                out.append({**block, "content": new_items})
                changed = True
                continue
        out.append(block)
    return out if changed else blocks


def store_blobs(conn_or_cur: Any, pending: Dict[str, Tuple[int, bytes]]) -> None:
    """Insert deduplicated blobs into ``content_blobs``."""
    if not pending:
        return
    conn_or_cur.executemany(
        "INSERT OR IGNORE INTO content_blobs (sha256, raw_bytes, data) VALUES (?, ?, ?)",
        [(sha, raw_len, data) for sha, (raw_len, data) in pending.items()],
    )


def load_blobs(
    conn: sqlite3.Connection,
    hashes: Iterable[str],
    *,
    table: str = "content_blobs",
) -> Dict[str, str]:
    """Batch-fetch and decompress blobs by SHA-256."""
    unique = list(dict.fromkeys(hashes))
    if not unique:
        return {}
    out: Dict[str, str] = {}
    for i in range(0, len(unique), 500):
        chunk = unique[i : i + 500]
        marks = ",".join("?" for _ in chunk)
        try:
            rows = conn.execute(
                f"SELECT sha256, data FROM {table} WHERE sha256 IN ({marks})",
                chunk,
            ).fetchall()
        except sqlite3.OperationalError:
            return out
        for row in rows:
            sha = row["sha256"] if isinstance(row, dict) else row[0]
            data = row["data"] if isinstance(row, dict) else row[1]
            out[sha] = zlib.decompress(data).decode("utf-8")
    return out


def hydrate_content_json(
    conn: sqlite3.Connection, raw_content: Optional[str]
) -> List[Dict[str, Any]]:
    """Parse a stored ``messages.content`` JSON string and hydrate any blobs."""
    if not raw_content:
        return []
    blocks = json.loads(raw_content)
    if BLOB_KEY not in raw_content:
        return blocks
    refs = collect_blob_refs(blocks)
    if not refs:
        return blocks
    return hydrate_blocks(blocks, load_blobs(conn, refs))


def hydrate_message_rows(
    conn: sqlite3.Connection, rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Batch-hydrate ``content`` JSON strings across multiple message rows."""
    parsed: List[Tuple[int, Any]] = []
    all_refs: Set[str] = set()
    for idx, row in enumerate(rows):
        raw = row.get("content")
        if isinstance(raw, str) and BLOB_KEY in raw:
            blocks = json.loads(raw)
            refs = collect_blob_refs(blocks)
            if refs:
                parsed.append((idx, blocks))
                all_refs.update(refs)
    if not all_refs:
        return rows
    blob_map = load_blobs(conn, all_refs)
    if not blob_map:
        return rows
    hydrated = list(rows)
    for idx, blocks in parsed:
        hydrated[idx] = {**hydrated[idx], "content": json.dumps(hydrate_blocks(blocks, blob_map))}
    return hydrated


def prune_orphan_blobs(conn: sqlite3.Connection) -> int:
    """Delete ``content_blobs`` rows not referenced by any stored message."""
    tables = {
        (r["name"] if isinstance(r, dict) else r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "content_blobs" not in tables:
        return 0
    referenced: Set[str] = set()
    cur = conn.execute(
        "SELECT content FROM messages WHERE content LIKE ?",
        (f'%"{BLOB_KEY}"%',),
    )
    for row in cur:
        raw = row["content"] if isinstance(row, dict) else row[0]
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
