"""Import Antigravity CLI (agy) conversation transcripts.

Antigravity CLI stores one directory per conversation under
``<root>/brain/<uuid>/.system_generated/logs/`` with:

- ``transcript_full.jsonl`` (layout ``agy-transcript-full/1``): full-fidelity
  step log, one JSON object per line.
- ``transcript.jsonl`` (layout ``agy-transcript/1``): truncated sibling of the
  same conversation (large fields shortened, with ``truncated_fields``).

An optional ``<root>/conversation_summaries.db`` SQLite database (table
``conversation_summaries``) supplies titles, parent links, agent names,
nesting depth, project IDs, workspace URIs, and step counts. It is opened
strictly read-only and is never required.

This importer accepts ``<root>``, ``<root>/brain``, a single conversation
directory, its ``.system_generated`` / ``logs`` directory, or a single
transcript ``.jsonl`` file. When both ``transcript_full.jsonl`` and
``transcript.jsonl`` exist for a conversation, ``transcript_full.jsonl`` is
preferred and both are never imported for the same UUID.

Every valid JSON line is preserved in its original file order with a stable,
unique message ID — even when ``step_index`` repeats or appears out of order.
All JSON structure (tool call arguments, media references without fetching,
timestamps, source, type, status, model, thinking, token counts, and unknown
fields) is preserved losslessly.
"""

import hashlib
import json
import logging
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from functools import partial
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from urllib.parse import unquote, urlparse

from llm_memex.importers import (
    Item,
    link_batch_parents,
    load_all,
    parents_first,
    parse_timestamp,
    stat_fingerprint,
)
from llm_memex.models import (
    Conversation,
    Message,
    media_block,
    text_block,
    thinking_block,
    tool_use_block,
)

logger = logging.getLogger(__name__)

# Bump when a change makes this importer read the same source differently;
# conversations stamped with an older revision are re-imported (cli.py).
IMPORTER_REVISION = 1

LAYOUT_FULL = "agy-transcript-full/1"
LAYOUT_TRUNCATED = "agy-transcript/1"

FULL_FILENAME = "transcript_full.jsonl"
TRUNCATED_FILENAME = "transcript.jsonl"
SUMMARIES_DB_NAME = "conversation_summaries.db"

KNOWN_SOURCES = frozenset({"USER_EXPLICIT", "MODEL", "SYSTEM"})
KNOWN_TYPES = frozenset({
    "USER_INPUT",
    "PLANNER_RESPONSE",
    "GENERIC",
    "SYSTEM_MESSAGE",
    "CHECKPOINT",
    "ERROR_MESSAGE",
    "EPHEMERAL_MESSAGE",
})

_SOURCE_TO_ROLE = {
    "USER_EXPLICIT": "user",
    "MODEL": "assistant",
    "SYSTEM": "system",
}

_TYPE_TO_ROLE = {
    "USER_INPUT": "user",
    "PLANNER_RESPONSE": "assistant",
    "SYSTEM_MESSAGE": "system",
    "CHECKPOINT": "system",
    "ERROR_MESSAGE": "system",
    "EPHEMERAL_MESSAGE": "system",
    "GENERIC": "system",
}

_HANDLED_RECORD_KEYS = frozenset({
    "step_index",
    "source",
    "type",
    "status",
    "created_at",
    "content",
    "tool_calls",
    "media",
    "model",
    "thinking",
    "truncated_fields",
    "token_counts",
    "usage",
})

_SUMMARY_COLUMNS = (
    "conversation_id",
    "title",
    "parent_conversation_id",
    "agent_name",
    "nesting_depth",
    "project_id",
    "workspace_uris",
    "step_count",
)

_TITLE_MAX = 80
_DETECT_LINES = 10


# ── Typed structures ───────────────────────────────────────────


@dataclass(frozen=True)
class _SummaryRow:
    conversation_id: str
    title: Optional[str] = None
    parent_conversation_id: Optional[str] = None
    agent_name: Optional[str] = None
    nesting_depth: Optional[int] = None
    project_id: Optional[str] = None
    workspace_uris: Any = None
    step_count: Optional[int] = None

    def hash_payload(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "title": self.title,
            "parent_conversation_id": self.parent_conversation_id,
            "agent_name": self.agent_name,
            "nesting_depth": self.nesting_depth,
            "project_id": self.project_id,
            "workspace_uris": self.workspace_uris,
            "step_count": self.step_count,
        }


@dataclass(frozen=True)
class _TranscriptTarget:
    conversation_id: str
    full_path: Optional[Path]
    truncated_path: Optional[Path]


# ── Detection & discovery ──────────────────────────────────────


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_agy_record(rec: Any) -> bool:
    """True when *rec* has the structural signature of an agy transcript line."""
    if not isinstance(rec, dict):
        return False
    if not _is_int(rec.get("step_index")):
        return False
    rec_type = rec.get("type")
    if not isinstance(rec_type, str) or not rec_type:
        return False
    source = rec.get("source")
    if rec_type in KNOWN_TYPES or source in KNOWN_SOURCES:
        return True
    return (
        isinstance(source, str)
        and bool(source)
        and (isinstance(rec.get("status"), str) or isinstance(rec.get("created_at"), str))
    )


def detect_file(path: Path) -> bool:
    """True if *path* is a JSONL file containing an agy transcript record."""
    if not path.is_file() or path.suffix != ".jsonl":
        return False
    try:
        with open(path, "rb") as f:
            seen = 0
            for raw_line in f:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line[0] == "\x00":
                    continue
                seen += 1
                if seen > _DETECT_LINES:
                    return False
                try:
                    rec = json.loads(line, strict=False)
                except ValueError:
                    continue
                if _is_agy_record(rec):
                    return True
    except OSError:
        return False
    return False


def _conversation_id_for_file(path: Path) -> str:
    """Derive a stable conversation ID (UUID) from a transcript file path."""
    resolved = path.resolve()
    parts = resolved.parts
    if (
        len(parts) >= 4
        and parts[-2] == "logs"
        and parts[-3] == ".system_generated"
        and parts[-4]
    ):
        return parts[-4]
    if resolved.name in (FULL_FILENAME, TRUNCATED_FILENAME) and resolved.parent.name:
        return resolved.parent.name
    return resolved.stem


def _target_from_logs_dir(logs_dir: Path, conv_id: str) -> Optional[_TranscriptTarget]:
    full = logs_dir / FULL_FILENAME
    trunc = logs_dir / TRUNCATED_FILENAME
    full_path = full if full.is_file() else None
    trunc_path = trunc if trunc.is_file() else None
    if full_path is None and trunc_path is None:
        return None
    return _TranscriptTarget(
        conversation_id=conv_id,
        full_path=full_path,
        truncated_path=trunc_path,
    )


def _discover_brain_dir(brain_dir: Path) -> List[_TranscriptTarget]:
    targets: List[_TranscriptTarget] = []
    try:
        entries = sorted(brain_dir.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return targets
    for child in entries:
        if not child.is_dir():
            continue
        logs_dir = child / ".system_generated" / "logs"
        if not logs_dir.is_dir():
            continue
        target = _target_from_logs_dir(logs_dir, child.name)
        if target is not None:
            targets.append(target)
    return targets


def _discover_targets(path: Path) -> List[_TranscriptTarget]:
    """Discover per-UUID transcript targets from root, brain, session dir, or file."""
    if path.is_file():
        if not detect_file(path):
            return []
        cid = _conversation_id_for_file(path)
        if path.name == TRUNCATED_FILENAME:
            return [_TranscriptTarget(cid, full_path=None, truncated_path=path)]
        return [_TranscriptTarget(cid, full_path=path, truncated_path=None)]

    if not path.is_dir():
        return []

    # 1. <root> containing brain/
    brain_subdir = path / "brain"
    if brain_subdir.is_dir():
        targets = _discover_brain_dir(brain_subdir)
        if targets:
            return targets

    # 2. <root>/brain (direct children hold .system_generated/logs/)
    targets = _discover_brain_dir(path)
    if targets:
        return targets

    # 3. <root>/brain/<uuid>
    conv_logs = path / ".system_generated" / "logs"
    if conv_logs.is_dir():
        target = _target_from_logs_dir(conv_logs, path.resolve().name)
        if target is not None:
            return [target]

    # 4. <root>/brain/<uuid>/.system_generated
    if path.name == ".system_generated" and (path / "logs").is_dir():
        target = _target_from_logs_dir(path / "logs", path.resolve().parent.name)
        if target is not None:
            return [target]

    # 5. <root>/brain/<uuid>/.system_generated/logs (or flat dir with transcript files)
    full = path / FULL_FILENAME
    trunc = path / TRUNCATED_FILENAME
    if full.is_file() or trunc.is_file():
        anchor = full if full.is_file() else trunc
        target = _target_from_logs_dir(path, _conversation_id_for_file(anchor))
        if target is not None:
            return [target]

    return []


def detect(path: str) -> bool:
    """True if *path* is an agy root, brain/session/logs dir, or transcript file."""
    p = Path(path)
    if p.is_file():
        return detect_file(p)
    for target in _discover_targets(p):
        for candidate in (target.full_path, target.truncated_path):
            if candidate is not None and detect_file(candidate):
                return True
    return False


# ── Optional conversation_summaries.db (strictly read-only) ───


def _find_root(path: Path) -> Optional[Path]:
    """Locate the agy root directory holding ``conversation_summaries.db``.

    Bounded to the agy tree itself (never walks above ``<root>``).
    """
    resolved = path.resolve()
    start = resolved.parent if resolved.is_file() else resolved
    if (start / SUMMARIES_DB_NAME).is_file():
        return start
    for candidate in (start, *start.parents[:4]):
        if candidate.name == "brain":
            root = candidate.parent
            return root if (root / SUMMARIES_DB_NAME).is_file() else None
    return None


def _open_readonly_sqlite(db_file: Path) -> sqlite3.Connection:
    """Open *db_file* strictly read-only, falling back to immutable mode."""
    base_uri = db_file.resolve().as_uri()
    try:
        conn = sqlite3.connect(f"{base_uri}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        # Probe readability in case WAL shm cannot be created on read-only media.
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        return conn
    except sqlite3.OperationalError:
        conn = sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True)
        conn.execute("PRAGMA query_only=ON")
        return conn


def _load_summaries(root: Optional[Path]) -> Dict[str, _SummaryRow]:
    """Read optional ``conversation_summaries.db`` metadata strictly read-only."""
    if root is None:
        return {}
    db_file = root / SUMMARIES_DB_NAME
    if not db_file.is_file():
        return {}
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_readonly_sqlite(db_file)
        conn.row_factory = sqlite3.Row
        table = conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type='table' AND name='conversation_summaries'"
        ).fetchone()
        if table is None:
            return {}
        available = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()
        }
        if "conversation_id" not in available:
            return {}
        cols = [col for col in _SUMMARY_COLUMNS if col in available]
        col_sql = ", ".join(f'"{c}"' for c in cols)
        rows = conn.execute(
            f"SELECT {col_sql} FROM conversation_summaries"
        ).fetchall()
        summaries: Dict[str, _SummaryRow] = {}
        for row in rows:
            cid = row["conversation_id"]
            if not isinstance(cid, str) or not cid:
                continue
            row_dict = {col: row[col] for col in cols}
            depth = row_dict.get("nesting_depth")
            step_count = row_dict.get("step_count")
            summaries[cid] = _SummaryRow(
                conversation_id=cid,
                title=row_dict.get("title") if isinstance(row_dict.get("title"), str) else None,
                parent_conversation_id=(
                    row_dict.get("parent_conversation_id")
                    if isinstance(row_dict.get("parent_conversation_id"), str)
                    and row_dict.get("parent_conversation_id")
                    else None
                ),
                agent_name=(
                    row_dict.get("agent_name")
                    if isinstance(row_dict.get("agent_name"), str)
                    and row_dict.get("agent_name")
                    else None
                ),
                nesting_depth=depth if _is_int(depth) else None,
                project_id=(
                    row_dict.get("project_id")
                    if isinstance(row_dict.get("project_id"), str)
                    and row_dict.get("project_id")
                    else None
                ),
                workspace_uris=row_dict.get("workspace_uris"),
                step_count=step_count if _is_int(step_count) else None,
            )
        return summaries
    except (sqlite3.Error, OSError):
        logger.warning(
            "Antigravity import: unable to read %s; continuing without summary metadata",
            SUMMARIES_DB_NAME,
        )
        return {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _parse_workspace_uris(raw: Any) -> Tuple[Any, Optional[str]]:
    """Parse ``workspace_uris`` and derive a local ``cwd`` if a ``file://`` URI exists."""
    uris: List[str] = []
    parsed_value: Any = None
    if isinstance(raw, list):
        parsed_value = raw
        uris = [u for u in raw if isinstance(u, str) and u.strip()]
    elif isinstance(raw, str) and raw.strip():
        stripped = raw.strip()
        try:
            loaded = json.loads(stripped)
        except ValueError:
            loaded = None
        if isinstance(loaded, list):
            parsed_value = loaded
            uris = [u for u in loaded if isinstance(u, str) and u.strip()]
        else:
            parsed_value = stripped
            uris = [part.strip() for part in stripped.splitlines() if part.strip()]
            if len(uris) == 1 and "," in uris[0] and "://" in uris[0]:
                uris = [part.strip() for part in uris[0].split(",") if part.strip()]

    cwd: Optional[str] = None
    for uri in uris:
        parsed = urlparse(uri)
        if parsed.scheme == "file" and parsed.path:
            cwd = unquote(parsed.path)
            break
    return parsed_value, cwd


# ── Record conversion ──────────────────────────────────────────


def _role_for_record(rec: Dict[str, Any]) -> str:
    source = rec.get("source")
    if isinstance(source, str) and source in _SOURCE_TO_ROLE:
        return _SOURCE_TO_ROLE[source]
    rec_type = rec.get("type")
    if isinstance(rec_type, str) and rec_type in _TYPE_TO_ROLE:
        return _TYPE_TO_ROLE[rec_type]
    return "unknown"


def _append_thinking_blocks(
    raw_thinking: Any, blocks: List[Dict[str, Any]], meta: Dict[str, Any]
) -> None:
    if raw_thinking is None:
        return
    if isinstance(raw_thinking, str):
        if raw_thinking:
            blocks.append(thinking_block(raw_thinking))
        return
    if isinstance(raw_thinking, dict):
        text = raw_thinking.get("text") or raw_thinking.get("thinking")
        if isinstance(text, str) and text:
            block = thinking_block(text)
            for k, v in raw_thinking.items():
                if k not in ("type", "text", "thinking"):
                    block[k] = v
            blocks.append(block)
        else:
            meta["raw_thinking"] = raw_thinking
        return
    if isinstance(raw_thinking, list):
        unmapped: List[Any] = []
        for item in raw_thinking:
            if isinstance(item, str) and item:
                blocks.append(thinking_block(item))
            elif isinstance(item, dict) and isinstance(
                item.get("text") or item.get("thinking"), str
            ):
                text = item.get("text") or item.get("thinking")
                if text:
                    block = thinking_block(text)
                    for k, v in item.items():
                        if k not in ("type", "text", "thinking"):
                            block[k] = v
                    blocks.append(block)
            else:
                unmapped.append(item)
        if unmapped:
            meta["raw_thinking"] = unmapped
        return
    meta["raw_thinking"] = raw_thinking


def _append_tool_call_blocks(
    raw_calls: Any,
    msg_id: str,
    blocks: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    if raw_calls is None:
        return
    if not isinstance(raw_calls, list):
        meta["raw_tool_calls"] = raw_calls
        return
    unmapped: List[Any] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            unmapped.append(tc)
            continue
        tc_id = tc.get("id")
        if not isinstance(tc_id, str) or not tc_id:
            tc_id = f"{msg_id}:tc{idx}"
        tc_name = tc.get("name")
        tc_name_str = tc_name if isinstance(tc_name, str) else (
            "" if tc_name is None else str(tc_name)
        )
        if "args" in tc:
            raw_args = tc["args"]
            args_key = "args"
        elif "arguments" in tc:
            raw_args = tc["arguments"]
            args_key = "arguments"
        elif "input" in tc:
            raw_args = tc["input"]
            args_key = "input"
        else:
            raw_args = None
            args_key = None

        if isinstance(raw_args, dict):
            tc_input = raw_args
        elif raw_args is None:
            tc_input = {}
        else:
            tc_input = {"raw_args": raw_args}

        block = tool_use_block(id=tc_id, name=tc_name_str, input=tc_input)
        extra_tc: Dict[str, Any] = {}
        for k, v in tc.items():
            if k in ("id", "name") or k == args_key:
                continue
            if k in ("type", "input"):
                extra_tc[k] = v
            else:
                block[k] = v
        if extra_tc:
            block["extra"] = extra_tc
        blocks.append(block)
    if unmapped:
        meta["raw_tool_calls"] = unmapped


def _append_media_blocks(
    raw_media: Any, blocks: List[Dict[str, Any]], meta: Dict[str, Any]
) -> None:
    """Convert agy media descriptors without fetching or reading attachments."""
    if raw_media is None:
        return
    if not isinstance(raw_media, list):
        meta["raw_media"] = raw_media
        return
    unmapped: List[Any] = []
    for item in raw_media:
        if not isinstance(item, dict):
            unmapped.append(item)
            continue
        mime = item.get("mime_type") or item.get("media_type")
        media_type = mime if isinstance(mime, str) and mime else "application/octet-stream"
        uri = item.get("uri") if isinstance(item.get("uri"), str) else (
            item.get("url") if isinstance(item.get("url"), str) else None
        )
        filename = item.get("filename") if isinstance(item.get("filename"), str) else (
            item.get("name") if isinstance(item.get("name"), str) else None
        )
        block = media_block(media_type, url=uri, filename=filename)
        extra_media: Dict[str, Any] = {}
        for k, v in item.items():
            if k in ("mime_type", "media_type", "uri", "url", "filename", "name"):
                continue
            if k in ("type", "data"):
                extra_media[k] = v
            else:
                block[k] = v
        if extra_media:
            block["extra"] = extra_media
        blocks.append(block)
    if unmapped:
        meta["raw_media"] = unmapped


def _extract_token_counts(rec: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Set[str]]:
    """Collect structured token count / usage fields without losing keys."""
    tokens: Dict[str, Any] = {}
    consumed: Set[str] = set()
    for key in ("token_counts", "usage"):
        if key in rec and rec[key] is not None:
            val = rec[key]
            if isinstance(val, dict):
                tokens.update(val)
            else:
                tokens[key] = val
            consumed.add(key)
    for key, val in rec.items():
        if key in consumed or key in _HANDLED_RECORD_KEYS:
            continue
        if key.endswith("_tokens") or key == "tokens":
            tokens[key] = val
            consumed.add(key)
    return (tokens if tokens else None), consumed


def _unique_message_id(
    conv_id: str, step_index: Any, line_no: int, seen_ids: Set[str]
) -> str:
    """Stable unique message ID even when ``step_index`` repeats or is out of order."""
    if _is_int(step_index):
        base = f"{conv_id}:s{step_index}"
    else:
        base = f"{conv_id}:l{line_no}"
    msg_id = base
    if msg_id in seen_ids:
        n = 2
        while f"{base}~{n}" in seen_ids:
            n += 1
        msg_id = f"{base}~{n}"
    seen_ids.add(msg_id)
    return msg_id


def _build_message(
    rec: Dict[str, Any],
    conv_id: str,
    line_no: int,
    parent_id: Optional[str],
    seen_ids: Set[str],
    *,
    is_truncated_file: bool,
) -> Message:
    step_index = rec.get("step_index")
    msg_id = _unique_message_id(conv_id, step_index, line_no, seen_ids)
    role = _role_for_record(rec)
    model = rec.get("model") if isinstance(rec.get("model"), str) and rec.get("model") else None
    created_at = parse_timestamp(rec.get("created_at"))

    blocks: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"line_index": line_no}

    if _is_int(step_index):
        meta["step_index"] = step_index
    elif step_index is not None:
        meta["step_index_raw"] = step_index
    if rec.get("source") is not None:
        meta["agy_source"] = rec["source"]
    if rec.get("type") is not None:
        meta["agy_type"] = rec["type"]
    if rec.get("status") is not None:
        meta["status"] = rec["status"]
    if rec.get("created_at") is not None:
        meta["created_at_raw"] = rec["created_at"]

    truncated_fields = rec.get("truncated_fields")
    if truncated_fields is not None:
        meta["truncated_fields"] = truncated_fields
    if is_truncated_file or bool(truncated_fields):
        meta["is_truncated"] = True

    _append_thinking_blocks(rec.get("thinking"), blocks, meta)

    content = rec.get("content")
    if isinstance(content, str):
        if content:
            blocks.append(text_block(content))
    elif content is not None:
        meta["raw_content"] = content

    _append_tool_call_blocks(rec.get("tool_calls"), msg_id, blocks, meta)
    _append_media_blocks(rec.get("media"), blocks, meta)

    token_counts, token_keys = _extract_token_counts(rec)
    if token_counts is not None:
        meta["token_counts"] = token_counts

    extra = {
        k: v
        for k, v in rec.items()
        if k not in _HANDLED_RECORD_KEYS and k not in token_keys
    }
    if extra:
        meta["extra"] = extra

    return Message(
        id=msg_id,
        role=role,
        content=blocks,
        parent_id=parent_id,
        model=model,
        created_at=created_at,
        metadata=meta,
    )


# ── Conversation assembly ──────────────────────────────────────


def _truncate_title(text: str) -> str:
    first_line = text.strip().splitlines()[0]
    return first_line[:_TITLE_MAX].rstrip() + ("…" if len(first_line) > _TITLE_MAX else "")


def _import_transcript_file(
    path: Path,
    conv_id: str,
    *,
    is_full: bool,
    summary: Optional[_SummaryRow],
    skipped: Counter,
) -> Optional[Conversation]:
    """Stream one transcript JSONL file into a Conversation, computing SHA-256."""
    layout = LAYOUT_FULL if is_full else LAYOUT_TRUNCATED
    hasher = hashlib.sha256()
    hasher.update(f"{layout}\n".encode("utf-8"))

    messages: List[Message] = []
    seen_ids: Set[str] = set()
    parent_id: Optional[str] = None
    timestamps: List[datetime] = []
    first_model: Optional[str] = None
    first_user_text: Optional[str] = None
    file_skipped_lines = 0

    with open(path, "rb") as f:
        for line_no, raw_line in enumerate(f, start=1):
            hasher.update(raw_line)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line[0] == "\x00":
                continue
            try:
                rec = json.loads(line, strict=False)
            except ValueError:
                skipped["<unparseable line>"] += 1
                file_skipped_lines += 1
                continue
            if not isinstance(rec, dict):
                skipped["<non-object line>"] += 1
                file_skipped_lines += 1
                continue

            msg = _build_message(
                rec,
                conv_id,
                line_no,
                parent_id,
                seen_ids,
                is_truncated_file=not is_full,
            )
            messages.append(msg)
            parent_id = msg.id
            if msg.created_at is not None:
                timestamps.append(msg.created_at)
            if first_model is None and msg.model:
                first_model = msg.model
            if (
                first_user_text is None
                and msg.role == "user"
                and (rec.get("type") == "USER_INPUT" or rec.get("source") == "USER_EXPLICIT")
            ):
                text = msg.get_text().strip()
                if text:
                    first_user_text = text

    if not messages:
        skipped["<empty transcript>"] += 1
        return None

    if summary is not None:
        hasher.update(
            json.dumps(summary.hash_payload(), sort_keys=True, default=str).encode("utf-8")
        )
    source_hash = f"sha256:{hasher.hexdigest()}"

    if timestamps:
        created_at = min(timestamps)
        updated_at = max(timestamps)
    else:
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            mtime = datetime.now(timezone.utc)
        created_at = mtime
        updated_at = mtime

    title: Optional[str] = None
    if summary is not None and summary.title and summary.title.strip():
        title = summary.title.strip()
    elif first_user_text:
        title = _truncate_title(first_user_text)
    elif summary is not None and summary.agent_name:
        title = f"Subagent {summary.agent_name}"

    tags = ["agy"]
    is_subagent = bool(
        summary is not None
        and (
            summary.parent_conversation_id
            or (summary.nesting_depth is not None and summary.nesting_depth > 0)
        )
    )
    if is_subagent:
        tags.append("agy-subagent")

    conv = Conversation(
        id=conv_id,
        title=title or "Untitled Antigravity session",
        source="agy",
        model=first_model,
        created_at=created_at,
        updated_at=updated_at,
        tags=tags,
    )
    for msg in messages:
        conv.add_message(msg)

    conv.metadata["importer_mode"] = "full"
    conv.metadata["transcript_variant"] = "full" if is_full else "truncated"
    if file_skipped_lines:
        conv.metadata["skipped_lines"] = file_skipped_lines

    if summary is not None:
        if summary.parent_conversation_id:
            conv.metadata["parent_conversation_id"] = summary.parent_conversation_id
        if summary.agent_name:
            conv.metadata["agent_name"] = summary.agent_name
        if summary.nesting_depth is not None:
            conv.metadata["nesting_depth"] = summary.nesting_depth
        if summary.project_id:
            conv.metadata["project_id"] = summary.project_id
        if summary.workspace_uris is not None:
            parsed_uris, cwd = _parse_workspace_uris(summary.workspace_uris)
            if parsed_uris is not None:
                conv.metadata["workspace_uris"] = parsed_uris
            if cwd:
                conv.metadata["cwd"] = cwd
        if summary.step_count is not None:
            conv.metadata["summary_step_count"] = summary.step_count

    conv.metadata["_provenance"] = {
        "source_type": "agy",
        "source_file": str(path),
        "source_id": conv_id,
        "source_hash": source_hash,
        "source_format": layout,
        "keep_missing_messages": True,
        "copy_assets": False,
    }
    return conv


def _import_target(
    target: _TranscriptTarget,
    summaries: Dict[str, _SummaryRow],
    skipped: Counter,
) -> Optional[Conversation]:
    """Import one conversation UUID, preferring ``transcript_full.jsonl``."""
    summary = summaries.get(target.conversation_id)
    candidates: List[Tuple[Path, bool]] = []
    if target.full_path is not None:
        candidates.append((target.full_path, True))
    if target.truncated_path is not None:
        candidates.append((target.truncated_path, False))

    for idx, (candidate, is_full) in enumerate(candidates):
        try:
            conv = _import_transcript_file(
                candidate,
                target.conversation_id,
                is_full=is_full,
                summary=summary,
                skipped=skipped,
            )
        except OSError:
            skipped["<read error>"] += 1
            continue
        if conv is not None:
            if is_full and idx == 0 and target.truncated_path is not None:
                skipped["<truncated sibling skipped>"] += 1
            return conv
    return None


def iter_items(path: str) -> Iterator[Item]:
    """One item per conversation UUID under *path*, parents first.

    The fingerprint covers the transcript files (full and truncated), their
    sizes and mtimes, and the conversation's summary row, so an unchanged
    conversation is never parsed. The summaries DB is read once.
    """
    p = Path(path)
    targets = _discover_targets(p)
    if not targets:
        return
    summaries = _load_summaries(_find_root(p))
    skipped: Counter = Counter()
    totals = {"convs": 0, "messages": 0, "failed": 0}
    items: List[Item] = []
    seen_conv_ids: Set[str] = set()
    for target in targets:
        if target.conversation_id in seen_conv_ids:
            continue
        seen_conv_ids.add(target.conversation_id)
        summary = summaries.get(target.conversation_id)
        files = [f for f in (target.full_path, target.truncated_path) if f is not None]
        items.append(Item(
            id=target.conversation_id,
            source_type="agy",
            fingerprint=stat_fingerprint(
                files, "agy", summary.hash_payload() if summary else None,
            ),
            parent_id=summary.parent_conversation_id if summary else None,
            load=partial(_load_target, target, summaries, skipped, totals),
        ))

    def _drop(item: Item) -> None:
        item.parent_id = None

    yield from parents_first(
        items, key=lambda i: i.id, parent=lambda i: i.parent_id, drop_parent=_drop,
    )
    if totals["failed"]:
        logger.warning(
            "Antigravity import: %d conversation(s) failed to import",
            totals["failed"],
        )
    if skipped or totals["convs"]:
        logger.info(
            "Antigravity import: %d conversation(s), %d message(s); counts: %s",
            totals["convs"],
            totals["messages"],
            dict(skipped.most_common()),
        )


def _load_target(
    target: _TranscriptTarget,
    summaries: Dict[str, _SummaryRow],
    skipped: Counter,
    totals: Dict[str, int],
) -> Optional[Conversation]:
    try:
        conv = _import_target(target, summaries, skipped)
    except Exception:
        totals["failed"] += 1
        skipped["<conversation failed>"] += 1
        return None
    if conv is not None:
        totals["convs"] += 1
        totals["messages"] += conv.message_count
    return conv


def import_path(path: str) -> List[Conversation]:
    """Import an agy root, brain/session/logs directory, or single transcript file.

    Children are linked to parents in the same import; parents come first.
    """
    convs = load_all(iter_items(path))
    return link_batch_parents(convs, "parent_conversation_id")
