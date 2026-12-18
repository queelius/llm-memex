"""Import OpenAI Codex CLI sessions (rollout JSONL files).

Codex writes session threads to
``<codex home>/sessions/YYYY/MM/DD/rollout-<timestamp>-<thread id>.jsonl``
(and older rollouts under ``sessions/`` and ``archived_sessions/`` may be
zstd-compressed ``*.jsonl.zst`` files). Two on-disk layouts exist, told apart by
the records' structure (never by the CLI version, which changes every few days
and does not line up with layout changes):

- ``codex-rollout/1`` (2025, before the envelope): a header line
  ``{"id", "timestamp", "instructions", "git"?}`` followed by bare response
  items (``{"type": "message", "role", "content"}``, ``function_call``,
  ``reasoning``, ...) and ``{"record_type": "state"}`` markers.
- ``codex-rollout/2``: every line is an envelope
  ``{"timestamp", "type", "payload", "ordinal"?}``; the first is
  ``session_meta`` (thread id, cwd, git, cli_version, source).

By default this importer keeps the **conversation skeleton**, like
``claude_code``: user and assistant messages (text and images). Tool calls,
reasoning, developer instructions, inter-agent messages, token counts and
UI events are skipped. ``codex_full`` reads the same files with
``full=True`` (see :func:`_full_entry`), adding tool calls and their
output, readable reasoning summaries and inter-agent messages, one message
per record. ``event_msg`` records are a UI event stream that
repeats the transcript, so only ``response_item`` messages are imported;
the stream's user messages are still read, as the record of what was
actually submitted as a user turn (see :func:`_is_client_context`).

Every record type the importer does not read is counted rather than
rejected, so a new Codex release adds to the "skipped" tally in the log
instead of failing the import.

**Split threads are trees.** A thread can span several rollout files
(segments), each opening with its own ``session_meta`` for the same thread
id. A later segment resumes the thread from an earlier point: its
``session_meta`` ordinal is the fork point, and the earlier segment's
records past it (which differ) are a branch the thread left behind. So each
segment is a linear chain, and a later segment's first message is parented
to the last message before the fork in the segment it resumed from. Both
branches are kept, as for Claude Code rewinds. Message ids are
``<thread>:<segment>:<key>``, where ``<segment>`` is the segment's own
``session_meta`` timestamp, so ids do not depend on which files an import
happened to read. Importing one file, or a subdirectory, still assembles
every segment of its threads from the Codex home, so a thread is never
replaced by a part of itself.

Subagent threads (``session_meta.source.subagent``) are imported as their
own conversations, tagged ``codex-subagent``. When their parent thread is
part of the same import they get ``parent_conversation_id``; the parent's
thread id is always kept in ``metadata.parent_thread_id``.
"""
import contextlib
import hashlib
import json
import logging
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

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
    tool_result_block,
    tool_use_block,
)

logger = logging.getLogger(__name__)

# Bump when a change makes this importer read the same source differently;
# conversations stamped with an older revision are re-imported (cli.py).
IMPORTER_REVISION = 1

LAYOUT_1 = "codex-rollout/1"
LAYOUT_2 = "codex-rollout/2"

_TITLE_MAX = 80
_SESSION_DIRS = ("sessions", "archived_sessions")
_ROLLOUT_RE = re.compile(
    r"^rollout-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?Z?-(.+)$"
)


# One decoder for every line: json.loads(..., strict=False) builds a new
# JSONDecoder per call, which costs about a quarter of the per-record time.
# strict=False because Codex writes some strings with raw control characters.
_DECODER = json.JSONDecoder(strict=False)


class _ZstdError(OSError):
    """Raised when streaming decompression of a ``.jsonl.zst`` file fails."""


def _is_zst(path: str) -> bool:
    return path.endswith(".jsonl.zst")


def _is_rollout_path(path: str) -> bool:
    return path.endswith(".jsonl") or path.endswith(".jsonl.zst")


def _rollout_stem(path: Path) -> str:
    """Filename without ``.jsonl`` or ``.jsonl.zst``."""
    name = path.name
    if name.endswith(".jsonl.zst"):
        return name[:-10]
    if name.endswith(".jsonl"):
        return name[:-6]
    return path.stem


def _filename_thread_id(path: Path) -> Optional[str]:
    """Thread id encoded in a standard ``rollout-<ts>-<id>.jsonl[.zst]`` name."""
    m = _ROLLOUT_RE.match(_rollout_stem(path))
    return m.group(1) if m else None


def _iter_rollout_files(root: Path) -> Iterator[Path]:
    """Yield plain ``*.jsonl`` files first, then ``*.jsonl.zst`` files under *root*."""
    yield from root.rglob("*.jsonl")
    yield from root.rglob("*.jsonl.zst")


# ── Reading ────────────────────────────────────────────────────


def _close_zstd(proc: subprocess.Popen, *, complete: bool) -> Tuple[int, str]:
    """Close *proc*'s pipes, terminate if stopped early, and reap it."""
    stderr_text = ""
    try:
        if proc.stdout is not None:
            proc.stdout.close()
        if complete and proc.stderr is not None:
            stderr_text = proc.stderr.read(4096).decode(
                "utf-8", errors="replace"
            ).strip()
    finally:
        if proc.stderr is not None:
            proc.stderr.close()
        if not complete and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            rc = proc.wait(timeout=5 if not complete else None)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            rc = proc.wait()
    return rc, stderr_text


def _iter_records_zst(path: str, skipped: Counter, hasher: Any = None) -> Iterator[Dict[str, Any]]:
    """Stream JSON objects from a ``.jsonl.zst`` rollout via ``zstd -dc``."""
    try:
        proc = subprocess.Popen(
            ["zstd", "-dc", "--", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as e:
        raise _ZstdError(f"failed to run zstd on {path}: {e}") from e
    completed = False
    rc = 0
    stderr_text = ""
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if hasher is not None:
                hasher.update(raw)
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                rec = _DECODER.decode(line)
            except ValueError:
                skipped["<unparseable line>"] += 1
                continue
            if isinstance(rec, dict):
                yield rec
            else:
                skipped["<unparseable line>"] += 1
        completed = True
    finally:
        rc, stderr_text = _close_zstd(proc, complete=completed)
    if completed and rc != 0:
        detail = stderr_text or f"exit status {rc}"
        raise _ZstdError(f"zstd decompression failed for {path}: {detail}")


def _iter_records(
    path: str, skipped: Counter, hasher: Any = None
) -> Iterator[Dict[str, Any]]:
    """Stream a rollout file's JSON objects, one line at a time.

    Rollout files reach gigabytes (a long thread's tool output), so nothing
    holds a whole file in memory. Codex writes some strings with raw control
    characters, which strict JSON rejects, so lines are parsed with
    ``strict=False``. A line that still fails (e.g. the half-written last
    line of a live session) is counted and skipped.
    """
    if _is_zst(path):
        yield from _iter_records_zst(path, skipped, hasher)
        return
    with open(path, "rb") as f:
        for raw_line in f:
            if hasher is not None:
                hasher.update(raw_line)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                rec = _DECODER.decode(line)
            except ValueError:
                skipped["<unparseable line>"] += 1
                continue
            if isinstance(rec, dict):
                yield rec
            else:
                skipped["<unparseable line>"] += 1


def _first_record_zst(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path) or os.path.isdir(path):
        return None
    try:
        proc = subprocess.Popen(
            ["zstd", "-dc", "--", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    rec: Optional[Dict[str, Any]] = None
    eof_reached = False
    rc = 0
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                parsed = _DECODER.decode(line)
            except ValueError:
                return None
            if isinstance(parsed, dict):
                rec = parsed
            eof_reached = not raw.endswith(b"\n")
            break
        else:
            eof_reached = True
    except OSError:
        return None
    finally:
        rc, _ = _close_zstd(proc, complete=eof_reached)
    if eof_reached and rc != 0:
        return None
    return rec


def _first_record(path: str) -> Optional[Dict[str, Any]]:
    if _is_zst(path):
        return _first_record_zst(path)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = _DECODER.decode(line)
                except ValueError:
                    return None
                return rec if isinstance(rec, dict) else None
    except OSError:
        return None
    return None


def _layout(first: Dict[str, Any]) -> Optional[str]:
    """Recognize the layout from the first record's structure."""
    if first.get("type") == "session_meta" and isinstance(first.get("payload"), dict):
        return LAYOUT_2
    if (
        "type" not in first
        and "payload" not in first
        and isinstance(first.get("id"), str)
        and "timestamp" in first
        and "instructions" in first
    ):
        return LAYOUT_1
    return None


def _header_meta(first: Dict[str, Any]) -> Dict[str, Any]:
    """Thread metadata from a file's first record (either layout)."""
    return first["payload"] if _layout(first) == LAYOUT_2 else first


def detect_file(path: str) -> bool:
    if not _is_rollout_path(path):
        return False
    first = _first_record(path)
    return first is not None and _layout(first) is not None


def detect(path: str) -> bool:
    """A Codex rollout file, a directory containing any, or a Codex home.

    For a Codex home (a directory holding ``sessions/`` or
    ``archived_sessions/``) only those two trees are looked at.
    """
    p = Path(path)
    if p.is_dir():
        roots = _session_roots(p) or [p]
        return any(
            detect_file(str(f)) for root in roots for f in _iter_rollout_files(root)
        )
    return detect_file(path)


def _thread_id(path: str) -> Optional[str]:
    return _thread_id_from(_first_record(path))


def _thread_id_from(first: Optional[Dict[str, Any]]) -> Optional[str]:
    if first is None or _layout(first) is None:
        return None
    tid = _header_meta(first).get("id")
    return tid if isinstance(tid, str) and tid else None


# ── Codex home: thread titles and sibling segments ─────────────


def _codex_home(path: Path) -> Optional[Path]:
    """The directory holding ``sessions/`` or ``archived_sessions/``, if any."""
    p = path.resolve()
    for candidate in (p, *p.parents):
        if candidate.name in _SESSION_DIRS:
            return candidate.parent
    return None


def _session_roots(home: Path) -> List[Path]:
    return [d for name in _SESSION_DIRS if (d := home / name).is_dir()]


@lru_cache(maxsize=8)
def _thread_names(index_path: str, mtime_ns: int) -> Dict[str, str]:
    """``{thread id: name}`` from session_index.jsonl; later lines win.

    Cached per (path, mtime), so a long-lived process sees renames.
    """
    names: Dict[str, str] = {}
    for rec in _iter_records(index_path, Counter()):
        tid, name = rec.get("id"), rec.get("thread_name")
        if isinstance(tid, str) and isinstance(name, str) and name.strip():
            names[tid] = name.strip()
    return names


def _thread_name(path: str, thread_id: str) -> Optional[str]:
    home = _codex_home(Path(path))
    if home is None:
        return None
    index = home / "session_index.jsonl"
    try:
        mtime = index.stat().st_mtime_ns
    except OSError:
        return None
    return _thread_names(str(index), mtime).get(thread_id)


def _candidate_matches_threads(path: Path, target_tids: Set[str]) -> bool:
    """True if *path* could belong to one of *target_tids* without reading it."""
    fid = _filename_thread_id(path)
    if fid is not None:
        return fid in target_tids
    if _is_zst(str(path)):
        stem = _rollout_stem(path)
        return any(tid in stem for tid in target_tids)
    return True


def _probe_thread_id(
    path: Path,
    known_tids: Dict[Path, Optional[str]],
    headers: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> Optional[str]:
    """Thread id from *path*'s header record, read once per file.

    When *headers* is given, each file's header (reduced by
    :func:`_slim_header`) is kept there, keyed by ``str(path)``, for
    :func:`_load_segments` and :func:`iter_items`: a compressed file spawns
    ``zstd`` for its header once, and a thread's parent link is known
    without reading the thread.
    """
    key = path.resolve()
    if key not in known_tids:
        first = _first_record(str(path))
        if headers is not None:
            headers[str(path)] = _slim_header(first)
        known_tids[key] = _thread_id_from(first)
    return known_tids[key]


# Header fields the importer reads (layout detection, thread metadata). A
# session_meta record also carries the base instructions, often tens of KB;
# the header cache keeps only these, so holding one per file stays small.
_HEADER_META_KEYS = ("id", "timestamp", "cwd", "git", "cli_version",
                     "source", "originator")


def _slim_header(first: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """*first* reduced to what :func:`_layout`, :func:`_header_meta` and
    :func:`_load_segments` read; None stays None."""
    if first is None:
        return None
    layout = _layout(first)
    if layout == LAYOUT_2:
        payload = first["payload"]
        slim: Dict[str, Any] = {
            "type": "session_meta",
            "payload": {k: payload[k] for k in _HEADER_META_KEYS if k in payload},
        }
        if "ordinal" in first:
            slim["ordinal"] = first["ordinal"]
        return slim
    if layout == LAYOUT_1:
        slim = {k: first[k] for k in _HEADER_META_KEYS if k in first}
        slim["instructions"] = None  # its presence marks layout 1
        return slim
    return first


def _group_rollouts(
    files: List[Path],
    known_tids: Optional[Dict[Path, Optional[str]]] = None,
    headers: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Group rollout files by thread id in chronological order.

    Deduplicates plain ``.jsonl`` and compressed ``.jsonl.zst`` copies of the
    same base file (preferring plain when readable, falling back to ``.zst``),
    and records unreadable ``.jsonl.zst`` rollouts by their filename thread id
    so callers never replace a saved thread with a partial subset of segments.
    """
    cache: Dict[Path, Optional[str]] = known_tids if known_tids is not None else {}
    by_base: Dict[Tuple[Path, str], Dict[str, Path]] = {}
    for f in files:
        key = (f.parent.resolve(), _rollout_stem(f))
        slot = by_base.setdefault(key, {})
        kind = "zst" if _is_zst(str(f)) else "plain"
        slot.setdefault(kind, f)

    ordered = sorted(by_base.items(), key=lambda item: (item[0][1], str(item[0][0])))
    threads: Dict[str, List[str]] = {}
    corrupt_threads: Dict[str, str] = {}
    resolved_rollout_stems: Set[str] = set()

    for (_, stem), slot in ordered:
        plain = slot.get("plain")
        if plain is None:
            continue
        tid = _probe_thread_id(plain, cache, headers)
        if tid is not None:
            threads.setdefault(tid, []).append(str(plain))
            if _ROLLOUT_RE.match(stem):
                resolved_rollout_stems.add(stem)
            continue
        zst = slot.get("zst")
        if zst is not None:
            tid = _probe_thread_id(zst, cache, headers)
            if tid is not None:
                threads.setdefault(tid, []).append(str(zst))
                if _ROLLOUT_RE.match(stem):
                    resolved_rollout_stems.add(stem)
            else:
                fid = _filename_thread_id(zst)
                if fid is not None:
                    corrupt_threads.setdefault(fid, str(zst))

    for (_, stem), slot in ordered:
        if "plain" in slot:
            continue
        zst = slot["zst"]
        if _ROLLOUT_RE.match(stem) and stem in resolved_rollout_stems:
            continue
        tid = _probe_thread_id(zst, cache, headers)
        if tid is not None:
            threads.setdefault(tid, []).append(str(zst))
            if _ROLLOUT_RE.match(stem):
                resolved_rollout_stems.add(stem)
        else:
            fid = _filename_thread_id(zst)
            if fid is not None:
                corrupt_threads.setdefault(fid, str(zst))

    for segs in threads.values():
        segs.sort(key=lambda s: (_rollout_stem(Path(s)), s))
    return threads, corrupt_threads


def _rollouts_by_thread(files: List[Path]) -> Dict[str, List[str]]:
    """Group rollout files by thread id, each list in chronological order.

    Rollout names start with the creation timestamp, so name order is
    chronological across the YYYY/MM/DD directories.
    """
    return _group_rollouts(files)[0]


# ── Content ────────────────────────────────────────────────────


def _block_element_name(text: str) -> Optional[str]:
    """The tag name if *text* has the shape of a client context block.

    Codex wraps context it generates itself in a block element: optionally
    one markdown heading line, then ``<name ...>`` followed immediately by a
    newline, and ``</name>`` closing at the very end with same-name tags
    balanced in between (measured on every such part in 1,031 real rollout
    files). Inline elements, such as a pasted ``<div>...</div>`` snippet or
    the ``<image ...>`` wrappers around an image, do not have this shape.
    """
    t = text.strip()
    if t.startswith("#"):
        heading, sep, rest = t.partition("\n")
        if not sep:
            return None
        t = rest.lstrip()
    if not t.startswith("<"):
        return None
    name_len = 0
    for ch in t[1:]:
        if ch.isalnum() or ch in "_-":
            name_len += 1
        else:
            break
    if name_len == 0:
        return None
    name = t[1:1 + name_len]
    close = f"</{name}>"
    open_end = t.find(">")
    if open_end < 0 or t[open_end - 1] == "/" or not t.endswith(close):
        return None
    if t[open_end + 1:open_end + 2] not in ("\n", "\r"):
        return None
    # The first <name> must be closed by the final </name>, not earlier.
    depth = 0
    i = 0
    while i < len(t):
        if t.startswith(close, i):
            depth -= 1
            if depth == 0 and i + len(close) != len(t):
                return None
            i += len(close)
            continue
        if t.startswith(f"<{name}", i) and (
            t[i + 1 + name_len:i + 2 + name_len] in (">", " ", "\n", "\t", "\r")
        ):
            depth += 1
        i += 1
    return name if depth == 0 else None


def _is_client_context(text: str, submitted: Set[str]) -> bool:
    """True when a user-role text part is context the client generated.

    Requires the block-element shape; and when the segment carries the UI
    stream's record of submitted user messages (*submitted*, from newer
    CLIs), the part must also be absent from it. Codex's own record wins:
    an answer to the agent's question is wrapped in such a block but is
    something the user submitted, and stays.
    """
    if _block_element_name(text) is None:
        return False
    stripped = text.strip()
    return not any(stripped == s or stripped in s for s in submitted)


def _data_url_block(url: str) -> Optional[Dict[str, Any]]:
    """A media block from an RFC 2397 ``data:<type>;base64,<data>`` URL."""
    if not url.startswith("data:"):
        return None
    header, sep, data = url[len("data:"):].partition(",")
    if not sep or not data:
        return None
    params = header.split(";")
    if "base64" not in params[1:]:
        return None
    return media_block(params[0] or "application/octet-stream", data=data)


def _submitted_texts(payload: Dict[str, Any]) -> List[str]:
    """User-message texts recorded by the UI event stream, if *payload* is one."""
    ptype = payload.get("type")
    if ptype == "user_message" and isinstance(payload.get("message"), str):
        return [payload["message"].strip()]
    if ptype == "item_completed":
        item = payload.get("item")
        if isinstance(item, dict) and item.get("type") == "UserMessage":
            return [
                c["text"].strip() for c in item.get("content") or []
                if isinstance(c, dict) and isinstance(c.get("text"), str)
            ]
    return []


# ── Segments ───────────────────────────────────────────────────


@dataclass
class _Entry:
    """A message as read, before client context is removed."""

    role: str
    parts: Any
    ts: Optional[str]
    ordinal: Optional[int]
    key: str
    model: Optional[str]
    # The response item's type; only "message" entries hold human turns.
    kind: str = "message"
    # Content already converted (full mode, non-message records).
    blocks: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Segment:
    """One rollout file of a thread."""

    path: str
    layout: str
    meta: Dict[str, Any]
    # Stable segment key for message ids: its own session_meta timestamp.
    key: str
    # Ordinal of the opening session_meta: where this segment resumed the
    # thread. None for the opening segment and for layout 1 (no ordinals).
    fork: Optional[int] = None
    first_ordinal: Optional[int] = None
    entries: List[_Entry] = field(default_factory=list)
    submitted: Set[str] = field(default_factory=set)
    # (ordinal or None, message id) for each message imported from it.
    messages: List[Tuple[Optional[int], str]] = field(default_factory=list)


def _load_segments(
    paths: List[str],
    skipped: Counter,
    headers: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> List[_Segment]:
    segments: List[_Segment] = []
    keys: Counter = Counter()
    for path in paths:
        if headers is not None and path in headers:
            first = headers.get(path)  # read while grouping (zstd spawned once)
        else:
            first = _first_record(path)
        layout = _layout(first) if first is not None else None
        if first is None or layout is None:
            if _is_zst(path):
                raise _ZstdError(f"unreadable compressed rollout segment: {path}")
            skipped["<unrecognized file>"] += 1
            continue
        meta = _header_meta(first)
        ordinal = first.get("ordinal")
        ordinal = ordinal if isinstance(ordinal, int) else None
        ts = meta.get("timestamp") if isinstance(meta.get("timestamp"), str) else None
        key = ts or _rollout_stem(Path(path))
        keys[key] += 1
        if keys[key] > 1:  # two segments opened in the same instant
            key = f"{key}~{keys[key]}"
        segments.append(_Segment(
            path=path, layout=layout, meta=meta, key=key,
            fork=ordinal if segments else None, first_ordinal=ordinal,
        ))
    return segments


def _read_segment(
    seg: _Segment,
    skipped: Counter,
    context: Dict[str, Any],
    full: bool = False,
    hasher: Any = None,
) -> None:
    """Stream one segment into ``seg.entries`` and ``seg.submitted``."""
    with contextlib.closing(_iter_records(seg.path, skipped, hasher=hasher)) as records:
        next(records, None)  # the header, already read into seg.meta
        for i, rec in enumerate(records, start=1):
            if seg.layout == LAYOUT_1:
                if "record_type" in rec:
                    skipped[f"record_type:{rec.get('record_type')}"] += 1
                    continue
                item, ts, ordinal = rec, None, None
            else:
                rtype, payload = rec.get("type"), rec.get("payload")
                if not isinstance(payload, dict):
                    skipped[str(rtype)] += 1
                    continue
                if rtype == "session_meta":
                    continue
                if rtype == "turn_context":
                    # Carries the model in effect for the turns that follow.
                    if isinstance(payload.get("model"), str):
                        context["model"] = payload["model"]
                        context.setdefault("first_model", payload["model"])
                    if isinstance(payload.get("cwd"), str):
                        context.setdefault("cwd", payload["cwd"])
                    continue
                if rtype == "event_msg":
                    seg.submitted.update(_submitted_texts(payload))
                    skipped["event_msg"] += 1
                    continue
                if rtype != "response_item":
                    skipped[str(rtype)] += 1
                    continue
                item, ts = payload, rec.get("timestamp")
                ordinal = rec.get("ordinal")
                ordinal = ordinal if isinstance(ordinal, int) else None
            ts = ts if isinstance(ts, str) else None
            if ts:
                parsed_ts = parse_timestamp(ts)
                if parsed_ts is not None:
                    prev_dt = context.get("last_ts_dt")
                    if prev_dt is None or parsed_ts >= prev_dt:
                        context["last_ts_dt"] = parsed_ts
                        context["last_ts"] = ts
            # Distinct prefixes: an ordinal and a line number never collide.
            key = f"o{ordinal}" if ordinal is not None else f"l{i}"
            itype = item.get("type")
            if itype != "message":
                entry = _full_entry(item, ts, ordinal, key, context, skipped) if full else None
                if entry is not None:
                    seg.entries.append(entry)
                elif not full:
                    skipped[f"response_item/{itype}"] += 1
                continue
            role = item.get("role")
            if role not in ("user", "assistant"):
                skipped[f"message/{role}"] += 1
                continue
            phase = item.get("phase")
            seg.entries.append(_Entry(
                role=role,
                parts=item.get("content"),
                ts=ts,
                ordinal=ordinal,
                key=key,
                model=context.get("model") if role == "assistant" else None,
                metadata={"phase": phase} if full and isinstance(phase, str) else {},
            ))


def _content_blocks(entry: _Entry, submitted: Set[str]) -> List[Dict[str, Any]]:
    if entry.blocks is not None:
        return entry.blocks
    blocks: List[Dict[str, Any]] = []
    if not isinstance(entry.parts, list):
        return blocks
    for part in entry.parts:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("input_text", "output_text"):
            text = part.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            if entry.role == "user" and _is_client_context(text, submitted):
                continue
            blocks.append(text_block(text))
        elif ptype == "input_image":
            url = part.get("image_url")
            block = _data_url_block(url) if isinstance(url, str) else None
            if block is not None:
                blocks.append(block)
    return blocks


def _part_blocks(parts: Any) -> List[Dict[str, Any]]:
    """Text and inline/referenced images from a list of content parts."""
    blocks: List[Dict[str, Any]] = []
    for part in parts if isinstance(parts, list) else []:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        text = part.get("text")
        if ptype in ("input_text", "output_text", "text") and isinstance(text, str):
            if text.strip():
                blocks.append(text_block(text))
        elif ptype in ("input_image", "output_image") and isinstance(part.get("image_url"), str):
            url = part["image_url"]
            block = _data_url_block(url)
            if block is not None:
                blocks.append(block)
            elif url.strip():
                blocks.append(media_block("image/png", url=url))
    return blocks


def _tool_input(item: Dict[str, Any]) -> Dict[str, Any]:
    """A tool call's input as a dict, as ``tool_use`` blocks carry it.

    ``function_call`` arguments are a JSON object in a string; a custom
    tool's (``exec``, ``apply_patch``) input is free text, kept under
    ``input``. Arguments that do not parse to an object are kept verbatim.
    """
    if item.get("type") == "custom_tool_call":
        return {"input": item.get("input")}
    raw = item.get("arguments")
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        parsed = None
    return parsed if isinstance(parsed, dict) else {"arguments": raw}


def _full_entry(
    item: Dict[str, Any],
    ts: Optional[str],
    ordinal: Optional[int],
    key: str,
    context: Dict[str, Any],
    skipped: Counter,
) -> Optional[_Entry]:
    """A non-message response item as an entry (full mode), or None if skipped.

    - ``function_call`` / ``custom_tool_call``: an assistant ``tool_use``,
      its id the ``call_id`` the output refers to.
    - ``function_call_output`` / ``custom_tool_call_output``: a ``tool_result``
      in a user-role message, the convention ``claude_code_full`` follows.
    - ``reasoning``: its readable summary as ``thinking``; most reasoning is
      only ``encrypted_content``, which cannot be read and is counted.
    - ``agent_message``: an inter-agent message into this thread (in every
      thread on record its author is another agent), as a user-role message
      with ``agent_author``/``agent_recipient`` in its metadata.

    Anything else (``additional_tools``, ``compaction``, new types) is counted.
    """
    itype = str(item.get("type"))
    role: Optional[str] = None
    blocks: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {}
    if itype in ("function_call", "custom_tool_call"):
        role = "assistant"
        call_id = item.get("call_id") or item.get("id") or ""
        block = tool_use_block(id=str(call_id), name=str(item.get("name") or ""),
                               input=_tool_input(item))
        if isinstance(item.get("namespace"), str) and item["namespace"]:
            block["namespace"] = item["namespace"]
        if isinstance(item.get("status"), str) and item["status"]:
            metadata["status"] = item["status"]
        blocks = [block]
    elif itype in ("local_shell_call", "web_search_call"):
        role = "assistant"
        call_id = item.get("call_id") or item.get("id") or ""
        action = item.get("action")
        inp = (
            action if isinstance(action, dict)
            else ({"action": action} if action is not None else {})
        )
        blocks = [tool_use_block(id=str(call_id), name=itype, input=inp)]
        if isinstance(item.get("status"), str) and item["status"]:
            metadata["status"] = item["status"]
    elif itype in ("function_call_output", "custom_tool_call_output"):
        role = "user"
        output = item.get("output")
        content = _part_blocks(output) if isinstance(output, list) else output
        blocks = [tool_result_block(tool_use_id=str(item.get("call_id") or ""),
                                    content=content)]
    elif itype == "reasoning":
        role = "assistant"
        parts = [
            part for key in ("summary", "content")
            if isinstance(item.get(key), list) for part in item[key]
        ]
        for part in parts:
            text = part.get("text") if isinstance(part, dict) else None
            if isinstance(text, str) and text.strip():
                blocks.append(thinking_block(text))
        if not blocks:
            skipped["response_item/reasoning:encrypted"] += 1
            return None
    elif itype == "agent_message":
        role = "user"
        blocks = _part_blocks(item.get("content"))
        for field_name in ("author", "recipient"):
            if isinstance(item.get(field_name), str):
                metadata[f"agent_{field_name}"] = item[field_name]
        if not blocks:
            skipped["response_item/agent_message:encrypted"] += 1
            return None
    else:
        skipped[f"response_item/{itype}"] += 1
        return None
    return _Entry(
        role=role, parts=None, ts=ts, ordinal=ordinal, key=key,
        model=context.get("model") if role == "assistant" else None,
        kind=itype, blocks=blocks, metadata=metadata,
    )


def _fork_parent(segments: List[_Segment], k: int) -> Optional[str]:
    """Parent message id for the first message of segment *k*.

    The last message before segment k's fork point, in the latest earlier
    segment that reaches back that far. Without ordinals (layout 1, or a
    segment whose records carry none), the previous segment's last message;
    with nothing before the fork in that segment, fall back along the chain.
    """
    if k == 0:
        return None
    seg = segments[k]
    if seg.fork is None:
        prev = segments[k - 1]
        return prev.messages[-1][1] if prev.messages else _fork_parent(segments, k - 1)
    for j in range(k - 1, -1, -1):
        cand = segments[j]
        if cand.first_ordinal is not None and cand.first_ordinal >= seg.fork:
            continue  # starts at or after the fork; cannot hold its parent
        if cand.messages and all(o is None for o, _ in cand.messages):
            return cand.messages[-1][1]
        before = [mid for o, mid in cand.messages if o is not None and o < seg.fork]
        if before:
            return before[-1]
        return _fork_parent(segments, j)
    return None


# ── Import ─────────────────────────────────────────────────────


def _subagent(source: Any) -> Optional[Dict[str, Any]]:
    """The ``source.subagent`` description, or None for a top-level thread."""
    if isinstance(source, dict) and isinstance(source.get("subagent"), dict):
        return source["subagent"]
    return None


def _subagent_title(sub: Optional[Dict[str, Any]]) -> Optional[str]:
    """"Subagent Ada (explorer)" for a spawned thread with no human turn.

    A spawned subagent receives its task as an inter-agent message, not a
    user message, so the first-human-message fallback finds nothing.
    """
    spawn = sub.get("thread_spawn") if sub else None
    if not isinstance(spawn, dict):
        return None
    nick, role = spawn.get("agent_nickname"), spawn.get("agent_role")
    if not isinstance(nick, str) or not nick:
        return None
    return f"Subagent {nick}" + (f" ({role})" if isinstance(role, str) and role else "")


def _title_text(blocks: List[Dict[str, Any]]) -> Optional[str]:
    """First text block that reads as prose (not a tag fragment)."""
    for b in blocks:
        text = b.get("text") if b.get("type") == "text" else None
        if isinstance(text, str) and not text.lstrip().startswith("<"):
            return text
    return None


def _import_thread(
    paths: List[str],
    skipped: Counter,
    full: bool = False,
    headers: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> Optional[Conversation]:
    segments = _load_segments(paths, skipped, headers)
    if not segments:
        return None
    meta = segments[0].meta
    thread_id = meta.get("id")
    if not isinstance(thread_id, str) or not thread_id:
        return None

    context: Dict[str, Any] = {}
    messages: List[Message] = []
    seen_ids: Set[str] = set()
    first_user_text: Optional[str] = None
    hasher = hashlib.sha256()
    for k, seg in enumerate(segments):
        hasher.update(f"{seg.layout}:{seg.key}\0".encode("utf-8"))
        _read_segment(seg, skipped, context, full, hasher=hasher)
        parent = _fork_parent(segments, k)
        for entry in seg.entries:
            blocks = _content_blocks(entry, seg.submitted)
            if not blocks:
                skipped[f"message/{entry.role}:no content"] += 1
                continue
            if entry.role == "user" and entry.kind == "message" and first_user_text is None:
                first_user_text = _title_text(blocks)
            msg_id = f"{thread_id}:{seg.key}:{entry.key}"
            if msg_id in seen_ids:  # a repeated ordinal; never overwrite
                n = 2
                while f"{msg_id}~{n}" in seen_ids:
                    n += 1
                msg_id = f"{msg_id}~{n}"
                skipped["<duplicate message key>"] += 1
            seen_ids.add(msg_id)
            messages.append(Message(
                id=msg_id,
                role=entry.role,
                content=blocks,
                parent_id=parent if parent != msg_id else None,
                model=entry.model,
                created_at=parse_timestamp(entry.ts) if entry.ts else None,
                metadata=entry.metadata,
            ))
            seg.messages.append((entry.ordinal, msg_id))
            parent = msg_id
        seg.entries = []  # release; only message ids are needed from here on

    if not messages:
        return None

    created = parse_timestamp(meta.get("timestamp"))
    updated = parse_timestamp(context.get("last_ts")) or created
    if created is None:
        created = updated
    if created is None:
        return None

    index_title = _thread_name(segments[0].path, thread_id)
    if index_title:
        hasher.update(f"\0title:{index_title}".encode("utf-8"))
    title = index_title
    if title is None and first_user_text:
        first_line = first_user_text.strip().splitlines()[0]
        title = first_line[:_TITLE_MAX].rstrip() + ("…" if len(first_line) > _TITLE_MAX else "")
    sub = _subagent(meta.get("source"))
    if title is None:
        title = _subagent_title(sub)
    conv = Conversation(
        id=thread_id,
        title=title or "Untitled Codex session",
        source="codex",
        model=context.get("first_model"),
        created_at=created,
        updated_at=updated,
        tags=["codex"],
    )
    for msg in messages:
        conv.add_message(msg)

    conv.metadata["importer_mode"] = "full" if full else "conversation_only"
    git = meta.get("git") if isinstance(meta.get("git"), dict) else {}
    # cwd/branch: where the thread started; client_version: the newest
    # client that wrote to it (the latest segment's header).
    context_fields = {
        "cwd": meta.get("cwd") or context.get("cwd"),
        "git_branch": git.get("branch"),
        "client_version": segments[-1].meta.get("cli_version"),
        "originator": meta.get("originator"),
    }
    for key, value in context_fields.items():
        if isinstance(value, str) and value:
            conv.metadata[key] = value

    if sub is not None:
        conv.tags.append("codex-subagent")
        spawn = sub.get("thread_spawn")
        if isinstance(spawn, dict):
            conv.metadata["subagent_kind"] = "thread_spawn"
            for key in ("parent_thread_id", "agent_nickname", "agent_role"):
                if isinstance(spawn.get(key), str) and spawn[key]:
                    conv.metadata[key] = spawn[key]
        else:
            # e.g. {"other": "guardian"}: a reviewer thread with no parent link.
            kind = next(iter(sub.values()), None)
            conv.metadata["subagent_kind"] = kind if isinstance(kind, str) else "other"

    if len(segments) > 1:
        conv.metadata["source_files"] = [s.path for s in segments]
    prov: Dict[str, Any] = {
        "source_type": "codex_full" if full else "codex",
        "source_file": segments[0].path,
        "source_id": thread_id,
        "source_hash": f"sha256:{hasher.hexdigest()}",
        # One layout per thread in practice; a thread resumed across a
        # layout change records both ("codex-rollout/1+codex-rollout/2").
        "source_format": "+".join(sorted({s.layout for s in segments})),
    }
    if full:
        prov["keep_missing_messages"] = True
    conv.metadata["_provenance"] = prov
    return conv


def _assemble(p: Path) -> Tuple[Dict[str, List[str]], Dict[str, str],
                                Dict[str, Optional[Dict[str, Any]]]]:
    """Group the rollout files under *p* into whole threads.

    Returns ``(threads, corrupt_threads, headers)``: segment paths per
    thread id in chronological order, threads with an unreadable segment,
    and the slim header of every file read. When *p* lies inside a Codex
    home, the other segments of each thread found under *p* are gathered
    from both ``sessions`` and ``archived_sessions`` without decompressing
    unrelated sessions. A Codex home itself (a directory holding
    ``sessions/`` or ``archived_sessions/``) reads exactly those two roots.
    """
    known_tids: Dict[Path, Optional[str]] = {}
    headers: Dict[str, Optional[Dict[str, Any]]] = {}
    roots = _session_roots(p) if p.is_dir() else []
    if roots:  # a Codex home: only its session trees, never the rest
        files = [f for root in roots for f in _iter_rollout_files(root)]
    else:
        files = list(_iter_rollout_files(p)) if p.is_dir() else [p]
    threads, corrupt_threads = _group_rollouts(files, known_tids, headers)
    home = p if roots else _codex_home(p)
    if home is not None and threads and not roots:
        target_tids = set(threads)
        p_resolved = p.resolve()
        seen_resolved = {f.resolve() for f in files}
        extra_files: List[Path] = []
        for root in _session_roots(home):
            if root.resolve() == p_resolved:
                continue
            for cand in _iter_rollout_files(root):
                if cand.resolve() in seen_resolved:
                    continue
                if _candidate_matches_threads(cand, target_tids):
                    extra_files.append(cand)
        if extra_files:
            combined = (
                [Path(s) for segs in threads.values() for s in segs]
                + [Path(c) for tid, c in corrupt_threads.items() if tid in target_tids]
                + extra_files
            )
            all_threads, all_corrupt = _group_rollouts(combined, known_tids, headers)
            threads = {tid: all_threads.get(tid, segs) for tid, segs in threads.items()}
            corrupt_threads = {
                tid: c for tid, c in all_corrupt.items() if tid in target_tids
            }
    return threads, corrupt_threads, headers


def _spawn_parent(header: Optional[Dict[str, Any]]) -> Optional[str]:
    """The parent thread id a subagent's header names, if any."""
    if header is None or _layout(header) is None:
        return None
    sub = _subagent(_header_meta(header).get("source"))
    spawn = sub.get("thread_spawn") if sub else None
    pid = spawn.get("parent_thread_id") if isinstance(spawn, dict) else None
    return pid if isinstance(pid, str) and pid else None


def iter_items(path: str, *, full: bool = False) -> Iterator[Item]:
    """One :class:`Item` per thread under *path*, parents first.

    The fingerprint covers every segment's path, size and mtime, the
    thread's ``session_index.jsonl`` title and the mode, so a thread whose
    files and title are unchanged is never decompressed or parsed.
    """
    p = Path(path)
    skipped: Counter = Counter()
    threads, corrupt_threads, headers = _assemble(p)
    source_type = "codex_full" if full else "codex"
    loaded = {"convs": 0}
    items: List[Item] = []
    for tid, paths in threads.items():
        if tid in corrupt_threads:
            skipped["<thread failed>"] += 1
            logger.warning(
                "Skipping Codex thread %s: unreadable segment %s",
                tid, corrupt_threads[tid],
            )
            continue
        title = _thread_name(paths[0], tid)
        items.append(Item(
            id=tid,
            source_type=source_type,
            fingerprint=stat_fingerprint(paths, source_type, title),
            parent_id=_spawn_parent(headers.get(paths[0])),
            load=partial(_load_thread, tid, paths, skipped, full, headers, loaded),
        ))

    def _drop(item: Item) -> None:
        item.parent_id = None

    yield from parents_first(
        items, key=lambda i: i.id, parent=lambda i: i.parent_id, drop_parent=_drop,
    )
    if skipped:
        logger.info(
            "Codex%s import: %d thread(s), %d read; skipped records by type: %s",
            " (full)" if full else "",
            len(items), loaded["convs"], dict(skipped.most_common()),
        )


def _load_thread(
    tid: str,
    paths: List[str],
    skipped: Counter,
    full: bool,
    headers: Dict[str, Optional[Dict[str, Any]]],
    loaded: Dict[str, int],
) -> Optional[Conversation]:
    try:
        conv = _import_thread(paths, skipped, full, headers)
    except Exception as e:  # one malformed thread must not sink the batch
        skipped["<thread failed>"] += 1
        logger.warning("Skipping Codex thread %s (%s): %s", tid, paths[0], e)
        return None
    finally:
        for seg in paths:  # read once; free the cached headers
            headers.pop(seg, None)
    if conv is not None:
        loaded["convs"] += 1
    return conv


def import_path(path: str, *, full: bool = False) -> List[Conversation]:
    """Import one rollout file, every rollout file under a directory, or a
    Codex home's ``sessions`` and ``archived_sessions``.

    *full* keeps tool calls, reasoning summaries and inter-agent messages
    (the ``codex_full`` importer); the default keeps the conversation only.
    Threads are always assembled whole (see :func:`_assemble`). Subagents
    are linked to parents in the same import; parents come first.
    """
    convs = load_all(iter_items(path, full=full))
    return link_batch_parents(convs, "parent_thread_id")
