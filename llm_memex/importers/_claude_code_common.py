"""Shared helpers for Claude Code importers (conversation_only and full).

Claude Code stores sessions as JSONL at ~/.claude/projects/<path>/<uuid>.jsonl.
Each line is a JSON event (user, assistant, progress, file-history-snapshot, etc.).
"""
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

from llm_memex.importers import Item, stat_fingerprint
from llm_memex.models import Conversation, Message

logger = logging.getLogger(__name__)

# The on-disk layout both importers parse, recorded in provenance.source_format.
# A future incompatible layout gets its own id ("claude-code-jsonl/2"), chosen
# from the records' structure, never from the client version string.
SOURCE_FORMAT = "claude-code-jsonl/1"

# Session-context fields copied from extract_session_metadata into
# conversation metadata.
SESSION_CONTEXT_KEYS = ("cwd", "git_branch", "client_version")

# Event types that Claude Code uses (for detection)
KNOWN_EVENT_TYPES = {
    "user", "assistant", "system", "progress",
    "file-history-snapshot", "queue-operation",
}


class MessageTreeBuilder:
    """Resolve each message's parent from Claude Code ``parentUuid`` links.

    Claude Code records carry ``parentUuid`` forming the real message tree
    (the root's is null); a rewind/edit branches within the same file by
    re-parenting onto an earlier ancestor. Pure linear chaining (parent =
    previous kept message) mis-parents those branches and corrupts the tree
    that ``get_all_paths()`` and ``messages.parent_id`` were built to model.

    Both importers skip many records (sidechain, empty, non-message events),
    so a message's literal ``parentUuid`` may reference a record that was not
    imported. :meth:`parent_for` walks up the ``parentUuid`` chain to the
    nearest already-imported ancestor, falling back to linear chaining only
    when a record carries no ``parentUuid`` key at all (legacy/odd records).

    Usage per record, in file order::

        tree = MessageTreeBuilder(records)
        ...
        msg = Message(..., parent_id=tree.parent_for(rec, msg_id))
        tree.mark(msg_id)
    """

    def __init__(self, records: List[dict]):
        self._parent_of: Dict[str, Optional[str]] = {
            r["uuid"]: r.get("parentUuid")
            for r in records
            if isinstance(r, dict) and r.get("uuid")
        }
        self._imported: set = set()
        self._last_imported: Optional[str] = None

    def parent_for(self, rec: dict, msg_id: str) -> Optional[str]:
        """Parent id for the message built from *rec* (id *msg_id*)."""
        if "parentUuid" in rec:
            resolved = self._nearest_imported(rec.get("parentUuid"))
        else:
            resolved = self._last_imported
        # Never let a message parent itself (defensive against malformed data).
        return resolved if resolved != msg_id else self._last_imported

    def mark(self, msg_id: str) -> None:
        """Record that *msg_id* was imported (call after appending it)."""
        self._imported.add(msg_id)
        self._last_imported = msg_id

    def _nearest_imported(self, parent_uuid: Optional[str]) -> Optional[str]:
        seen: set = set()
        cur = parent_uuid
        while cur is not None and cur not in seen:
            if cur in self._imported:
                return cur
            seen.add(cur)
            cur = self._parent_of.get(cur)
        return None  # whole ancestor chain skipped: treat as a root


def sniff_session_id(path: str) -> Optional[str]:
    """The session id of a Claude Code JSONL transcript, or None if it is not one.

    Checks the first few records for a sessionId and a known event type.
    Some sessions start with file-history-snapshot records before the first
    conversation event, so we scan up to 10 lines. The first sessionId seen
    is the one :func:`extract_session_metadata` makes the conversation id.
    """
    try:
        if not path.endswith(".jsonl"):
            return None
        has_known_type = False
        session_id = None
        # errors="replace" tolerates corrupt (non-UTF8) bytes; the per-line JSON
        # try/except then skips any line the replacement made unparseable.
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= 10:
                    break
                line = line.strip()
                if not line or line[0] == '\x00':
                    continue
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("type") in KNOWN_EVENT_TYPES:
                    has_known_type = True
                if session_id is None and record.get("sessionId"):
                    session_id = record["sessionId"]
                if has_known_type and session_id is not None:
                    return session_id if isinstance(session_id, str) else str(session_id)
        return None
    except (IOError, OSError):
        return None


def detect_file(path: str) -> bool:
    """Check if a single file is a Claude Code JSONL session transcript."""
    return sniff_session_id(path) is not None


def detect(path: str) -> bool:
    """Check if path is a Claude Code JSONL session or directory of sessions."""
    p = Path(path)
    if p.is_dir():
        return any(detect_file(str(jsonl)) for jsonl in p.rglob("*.jsonl"))
    return detect_file(path)


def parse_iso(ts: Any) -> Optional[datetime]:
    """Parse ISO 8601 timestamp, handling trailing Z.

    Tolerates non-string input (a malformed export may carry a numeric or null
    timestamp): returns None instead of raising AttributeError / ValueError.
    """
    if not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def slug_to_title(slug: str) -> str:
    """Convert a slug like 'immutable-splashing-thompson' to title case."""
    return slug.replace("-", " ").title()


def file_sha256(path: str) -> Optional[str]:
    """Return ``sha256:<hex>`` for *path*, or None if unreadable."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    except OSError:
        return None
    return f"sha256:{h.hexdigest()}"


def unique_message_id(raw_id: Any, fallback: str, seen: Set[str]) -> str:
    """Return a non-empty unique message ID, disambiguating repeats with ``~N``."""
    base = raw_id if isinstance(raw_id, str) and raw_id else fallback
    msg_id = base
    if msg_id in seen:
        n = 2
        while f"{base}~{n}" in seen:
            n += 1
        msg_id = f"{base}~{n}"
    seen.add(msg_id)
    return msg_id


def parse_records(path: str) -> List[Dict[str, Any]]:
    """Parse a JSONL file into a list of records, skipping corrupted lines."""
    records = []
    # errors="replace" tolerates corrupt (non-UTF8) bytes; the per-line JSON
    # try/except then skips any line the replacement made unparseable.
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] == '\x00':
                continue
            try:
                records.append(json.loads(line))
            except (json.JSONDecodeError, ValueError):
                continue
    return records


def extract_session_metadata(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract session-level metadata from records.

    Returns dict with keys: session_id, slug, first_ts, last_ts, model, and the
    session context cwd, git_branch, client_version. cwd and git_branch are the
    first values seen (where the session started, which is also the project
    directory Claude Code files it under); client_version is the last (the
    newest client that wrote to it, since a resumed session can span upgrades).
    """
    session_id = None
    slug = None
    first_ts = None
    last_ts = None
    model = None
    cwd = None
    git_branch = None
    client_version = None

    for rec in records:
        if session_id is None and rec.get("sessionId"):
            session_id = rec["sessionId"]
        if slug is None and rec.get("slug"):
            slug = rec["slug"]
        if cwd is None and isinstance(rec.get("cwd"), str) and rec["cwd"]:
            cwd = rec["cwd"]
        if git_branch is None and isinstance(rec.get("gitBranch"), str) and rec["gitBranch"]:
            git_branch = rec["gitBranch"]
        if isinstance(rec.get("version"), str) and rec["version"]:
            client_version = rec["version"]
        if rec.get("timestamp"):
            ts = rec["timestamp"]
            if first_ts is None:
                first_ts = ts
            last_ts = ts
        if model is None and rec.get("type") == "assistant":
            msg = rec.get("message")
            if isinstance(msg, dict):
                model = msg.get("model")

    return {
        "session_id": session_id,
        "slug": slug,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "model": model,
        "cwd": cwd,
        "git_branch": git_branch,
        "client_version": client_version,
    }


def build_conversation(
    messages: List[Message],
    meta: Dict[str, Any],
    path: str,
    source_type: str,
    importer_mode: str,
) -> Conversation:
    """Assemble a Conversation from extracted messages and session metadata.

    Shared by both Claude Code importers. The only per-importer differences are
    source_type (provenance) and importer_mode (metadata); the conversation
    fields, title-from-slug rule, and provenance shape are identical.
    """
    session_id = meta["session_id"]
    title = slug_to_title(meta["slug"]) if meta["slug"] else "Untitled Session"

    now = datetime.now(timezone.utc)
    # parse_iso returns None for a non-string / malformed timestamp; fall back to now.
    created_at = (parse_iso(meta["first_ts"]) if meta["first_ts"] else None) or now
    updated_at = (parse_iso(meta["last_ts"]) if meta["last_ts"] else None) or now
    conv = Conversation(
        id=session_id,
        title=title,
        source="claude_code",
        model=meta["model"],
        created_at=created_at,
        updated_at=updated_at,
        tags=["claude-code"],
    )

    for msg in messages:
        conv.add_message(msg)

    prov: Dict[str, Any] = {
        "source_type": source_type,
        "source_file": path,
        "source_id": session_id,
        "source_format": SOURCE_FORMAT,
    }
    digest = file_sha256(path)
    if digest is not None:
        prov["source_hash"] = digest
    if importer_mode == "full":
        prov["keep_missing_messages"] = True
    conv.metadata["_provenance"] = prov
    conv.metadata["importer_mode"] = importer_mode
    # Session context, queryable as json_extract(metadata, '$.cwd'). Absent
    # fields are left out rather than stored as null.
    for key in SESSION_CONTEXT_KEYS:
        if meta.get(key):
            conv.metadata[key] = meta[key]

    return conv


def find_subagent_files(session_path: str) -> List[Path]:
    """Find subagent JSONL files for a session.

    Claude Code stores subagent files at:
        <project>/<uuid>/subagents/agent-*.jsonl
    where the session file is:
        <project>/<uuid>.jsonl
    """
    p = Path(session_path)
    subagents_dir = p.parent / p.stem / "subagents"
    if not subagents_dir.is_dir():
        return []
    return sorted(subagents_dir.glob("*.jsonl"))


def extract_agent_id(subagent_path: Path) -> str:
    """Extract the agent ID from a subagent file path (stem of the filename)."""
    return subagent_path.stem


def iter_session_items(
    path: str,
    import_fn: Callable[[str], List[Conversation]],
    source_type: str,
    *,
    with_subagents: Optional[Callable[[Path, str, Dict[str, Any]], Iterator[Item]]] = None,
) -> Iterator[Item]:
    """One :class:`Item` per session file under *path* (or *path* itself).

    The item id is the session id read from the file's first lines, and its
    fingerprint is the file's path, size and mtime, so an unchanged session
    is never parsed. *with_subagents* yields a session's subagent items
    right after it (parents first). A session that fails to parse is logged
    and skipped, never fatal to the batch.
    """
    p = Path(path)
    counts = {"detected": 0, "convs": 0, "empty": 0, "subagent": 0, "errored": 0}

    def load(file: Path, state: Dict[str, Any]) -> Optional[Conversation]:
        try:
            result = import_fn(str(file))
        except Exception as e:
            counts["errored"] += 1
            logger.warning("Skipping %s: %s", file, e)
            state["empty"] = True
            return None
        if not result:
            counts["empty"] += 1
            state["empty"] = True
            return None
        counts["convs"] += 1
        return result[0]

    if p.is_dir():
        files = []
        for jsonl in sorted(p.rglob("*.jsonl")):
            if any(part == "subagents" for part in jsonl.parts):
                counts["subagent"] += 1
                continue
            files.append(jsonl)
    else:
        files = [p]
    for file in files:
        sid = sniff_session_id(str(file))
        if sid is None:
            if p.is_dir():
                continue
            # A named file is read even when its first lines are odd, as
            # import_path always did; without a session id it cannot be
            # skipped before parsing.
            fingerprint = None
            sid = file.stem
        else:
            fingerprint = stat_fingerprint([file], source_type)
        counts["detected"] += 1
        state: Dict[str, Any] = {}
        yield Item(id=sid, source_type=source_type, fingerprint=fingerprint,
                   load=lambda f=file, st=state: load(f, st))
        if with_subagents is not None:
            yield from with_subagents(file, sid, state)
    if p.is_dir():
        logger.info(
            "Directory import: %d detected, %d with messages read, "
            "%d empty, %d subagent skipped, %d errored",
            counts["detected"], counts["convs"], counts["empty"],
            counts["subagent"], counts["errored"],
        )
