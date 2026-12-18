"""Convention-based importers. Each module provides detect() and import_path().

An importer may also provide ``iter_items(path)``: it yields one
:class:`Item` per conversation, parents before children, without parsing
the conversation. The CLI asks the database whether the item's
``fingerprint`` (a hash of the source files' paths, sizes and mtimes, see
:func:`stat_fingerprint`) and the importer revision match what it stored
last time, and calls ``item.load()`` only when they do not. So an unchanged
source is never parsed, and only one conversation is held in memory at a
time. The consumer finishes with each item before asking for the next, so
an ``iter_items`` generator may log its summary after its last item.
"""
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (
    Any, Callable, Dict, Iterable, List, Optional, Sequence, TypeVar,
)

from llm_memex.models import Conversation


def _epoch_to_utc(value: float) -> Optional[datetime]:
    """Convert a numeric epoch (seconds) to a timezone-aware UTC datetime.

    Returns None for non-finite values or epochs outside the representable range,
    instead of raising OverflowError / OSError / ValueError.
    """
    if not math.isfinite(value):
        return None
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc)
    except (ValueError, OSError, OverflowError):
        return None


def utc_now() -> datetime:
    """Now, timezone-aware UTC: the fallback for a time a source lacks."""
    return datetime.now(timezone.utc)


def settle_times(conv: Conversation, *, created_known: bool,
                 updated_known: bool) -> None:
    """Fill the conversation times a source did not give from its messages.

    An importer that found no creation or update time first sets a
    placeholder (:func:`utc_now`); once the messages are in, the earliest
    and latest message times replace it, so a re-import of the same file
    gives the same times (and is recognized as unchanged).
    """
    times = [m.created_at for m in conv.messages.values() if m.created_at]
    if not times:
        return
    if not created_known:
        conv.created_at = min(times)
    if not updated_known:
        conv.updated_at = max(times)


def parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse a timestamp from various formats (int/float epoch, ISO string).

    All returned datetimes are timezone-aware UTC: numeric epochs are interpreted
    as UTC, ISO strings are parsed and (if naive) treated as UTC, then converted
    to UTC. This keeps mixed-source timestamps mutually comparable.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        # bool is an int subclass; a boolean is never a meaningful timestamp.
        return None
    if isinstance(value, (int, float)):
        return _epoch_to_utc(float(value))
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            dt = None
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        try:
            epoch = float(value)
        except (ValueError, OverflowError):
            return None
        return _epoch_to_utc(epoch)
    return None


def detect_model(data: dict, message_keys: List[str], default: str) -> Optional[str]:
    """Detect model from conversation data by scanning top-level then messages.

    Always returns a string or None: a non-string top-level "model" (e.g. a dict
    or list from a malformed export) is rejected rather than passed through.

    Args:
        data: Conversation dict.
        message_keys: Keys to try for the message list (e.g. ["chat_messages", "messages"]).
        default: Fallback model name.
    """
    model = data.get("model")
    if isinstance(model, str):
        return model
    for key in message_keys:
        if key in data:
            seq = data[key]
            if isinstance(seq, list):
                for msg in seq:
                    if isinstance(msg, dict):
                        candidate = msg.get("model")
                        if isinstance(candidate, str) and candidate:
                            return candidate
            break
    return default


# ── Items: skip before parse, one conversation in memory at a time ──


@dataclass
class Item:
    """One conversation an importer can read, before it reads it.

    ``id`` is the id ``load()`` will give the conversation. ``fingerprint``
    is None when the importer cannot tell cheaply whether the source
    changed; such an item is always loaded. ``parent_id`` names a parent
    conversation (a subagent's session), used only to order parents first:
    the conversation itself records the link in its metadata, and the
    import links it once the parent is stored. ``load()`` returns the
    conversation, or None when the source yields nothing.
    """

    id: str
    load: Callable[[], Optional[Conversation]]
    source_type: Optional[str] = None
    fingerprint: Optional[str] = None
    parent_id: Optional[str] = None


def stat_fingerprint(paths: Iterable[Any], *extra: Any) -> Optional[str]:
    """``stat1:<sha256>`` over each path's (path, size, mtime_ns) and *extra*.

    *extra* holds the side inputs a conversation also depends on (a Codex
    thread's index title, an agy summary row). Returns None when a path
    cannot be stat'ed, so the item is loaded. A file rewritten in place with
    the same size and mtime is not noticed; ``--force`` re-reads everything.
    """
    parts: List[Any] = []
    for path in paths:
        try:
            st = os.stat(path)
        except OSError:
            return None
        parts.append([str(path), st.st_size, st.st_mtime_ns])
    parts.append(list(extra))
    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return "stat1:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


N = TypeVar("N")


def parents_first(
    nodes: Sequence[N],
    *,
    key: Callable[[N], str],
    parent: Callable[[N], Optional[str]],
    drop_parent: Callable[[N], None],
) -> List[N]:
    """Order *nodes* so each comes after its parent, when that parent is
    among *nodes*. Otherwise the input order is kept.

    Iterative, so a deep chain of subagents cannot hit the recursion
    limit. On a cycle, the node whose parent would close it has its link
    dropped (``drop_parent``), as the recursive helpers this replaces did.
    """
    by_id: Dict[str, N] = {}
    for n in nodes:
        by_id.setdefault(key(n), n)
    placed: set = set()
    ordered: List[N] = []
    for start in nodes:
        if key(start) in placed:
            continue
        chain = [start]
        on_chain = {key(start)}
        cur = start
        while True:
            pid = parent(cur)
            up = by_id.get(pid) if pid else None
            if up is None or key(up) in placed:
                break
            if key(up) in on_chain:  # cycle: drop the closing link
                drop_parent(cur)
                break
            chain.append(up)
            on_chain.add(key(up))
            cur = up
        for n in reversed(chain):
            if key(n) not in placed:
                placed.add(key(n))
                ordered.append(n)
    return ordered


def link_batch_parents(convs: List[Conversation], *meta_keys: str) -> List[Conversation]:
    """Link conversations to parents present in the same batch; parents first.

    ``parent_conversation_id`` is a foreign key, so a child may point only
    at a conversation saved before it. The parent id is read from the first
    of *meta_keys* present in the child's metadata. A parent missing from
    the batch leaves the link unset (the metadata still records it).
    """
    ids = {c.id for c in convs}
    for c in convs:
        for k in meta_keys:
            pid = c.metadata.get(k)
            if isinstance(pid, str) and pid:
                if pid in ids and pid != c.id:
                    c.parent_conversation_id = pid
                break

    def _drop(c: Conversation) -> None:
        c.parent_conversation_id = None

    return parents_first(
        convs,
        key=lambda c: c.id,
        parent=lambda c: c.parent_conversation_id,
        drop_parent=_drop,
    )


def load_all(items: Iterable[Item]) -> List[Conversation]:
    """Load every item: the list ``import_path`` returns."""
    out: List[Conversation] = []
    for item in items:
        conv = item.load()
        if conv is not None:
            out.append(conv)
    return out
