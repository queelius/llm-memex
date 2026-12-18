"""Import an arkiv archive back into llm-memex.

Arkiv bundles emitted by :mod:`llm_memex.exporters.arkiv_export` (or any other
tool following the arkiv spec, within reason) are read, grouped into
conversations, and converted back into :class:`Conversation` + :class:`Message`
objects.

Supported input layouts (all detected automatically):

- directory with ``conversations.jsonl``, ``README.md``, and ``schema.yaml``
- ``.zip`` file containing those three files
- ``.tar.gz`` / ``.tgz`` file containing those three files
- bare ``.jsonl`` file of arkiv records (no README/schema needed)
- ``.jsonl.gz`` file of gzipped arkiv records — the format the browser SPA
  emits for round-tripping annotations back to the primary DB

This is intentionally forgiving — if ``README.md`` or ``schema.yaml`` is
missing but ``conversations.jsonl`` is present, we still import. The archive's
"identity as an llm-memex arkiv" is a soft claim; the JSONL records are what
we actually need.

Round-trip fidelity notes:
    The current arkiv format is text-centric (one record per text-bearing
    message). A round-trip DB → arkiv → DB preserves conversations, messages
    (with roles, timestamps, content blocks reconstructed from plain text),
    tags, and message-level notes. Messages form one chain in time order,
    unless a record names its parent in ``metadata.parent_id`` (null for a
    root): then the tree is kept. Times keep their UTC offsets; a time
    without one is UTC. It does NOT preserve:

    - Empty messages (e.g. empty system prompts) — filtered out on export.
    - tool_use / thinking / media content blocks — export emits text only.
    - Enrichments (summaries, topics, importance) — not emitted.
    - Provenance (source_type, source_file, source_hash) — not emitted.
    - Conversation-level flags (starred_at, pinned_at, archived_at, sensitive).

    Conversation-level notes round-trip too: they are carried as a
    per-conversation record with metadata.target_kind="conversation" and
    metadata.conversation_notes, materialized back on import.

    Because the copy is lossy, this importer sets ``REPLACES_EXISTING =
    False``: ``llm-memex import <bundle>`` adds conversations the database
    does not have, but refuses (before writing anything) when any bundle
    conversation already exists. ``--merge`` is the round-trip mode: it adds
    only new messages, tags and notes and leaves stored conversations whole.
    ``--force`` replaces them with the bundle's text-only copy.

    Notes ride on side channels (``msg.metadata["_arkiv_notes"]`` and
    ``conv.metadata["_arkiv_conversation_notes"]``) that the CLI pops before
    saving and writes to the ``notes`` table after, in every mode.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from arkiv import iter_jsonl, peek_jsonl

from llm_memex.exporters.arkiv_export import MEMBER
from llm_memex.importers import parse_timestamp, utc_now
from llm_memex.models import Conversation, Message, text_block

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# Bump when a change makes this importer read the same source differently;
# conversations stamped with an older revision are re-imported (cli.py).
# 2: times keep their offsets (were dropped) and a missing time is no longer
#    the local clock; a record's metadata.parent_id is honored.
IMPORTER_REVISION = 2

# An arkiv bundle is a lossy copy (text only, no tool calls, media or
# provenance). Without --merge or --force the CLI refuses to let it replace a
# stored conversation (llm-B1: following the bundle README without --merge
# used to destroy full-fidelity conversations). LOSSY_COPY says what is lost.
REPLACES_EXISTING = False
LOSSY_COPY = "text only: no tool calls, media, enrichments or provenance"


# ── detection ──────────────────────────────────────────────────

def _is_llm_memex_arkiv_record(rec: Dict[str, Any]) -> bool:
    """Heuristic: does this record look like one of ours?

    A record from llm-memex arkiv export has ``metadata.conversation_id``
    and ``metadata.role``. We're permissive — other arkiv tools may emit
    similar shapes and we're happy to read those too, but we at least want
    these two keys so we can group-and-reconstruct.
    """
    if not isinstance(rec, dict):
        return False
    meta = rec.get("metadata", {})
    if not isinstance(meta, dict):
        return False
    return "conversation_id" in meta and "role" in meta


def detect(path: str) -> bool:
    """Return True if *path* looks like an arkiv bundle we can read."""
    if not Path(path).exists():
        return False
    rec = peek_jsonl(path, MEMBER)
    return rec is not None and _is_llm_memex_arkiv_record(rec)


# ── reconstruction ─────────────────────────────────────────────

def import_path(path: str) -> List[Conversation]:
    """Import an arkiv bundle. Returns a list of Conversation objects.

    Message ordering within a conversation is by record timestamp (arkiv
    records carry per-message timestamps). Ties are broken by the order
    they appear in the JSONL.
    """
    # Group records by conversation_id. Each bucket preserves record order
    # for stable message sequencing when timestamps tie.
    buckets: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, rec in enumerate(iter_jsonl(path, MEMBER)):
        meta = rec.get("metadata") or {}
        cid = meta.get("conversation_id")
        if not cid:
            continue
        buckets.setdefault(cid, []).append((idx, rec))

    conversations: List[Conversation] = []
    for cid, recs in buckets.items():
        conv = _reconstruct_conversation(cid, recs)
        if conv is not None:
            conversations.append(conv)
    return conversations


def _reconstruct_conversation(
    conv_id: str, recs: List[Tuple[int, Dict[str, Any]]]
) -> Optional[Conversation]:
    """Build a Conversation from grouped records."""
    if not recs:
        return None

    # Pull conversation-level info from the first record that has it;
    # metadata is duplicated per record in the arkiv format, so any will do.
    first_meta = recs[0][1].get("metadata") or {}
    title = first_meta.get("conversation_title")
    source = first_meta.get("source")
    model = first_meta.get("model")
    tags = list(first_meta.get("tags") or [])

    # Sort by (time, original_index) for stable ordering. Times are parsed
    # (offsets honored, naive = UTC) so mixed forms order correctly; a
    # record without a time sorts first, as before.
    timed = [(parse_timestamp(rec.get("timestamp")), idx, rec) for idx, rec in recs]
    timed.sort(key=lambda t: (t[0] is not None, t[0] or _EPOCH, t[1]))
    recs_sorted = [(idx, rec) for _, idx, rec in timed]
    times = [ts for ts, _, _ in timed if ts is not None]

    conv = Conversation(
        id=conv_id,
        created_at=times[0] if times else utc_now(),
        updated_at=times[-1] if times else utc_now(),
        title=title,
        source=source,
        model=model,
        tags=tags,
    )

    prev_id: Optional[str] = None
    conv_notes: List[Dict[str, Any]] = []
    for pos, ((_, rec), (created, _, _)) in enumerate(zip(recs_sorted, timed)):
        meta = rec.get("metadata") or {}

        # Conversation-level note carrier (no message): collect its notes for
        # the CLI to materialize and do not synthesize a spurious message.
        if meta.get("target_kind") == "conversation" and meta.get(
            "conversation_notes"
        ):
            conv_notes.extend(meta["conversation_notes"])
            continue

        msg_id = meta.get("message_id")
        if not msg_id:
            # Synthesize a stable id from conv + position so re-imports match.
            # ``pos`` is the index within recs_sorted; since each original
            # index is unique, this equals the old list.index() result but in
            # O(1) instead of O(n) per record.
            msg_id = f"{conv_id}:{pos}"
        role = meta.get("role") or "unknown"
        content_text = rec.get("content") or ""

        # A record that names its parent keeps the tree (branches survive
        # the round trip); otherwise records form one chain in time order.
        if "parent_id" in meta:
            parent = meta["parent_id"]
            parent = parent if isinstance(parent, str) and parent else None
        else:
            parent = prev_id
        msg = Message(
            id=msg_id,
            role=role,
            content=[text_block(content_text)] if content_text else [],
            parent_id=parent,
            created_at=created,
        )
        # message-level notes: preserved as pending marginalia for the CLI to
        # materialize after save_conversation. We stash them in msg.metadata
        # so downstream code can pick them up without a schema change.
        msg_notes = meta.get("notes") or []
        if msg_notes:
            msg.metadata = dict(msg.metadata)
            msg.metadata["_arkiv_notes"] = msg_notes

        # Per-message model overrides conv.model for that message only.
        per_msg_model = meta.get("model")
        if per_msg_model and per_msg_model != conv.model:
            msg.model = per_msg_model

        conv.add_message(msg)
        prev_id = msg_id

    # Stash conversation-level notes for the CLI to materialize after save,
    # mirroring how message-level notes ride on msg.metadata["_arkiv_notes"].
    if conv_notes:
        conv.metadata = dict(conv.metadata)
        conv.metadata["_arkiv_conversation_notes"] = conv_notes

    return conv
