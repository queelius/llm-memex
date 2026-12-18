"""Import policy: how an importer's read becomes stored conversations.

The CLI (``llm-memex import``) reads a source with an importer and hands the
conversations to :func:`save_conversations`. Everything that decides what a
re-import may change lives here, not in the CLI: the unchanged checks, the
fold of a stored copy into a shorter or truncated read
(:func:`keep_missing_messages`), the parent rules, the arkiv note side
channels and the refusal of lossy overwrites.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from llm_memex.importers import Item
from llm_memex.models import Conversation, Message


class ImportRefused(Exception):
    """An import that would replace stored conversations with a lossy copy."""


# ── Ownership (contract C21) ─────────────────────────────────────────
#
# A conversation's row mixes fields an importer owns with fields a person
# or agent authored. A re-import replaces the importer's fields only:
#
#   title     importer-owned, unless the user set one (title_user).
#   metadata  the importer's object, with the keys the user set
#             (metadata_user) merged over it.
#   tags      the importer's tags are added, except those the user removed
#             (tags_removed); tags the user added are never removed.
#   summary, starred/pinned/archived, sensitive, notes, enrichments:
#             never cleared by an import (Database.save_conversation).
#   messages  the importer's, plus every message the user appended
#             (metadata.origin = "user") that the source does not have;
#             a message whose content the user replaced (a redaction or an
#             edit, metadata.content_edited_at) keeps that content, so the
#             FTS index never sees the source's text again.
#   parent    the incoming parent wins, unless it is not stored.


@dataclass
class OwnedState:
    """What a person or agent authored on one stored conversation."""

    title: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags_removed: List[str] = field(default_factory=list)
    messages: List[Message] = field(default_factory=list)


def apply_owned_state(conv: Conversation, owned: OwnedState) -> None:
    """Fold *owned* into an importer's *conv*, in place (see the rules above)."""
    from llm_memex.db import EDITED_KEY, ORIGIN_KEY

    if owned.title is not None:
        conv.title = owned.title
    if owned.metadata:
        conv.metadata = {**conv.metadata, **owned.metadata}
    if owned.tags_removed:
        removed = set(owned.tags_removed)
        conv.tags = [t for t in conv.tags if t not in removed]
    for stored in owned.messages:
        incoming = conv.messages.get(stored.id)
        if incoming is None:
            if stored.metadata.get(ORIGIN_KEY) == "user":
                conv.add_message(stored)  # appended by the user: carry over
            continue
        if stored.metadata.get(EDITED_KEY):
            incoming.content = stored.content
            incoming.metadata = {**incoming.metadata,
                                 EDITED_KEY: stored.metadata[EDITED_KEY]}
        if stored.metadata.get(ORIGIN_KEY) == "user":
            incoming.metadata = {**incoming.metadata, ORIGIN_KEY: "user"}


# The note fields an arkiv bundle may carry: what track llm-B's exporter and
# the HTML viewer's download write (marginalia.EXPORT_FIELDS there). The
# target (conversation_id, message_id, target_kind) comes from where the note
# rides in the bundle, never from the note itself.
NOTE_FIELDS = (
    "id", "text", "kind", "created_at", "updated_at", "anchor_start",
    "anchor_end", "anchor_hash", "parent_note_id", "archived_at",
)


def _note_row(note, conversation_id, message_id=None):
    """One arkiv note as a ``merge_arkiv_notes`` row, every field kept."""
    row = {k: note[k] for k in NOTE_FIELDS if note.get(k) is not None}
    row["conversation_id"] = conversation_id
    if message_id is not None:
        row["message_id"] = message_id
        row["target_kind"] = "message"
    else:
        row["target_kind"] = "conversation"
    return row


def take_arkiv_notes(conv):
    """Pop the arkiv importer's note side channels off *conv*; return note rows.

    The arkiv importer carries message notes on
    ``msg.metadata["_arkiv_notes"]`` and conversation notes on
    ``conv.metadata["_arkiv_conversation_notes"]``. Both are popped here,
    before any save or merge, so they never reach the stored metadata JSON
    (where a note's text would outlive its deletion from ``notes`` and
    travel in a ``--no-notes`` export). Each row keeps every field the
    bundle carries (:data:`NOTE_FIELDS`: times, kind, anchors, reply link,
    archive state), so the merge can tell a newer edit from an older one.
    The rows go to :func:`merge_arkiv_notes` once the conversation is stored.
    """
    notes = []
    for msg in conv.messages.values():
        arkiv_notes = msg.metadata.pop("_arkiv_notes", None) if msg.metadata else None
        for n in arkiv_notes or []:
            if not isinstance(n, dict) or not n.get("id") or not n.get("text"):
                continue
            notes.append(_note_row(n, conv.id, msg.id))
    conv_notes = (
        conv.metadata.pop("_arkiv_conversation_notes", None) if conv.metadata else None
    )
    for n in conv_notes or []:
        if not isinstance(n, dict) or not n.get("id") or not n.get("text"):
            continue
        notes.append(_note_row(n, conv.id))
    return notes


def merge_arkiv_notes(db, notes) -> int:
    """Write the notes an import carried: the one path from every import
    mode to the ``notes`` table. Returns the number of notes added.

    The rules are :meth:`Database.merge_notes`'s: a new note keeps every
    field, the newer of two edits wins (contract C21), a note hard-deleted
    here stays deleted, and nothing is restored. Track llm-B's
    ``marginalia.merge_notes`` implements the same rules and also applies
    archive state (``notes.archived_at``); the A/B merge points this
    function at it and drops ``Database.merge_notes``'s newer-edit branch,
    so one implementation remains.
    """
    return db.merge_notes(notes) if notes else 0


def materialize_arkiv_notes(conv, db):
    """Pop *conv*'s arkiv note side channels and merge them into the notes
    table (idempotent on re-imports). The conversation must already be
    stored."""
    merge_arkiv_notes(db, take_arkiv_notes(conv))


def _dt_utc_naive(dt: datetime | None) -> datetime | None:
    """Normalize a datetime to naive UTC so loaded (naive) and imported
    (aware) timestamps can be compared without TypeError."""
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _dt_sec(dt: datetime | None) -> str | None:
    """Second-resolution UTC timestamp string matching db._fmt_dt."""
    norm = _dt_utc_naive(dt)
    return norm.strftime("%Y-%m-%d %H:%M:%S") if norm is not None else None


def _is_truncated_message(msg) -> bool:
    """True when a message was produced from a truncated transcript record."""
    meta = msg.metadata or {}
    return bool(meta.get("truncated_fields") or meta.get("is_truncated"))


def _keep_existing_content(old, new):
    """True when the stored message should keep its content: its media was
    already copied in, the new read is a truncated version of an untruncated
    stored message, or the new read has nothing readable to replace it."""
    if any(b.get("type") == "media" and str(b.get("url", "")).startswith("assets/")
           for b in old.content):
        return True
    if _is_truncated_message(new) and not _is_truncated_message(old):
        return True
    return not any(b.get("type") != "text" or (b.get("text") or "").strip()
                   for b in new.content)


def _is_subsequence(short, long) -> bool:
    """True when every item of *short* appears in *long*, in order."""
    it = iter(long)
    return all(any(item == other for other in it) for item in short)


def keep_parts_of_gone_sources(conv, db, unreadable) -> int:
    """Keep stored content blocks whose side source is gone (llm-A-B3).

    *unreadable* maps message id to the number of parts the importer could
    not read because their source no longer exists (Claude Code's
    ``paste-cache`` files, which it cleans). For each such message already
    stored, the stored blocks are kept when they are the incoming blocks
    plus at most that many more, in order: exactly the parts that went
    missing, never "whichever copy has more blocks". Returns how many
    messages kept stored content.
    """
    kept = 0
    for msg_id, gone in (unreadable or {}).items():
        new = conv.messages.get(msg_id)
        if new is None or not isinstance(gone, int) or gone <= 0:
            continue
        stored = db.get_message_content(conv.id, msg_id)
        if stored is None:
            continue
        extra = len(stored) - len(new.content)
        if 0 < extra <= gone and _is_subsequence(new.content, stored):
            new.content = stored
            kept += 1
    return kept


def keep_stored_parent(old, new, incoming) -> bool:
    """Whether a re-read message keeps its stored parent (llm-A-B6).

    The incoming parent wins when both it and the stored parent are messages
    of the incoming read: that is the importer's current reading of the tree,
    and an importer fix that corrects structure must reach the store. The
    stored parent stays when the incoming read cannot speak for it: the
    incoming parent is None or absent from the read (a truncated or shorter
    snapshot), or the stored parent is a message the source no longer
    delivers (an export that re-links the tree around nodes it omits, as
    ChatGPT's ``openai-export/2`` does), so the tree around preserved
    messages stays whole.
    """
    if new.parent_id == old.parent_id:
        return True
    if new.parent_id is None or new.parent_id not in incoming:
        return True
    return old.parent_id is not None and old.parent_id not in incoming


def undo_parent_cycles(messages, retaken) -> None:
    """Revert incoming parents that would close a cycle with stored ones.

    *retaken* maps message id to its stored parent for every message whose
    parent was taken from the incoming read; reverted entries are popped.
    Mixing two readings of a tree can close a loop that neither had. On
    each loop, the incoming parents are reverted to the stored ones, which
    formed a tree; an incoming parent that only leads into a loop is kept.

    Linear in the number of messages when there is no loop: a walk stops at
    any message an earlier walk already settled, so a chain whose every
    parent moved (an importer fix) costs one pass, not one walk to the root
    per message.
    """
    if not retaken:
        return
    settled = set()  # messages known to reach a root, or an unfixable loop
    for start in list(retaken):
        path, index = [], {}
        current = start
        while current is not None and current not in settled:
            msg = messages.get(current)
            if msg is None:  # parent outside the conversation: a root
                break
            if current in index:  # the walk ran into a loop
                loop = path[index[current]:]
                undo = [loop_id for loop_id in loop if loop_id in retaken]
                if not undo:  # a loop in one reading alone: not ours to fix
                    break
                for loop_id in undo:
                    messages[loop_id].parent_id = retaken.pop(loop_id)
                del path[index[current]:]
                for loop_id in loop:
                    del index[loop_id]
                continue  # walk on from the loop's entry, reverted parents
            index[current] = len(path)
            path.append(current)
            current = msg.parent_id
        settled.update(path)


def keep_missing_messages(conv, db) -> bool:
    """Fold the stored copy of *conv* into it, for a source that may omit what
    an earlier export held or re-deliver a shorter/truncated snapshot.

    Stored messages the source no longer has stay, stored messages keep their
    parents where the incoming read cannot speak for them (see
    :func:`keep_stored_parent`), so the tree around preserved messages stays
    whole while an importer fix can still correct the tree, untruncated
    stored messages are not downgraded by truncated copies, and conversation
    timestamps never shrink past the preserved messages.

    Returns True when *conv* was a strict subset or truncated downgrade of the
    stored copy (no messages added or changed, and at least one stored message
    was preserved or protected from truncation).
    """
    existing = db.load_conversation(conv.id)
    if existing is None:
        return False
    incoming = conv.messages
    conv.clear_messages()
    missing_from_incoming = 0
    kept_richer_existing = 0
    added_or_changed = 0
    retaken = {}  # message id -> stored parent, where the incoming parent won
    merged = {}
    for msg_id, old in existing.messages.items():
        new = incoming.get(msg_id)
        if new is None:
            missing_from_incoming += 1
            merged[msg_id] = old
            continue
        if keep_stored_parent(old, new, incoming):
            new.parent_id = old.parent_id
        else:
            retaken[msg_id] = old.parent_id
        if _keep_existing_content(old, new):
            new.content = old.content
            if _is_truncated_message(new) and not _is_truncated_message(old):
                new.metadata = dict(old.metadata)
                kept_richer_existing += 1
        merged[msg_id] = new
    for msg_id, new in incoming.items():
        if msg_id not in existing.messages:
            added_or_changed += 1
            merged[msg_id] = new
    undo_parent_cycles(merged, retaken)
    for msg_id, msg in merged.items():
        old = existing.messages.get(msg_id)
        if old is not None and msg is not old and (
            msg.role != old.role
            or msg.parent_id != old.parent_id
            or msg.content != old.content
            or msg.model != old.model
            or msg.metadata != old.metadata
            or _dt_sec(msg.created_at) != _dt_sec(old.created_at)
        ):
            added_or_changed += 1
        conv.add_message(msg)
    old_upd, new_upd = _dt_utc_naive(existing.updated_at), _dt_utc_naive(conv.updated_at)
    if old_upd is not None and (new_upd is None or old_upd > new_upd):
        conv.updated_at = existing.updated_at
    old_cre, new_cre = _dt_utc_naive(existing.created_at), _dt_utc_naive(conv.created_at)
    if old_cre is not None and (new_cre is None or old_cre < new_cre):
        conv.created_at = existing.created_at
    return (missing_from_incoming > 0 or kept_richer_existing > 0) and added_or_changed == 0


def link_existing_parent(conv, db) -> None:
    """Link *conv* to its parent conversation when that parent already exists
    in *db* (e.g. a single-file child import after its parent was archived)."""
    meta_parent = (
        conv.metadata.get("parent_conversation_id")
        or conv.metadata.get("parent_thread_id")
    )
    if not isinstance(meta_parent, str) or not meta_parent or meta_parent == conv.id:
        return
    exists = db.conn.execute(
        "SELECT 1 FROM conversations WHERE id=?", (meta_parent,)
    ).fetchone()
    if exists is not None and not _stored_descendant(db, meta_parent, conv.id):
        conv.parent_conversation_id = meta_parent


def _stored_descendant(db, conv_id: str, ancestor: str, limit: int = 10_000) -> bool:
    """True when the stored parent chain from *conv_id* reaches *ancestor*.

    Linking *ancestor* under *conv_id* would then close a cycle (two
    subagents naming each other, imported one at a time).
    """
    seen = set()
    cur: Optional[str] = conv_id
    while cur is not None and cur not in seen and len(seen) < limit:
        if cur == ancestor:
            return True
        seen.add(cur)
        row = db.conn.execute(
            "SELECT parent_conversation_id FROM conversations WHERE id=?", (cur,)
        ).fetchone()
        cur = row["parent_conversation_id"] if row is not None else None
    return False


def drop_dangling_parent(conv, db) -> None:
    """Unset a parent link whose parent is not stored, or that would close
    a cycle. ``parent_conversation_id`` is a foreign key; the metadata keeps
    the parent's id either way."""
    pid = conv.parent_conversation_id
    if pid is None:
        return
    row = db.conn.execute("SELECT 1 FROM conversations WHERE id=?", (pid,)).fetchone()
    if row is None or pid == conv.id or _stored_descendant(db, pid, conv.id):
        conv.parent_conversation_id = None


def refuse_lossy_overwrite(convs, db, importer, *, merge=False,
                           force=False) -> None:
    """Raise ImportRefused when a lossy source would replace stored data.

    An importer module that sets ``REPLACES_EXISTING = False`` reads a lossy
    copy (the arkiv importer: text only, no tool calls, media or
    provenance); its ``LOSSY_COPY`` says what the copy lacks. Without
    --merge or --force it may add new conversations but never replace
    stored ones, so the whole import is refused before anything is written.
    """
    if importer is None or getattr(importer, "REPLACES_EXISTING", True):
        return
    if merge or force:
        return
    existing = db.existing_conversation_ids([c.id for c in convs])
    if not existing:
        return
    name = getattr(importer, "__name__", "this").rsplit(".", 1)[-1]
    lost = getattr(importer, "LOSSY_COPY", None)
    raise ImportRefused(
        f"{len(existing)} of {len(convs)} conversation(s) in this {name} "
        f"import already exist in {db.db_path}. The {name} format is a lossy "
        f"copy{f' ({lost})' if lost else ''}, so importing it would replace "
        f"the stored conversations with less. Use --merge to add only new "
        f"conversations, messages, tags and notes, or --force to replace "
        f"them anyway."
    )


def _source_unchanged(conv, prov, db) -> bool:
    """True when the importer read the same bytes it read last time.

    Checked before :func:`keep_missing_messages`, which loads the whole
    stored conversation: an unchanged accumulating source (``codex_full``,
    ``claude_code_full``, ``agy``) used to reload every stored conversation
    on every run (llm-A-P2). Needs both an importer revision and a source
    hash; importers without a hash keep the timestamp and count check.
    """
    if not prov or not prov.get("source_hash") or not prov.get("importer_version"):
        return False
    return db.source_unchanged(
        conv.id, prov.get("source_type", "unknown"),
        prov["importer_version"], prov["source_hash"],
    )


class _Saver:
    """Saves one conversation at a time under one set of import options."""

    def __init__(self, db, *, source_dir: Path, asset_dir: Optional[Path],
                 force: bool, merge: bool, copy_assets: bool) -> None:
        self.db = db
        self.source_dir = source_dir
        self.asset_dir = asset_dir
        self.force = force
        self.merge = merge
        self.copy_assets = copy_assets
        self.imported = 0
        self.unchanged = 0
        self.not_parsed = 0  # unchanged items skipped before parsing
        self.deleted = 0  # skipped: hard-deleted by the user (tombstoned)
        self.streaming = False  # set by import_items

    def tombstoned(self, conv_id: str) -> bool:
        """True when *conv_id* was hard-deleted and must stay deleted.

        A deleted conversation is not brought back by a re-import (C21);
        ``--force`` brings it back and forgets the tombstone.
        """
        if not self.db.is_tombstoned(conv_id):
            return False
        if self.force:
            self.db.clear_tombstone(conv_id)
            return False
        self.deleted += 1
        return True

    @property
    def seen(self) -> int:
        return self.imported + self.unchanged

    def _assets(self, conv, prov) -> None:
        from llm_memex.assets import copy_assets, resolve_source_assets

        if not self.copy_assets or (prov and not prov.get("copy_assets", True)):
            return
        if self.merge and not prov:
            return  # the arkiv round trip carries no media to resolve
        resolve_source_assets(
            conv, self.source_dir, prov.get("source_type", "") if prov else "",
        )
        copy_assets(conv, self.asset_dir)

    def _provenance(self, conv_id, prov, fingerprint) -> None:
        self.db.save_provenance(
            conv_id,
            source_type=prov.get("source_type", "unknown"),
            source_file=prov.get("source_file"),
            source_id=prov.get("source_id"),
            source_hash=prov.get("source_hash"),
            importer_version=prov.get("importer_version"),
            source_format=prov.get("source_format"),
            source_fingerprint=fingerprint,
        )

    def _unchanged(self, conv, prov, fingerprint, pending_notes) -> str:
        self.unchanged += 1
        with self.db.transaction():
            if fingerprint is not None and prov:
                # Parsed, yet unchanged (a touched file, or the first run
                # that computes fingerprints): remember the fingerprint so
                # the next run skips this source before parsing it.
                self.db.set_source_fingerprint(
                    conv.id, prov.get("source_type", "unknown"), fingerprint,
                )
            if pending_notes:
                merge_arkiv_notes(self.db, pending_notes)
        return "unchanged"

    def save(self, conv, *, fingerprint: Optional[str] = None) -> str:
        """Save *conv*; returns ``"imported"`` or ``"unchanged"``."""
        db = self.db
        # Before any save: arkiv notes must never be serialized into the
        # stored metadata JSON (llm-A-M1, llm-B-M1).
        pending_notes = take_arkiv_notes(conv)
        if not self.streaming and self.tombstoned(conv.id):
            return "deleted"
        # Pop _provenance BEFORE any save so it is never serialized into the
        # metadata JSON; it is written to the provenance table instead.
        prov = conv.metadata.pop("_provenance", None)
        if self.merge:
            # Merge mode: preserve existing state, add only new messages and
            # tags. Platform importers (claude_code_full/openai/anthropic)
            # set _provenance and may carry media; the documented arkiv
            # round trip sets neither, so the asset pipeline and provenance
            # write only run when provenance is present.
            self._assets(conv, prov)
            if self.streaming:
                drop_dangling_parent(conv, db)
            if conv.parent_conversation_id is None:
                link_existing_parent(conv, db)
            with db.transaction():
                # Only the round trip (no provenance) adds a person's
                # messages; a platform's --merge adds the source's.
                stats = db.merge_conversation(conv, mark_authored=not prov)
                if prov and stats["created_conversation"]:
                    self._provenance(conv.id, prov, fingerprint)
                if pending_notes:
                    merge_arkiv_notes(db, pending_notes)
            if stats["created_conversation"] or stats["added_messages"] or stats["added_tags"]:
                self.imported += 1
                return "imported"
            self.unchanged += 1
            return "unchanged"

        # Skip-if-unchanged checks (bypass with force). With provenance, a
        # row read by an older importer revision or a different source_hash
        # counts as changed.
        if not self.force and _source_unchanged(conv, prov, db):
            return self._unchanged(conv, prov, fingerprint, pending_notes)
        preserved_superset = False
        if prov and prov.get("keep_missing_messages"):
            preserved_superset = keep_missing_messages(conv, db)
        prov_check = (
            {"source_type": prov.get("source_type", "unknown"),
             "importer_version": prov.get("importer_version"),
             "source_hash": prov.get("source_hash")}
            if prov else {}
        )
        if not self.force and (
            db.conversation_unchanged(
                conv.id, conv.updated_at, conv.message_count, **prov_check
            )
            or (
                preserved_superset
                and db.conversation_unchanged(
                    conv.id, conv.updated_at, conv.message_count,
                    source_type=prov_check.get("source_type"),
                    importer_version=prov_check.get("importer_version"),
                )
            )
        ):
            return self._unchanged(conv, prov, fingerprint, pending_notes)

        if prov and prov.get("unreadable_parts"):
            keep_parts_of_gone_sources(conv, db, prov["unreadable_parts"])
        self._assets(conv, prov)
        if self.streaming:
            # One conversation at a time: the importer could not link this
            # child against its batch, so check the stored parent instead.
            drop_dangling_parent(conv, db)
        if conv.parent_conversation_id is None:
            link_existing_parent(conv, db)
        # One transaction: the conversation, its provenance and its notes
        # land together or not at all (llm-A-B9). save_conversation leaves
        # enrichments alone and removes only this source's provenance row.
        with db.transaction():
            db.save_conversation(
                conv, source_type=prov.get("source_type", "unknown") if prov else None,
            )
            if prov:
                self._provenance(conv.id, prov, fingerprint)
            if pending_notes:
                merge_arkiv_notes(db, pending_notes)
        self.imported += 1
        return "imported"

    def report_deleted(self) -> None:
        if self.deleted:
            print(f"{self.deleted} conversation(s) skipped: deleted from this "
                  f"database before (use --force to bring them back)",
                  file=sys.stderr)

    def progress(self, total: Optional[int] = None) -> None:
        """Progress to stderr, every 50 conversations."""
        if self.seen % 50:
            return
        of = f"/{total}" if total else ""
        print(f"\rImporting: {self.seen}{of} conversations "
              f"({self.imported} imported, {self.unchanged} unchanged)...",
              end="", file=sys.stderr, flush=True)

    def clear_progress(self) -> None:
        if self.seen >= 50:
            print("\r" + " " * 79 + "\r", end="", file=sys.stderr, flush=True)


def save_conversations(convs, db, *, source_dir: Path,
                       asset_dir: Optional[Path], force: bool = False,
                       merge: bool = False, copy_assets: bool = True,
                       importer=None) -> Tuple[int, int]:
    """Save imported conversations to *db*. Returns (imported, unchanged).

    *source_dir* is the base for asset resolution; *asset_dir* is where
    media is copied (``<database dir>/assets``). *importer* is the importer
    module that produced *convs*, when known (see
    :func:`refuse_lossy_overwrite`).

    Behavior modes:
      - default:  upsert each changed conversation (``save_conversation``:
                  the row is updated in place, messages, FTS rows and
                  provenance are rewritten from the source; notes, tags,
                  user flags and enrichments survive). A conversation whose
                  importer revision and source hash match the stored
                  provenance, or whose timestamps, message count, revision
                  and hash all match, is skipped as unchanged.
                  An importer with ``REPLACES_EXISTING = False`` (arkiv) is
                  refused when any of its conversations already exist.
      - force:    bypass the unchanged checks and the arkiv refusal.
      - merge:    for each conversation, keep existing DB state and only
                  INSERT OR IGNORE new messages + tags. Preserves
                  enrichments and provenance. This is the round-trip mode
                  for merging SPA-added annotations back into the primary DB.
    In every mode, notes carried by an arkiv bundle are taken off the
    conversation before it is saved and written to ``notes`` after.
    """
    convs = list(convs)
    refuse_lossy_overwrite(convs, db, importer, merge=merge, force=force)
    saver = _Saver(db, source_dir=source_dir, asset_dir=asset_dir, force=force,
                   merge=merge, copy_assets=copy_assets)
    show = len(convs) > 10
    with db.import_session():
        for conv in convs:
            saver.save(conv)
            if show:
                saver.progress(len(convs))
    if show:
        saver.clear_progress()
    saver.report_deleted()
    return (saver.imported, saver.unchanged)


class SourceError(Exception):
    """An importer failed while enumerating its source (not while saving)."""


def _enumerate(items: Iterable[Item]) -> Iterator[Item]:
    """*items*, with any error the importer raises wrapped in SourceError."""
    it = iter(items)
    while True:
        try:
            item = next(it)
        except StopIteration:
            return
        except Exception as e:
            raise SourceError(str(e)) from e
        yield item


def import_items(items: Iterable[Item], db, *, importer_version: Optional[str],
                 source_dir: Path, asset_dir: Optional[Path],
                 force: bool = False, merge: bool = False,
                 copy_assets: bool = True) -> Tuple[int, int, int]:
    """Import an importer's ``iter_items`` stream, one conversation at a time.

    An item whose stat fingerprint and importer revision match the stored
    provenance is counted unchanged without calling ``item.load()``, so its
    source is never read (llm-A-P1). Every other item is loaded, saved with
    the same rules as :func:`save_conversations`, and dropped before the
    next one is read (llm-A-B2). Merge mode loads every item.

    Returns (imported, unchanged, not_parsed); *not_parsed* counts the
    unchanged items skipped before parsing. Raises :class:`SourceError` when
    the importer fails while enumerating.
    """
    saver = _Saver(db, source_dir=source_dir, asset_dir=asset_dir, force=force,
                   merge=merge, copy_assets=copy_assets)
    saver.streaming = True
    with db.import_session():
        for item in _enumerate(items):
            if saver.tombstoned(item.id):
                pass
            elif (not force and not merge and item.fingerprint is not None
                    and item.source_type is not None
                    and db.fingerprint_unchanged(item.id, item.source_type,
                                                 importer_version, item.fingerprint)):
                saver.unchanged += 1
                saver.not_parsed += 1
            else:
                conv = item.load()
                if conv is not None:
                    prov = conv.metadata.get("_provenance")
                    if isinstance(prov, dict):
                        prov.setdefault("importer_version", importer_version)
                    saver.save(conv, fingerprint=item.fingerprint)
                    del conv
            saver.progress()
    saver.clear_progress()
    saver.report_deleted()
    return (saver.imported, saver.unchanged, saver.not_parsed)
