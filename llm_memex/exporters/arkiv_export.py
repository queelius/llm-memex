"""Export conversations as an arkiv archive.

Writes the bundle as a directory, a ``.zip``, or a ``.tar.gz`` depending on
the file extension of ``path``. All three layouts contain the same files:

- ``conversations.jsonl``  -- one record per message (arkiv universal format)
- ``README.md``            -- YAML frontmatter (ECHO self-description)
- ``schema.yaml``          -- metadata key statistics

Compression choice prioritizes longevity: ``.zip`` and ``.tar.gz`` are both
ubiquitous (every OS and scripting language has supported them for 30+ years).
"""
import io
import json
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

from arkiv import bundle_format, pack_bundle, records_to_jsonl

from llm_memex import marginalia
from llm_memex.exporters._snapshot import SensitiveTally
from llm_memex.models import Conversation

MEMBER = "conversations.jsonl"
_MEMBERS = (MEMBER, "schema.yaml", "README.md")

# Called with the database (and no conversations) by the CLI, so it streams
# one conversation at a time instead of holding the archive in memory.
READS_DATABASE = True


def export(conversations: List[Conversation], path: str, **kwargs) -> int:
    """Export conversations to an arkiv archive; return how many.

    Output format is inferred from *path*'s extension:

    - ``path.zip``           -> single zip file
    - ``path.tar.gz``/`.tgz` -> single gzip-compressed tarball
    - any other path         -> directory containing the three files

    With no *conversations* but a ``db`` and ``db_path`` (how the CLI calls
    a ``READS_DATABASE`` exporter), the conversations are read from the
    database one at a time, archived ones only with ``include_archived``.
    Records are streamed to disk either way; a zip or tarball is packed from
    a temporary directory (in ``$TMPDIR``) at the end. The bytes are the same
    as building every record in memory first.

    Parameters
    ----------
    include_notes : bool
        Include notes (message notes inline, conversation notes on a carrier
        record) with every field they have (default True).
    include_archived : bool
        Include archived conversations (database mode) and archived notes,
        which carry their ``archived_at`` (default False).
    db : Database | None
        Database instance for reading conversations and notes.
    """
    include_notes = kwargs.get("include_notes", True)
    include_archived = kwargs.get("include_archived", False)
    db = kwargs.get("db")
    if not conversations and db is not None and kwargs.get("db_path") is not None:
        conversations = iter_conversations(db, include_archived=include_archived)
    tally = SensitiveTally()
    stream = tally.watch(conversations)
    options = dict(include_notes=include_notes, db=db,
                   include_archived_notes=include_archived)
    fmt = bundle_format(path)
    if fmt == "dir":
        count = write_directory(stream, Path(path), **options)
    elif fmt in ("zip", "tar.gz"):
        with tempfile.TemporaryDirectory(prefix="llm-memex-arkiv-") as tmp:
            count = write_directory(stream, Path(tmp), **options)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            pack_bundle(tmp, path)
    else:
        raise ValueError(f"cannot write an arkiv bundle as {fmt!r}: {path}")
    tally.report("arkiv")
    return count


def iter_conversations(db: Any, *, include_archived: bool) -> Iterator[Conversation]:
    """Every conversation, loaded one at a time, in the CLI's export order."""
    archived = None if include_archived else False
    ids: List[str] = []
    cursor = None
    while True:
        result = db.query_conversations(limit=100, cursor=cursor, archived=archived)
        ids.extend(item["id"] for item in result["items"])
        if not result["has_more"]:
            break
        cursor = result["next_cursor"]
    for cid in ids:
        conv = db.load_conversation(cid)
        if conv is not None:  # deleted since the listing
            yield conv


def write_directory(
    conversations: Iterable[Conversation],
    out_dir: Path,
    *,
    include_notes: bool = True,
    db: Any = None,
    include_archived_notes: bool = True,
) -> int:
    """Stream *conversations* into an arkiv directory bundle; return their count.

    Output is byte-identical to :func:`export` for the same conversations, but
    only one conversation's records are in memory at a time: each is serialized
    and appended to ``conversations.jsonl`` before the next is requested from
    the iterable. ``schema.yaml`` statistics are accumulated from the same
    stream, so the records are never held together. *out_dir* (and parents) is
    created if missing.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _MEMBERS:
        if (out_dir / name).is_symlink():  # never write through a link
            raise ValueError(f"{out_dir / name} is a symbolic link; refusing to write")
    num_conversations = 0
    record_count = 0

    with open(out_dir / MEMBER, "wb") as fh:

        def written_records() -> Iterator[Dict[str, Any]]:
            nonlocal num_conversations, record_count
            for conv in conversations:
                num_conversations += 1
                chunk = list(_conversation_records(
                    conv, include_notes=include_notes, db=db,
                    include_archived_notes=include_archived_notes,
                ))
                # records_to_jsonl concatenates per-record lines, so chunks
                # concatenate to exactly what one call over all records yields.
                fh.write(records_to_jsonl(chunk))
                fh.flush()  # on disk before the next conversation is pulled
                record_count += len(chunk)
                yield from chunk

        schema = _compute_schema(written_records())

    (out_dir / "schema.yaml").write_bytes(
        _schema_yaml_bytes(schema, record_count=record_count)
    )
    (out_dir / "README.md").write_bytes(
        _readme_bytes(num_conversations=num_conversations)
    )
    return num_conversations


def _build_records(
    conversations: List[Conversation],
    *,
    include_notes: bool = True,
    db: Any = None,
    include_archived_notes: bool = True,
) -> List[Dict[str, Any]]:
    """Convert conversations to arkiv records (one per message)."""
    records: List[Dict[str, Any]] = []
    for conv in conversations:
        records.extend(_conversation_records(
            conv, include_notes=include_notes, db=db,
            include_archived_notes=include_archived_notes,
        ))
    return records


def _conversation_records(
    conv: Conversation,
    *,
    include_notes: bool = True,
    db: Any = None,
    include_archived_notes: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Yield the arkiv records of one conversation (one per message, plus a
    carrier record when it has conversation-level notes)."""
    # Notes of this conversation, each with every field it has (see
    # marginalia.export_payload), so an edit or a delete survives the trip.
    msg_notes: Dict[str, List[Dict[str, Any]]] = {}
    conv_notes: List[Dict[str, Any]] = []
    if include_notes and db:
        for note in marginalia.rows_for_export(
            db, conv.id, include_archived=include_archived_notes
        ):
            if note.get("target_kind") == "message":
                if note.get("message_id"):
                    msg_notes.setdefault(note["message_id"], []).append(
                        marginalia.export_payload(note))
            elif note.get("id") and note.get("text"):
                conv_notes.append(marginalia.export_payload(note))

    conv_tags = conv.tags
    for msg in conv.messages.values():
        text = msg.get_text()
        if not text:
            continue

        timestamp = (
            msg.created_at.isoformat()
            if msg.created_at
            else conv.created_at.isoformat()
        )

        metadata: Dict[str, Any] = {"conversation_id": conv.id, "role": msg.role}
        if conv.title:
            metadata["conversation_title"] = conv.title
        if conv.source:
            metadata["source"] = conv.source
        if msg.model:
            metadata["model"] = msg.model
        elif conv.model:
            metadata["model"] = conv.model
        metadata["message_id"] = msg.id
        if conv_tags:
            metadata["tags"] = conv_tags

        # Attach message-level notes
        notes_for_msg = msg_notes.get(msg.id, [])
        if notes_for_msg:
            metadata["notes"] = notes_for_msg

        yield {
            "mimetype": "text/plain",
            "content": text,
            "timestamp": timestamp,
            "metadata": metadata,
        }

    # Conversation-level notes (the default annotation path in a
    # published SPA, where chat is off) have no message_id, so they were
    # never emitted by the per-message loop and silently lost on the
    # round-trip. Emit one carrier record per conversation that has them.
    if conv_notes:
        carrier_meta: Dict[str, Any] = {
            "conversation_id": conv.id,
            "target_kind": "conversation",
            "conversation_notes": conv_notes,
        }
        if conv.title:
            carrier_meta["conversation_title"] = conv.title
        yield {
            "mimetype": "text/plain",
            "content": conv.title or conv.id,
            "timestamp": conv.created_at.isoformat(),
            "metadata": carrier_meta,
        }


def _compute_schema(
    records: Iterable[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compute metadata key statistics from emitted records.

    For each metadata key, track: type, count, and either enumerated values
    (if ≤20 unique) or a single example (if >20).
    """
    key_stats: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        meta = rec.get("metadata", {})
        for key, value in meta.items():
            if key not in key_stats:
                # ``first_example`` captures the first real (raw, JSON-
                # serializable) value seen for this key, in record order. When
                # a key crosses the >20-unique cap we emit this deterministic
                # value rather than pulling an arbitrary element out of a set
                # (set iteration order depends on PYTHONHASHSEED, which would
                # break byte-stability of schema.yaml, and ``str()`` of a
                # hashed list/dict yields tuple-repr / sorted-JSON garbage).
                key_stats[key] = {
                    "type": _json_type(value),
                    "count": 0,
                    "values": set(),
                    "first_example": value,
                }
            key_stats[key]["count"] += 1
            # Track unique values (cap collection at 21 to know if >20)
            vals = key_stats[key]["values"]
            if isinstance(vals, set) and len(vals) <= 20:
                vals.add(_hashable(value))

    # Convert sets to lists or pick an example
    result = {}
    for key, stats in key_stats.items():
        entry: Dict[str, Any] = {"type": stats["type"], "count": stats["count"]}
        vals = stats["values"]
        if isinstance(vals, set) and len(vals) <= 20:
            entry["values"] = sorted(str(v) for v in vals)
        else:
            # >20 unique values: emit the deterministic first real value
            # (faithful and JSON-serializable), not an arbitrary set element.
            entry["example"] = stats["first_example"]
        result[key] = entry
    return result


def _json_type(value: Any) -> str:
    """Return the JSON type name for a Python value."""
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _hashable(value: Any) -> Any:
    """Make a value hashable for set storage.

    Recurses into lists so a list of dicts becomes a tuple of JSON strings
    (each dict JSON-serialized) rather than a tuple of unhashable dicts.
    """
    if isinstance(value, list):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def _schema_yaml_bytes(
    schema: Dict[str, Dict[str, Any]], record_count: int
) -> bytes:
    """Render schema.yaml as bytes."""
    import yaml

    # ``_compute_schema`` already returns per-key entries shaped exactly as
    # ``{type, count, values|example}`` (with ``values`` as a list), in the
    # insertion order this YAML needs, so it can be embedded directly.
    doc = {
        "conversations": {
            "record_count": record_count,
            "metadata_keys": schema,
        }
    }
    buf = io.StringIO()
    buf.write("# Auto-generated by llm-memex. Edit freely.\n")
    yaml.safe_dump(
        doc,
        buf,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )
    return buf.getvalue().encode("utf-8")


def _readme_bytes(num_conversations: int) -> bytes:
    """Render README.md as bytes."""
    # Look up via installed package metadata rather than `from llm_memex
    # import __version__` — the latter is ambiguous under pytest where
    # `tests/llm_memex/` shadows the real package on sys.path.
    try:
        from importlib.metadata import version as _pkg_version
        __version__ = _pkg_version("llm-memex")
    except Exception:
        __version__ = "unknown"

    today = date.today().isoformat()
    lines = [
        "---",
        "name: llm-memex conversations archive",
        f"description: \"{num_conversations} conversations exported from llm-memex\"",
        f"datetime: {today}",
        f"generator: llm-memex {__version__}",
        "contents:",
        "  - path: conversations.jsonl",
        "    description: Conversation messages in arkiv universal record format",
        "---",
        "",
        "# llm-memex Conversations Archive",
        "",
        f"This archive contains {num_conversations} conversation(s) exported from llm-memex",
        "in [arkiv](https://github.com/queelius/arkiv) universal record format.",
        "",
        "Each record in `conversations.jsonl` represents one message with metadata",
        "linking it back to its conversation, speaker role, and source platform.",
        "",
        "To import into arkiv:",
        "",
        "```bash",
        "arkiv import README.md --db archive.db",
        "```",
        "",
        "To merge it back into an llm-memex database (round-trip):",
        "",
        "```bash",
        "llm-memex import <this bundle> --format arkiv --merge",
        "```",
        "",
        "Always pass `--merge` when the database already holds these",
        "conversations. This bundle keeps only the text of each message, as a",
        "linear chain: no tool calls, thinking, media, branches, flags or",
        "provenance. `--merge` adds what is new (messages, tags, notes) and",
        "leaves everything the database already holds in place. Each note",
        "carries all its fields (kind, times, anchors, the note it replies to,",
        "and `archived_at` when it was deleted), so an edit or a deletion made",
        "where the bundle was annotated can be told apart from the original.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")
