"""Export conversations as JSON."""
import json
from typing import Any, Dict, Iterable, List

from llm_memex.exporters._snapshot import SensitiveTally
from llm_memex.models import Conversation

# The CLI hands this exporter its database instead of a list, and it reads
# one conversation at a time, so the archive is never held in memory.
READS_DATABASE = True


def export(conversations: Iterable[Conversation], path: str, **kwargs) -> int:
    """Export conversations to a JSON file; return how many.

    Output is a JSON array of conversation objects, each containing
    full message data including content blocks. It is written one
    conversation at a time; the bytes are those of ``json.dump(array, f,
    indent=2)``.

    With no *conversations* but a ``db`` and ``db_path`` (how the CLI calls
    a ``READS_DATABASE`` exporter), the conversations are read from the
    database one at a time, archived ones only with ``include_archived``.

    Parameters
    ----------
    include_notes : bool
        Include notes arrays on conversations and messages (default True).
    include_archived : bool
        Include archived conversations (database mode) and archived notes,
        marked with ``archived_at`` (default False).
    db : Database | None
        Database instance for reading conversations and notes.
    """
    include_notes = kwargs.get("include_notes", True)
    # Archived notes stay out unless asked for, like archived conversations.
    include_archived = kwargs.get("include_archived", False)
    db = kwargs.get("db")
    if not conversations and db is not None and kwargs.get("db_path") is not None:
        from llm_memex.exporters.arkiv_export import iter_conversations
        conversations = iter_conversations(db, include_archived=include_archived)
    tally = SensitiveTally()
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for conv in tally.watch(conversations):
            item = _conversation_dict(conv, db, include_notes, include_archived)
            text = json.dumps(item, indent=2)
            # An array element sits one level deeper: indent every line.
            f.write(("[\n" if count == 0 else ",\n") + "  " + text.replace("\n", "\n  "))
            count += 1
        f.write("\n]" if count else "[]")
    tally.report("json")
    return count


def _conversation_dict(conv: Conversation, db: Any, include_notes: bool,
                       include_archived: bool) -> Dict[str, Any]:
    """One conversation as an element of the exported array."""
    conv_notes: List[Dict[str, Any]] = []
    msg_notes: Dict[str, List[Dict[str, Any]]] = {}

    if include_notes and db:
        all_notes = db.get_notes(conversation_id=conv.id,
                                 include_archived=include_archived)
        for note in all_notes:
            entry = {
                "id": note["id"],
                "text": note["text"],
                "created_at": str(note["created_at"]),
            }
            if note.get("archived_at"):
                entry["archived_at"] = str(note["archived_at"])
            if note["target_kind"] == "conversation":
                conv_notes.append(entry)
            elif note["target_kind"] == "message" and note["message_id"]:
                msg_notes.setdefault(note["message_id"], []).append(entry)

    messages = []
    for m in conv.messages.values():
        msg_dict: Dict[str, Any] = {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "parent_id": m.parent_id,
            "model": m.model,
        }
        if include_notes and db:
            msg_dict["notes"] = msg_notes.get(m.id, [])
        messages.append(msg_dict)

    conv_dict: Dict[str, Any] = {
        "id": conv.id,
        "title": conv.title,
        "source": conv.source,
        "model": conv.model,
        "tags": conv.tags,
        "created_at": str(conv.created_at),
        "updated_at": str(conv.updated_at),
        "messages": messages,
    }
    if include_notes and db:
        conv_dict["notes"] = conv_notes
    return conv_dict
