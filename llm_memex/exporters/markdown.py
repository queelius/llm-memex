"""Export conversations as Markdown."""
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from llm_memex.exporters._snapshot import SensitiveTally
from llm_memex.models import Conversation, Message

_FORK_TEXT_MAX = 60

# The CLI hands this exporter its database instead of a list, and it reads
# one conversation at a time, so the archive is never held in memory.
READS_DATABASE = True


def fresh_branches(conv: Conversation) -> Iterator[Tuple[int, Optional[Message], List[Message]]]:
    """Each path of *conv* as ``(path index, fork parent, fresh messages)``.

    The first path comes whole (fork parent None). A later path keeps only
    the messages no earlier path showed, with the message it forks from, so
    a conversation with many branches does not repeat its shared start once
    per branch. Paths with nothing new are skipped.
    """
    emitted: set = set()
    for index, path in enumerate(conv.get_all_paths()):
        fresh = [m for m in path if m.id not in emitted]
        if not fresh:
            continue
        emitted.update(m.id for m in fresh)
        parent = conv.messages.get(fresh[0].parent_id) if index and fresh[0].parent_id else None
        yield index, parent, fresh


def fork_line(parent: Optional[Message]) -> str:
    """One line naming the message a branch continues from."""
    if parent is None:
        return "*Starts separately from the first path*"
    text = " ".join(parent.get_text().split())
    shown = text[:_FORK_TEXT_MAX] + ("..." if len(text) > _FORK_TEXT_MAX else "")
    return f"*Continues after {parent.role} message {parent.id}: {shown}*"


def export(conversations: Iterable[Conversation], path: str, **kwargs) -> int:
    """Export conversations to a Markdown file; return how many.

    Each conversation becomes a top-level heading with messages listed below.
    A branching conversation shows its first path whole; each later branch
    follows a horizontal rule, under "## Branch N" with the message it forks
    from, and shows only the messages no earlier branch showed. Written one
    conversation at a time.

    With no *conversations* but a ``db`` and ``db_path`` (how the CLI calls
    a ``READS_DATABASE`` exporter), the conversations are read from the
    database one at a time, archived ones only with ``include_archived``.

    Parameters
    ----------
    include_notes : bool
        Include notes as blockquotes (default True).
    include_archived : bool
        Include archived conversations (database mode) and archived notes
        (default False).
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
            lines = _conversation_lines(conv, db, include_notes, include_archived)
            # Every line is joined to the next by one more newline, across
            # conversations too.
            f.write(("\n" if count else "") + "\n".join(lines))
            count += 1
    tally.report("markdown")
    return count


def _conversation_lines(conv: Conversation, db: Any, include_notes: bool,
                        include_archived: bool) -> List[str]:
    """The Markdown lines of one conversation (each ends with a newline)."""
    lines: List[str] = [f"# {conv.title or conv.id}\n"]
    if conv.source:
        lines.append(f"*Source: {conv.source}*\n")

    # Conversation-level notes
    conv_notes: List[Dict] = []
    msg_notes: Dict[str, List[Dict]] = {}
    if include_notes and db:
        all_notes = db.get_notes(conversation_id=conv.id,
                                 include_archived=include_archived)
        for note in all_notes:
            if note["target_kind"] == "conversation":
                conv_notes.append(note)
            elif note["target_kind"] == "message" and note["message_id"]:
                msg_notes.setdefault(note["message_id"], []).append(note)

    for note in conv_notes:
        lines.append(f"> **Note:** {note['text']}\n")

    for branch, (_index, parent, fresh) in enumerate(fresh_branches(conv), start=1):
        if branch > 1:
            lines.append(f"## Branch {branch}\n")
            lines.append(fork_line(parent) + "\n")
        for msg in fresh:
            text = msg.get_content_md()
            lines.append(f"**{msg.role}**: {text}\n")
            for note in msg_notes.get(msg.id, []):
                lines.append(f"> **Note:** {note['text']}\n")
        lines.append("---\n")
    return lines
