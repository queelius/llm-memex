"""Export conversations as Markdown."""
from typing import Dict, Iterator, List, Optional, Tuple

from llm_memex.exporters._snapshot import report_sensitive_kept
from llm_memex.models import Conversation, Message

_FORK_TEXT_MAX = 60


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


def export(conversations: List[Conversation], path: str, **kwargs) -> None:
    """Export conversations to a Markdown file.

    Each conversation becomes a top-level heading with messages listed below.
    A branching conversation shows its first path whole; each later branch
    follows a horizontal rule, under "## Branch N" with the message it forks
    from, and shows only the messages no earlier branch showed.

    Parameters
    ----------
    include_notes : bool
        Include notes as blockquotes (default True).
    include_archived : bool
        Include archived notes too (default False).
    db : Database | None
        Database instance for querying notes.
    """
    include_notes = kwargs.get("include_notes", True)
    # Archived notes stay out unless asked for, like archived conversations.
    include_archived = kwargs.get("include_archived", False)
    conversations = list(conversations)
    report_sensitive_kept(conversations, "markdown")
    db = kwargs.get("db")

    lines: List[str] = []
    for conv in conversations:
        lines.append(f"# {conv.title or conv.id}\n")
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
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
