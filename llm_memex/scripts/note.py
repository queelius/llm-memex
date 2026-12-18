"""Add, list, search, archive, restore and delete marginalia notes.

Notes and conversations are shown with their full ids, which is what
``--conv``, ``archive``, ``restore`` and ``delete`` take. A missing argument
exits with status 2; a conversation, message or note that does not exist
exits with status 1.

``archive`` is the reversible soft delete (``restore`` undoes it); MCP
clients do the same with ``archive_record``. ``delete`` is the hard delete:
it removes the note for good and records a tombstone
(``llm-memex://marginalia/<id>``) so a federation index can drop it too. A
note with replies is deleted only with ``--force``, which deletes the replies
as well.
"""
from __future__ import annotations

import sqlite3
import sys

USAGE_ERROR = 2
NOT_FOUND = 1


def _fail(message: str, status: int) -> None:
    """Report *message* on stderr and exit with *status*."""
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(status)


def _exists(db, sql: str, params: tuple) -> bool:
    return bool(db.execute_sql(sql, params))


def register_args(parser):
    """Add note-specific CLI arguments via subparsers for each action."""
    subs = parser.add_subparsers(dest="action")

    add_p = subs.add_parser("add", help="Add a note to a conversation or message")
    add_p.add_argument("--conv", help="Conversation ID (required)")
    add_p.add_argument("--msg", help="Message ID (for message-level notes)")
    add_p.add_argument("rest", nargs="*", help="Note text (positional words joined)")

    list_p = subs.add_parser("list", help="List notes for a conversation")
    list_p.add_argument("--conv", help="Conversation ID (required)")
    list_p.add_argument("--msg", help="Filter by message ID")

    search_p = subs.add_parser("search", help="Full-text search across notes")
    search_p.add_argument("rest", nargs="*", help="Search query (positional words joined)")
    search_p.add_argument("--limit", type=int, default=50,
                          help="Max results (default: 50)")

    archive_p = subs.add_parser("archive", help="Archive a note (reversible)")
    archive_p.add_argument("rest", nargs="*", help="Note ID")

    restore_p = subs.add_parser("restore", help="Restore an archived note")
    restore_p.add_argument("rest", nargs="*", help="Note ID")

    delete_p = subs.add_parser("delete", help="Delete a note for good")
    delete_p.add_argument("rest", nargs="*", help="Note ID")
    delete_p.add_argument("--force", action="store_true",
                          help="Also delete the note's replies")


def run(db, args, apply=False):
    """Execute the requested note action."""
    action = args.action

    if action == "add":
        return _add(db, args, apply)
    elif action == "list":
        return _list(db, args)
    elif action == "search":
        return _search(db, args)
    elif action in ("archive", "restore"):
        return _archive(db, args, apply, archived=action == "archive")
    elif action == "delete":
        return _delete(db, args, apply)
    _fail("specify an action: add, list, search, archive, restore, or delete.",
          USAGE_ERROR)


def _check_target(db, conv_id, msg_id) -> None:
    """Exit unless the conversation (and message, when given) exists."""
    if not _exists(db, "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)):
        _fail(f"conversation {conv_id} not found.", NOT_FOUND)
    if msg_id is not None and not _exists(
        db, "SELECT 1 FROM messages WHERE conversation_id = ? AND id = ?",
        (conv_id, msg_id),
    ):
        _fail(f"message {msg_id} not found in conversation {conv_id}.", NOT_FOUND)


def _add(db, args, apply):
    if not args.conv:
        _fail("--conv is required for add.", USAGE_ERROR)

    text = " ".join(args.rest) if args.rest else ""
    if not text:
        _fail("note text is required.", USAGE_ERROR)

    _check_target(db, args.conv, args.msg)

    if not apply:
        target = f"msg {args.msg}" if args.msg else "conversation"
        print(f"[DRY] Would add note to conv {args.conv} ({target}):")
        print(f"  {text!r}")
        print("\nRe-run with --apply to write.")
        return {"action": "add", "applied": False}

    try:
        note_id = db.add_note(
            conversation_id=args.conv,
            message_id=args.msg,
            text=text,
        )
    except (ValueError, sqlite3.IntegrityError) as e:
        _fail(f"could not add the note: {e}", NOT_FOUND)
    target = "message" if args.msg else "conversation"
    print(f"Added {target} note {note_id} to conv {args.conv}")
    return {"action": "add", "applied": True, "note_id": note_id}


def _list(db, args):
    if not args.conv:
        _fail("--conv is required for list.", USAGE_ERROR)

    notes = db.get_notes(conversation_id=args.conv, message_id=args.msg)
    if not notes:
        # A missing target is an error, not an empty list. Checked only when
        # nothing matched, so notes on a message a re-import dropped stay
        # listable by --msg.
        _check_target(db, args.conv, args.msg)
        print("No notes found.")
        return {"action": "list", "count": 0}

    from llm_memex import marginalia

    archived = set()
    if marginalia.has_archived_column(db):
        archived = {r["id"] for r in db.execute_sql(
            "SELECT id FROM notes WHERE conversation_id = ? AND archived_at IS NOT NULL",
            (args.conv,))}
    for n in notes:
        target = f"msg {n['message_id']}" if n["target_kind"] == "message" else "conv"
        ts = n["created_at"]
        flag = " (archived)" if n["id"] in archived else ""
        print(f"  [{n['id']}] ({target}){flag} {ts}: {n['text']}")

    print(f"\n{len(notes)} note(s).")
    return {"action": "list", "count": len(notes)}


def _search(db, args):
    query = " ".join(args.rest) if args.rest else ""
    if not query:
        _fail("search query is required.", USAGE_ERROR)

    limit = getattr(args, "limit", 50)
    results = db.search_notes(query, limit=limit)
    if not results:
        print("No matching notes found.")
        return {"action": "search", "count": 0}

    for n in results:
        conv = n["conversation_id"] or "(conversation deleted)"
        target = f"msg {n['message_id']}" if n["target_kind"] == "message" else "conv"
        print(f"  [{n['id']}] conv {conv} ({target}): {n['text']}")

    print(f"\n{len(results)} result(s).")
    return {"action": "search", "count": len(results)}


def _note_arg(db, args, action):
    note_id = args.rest[0] if args.rest else None
    if not note_id:
        _fail(f"note id is required for {action}.", USAGE_ERROR)
    if not _exists(db, "SELECT 1 FROM notes WHERE id = ?", (note_id,)):
        _fail(f"note {note_id} not found (use the full id `note list` shows).",
              NOT_FOUND)
    return note_id


def _archive(db, args, apply, *, archived):
    from llm_memex import marginalia

    action = "archive" if archived else "restore"
    note_id = _note_arg(db, args, action)
    if not apply:
        print(f"[DRY] Would {action} note {note_id}.")
        print("\nRe-run with --apply to write.")
        return {"action": action, "applied": False}
    try:
        stamp = marginalia.set_archived(db, note_id, archived)
    except marginalia.MarginaliaError as e:
        _fail(str(e), NOT_FOUND)
    print(f"{'Archived' if archived else 'Restored'} note {note_id}.")
    return {"action": action, "applied": True, "archived_at": stamp}


def _descendants(db, note_id):
    """Reply ids under *note_id*, deepest first."""
    rows = db.execute_sql(
        "WITH RECURSIVE r(id, depth) AS ("
        " SELECT id, 1 FROM notes WHERE parent_note_id = ?"
        " UNION SELECT n.id, r.depth + 1 FROM notes n JOIN r ON n.parent_note_id = r.id"
        " WHERE r.depth < 1000)"
        " SELECT id, MAX(depth) AS depth FROM r GROUP BY id ORDER BY depth DESC, id",
        (note_id,),
    )
    return [r["id"] for r in rows]


def _delete(db, args, apply):
    from llm_memex import marginalia

    note_id = _note_arg(db, args, "delete")
    replies = _descendants(db, note_id)
    if replies and not getattr(args, "force", False):
        _fail(f"note {note_id} has {len(replies)} repl"
              f"{'y' if len(replies) == 1 else 'ies'}; deleting it deletes them "
              "too. Pass --force to do that, or `note archive` it instead.",
              USAGE_ERROR)

    if not apply:
        extra = f" and {len(replies)} repl{'y' if len(replies) == 1 else 'ies'}" if replies else ""
        print(f"[DRY] Would delete note {note_id}{extra}.")
        print("\nRe-run with --apply to write.")
        return {"action": "delete", "applied": False}

    # Replies first, one by one, so each leaves its full-text entry and a
    # tombstone (the database's own cascade would do neither).
    for reply in replies:
        db.delete_note(reply)
        marginalia.write_tombstone(db, marginalia.note_uri(reply), marginalia.KIND)
    db.delete_note(note_id)
    marginalia.write_tombstone(db, marginalia.note_uri(note_id), marginalia.KIND)
    print(f"Deleted note {note_id}" + (f" and {len(replies)} replies." if replies else "."))
    return {"action": "delete", "applied": True, "deleted": True,
            "replies_deleted": len(replies)}
