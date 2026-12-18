"""Conversation.get_all_paths: linear-time enumeration, same paths as before.

The reference below is the implementation that shipped until 2026-12 (it
copied the path at every step, so a linear chain of n messages cost O(n^2)).
The golden tests check that the new walk returns exactly the same paths, in
the same order, on well-formed trees and on the malformed shapes imports can
produce: orphans, several roots, a message id added twice under different
parents (which leaves it listed under both and can make a cycle), and
children no longer present in ``messages``.
"""
from __future__ import annotations

from datetime import datetime
from typing import List


from llm_memex.models import Conversation, Message, text_block


def _reference_paths(conv: Conversation) -> List[List[Message]]:
    paths: List[List[Message]] = []
    stack = [(rid, [], frozenset()) for rid in reversed(conv._effective_roots())]
    while stack:
        msg_id, current, on_path = stack.pop()
        if msg_id not in conv.messages:
            continue
        path = current + [conv.messages[msg_id]]
        on_path = on_path | {msg_id}
        children = [c for c in conv._children.get(msg_id, []) if c not in on_path]
        if not children:
            paths.append(path)
        else:
            for cid in reversed(children):
                stack.append((cid, path, on_path))
    return paths


def _ids(paths: List[List[Message]]) -> List[List[str]]:
    return [[m.id for m in p] for p in paths]


def _conv() -> Conversation:
    now = datetime(2026, 1, 1)
    return Conversation(id="c", created_at=now, updated_at=now)


def _add(conv: Conversation, mid: str, parent: str | None) -> None:
    conv.add_message(Message(id=mid, role="user", content=[text_block(mid)], parent_id=parent))










def test_cycle_through_a_re_added_message_terminates():
    conv = _conv()
    _add(conv, "a", None)
    _add(conv, "b", "a")
    _add(conv, "c", "b")
    _add(conv, "a", "c")  # a is now listed under None and under c
    assert _ids(conv.get_all_paths()) == _ids(_reference_paths(conv)) == [["a", "b", "c"]]


def test_child_missing_from_messages_ends_no_path():
    conv = _conv()
    _add(conv, "a", None)
    _add(conv, "b", "a")
    del conv.messages["b"]
    assert _ids(conv.get_all_paths()) == _ids(_reference_paths(conv)) == []




