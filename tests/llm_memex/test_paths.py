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

import random
import time
from datetime import datetime
from typing import List

import pytest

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


def _random_conversation(rng: random.Random, n: int, *, malformed: bool) -> Conversation:
    conv = _conv()
    ids: List[str] = []
    for i in range(n):
        mid = f"m{i}"
        roll = rng.random()
        if not ids or roll < 0.05:
            parent = None  # another root
        elif malformed and roll < 0.12:
            parent = f"missing{i}"  # orphan: parent never added
        elif roll < 0.6:
            parent = ids[-1]  # extend the current branch
        else:
            parent = rng.choice(ids)  # branch somewhere earlier
        _add(conv, mid, parent)
        ids.append(mid)
    if malformed:
        # Re-add some ids under a different parent (possibly a descendant):
        # the old parent keeps listing them, which can make a cycle.
        for _ in range(max(1, n // 10)):
            mid = rng.choice(ids)
            _add(conv, mid, rng.choice(ids + [None]))
        # Drop a few messages while _children still lists them.
        for _ in range(max(1, n // 25)):
            conv.messages.pop(rng.choice(ids), None)
    return conv


@pytest.mark.parametrize("seed", range(40))
def test_golden_random_trees(seed):
    rng = random.Random(seed)
    conv = _random_conversation(rng, rng.randint(1, 120), malformed=False)
    assert _ids(conv.get_all_paths()) == _ids(_reference_paths(conv))


@pytest.mark.parametrize("seed", range(60))
def test_golden_malformed_trees(seed):
    rng = random.Random(1000 + seed)
    conv = _random_conversation(rng, rng.randint(1, 80), malformed=True)
    assert _ids(conv.get_all_paths()) == _ids(_reference_paths(conv))


def test_paths_are_independent_lists():
    conv = _conv()
    _add(conv, "a", None)
    _add(conv, "b", "a")
    _add(conv, "c", "a")
    paths = conv.get_all_paths()
    assert _ids(paths) == [["a", "b"], ["a", "c"]]
    paths[0].append("x")  # a caller mutating one path leaves the others alone
    assert _ids(paths[1:]) == [["a", "c"]]
    assert paths[0][0] is conv.messages["a"]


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


def test_empty_conversation():
    assert _conv().get_all_paths() == []


def test_long_chain_is_linear():
    """A 32,000-message chain against a 2,000-message one: 16x the messages
    may cost at most 100x the time (the old quadratic walk took ~250x:
    16,000 messages 4.6 s against 2,000 in 0.025 s). The floor keeps a fast
    machine's timer noise from failing it."""
    def chain(n: int) -> Conversation:
        conv = _conv()
        _add(conv, "m0", None)
        for i in range(1, n):
            _add(conv, f"m{i}", f"m{i - 1}")
        return conv

    small, big = chain(2_000), chain(32_000)

    def best(conv: Conversation) -> float:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            paths = conv.get_all_paths()
            times.append(time.perf_counter() - start)
        assert len(paths) == 1 and len(paths[0]) == len(conv.messages)
        return min(times)

    t_small, t_big = best(small), best(big)
    assert t_big < max(100 * t_small, 0.1), (t_small, t_big)
