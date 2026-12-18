"""The arkiv exporter reads the database itself, one conversation at a time
(READS_DATABASE), and writes the same bytes as the list API."""
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from llm_memex.db import Database
from llm_memex.exporters import arkiv_export
from llm_memex.models import Conversation, Message, text_block

T0 = datetime(2026, 3, 1, 9, 0, 0)


def _seed(path, n=5):
    with Database(str(path)) as db:
        for i in range(n):
            conv = Conversation(f"c{i}", T0 + timedelta(minutes=i), T0 + timedelta(minutes=i),
                                title=f"conversation {i}",
                                archived_at=T0 if i == 0 else None)
            conv.add_message(Message(id="m1", role="user", content=[text_block(f"hello {i}")],
                                     created_at=T0, sensitive=(i == 2)))
            conv.add_message(Message(id="m2", role="assistant", parent_id="m1",
                                     content=[text_block(f"reply {i}")], created_at=T0))
            conv.tags = ["t"]
            db.save_conversation(conv)
            db.add_note(conversation_id=conv.id, message_id="m2", text=f"note {i}")
    return Path(path)










def test_archived_conversations_need_include_archived(tmp_path):
    src = _seed(tmp_path / "db")
    with Database(str(src)) as db:
        assert arkiv_export.export([], str(tmp_path / "a"), db=db, db_path=db.db_path) == 4
        assert arkiv_export.export([], str(tmp_path / "b"), db=db, db_path=db.db_path,
                                   include_archived=True) == 5
    assert b'"c0"' not in (tmp_path / "a" / "conversations.jsonl").read_bytes()
    assert b'"c0"' in (tmp_path / "b" / "conversations.jsonl").read_bytes()






def test_a_symlinked_member_is_refused(tmp_path):
    src = _seed(tmp_path / "db")
    out = tmp_path / "out"
    out.mkdir()
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep me")
    os.symlink(target, out / "README.md")
    with Database(str(src)) as db, pytest.raises(ValueError, match="symbolic link"):
        arkiv_export.export([], str(out), db=db, db_path=db.db_path)
    assert target.read_text() == "keep me"


