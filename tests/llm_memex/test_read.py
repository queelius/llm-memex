"""Read-side helpers behind the MCP tools (llm_memex.read, records, schema_info)."""
from datetime import datetime, timedelta


from llm_memex import read, records
from llm_memex.models import Conversation, Message, text_block


class TestDefaultPath:
    """Tree.default_path must equal Conversation.get_all_paths()[0], the path
    every exporter and the old get_conversation(path_index=0) use, without
    enumerating every path."""

    def _random_conv(self, rng, n):
        when = datetime(2026, 1, 1)
        conv = Conversation(id="g", created_at=when, updated_at=when)
        ids = []
        for i in range(n):
            mid = f"m{i}"
            r = rng.random()
            if not ids or r < 0.1:
                parent = None  # another root
            elif r < 0.18:
                parent = f"gone{i}"  # dangling parent: an orphan root
            else:
                parent = rng.choice(ids[-6:] if rng.random() < 0.7 else ids)
            # Ties and out-of-order timestamps on purpose.
            stamp = when + timedelta(seconds=rng.choice([0, 1, 1, 2, i, n - i]))
            conv.add_message(Message(id=mid, role="user", content=[text_block(mid)],
                                     parent_id=parent, created_at=stamp))
            ids.append(mid)
        return conv



    def test_cycle_below_a_root_terminates(self):
        tree = read.Tree([{"id": "r", "parent_id": None}, {"id": "a", "parent_id": "r"},
                          {"id": "b", "parent_id": "a"}, {"id": "a", "parent_id": "b"}])
        assert tree.default_path()[:2] == ["r", "a"]








class TestResolutionOrder:
    def test_full_copies_first(self):
        dbs = dict.fromkeys(["openai", "claude_code", "codex", "claude_code_full", "codex_full"])
        assert records.resolution_order(dbs) == [
            "openai", "claude_code_full", "codex_full", "claude_code", "codex"]





