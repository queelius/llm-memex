from llm_memex.models import text_block, media_block, tool_use_block, tool_result_block, thinking_block

class TestContentBlocks:
    def test_text_block(self):
        assert text_block("hello") == {"type": "text", "text": "hello"}

    def test_media_block_url(self):
        b = media_block("image/png", url="https://example.com/img.png")
        assert b == {"type": "media", "media_type": "image/png", "url": "https://example.com/img.png"}

    def test_media_block_data(self):
        b = media_block("image/jpeg", data="base64data==")
        assert b == {"type": "media", "media_type": "image/jpeg", "data": "base64data=="}

    def test_media_block_filename(self):
        assert media_block("application/pdf", url="x", filename="doc.pdf")["filename"] == "doc.pdf"

    def test_media_block_minimal(self):
        assert media_block("audio/mp3") == {"type": "media", "media_type": "audio/mp3"}

    def test_tool_use_block(self):
        b = tool_use_block("call_1", "search", {"query": "test"})
        assert b == {"type": "tool_use", "id": "call_1", "name": "search", "input": {"query": "test"}}

    def test_tool_result_block(self):
        assert tool_result_block("call_1", content="5 results") == {
            "type": "tool_result", "tool_use_id": "call_1", "content": "5 results"
        }

    def test_tool_result_error(self):
        assert tool_result_block("call_1", content="fail", is_error=True)["is_error"] is True

    def test_tool_result_minimal(self):
        assert tool_result_block("call_1") == {"type": "tool_result", "tool_use_id": "call_1"}

    def test_thinking_block(self):
        assert thinking_block("reasoning...") == {"type": "thinking", "text": "reasoning..."}

import pytest
from datetime import datetime
from llm_memex.models import Message, Conversation

class TestMessage:
    def test_create_simple(self):
        msg = Message(id="m1", role="user", content=[text_block("hello")])
        assert msg.id == "m1"
        assert msg.parent_id is None
        assert msg.sensitive is False
        assert msg.metadata == {}

    def test_get_text(self):
        msg = Message(id="m1", role="user", content=[text_block("a"), text_block("b")])
        assert msg.get_text() == "a\nb"

    def test_get_text_skips_non_text(self):
        msg = Message(id="m1", role="assistant", content=[
            text_block("before"), tool_use_block("c1", "search", {"q": "x"}), text_block("after"),
        ])
        assert msg.get_text() == "before\nafter"

    def test_get_text_empty(self):
        assert Message(id="m1", role="user", content=[]).get_text() == ""

    def test_get_text_coerces_non_str_text(self):
        """A malformed import may carry a non-str text (e.g. an int). get_text must
        not raise TypeError on the str-join; it coerces to str instead."""
        msg = Message(id="m1", role="user", content=[
            {"type": "text", "text": 42}, text_block("ok"),
        ])
        assert msg.get_text() == "42\nok"


class TestRenderMediaMd:
    def test_javascript_url_not_emitted_as_link(self):
        """A javascript: media url must never become a clickable markdown link."""
        from llm_memex.models import _render_media_md
        rendered = _render_media_md({
            "type": "media", "media_type": "image/png",
            "url": "javascript:alert(1)", "filename": "evil.png",
        })
        assert "javascript:alert(1)" not in rendered
        assert "](" not in rendered  # no markdown link/image target at all
        assert "evil.png" in rendered  # plain-text label is preserved

    def test_data_html_url_not_emitted_as_link(self):
        """A data:text/html payload must not be smuggled through as a link target."""
        from llm_memex.models import _render_media_md
        rendered = _render_media_md({
            "type": "media", "media_type": "text/html",
            "url": "data:text/html;base64,PHNjcmlwdD4=", "filename": "x.html",
        })
        assert "data:text/html" not in rendered
        assert "](" not in rendered

    def test_normal_https_image_renders_link(self):
        """A valid https image url still renders the standard markdown image."""
        from llm_memex.models import _render_media_md
        rendered = _render_media_md({
            "type": "media", "media_type": "image/png",
            "url": "https://example.com/img.png", "filename": "img.png",
        })
        assert rendered == "![img.png](https://example.com/img.png)"

    def test_data_image_renders_link(self):
        """A data:image base64 block still renders as an inline image."""
        from llm_memex.models import _render_media_md
        rendered = _render_media_md({
            "type": "media", "media_type": "image/png", "data": "QUJD",
        })
        assert rendered == "![image](data:image/png;base64,QUJD)"

    def test_content_md_drops_unsafe_media_link(self):
        """get_content_md (markdown exporter surface) must not emit a javascript: link."""
        msg = Message(id="m1", role="user", content=[
            text_block("see attachment"),
            {"type": "media", "media_type": "image/png",
             "url": "javascript:alert(1)", "filename": "evil.png"},
        ])
        md = msg.get_content_md()
        assert "javascript:" not in md
        assert "](" not in md

class TestConversation:
    def _linear(self):
        now = datetime.now()
        conv = Conversation(id="c1", created_at=now, updated_at=now)
        for i, (role, txt) in enumerate([("user","q1"),("assistant","a1"),("user","q2"),("assistant","a2")], 1):
            conv.add_message(Message(
                id=f"m{i}", role=role, content=[text_block(txt)],
                parent_id=f"m{i-1}" if i > 1 else None,
            ))
        return conv

    def test_add_message(self):
        conv = self._linear()
        assert len(conv.messages) == 4
        assert conv.root_ids == ["m1"]
        assert conv.message_count == 4

    def test_get_children(self):
        conv = self._linear()
        assert [c.id for c in conv.get_children("m1")] == ["m2"]
        assert [c.id for c in conv.get_children(None)] == ["m1"]

    def test_get_all_paths_linear(self):
        paths = self._linear().get_all_paths()
        assert len(paths) == 1
        assert [m.id for m in paths[0]] == ["m1", "m2", "m3", "m4"]

    def test_get_all_paths_branching(self):
        now = datetime.now()
        conv = Conversation(id="c1", created_at=now, updated_at=now)
        conv.add_message(Message(id="m1", role="user", content=[text_block("q")]))
        conv.add_message(Message(id="m2a", role="assistant", content=[text_block("a1")], parent_id="m1"))
        conv.add_message(Message(id="m2b", role="assistant", content=[text_block("a2")], parent_id="m1"))
        paths = conv.get_all_paths()
        assert len(paths) == 2
        assert {tuple(m.id for m in p) for p in paths} == {("m1","m2a"), ("m1","m2b")}

    def test_get_path(self):
        conv = self._linear()
        assert [m.id for m in conv.get_path("m3")] == ["m1", "m2", "m3"]

    def test_get_path_not_found(self):
        assert self._linear().get_path("nope") is None

    def test_get_leaf_ids(self):
        assert self._linear().get_leaf_ids() == ["m4"]

    def test_get_all_paths_deep_chain(self):
        """Iterative get_all_paths should handle chains > 1000 messages (issue #10)."""
        conv = Conversation(id="deep", created_at=datetime.now(), updated_at=datetime.now())
        # Build a chain of 1500 messages (exceeds Python default recursion limit of 1000)
        for i in range(1500):
            conv.add_message(Message(
                id=f"m{i}", role="user", content=[text_block(f"msg{i}")],
                parent_id=f"m{i-1}" if i > 0 else None,
            ))
        paths = conv.get_all_paths()
        assert len(paths) == 1
        assert len(paths[0]) == 1500
        assert paths[0][0].id == "m0"
        assert paths[0][-1].id == "m1499"

    @pytest.mark.timeout(5)
    def test_get_all_paths_terminates_on_cycle(self):
        """A duplicate message id that re-parents into an ancestor must not hang get_all_paths."""
        now = datetime.now()
        conv = Conversation(id="c1", created_at=now, updated_at=now)
        conv.add_message(Message(id="m1", role="user", content=[text_block("a")]))
        conv.add_message(Message(id="m2", role="assistant", content=[text_block("b")], parent_id="m1"))
        # Malformed re-add: same id m1 now claims m2 as parent, forming an m1->m2->m1 cycle.
        conv.add_message(Message(id="m1", role="user", content=[text_block("a")], parent_id="m2"))
        paths = conv.get_all_paths()  # must terminate, not loop forever
        for p in paths:
            ids = [m.id for m in p]
            assert len(ids) == len(set(ids)), "a path must not repeat a message id"
        seen = {m.id for p in paths for m in p}
        assert {"m1", "m2"} <= seen

    @pytest.mark.timeout(5)
    def test_get_path_terminates_on_cycle(self):
        """get_path must not loop forever when parent_id links form a cycle."""
        now = datetime.now()
        conv = Conversation(id="c1", created_at=now, updated_at=now)
        conv.add_message(Message(id="m1", role="user", content=[text_block("a")]))
        conv.add_message(Message(id="m2", role="assistant", content=[text_block("b")], parent_id="m1"))
        conv.add_message(Message(id="m1", role="user", content=[text_block("a")], parent_id="m2"))
        path = conv.get_path("m2")  # m2 -> m1 -> m2 -> ... must terminate
        ids = [m.id for m in path]
        assert len(ids) == len(set(ids)), "get_path must not repeat ids on a cycle"

    def test_get_all_paths_includes_orphaned_messages(self):
        """A message whose parent_id references a missing message must not be silently dropped."""
        now = datetime.now()
        conv = Conversation(id="c1", created_at=now, updated_at=now)
        conv.add_message(Message(id="m1", role="user", content=[text_block("a")]))
        conv.add_message(Message(id="orphan", role="assistant",
                                 content=[text_block("b")], parent_id="ghost"))
        paths = conv.get_all_paths()
        all_ids = {m.id for p in paths for m in p}
        assert "orphan" in all_ids, "orphan with a dangling parent_id should still appear"
        assert "m1" in all_ids


class TestTreeMembership:
    """add_message keeps lists and membership sets in step (llm-A item 7)."""

    def _conv(self):
        from datetime import datetime, timezone
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return Conversation(id="c", created_at=t, updated_at=t)

    def test_repeated_ids_are_listed_once_in_order(self):
        conv = self._conv()
        for mid, parent in (("r1", None), ("r2", None), ("r1", None),
                            ("a", "r1"), ("b", "r1"), ("a", "r1")):
            conv.add_message(Message(id=mid, role="user", content=[], parent_id=parent))
        assert conv.root_ids == ["r1", "r2"]
        assert [m.id for m in conv.get_children("r1")] == ["a", "b"]
        assert conv.message_count == 4

    def test_lists_replaced_from_outside_are_noticed(self):
        conv = self._conv()
        conv.add_message(Message(id="r1", role="user", content=[]))
        conv.add_message(Message(id="a", role="user", content=[], parent_id="r1"))
        conv.root_ids, conv._children = [], {}
        conv.add_message(Message(id="r1", role="user", content=[]))
        conv.add_message(Message(id="a", role="user", content=[], parent_id="r1"))
        assert conv.root_ids == ["r1"] and conv._children["r1"] == ["a"]

    def test_clear_messages_resets_the_tree(self):
        conv = self._conv()
        conv.add_message(Message(id="r1", role="user", content=[]))
        conv.clear_messages()
        assert conv.messages == {} and conv.root_ids == [] and conv.message_count == 0
        conv.add_message(Message(id="r1", role="user", content=[]))
        assert conv.root_ids == ["r1"]

    def test_equality_ignores_the_sets(self):
        a, b = self._conv(), self._conv()
        for conv in (a, b):
            conv.add_message(Message(id="r1", role="user", content=[]))
        b._root_set = set()
        assert a == b
