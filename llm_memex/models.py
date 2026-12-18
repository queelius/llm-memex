"""Data model for memex conversations."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

ContentBlock = Dict[str, Any]  # Always has "type" key

def text_block(text: str) -> ContentBlock:
    return {"type": "text", "text": text}

def media_block(media_type: str, *, url: str | None = None, data: str | None = None, filename: str | None = None) -> ContentBlock:
    block: ContentBlock = {"type": "media", "media_type": media_type}
    if url is not None: block["url"] = url
    if data is not None: block["data"] = data
    if filename is not None: block["filename"] = filename
    return block

def tool_use_block(id: str, name: str, input: Dict[str, Any]) -> ContentBlock:
    return {"type": "tool_use", "id": id, "name": name, "input": input}

def tool_result_block(tool_use_id: str, content: Any = None, is_error: bool = False) -> ContentBlock:
    block: ContentBlock = {"type": "tool_result", "tool_use_id": tool_use_id}
    if content is not None: block["content"] = content
    if is_error: block["is_error"] = True
    return block

def thinking_block(text: str) -> ContentBlock:
    return {"type": "thinking", "text": text}


import re

# Schemes/paths permitted as media link targets in exported markdown. Mirrors the
# HTML SPA's safeMediaUrl allowlist (see exporters/html_template.py): anything
# else (javascript:, vbscript:, data:text/html, file:, ...) is dropped to a
# plain-text label so the markdown, which is routinely rendered to HTML, cannot
# carry an active payload.
_SAFE_MEDIA_URL_RE = re.compile(
    r"""^(
        https?:                 # http(s) links
      | mailto:                 # email links
      | data:image/             # inline image data URIs only
      | data:audio/             # inline audio data URIs only
      | data:video/             # inline video data URIs only
      | assets/                 # exporter-local asset paths
      | (?!\w+:)                # any path that is NOT scheme-prefixed (relative)
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def _is_safe_media_url(url: str) -> bool:
    """True if url may be emitted as a markdown link target. Reject anything with
    HTML-dangerous characters outright (defense in depth against attribute escape
    via crafted filenames/urls), then require the allowlisted scheme/path shape."""
    if not url:
        return False
    if re.search(r"""["'<>`\s]""", url):
        return False
    return _SAFE_MEDIA_URL_RE.match(url) is not None


def _render_media_md(block: ContentBlock) -> str:
    """Render a media content block as markdown."""
    media_type = block.get("media_type", "")
    url = block.get("url", "")
    filename = block.get("filename", "")
    data = block.get("data", "")

    # Build a data URI if we have base64 data but no URL
    if not url and data:
        url = f"data:{media_type};base64,{data}"

    if not url:
        return f"[{filename}]" if filename else ""

    # We have a URL. Drop unsafe targets (javascript:, data:text/html, etc.) to a
    # plain-text label with no link, so exported markdown (often rendered to HTML)
    # cannot carry an active payload. Valid targets fall through to normal rendering.
    if not _is_safe_media_url(url):
        label = filename or (media_type.split("/")[0] if media_type else "") or "attachment"
        return f"[attachment: {label}]"

    if media_type.startswith("image/"):
        alt = filename or "image"
        return f"![{alt}]({url})"
    elif media_type.startswith("audio/"):
        label = filename or "audio"
        return f"[audio: {label}]({url})"
    elif media_type.startswith("video/"):
        label = filename or "video"
        return f"[video: {label}]({url})"
    elif media_type == "application/pdf":
        label = filename or "document"
        return f"[pdf: {label}]({url})"
    else:
        label = filename or "attachment"
        return f"[attachment: {label}]({url})"


@dataclass
class Message:
    id: str
    role: str
    content: List[ContentBlock]
    parent_id: Optional[str] = None
    model: Optional[str] = None
    created_at: Optional[datetime] = None
    sensitive: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_text(self) -> str:
        # str(...) guards against malformed imports where "text" is non-str
        # (e.g. an int), which would otherwise raise TypeError on the join.
        return "\n".join(
            str(block["text"]) for block in self.content
            if block.get("type") == "text" and block.get("text")
        )

    def get_content_md(self) -> str:
        """Render all content blocks as markdown, including media."""
        parts = []
        for block in self.content:
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                parts.append(block["text"])
            elif btype == "media":
                rendered = _render_media_md(block)
                if rendered:
                    parts.append(rendered)
            # Skip tool_use, tool_result, thinking
        return "\n\n".join(parts)

@dataclass
class Conversation:
    id: str
    created_at: datetime
    updated_at: datetime
    title: Optional[str] = None
    source: Optional[str] = None
    model: Optional[str] = None
    summary: Optional[str] = None
    message_count: int = 0
    starred_at: Optional[datetime] = None
    pinned_at: Optional[datetime] = None
    archived_at: Optional[datetime] = None
    parent_conversation_id: Optional[str] = None
    sensitive: bool = False
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    messages: Dict[str, Message] = field(default_factory=dict)
    root_ids: List[str] = field(default_factory=list)
    _children: Dict[Optional[str], List[str]] = field(default_factory=dict, repr=False)
    # Membership sets beside the ordered lists above, so add_message is O(1)
    # (a list scan made a conversation with many roots or a wide fan-out
    # quadratic). A list replaced or edited from outside is noticed by its
    # length and its set rebuilt.
    _root_set: Set[str] = field(default_factory=set, repr=False, compare=False)
    _child_sets: Dict[Optional[str], Set[str]] = field(
        default_factory=dict, repr=False, compare=False)

    def add_message(self, message: Message) -> None:
        self.messages[message.id] = message
        self.message_count = len(self.messages)
        if message.parent_id is None:
            if len(self._root_set) != len(self.root_ids):
                self._root_set = set(self.root_ids)
            if message.id not in self._root_set:
                self._root_set.add(message.id)
                self.root_ids.append(message.id)
        kids = self._children.setdefault(message.parent_id, [])
        seen = self._child_sets.get(message.parent_id)
        if seen is None or len(seen) != len(kids):
            seen = self._child_sets[message.parent_id] = set(kids)
        if message.id not in seen:
            seen.add(message.id)
            kids.append(message.id)

    def clear_messages(self) -> None:
        """Remove every message (and the tree built from them)."""
        self.messages, self.root_ids, self._children = {}, [], {}
        self._root_set, self._child_sets = set(), {}
        self.message_count = 0

    def get_children(self, message_id: Optional[str]) -> List[Message]:
        return [self.messages[cid] for cid in self._children.get(message_id, []) if cid in self.messages]

    def _effective_roots(self) -> List[str]:
        """Root ids for traversal: the real roots, plus any message whose parent_id
        dangles (references a message not present), so orphans are never silently
        dropped from paths."""
        roots = list(self.root_ids)
        seen = set(roots)
        for mid, msg in self.messages.items():
            if (msg.parent_id is not None and msg.parent_id not in self.messages
                    and mid not in seen):
                roots.append(mid)
                seen.add(mid)
        return roots

    def get_all_paths(self) -> List[List[Message]]:
        """Get all root-to-leaf paths, in depth-first order (roots, then
        children, in the order they were added).

        Iterative, so 50k-message chains do not hit the recursion limit, and
        linear in the size of the result: one shared path is extended and
        cut back as the walk goes (backtracking), and copied only when it
        reaches a leaf. (Copying it at every step made a linear chain of n
        messages cost O(n^2).) A per-path visited set breaks cycles (a
        malformed import can repeat a message id and re-parent it into an
        ancestor) so traversal always terminates."""
        messages = self.messages
        children_of = self._children
        paths: List[List[Message]] = []

        def open_children(msg_id: str, on_path: set) -> List[str]:
            return [c for c in children_of.get(msg_id, ()) if c not in on_path]

        for root in self._effective_roots():
            if root not in messages:
                continue
            path: List[Message] = [messages[root]]
            ids: List[str] = [root]
            on_path = {root}
            pending = open_children(root, on_path)
            if not pending:
                paths.append(list(path))
                continue
            # One iterator of unvisited children per non-leaf on the path.
            stack = [iter(pending)]
            while stack:
                child = next(stack[-1], None)
                if child is None:  # every child of the deepest node is done
                    stack.pop()
                    path.pop()
                    on_path.discard(ids.pop())
                    continue
                if child not in messages:
                    continue
                path.append(messages[child])
                ids.append(child)
                on_path.add(child)
                pending = open_children(child, on_path)
                if pending:
                    stack.append(iter(pending))
                else:
                    paths.append(list(path))
                    path.pop()
                    on_path.discard(ids.pop())
        return paths

    def get_path(self, leaf_id: str) -> Optional[List[Message]]:
        if leaf_id not in self.messages:
            return None
        path = []
        current = leaf_id
        seen: set[str] = set()
        while current is not None and current not in seen:
            msg = self.messages.get(current)
            if msg is None: break
            seen.add(current)
            path.append(msg)
            current = msg.parent_id
        path.reverse()
        return path

    def get_leaf_ids(self) -> List[str]:
        has_children = {pid for pid, kids in self._children.items() if kids and pid is not None}
        return [mid for mid in self.messages if mid not in has_children]
