"""Import Claude Code conversation transcripts with full fidelity (JSONL session files).

Claude Code stores sessions as JSONL at ~/.claude/projects/<path>/<uuid>.jsonl.
Each line is a JSON event (user, assistant, progress, file-history-snapshot, etc.).

Unlike the conversation_only importer (claude_code), this preserves **all** content
blocks: tool_use, tool_result, and thinking blocks are kept alongside text. This
enables auditing tool usage, replaying sessions, and analyzing thinking patterns.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

from llm_memex.importers import Item, load_all, stat_fingerprint
from llm_memex.models import (
    Conversation, Message,
    media_block, text_block, thinking_block, tool_use_block, tool_result_block,
)
from llm_memex.importers._claude_code_common import (
    detect,  # re-exported as public API
    parse_iso as _parse_iso,
    parse_records,
    extract_session_metadata,
    build_conversation,
    iter_session_items,
    find_subagent_files,
    extract_agent_id,
    unique_message_id,
    MessageTreeBuilder,
)

# Bump when a change makes this importer read the same source differently;
# conversations stamped with an older revision are re-imported (cli.py).
# 2: records the session's cwd, git branch and client version.
# 3: preserves multimodal/mixed user list blocks, unknown assistant blocks,
#    message-level metadata (usage/stop_reason/toolUseResult), duplicate uuid
#    disambiguation, and provenance source_hash/keep_missing_messages.
IMPORTER_REVISION = 3


def import_path(path: str) -> List[Conversation]:
    """Import a Claude Code JSONL session file or directory of sessions.

    If path is a directory, finds all .jsonl files recursively and imports each.
    For each parent session, also imports its subagent files with parent links.
    Parents are returned before children to satisfy FK ordering.
    """
    return load_all(iter_items(path))


def iter_items(path: str) -> Iterator[Item]:
    """One item per session file, each followed by its subagents' items.

    Every item's fingerprint is its own file's path, size and mtime, so an
    unchanged session or subagent transcript is never parsed. A subagent is
    read only when its parent session has messages (or was not re-read
    because it is unchanged).
    """
    return iter_session_items(
        path, _import_single, "claude_code_full", with_subagents=_subagent_items,
    )


def _subagent_items(session_file: Path, session_id: str,
                    parent_state: Dict[str, Any]) -> Iterator[Item]:
    """Items for the subagent files of one session (see ``iter_items``)."""
    for sub_path in find_subagent_files(str(session_file)):
        agent_id = extract_agent_id(sub_path)

        def load(sub_path=sub_path) -> Optional[Conversation]:
            if parent_state.get("empty"):
                return None  # as before: no subagents without their session
            try:
                return _import_subagent(sub_path, session_id)
            except Exception as e:
                logger.warning("Skipping subagent %s: %s", sub_path, e)
                return None

        yield Item(
            id=f"{session_id}:{agent_id}",
            source_type="claude_code_full",
            fingerprint=stat_fingerprint([sub_path], "claude_code_full"),
            parent_id=session_id,
            load=load,
        )


def _convert_media_block(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert an Anthropic image/document block to a memex media or text block."""
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    stype = source.get("type")
    default_mt = "application/pdf" if block.get("type") == "document" else "image/png"
    raw_mt = source.get("media_type")
    media_type = raw_mt if isinstance(raw_mt, str) and raw_mt else default_mt
    filename = block.get("title") if isinstance(block.get("title"), str) else None
    if stype == "base64" and isinstance(source.get("data"), str) and source["data"]:
        return media_block(media_type, data=source["data"], filename=filename)
    if stype == "url" and isinstance(source.get("url"), str) and source["url"]:
        return media_block(media_type, url=source["url"], filename=filename)
    if stype == "text" and isinstance(source.get("data"), str) and source["data"]:
        return text_block(source["data"])
    return None


def _convert_assistant_block(block: Any) -> Optional[Dict[str, Any]]:
    """Convert a Claude Code assistant content block to a memex content block.

    Preserves text, thinking (with signature when present), tool_use, media,
    and any unknown structured block types rather than silently dropping them.
    """
    if not isinstance(block, dict):
        return None
    btype = block.get("type")
    if btype == "text":
        raw_text = block.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        return text_block(text) if text else None
    elif btype == "thinking":
        # Claude Code uses {"type": "thinking", "thinking": "..."} but
        # memex convention is {"type": "thinking", "text": "..."}
        raw = block.get("thinking") or block.get("text") or ""
        text = raw if isinstance(raw, str) else ""
        if not text:
            return None
        out = thinking_block(text)
        if isinstance(block.get("signature"), str) and block["signature"]:
            out["signature"] = block["signature"]
        return out
    elif btype == "tool_use":
        raw_input = block.get("input")
        inp = (
            raw_input if isinstance(raw_input, dict)
            else ({} if raw_input is None else {"value": raw_input})
        )
        out = tool_use_block(
            id=str(block.get("id") or ""),
            name=str(block.get("name") or ""),
            input=inp,
        )
        for k, v in block.items():
            if k not in ("type", "id", "name", "input"):
                out[k] = v
        return out
    elif btype in ("image", "document"):
        return _convert_media_block(block) or dict(block)
    elif isinstance(btype, str) and btype:
        return dict(block)
    return None


def _convert_tool_result_block(block: Any) -> Optional[Dict[str, Any]]:
    """Convert a Claude Code tool_result block to a memex tool_result block.

    Returns a content block dict, or None if the block should be skipped.
    """
    if not isinstance(block, dict) or block.get("type") != "tool_result":
        return None
    return tool_result_block(
        tool_use_id=str(block.get("tool_use_id") or ""),
        content=block.get("content"),
        is_error=bool(block.get("is_error", False)),
    )


def _convert_user_block(block: Any) -> Optional[Dict[str, Any]]:
    """Convert a block inside a list-valued Claude Code user message.

    Handles tool_result, text, image/document, and unknown structured blocks so
    multimodal prompts and mixed tool_result + text turns are never dropped.
    """
    if isinstance(block, str):
        return text_block(block) if block.strip() else None
    if not isinstance(block, dict):
        return None
    btype = block.get("type")
    if btype == "tool_result":
        return _convert_tool_result_block(block)
    if btype == "text":
        raw_text = block.get("text")
        return text_block(raw_text) if isinstance(raw_text, str) and raw_text.strip() else None
    if btype in ("image", "document"):
        return _convert_media_block(block) or dict(block)
    if isinstance(btype, str) and btype:
        return dict(block)
    return None


def _message_metadata(rec: Dict[str, Any], msg: Dict[str, Any], role: str) -> Dict[str, Any]:
    """Extract structured per-message metadata present on a Claude Code record."""
    meta: Dict[str, Any] = {}
    if role == "assistant":
        usage = msg.get("usage")
        if isinstance(usage, dict) and usage:
            meta["usage"] = usage
        stop_reason = msg.get("stop_reason")
        if isinstance(stop_reason, str) and stop_reason:
            meta["stop_reason"] = stop_reason
        api_msg_id = msg.get("id")
        if isinstance(api_msg_id, str) and api_msg_id:
            meta["message_id"] = api_msg_id
        request_id = rec.get("requestId")
        if isinstance(request_id, str) and request_id:
            meta["request_id"] = request_id
    elif role == "user":
        if rec.get("isMeta") is True:
            meta["is_meta"] = True
        if rec.get("toolUseResult") is not None:
            meta["tool_use_result"] = rec["toolUseResult"]
    return meta


def _import_single(path: str, ignore_sidechain: bool = False) -> List[Conversation]:
    """Import a single Claude Code JSONL session with full content fidelity.

    Preserves all content block types:
    - User messages: text (external) and tool_result (internal) messages
    - Assistant messages: text, thinking, and tool_use blocks
    Skips: progress, file-history-snapshot, queue-operation events.

    Args:
        path: Path to JSONL file.
        ignore_sidechain: If True, don't skip isSidechain records. Used for
            subagent files where all records are sidechain.
    """
    records = parse_records(path)
    if not records:
        return []

    meta = extract_session_metadata(records)
    session_id = meta["session_id"]
    if session_id is None:
        return []

    messages = []
    seen_ids = set()
    # Reconstruct the real message tree from parentUuid rather than linear
    # chaining, so rewind/edit branches are not mis-parented (LLM-5).
    tree = MessageTreeBuilder(records)

    for rec in records:
        event_type = rec.get("type")

        if not ignore_sidechain and rec.get("isSidechain"):
            continue

        msg = rec.get("message") or {}
        if not isinstance(msg, dict):
            msg = {}

        if event_type == "user":
            content = msg.get("content")
            blocks = []

            if isinstance(content, str):
                # External user message with plain text
                if not content.strip():
                    continue
                blocks = [text_block(content)]
            elif isinstance(content, list):
                # User message with tool_result, text, image/document, or other blocks
                for block in content:
                    converted = _convert_user_block(block)
                    if converted is not None:
                        blocks.append(converted)

            if not blocks:
                continue

            msg_id = unique_message_id(
                rec.get("uuid"), f"user_{len(messages)}", seen_ids
            )
            messages.append(Message(
                id=msg_id,
                role="user",
                content=blocks,
                parent_id=tree.parent_for(rec, msg_id),
                created_at=_parse_iso(rec["timestamp"]) if rec.get("timestamp") else None,
                metadata=_message_metadata(rec, msg, "user"),
            ))
            tree.mark(msg_id)

        elif event_type == "assistant":
            content_blocks = msg.get("content", [])
            if not isinstance(content_blocks, list):
                continue

            blocks = []
            for block in content_blocks:
                converted = _convert_assistant_block(block)
                if converted is not None:
                    blocks.append(converted)

            if not blocks:
                continue

            msg_id = unique_message_id(
                rec.get("uuid"), f"asst_{len(messages)}", seen_ids
            )
            messages.append(Message(
                id=msg_id,
                role="assistant",
                content=blocks,
                parent_id=tree.parent_for(rec, msg_id),
                model=msg.get("model"),
                created_at=_parse_iso(rec["timestamp"]) if rec.get("timestamp") else None,
                metadata=_message_metadata(rec, msg, "assistant"),
            ))
            tree.mark(msg_id)

    if not messages:
        return []

    conv = build_conversation(
        messages, meta, path,
        source_type="claude_code_full",
        importer_mode="full",
    )
    return [conv]


# Agent type → extra tags mapping
_AGENT_TYPE_TAGS = {
    "compact": "claude-code-compact",
    "acompact": "claude-code-compact",
    "prompt_suggestion": "claude-code-prompt-suggestion",
    "aprompt_suggestion": "claude-code-prompt-suggestion",
}


def _import_subagent(subagent_path: Path, parent_session_id: str) -> Optional[Conversation]:
    """Import a single subagent JSONL file with parent link.

    Returns None if the file yields no messages.
    """
    agent_id = extract_agent_id(subagent_path)
    convs = _import_single(str(subagent_path), ignore_sidechain=True)
    if not convs:
        return None

    conv = convs[0]
    # Deterministic ID encoding the relationship
    conv.id = f"{parent_session_id}:{agent_id}"
    conv.parent_conversation_id = parent_session_id
    conv.metadata["agent_id"] = agent_id

    # Update provenance
    conv.metadata["_provenance"]["source_id"] = conv.id

    # Tag by agent type
    conv.tags.append("claude-code-agent")
    extra_tag = _AGENT_TYPE_TAGS.get(agent_id)
    if extra_tag and extra_tag not in conv.tags:
        conv.tags.append(extra_tag)

    return conv
