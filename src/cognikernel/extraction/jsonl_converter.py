"""Convert a Claude Code session JSONL file to plain text for the extraction pipeline.

Claude Code stores sessions at ~/.claude/projects/<hash>/<session-id>.jsonl.
Each line is a JSON object. Only user/assistant text blocks carry signal;
everything else (tool calls, thinking, metadata, file snapshots) is noise.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from typing import Any


_ROLE_HEADER = {"user": "User", "assistant": "Assistant"}
_log = logging.getLogger(__name__)


def turns_to_transcript(turns: list[tuple[str, str]]) -> str:
    """Flatten turns into the User: / Assistant: prose the trie scanner reads."""
    return "\n\n".join(f"{_ROLE_HEADER[role]}:\n{text}" for role, text in turns)


def jsonl_to_transcript(jsonl_text: str) -> str:
    """Return a plain-text transcript extracted from a Claude Code JSONL session.

    Keeps only human-readable user and assistant text blocks, formatted as
    ## User / ## Assistant sections so the trie scanner gets clean prose.
    """
    return turns_to_transcript(jsonl_to_turns(jsonl_text))


def jsonl_to_turns(jsonl_text: str) -> list[tuple[str, str]]:
    """The user and assistant text turns of a Claude Code JSONL session, in order.

    Each role comes from its JSONL record, never from the text: message text is
    kept verbatim and can itself contain a line such as "Assistant:".
    """
    turns: list[tuple[str, str]] = []

    for obj in iter_jsonl_objects(jsonl_text.splitlines()):
        msg_type = obj.get("type")
        message = obj.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")

        if msg_type == "user":
            if obj.get("isMeta"):
                continue
            text = content.strip() if isinstance(content, str) else _join_text_blocks(content)
            if text:
                turns.append(("user", text))

        elif msg_type == "assistant":
            text = _join_text_blocks(content)
            if text:
                turns.append(("assistant", text))

    return turns


# ── internals ────────────────────────────────────────────────────────────────

def iter_jsonl_objects(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield object records and log one count for skipped non-object lines."""
    skipped = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            skipped += 1
            continue
        if isinstance(record, dict):
            yield record
        else:
            skipped += 1
    if skipped:
        _log.debug("Skipped %d malformed or non-object JSONL records", skipped)


def _join_text_blocks(blocks: object) -> str:
    if not isinstance(blocks, list):
        return ""
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n".join(parts)
