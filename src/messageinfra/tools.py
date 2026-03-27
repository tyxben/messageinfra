"""Arcana tools for messageinfra agents.

Uses Tool(fn=...) class when available (b10+), falls back to @arcana.tool() decorator (b9).
Pure functions are always importable without arcana.
"""

from __future__ import annotations

import hashlib
import html as html_mod
import re
from datetime import datetime, timezone


# --- Pure functions (testable without arcana) ---


def hash_content(text: str) -> str:
    """Compute a content hash for deduplication."""
    if not text or not text.strip():
        return "EMPTY"
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode()).hexdigest()[:32]


def assess_freshness(iso_timestamp: str) -> str:
    """Assess the freshness of information based on its timestamp."""
    try:
        ts = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age_hours = (now - ts).total_seconds() / 3600

        if age_hours < 1:
            label = "fresh"
        elif age_hours < 24:
            label = "recent"
        elif age_hours < 168:  # 7 days
            label = "stale"
        else:
            label = "old"

        return f"age_hours={age_hours:.1f}, freshness={label}"
    except (ValueError, TypeError):
        return "error: invalid timestamp"


def strip_html(html: str) -> str:
    """Remove HTML tags and decode entities."""
    if not html:
        return ""
    text = re.sub(r"<[^>]+>", " ", html)
    text = html_mod.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def content_stats(text: str) -> str:
    """Get basic statistics about content."""
    if not text or not text.strip():
        return "words=0, reading_time_min=0"
    words = len(text.split())
    reading_min = max(1, round(words / 200))
    return f"words={words}, reading_time_min={reading_min}"


# --- Arcana Tool wrappers (lazy, compatible with b9 and b10+) ---

_TOOL_DEFS = [
    {
        "fn": hash_content,
        "when_to_use": "When you need to check if content is a duplicate of something already seen",
        "what_to_expect": "Returns the SHA-256 hash prefix of the content for dedup comparison",
        "failure_meaning": "The content could not be hashed (empty or invalid)",
    },
    {
        "fn": assess_freshness,
        "when_to_use": "When you need to assess how recent or time-sensitive information is",
        "what_to_expect": "Returns age in hours and a freshness label (fresh/recent/stale/old)",
        "failure_meaning": "The timestamp could not be parsed",
    },
    {
        "fn": strip_html,
        "when_to_use": "When you need to extract plain text from HTML content",
        "what_to_expect": "Returns cleaned plain text with HTML tags removed and entities decoded",
        "failure_meaning": "The content could not be cleaned",
    },
    {
        "fn": content_stats,
        "when_to_use": "When you need to count words or estimate reading time for content",
        "what_to_expect": "Returns word count and estimated reading time in minutes",
        "failure_meaning": "The content was empty",
    },
]


def build_tools() -> list:
    """Build arcana Tool instances. Compatible with b9 (@decorator) and b10+ (Tool class)."""
    import arcana

    # Try b10+ Tool class first
    if hasattr(arcana, "Tool"):
        return [arcana.Tool(**td) for td in _TOOL_DEFS]

    # Fallback to b9 @arcana.tool() decorator
    tools = []
    for td in _TOOL_DEFS:
        fn = td["fn"]
        decorated = arcana.tool(
            when_to_use=td["when_to_use"],
            what_to_expect=td["what_to_expect"],
            failure_meaning=td["failure_meaning"],
        )(fn)
        tools.append(decorated)
    return tools
