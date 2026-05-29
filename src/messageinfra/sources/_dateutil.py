"""Date parsing utilities shared across source adapters."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


def parse_date(
    raw: str | None = None,
    *fallback_fields: str,
    entry: dict | None = None,
) -> datetime:
    """Parse a date string with multiple format fallbacks.

    Tries: ISO 8601, RFC 2822 (email), then returns utcnow().
    If *entry* dict is given, tries each fallback_field from entry.
    """
    candidates: list[str] = [raw] if raw else []
    if entry:
        for field in fallback_fields:
            val = entry.get(field)
            if val and val not in candidates:
                candidates.append(val)

    for candidate in candidates:
        if not candidate:
            continue
        # ISO 8601
        try:
            dt = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc)
        except (ValueError, TypeError):
            pass
        # RFC 2822
        try:
            return parsedate_to_datetime(candidate).astimezone(timezone.utc)
        except (ValueError, TypeError):
            pass

    return datetime.now(timezone.utc)
