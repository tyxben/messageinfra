"""Keyword-based pre-filter — fast, free, runs before LLM stages.

Scores items by keyword relevance to user interests. Items below threshold
are immediately skipped, saving expensive LLM calls.
"""

from __future__ import annotations

import re
from .models import InfoItem, UserProfile


def _is_meaningful_keyword(word: str) -> bool:
    """Whether a word is usable as a relevance keyword.

    English needs len > 2 to avoid noise ("ai", "ml"), but 2-char CJK words
    carry full semantics (公链, 钱包, 漏洞, 被盗…) and must be kept.
    """
    if len(word) > 2:
        return True
    return len(word) == 2 and any("\u4e00" <= c <= "\u9fff" for c in word)


def prefilter_items(
    items: list[InfoItem],
    profile: UserProfile | None = None,
    max_items: int = 60,
) -> tuple[list[InfoItem], list[InfoItem]]:
    """Split items into (keep, skip) based on keyword relevance.

    If no profile, keep all items (up to max_items).
    Returns (items_to_process, items_skipped).
    """
    if not profile or not profile.interests:
        return items[:max_items], items[max_items:]

    # Build keyword set from profile interests
    keywords: dict[str, float] = {}
    for interest in profile.interests:
        topic = interest.get("topic", "").lower()
        weight = interest.get("weight", 0.5)
        note = interest.get("note", "").lower()
        # Split topic and note into individual keywords
        for word in re.split(r'[,\s/]+', topic):
            w = word.strip()
            if w and _is_meaningful_keyword(w):
                keywords[w] = max(keywords.get(w, 0), weight)
        for word in re.split(r'[,\s/]+', note):
            w = word.strip()
            if w and _is_meaningful_keyword(w):
                keywords[w] = max(keywords.get(w, 0), weight * 0.5)

    # Add current_focus keywords at high weight
    for focus in profile.current_focus:
        for word in re.split(r'[,\s/]+', focus.lower()):
            w = word.strip()
            if w and _is_meaningful_keyword(w):
                keywords[w] = max(keywords.get(w, 0), 0.9)

    # Score each item
    scored: list[tuple[float, int, InfoItem]] = []
    for idx, item in enumerate(items):
        text = f"{item.title} {item.content}".lower()
        score = 0.0
        matched = 0
        for kw, weight in keywords.items():
            if kw in text:
                score += weight
                matched += 1
        # Bonus for preferred sources
        if profile.preferred_sources:
            src_lower = item.source.lower()
            for ps in profile.preferred_sources:
                if ps.lower() in src_lower:
                    score += 0.3
                    break
        # Normalize: at least 1 keyword match to keep
        scored.append((score, idx, item))

    # Sort by score descending
    scored.sort(key=lambda x: -x[0])

    # Keep top max_items, but always keep items with score > 0
    keep = []
    skip = []
    for score, idx, item in scored:
        if len(keep) < max_items and score > 0:
            keep.append(item)
        else:
            skip.append(item)

    # If we don't have enough, add some zero-score items — and take them out
    # of skip so keep/skip stay a disjoint partition of the input. (Reaching
    # this branch means keep never hit max_items, so skip holds exactly the
    # zero-score items in score-sorted order.)
    if len(keep) < max_items // 2:
        extra = max_items // 2 - len(keep)
        keep.extend(skip[:extra])
        del skip[:extra]

    return keep, skip


def dedup_items(items: list[InfoItem], seen_hashes: set[str] | None = None) -> list[InfoItem]:
    """Remove duplicate items by content hash."""
    if seen_hashes is None:
        seen_hashes = set()
    unique = []
    for item in items:
        h = item.content_hash
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique.append(item)
    return unique
