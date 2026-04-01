"""RSS/Atom feed source adapter."""

from __future__ import annotations

import html as html_mod
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import feedparser
import httpx

from ..models import InfoItem
from .base import Source, SourceError


class RssSource(Source):
    """Fetch items from RSS/Atom feeds."""

    def __init__(
        self,
        url: str,
        source_name: str | None = None,
        max_items: int = 50,
    ) -> None:
        self.url = url
        self._name = source_name or f"rss:{url}"
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None
        self._follow_redirects = True

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15, follow_redirects=True)
            resp = await self._client.get(self.url)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"Failed to fetch RSS feed {self.url}: {e}") from e

        feed = feedparser.parse(resp.text)
        items: list[InfoItem] = []

        for entry in feed.entries[: self.max_items]:
            content = (
                entry.get("summary", "")
                or entry.get("description", "")
                or (entry.get("content", [{}])[0].get("value", "") if entry.get("content") else "")
            )
            # Strip HTML and decode entities
            content_clean = re.sub(r"<[^>]+>", " ", content)
            content_clean = html_mod.unescape(content_clean)
            content_clean = re.sub(r"\s+", " ", content_clean).strip()

            ts = self._parse_date(entry)

            items.append(
                InfoItem(
                    source=self.name,
                    content=content_clean,
                    title=entry.get("title", ""),
                    url=entry.get("link", ""),
                    timestamp=ts,
                    metadata={
                        "feed_title": feed.feed.get("title", ""),
                        "author": entry.get("author", ""),
                    },
                )
            )

        return items

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _parse_date(entry: dict) -> datetime:
        for field in ("published", "updated", "created"):
            raw = entry.get(field)
            if raw:
                try:
                    return parsedate_to_datetime(raw).astimezone(timezone.utc)
                except (ValueError, TypeError):
                    pass
                try:
                    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    return dt.astimezone(timezone.utc)
                except (ValueError, TypeError):
                    pass
        return datetime.now(timezone.utc)
