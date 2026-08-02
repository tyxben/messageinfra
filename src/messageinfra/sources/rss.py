"""RSS/Atom feed source adapter."""

from __future__ import annotations

import html as html_mod
import re

import feedparser
import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

# Some feeds sit behind Cloudflare-style bot protection that 403s httpx's
# default User-Agent; presenting a browser UA keeps them reachable.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


class RssSource(BaseHTTPSource):
    """Fetch items from RSS/Atom feeds."""

    def __init__(
        self,
        url: str,
        source_name: str | None = None,
        max_items: int = 50,
        timeout: int = 15,
    ) -> None:
        super().__init__(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        self.url = url
        self._name = source_name or f"rss:{url}"
        self.max_items = max_items

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()
            resp = await client.get(self.url)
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

            ts = parse_date(None, "published", "updated", "created", entry=entry)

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
