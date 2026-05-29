"""DEV.to source — free public API, no key required."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

DEVTO_API = "https://dev.to/api/articles"


class DevToSource(BaseHTTPSource):
    """Fetch articles from the DEV.to API (free, no key)."""

    def __init__(
        self,
        tag: str = "",
        top: int = 7,
        state: str = "",
        max_items: int = 25,
        timeout: int = 15,
    ) -> None:
        super().__init__(timeout=timeout)
        self.tag = tag
        self.top = top
        self.state = state
        self.max_items = max_items

    @property
    def name(self) -> str:
        if self.state:
            label = self.state
        elif self.tag:
            label = self.tag
        else:
            label = "top"
        return f"devto:{label}"

    def _build_url(self) -> str:
        url = f"{DEVTO_API}?per_page={self.max_items}"
        if self.state:
            url += f"&state={self.state}"
        else:
            if self.tag:
                url += f"&tag={self.tag}"
            url += f"&top={self.top}"
        return url

    async def fetch(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()

            resp = await client.get(self._build_url())
            resp.raise_for_status()
            articles: list[dict] = resp.json()

            items: list[InfoItem] = []
            for article in articles:
                title = article.get("title", "")
                description = article.get("description", "")
                url = article.get("url", "")

                ts = parse_date(article.get("published_at"))

                user = article.get("user") or {}

                items.append(
                    InfoItem(
                        source=self.name,
                        content=description,
                        title=title,
                        url=url,
                        timestamp=ts,
                        metadata={
                            "reactions": article.get("positive_reactions_count", 0),
                            "comments": article.get("comments_count", 0),
                            "reading_time": article.get("reading_time_minutes", 0),
                            "tags": article.get("tag_list", []),
                            "author": user.get("username", ""),
                            "author_name": user.get("name", ""),
                        },
                    )
                )
            return items

        except httpx.HTTPError as e:
            raise SourceError(f"DEV.to API failed: {e}") from e
