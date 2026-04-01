"""DEV.to source — free public API, no key required."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

DEVTO_API = "https://dev.to/api/articles"


class DevToSource(Source):
    """Fetch articles from the DEV.to API (free, no key)."""

    def __init__(
        self,
        tag: str = "",
        top: int = 7,
        state: str = "",
        max_items: int = 25,
    ) -> None:
        self.tag = tag
        self.top = top
        self.state = state
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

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
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            resp = await self._client.get(self._build_url())
            resp.raise_for_status()
            articles: list[dict] = resp.json()

            items: list[InfoItem] = []
            for article in articles:
                title = article.get("title", "")
                description = article.get("description", "")
                url = article.get("url", "")
                published_at = article.get("published_at", "")

                if published_at:
                    ts = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
                else:
                    ts = datetime.now(timezone.utc)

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

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
