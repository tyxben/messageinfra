"""Serper source — Google Search API via serper.dev."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

SERPER_SEARCH_URL = "https://google.serper.dev/search"
SERPER_NEWS_URL = "https://google.serper.dev/news"


class SerperSource(Source):
    """Fetch search or news results from the Serper (Google Search) API.

    Free tier: 2500 requests/month.  Requires an API key from serper.dev.
    """

    def __init__(
        self,
        api_key: str,
        query: str,
        search_type: str = "search",
        num: int = 10,
    ) -> None:
        if search_type not in ("search", "news"):
            raise ValueError(f"search_type must be 'search' or 'news', got {search_type!r}")
        self.api_key = api_key
        self.query = query
        self.search_type = search_type
        self.num = num
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"serper:{self.search_type}:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            url = SERPER_NEWS_URL if self.search_type == "news" else SERPER_SEARCH_URL
            headers = {
                "X-API-KEY": self.api_key,
                "Content-Type": "application/json",
            }
            payload = {
                "q": self.query,
                "num": self.num,
                "gl": "us",
                "hl": "en",
            }

            resp = await self._client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data: dict = resp.json()

            now = datetime.now(timezone.utc)

            if self.search_type == "news":
                return self._parse_news(data, now)
            return self._parse_search(data, now)

        except httpx.HTTPError as e:
            raise SourceError(f"Serper API failed: {e}") from e

    def _parse_search(self, data: dict, now: datetime) -> list[InfoItem]:
        items: list[InfoItem] = []
        for result in data.get("organic", []):
            items.append(
                InfoItem(
                    source=self.name,
                    content=result.get("snippet", ""),
                    title=result.get("title", ""),
                    url=result.get("link", ""),
                    timestamp=now,
                    metadata={
                        "position": result.get("position", 0),
                    },
                )
            )
        return items

    def _parse_news(self, data: dict, now: datetime) -> list[InfoItem]:
        items: list[InfoItem] = []
        for result in data.get("news", []):
            items.append(
                InfoItem(
                    source=self.name,
                    content=result.get("snippet", ""),
                    title=result.get("title", ""),
                    url=result.get("link", ""),
                    timestamp=now,
                    metadata={
                        "date": result.get("date", ""),
                        "news_source": result.get("source", ""),
                    },
                )
            )
        return items

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
