"""NewsAPI source — requires API key (free tier: 100 req/day)."""

from __future__ import annotations

import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

NEWSAPI_EVERYTHING = "https://newsapi.org/v2/everything"
NEWSAPI_HEADLINES = "https://newsapi.org/v2/top-headlines"


class NewsApiSource(BaseHTTPSource):
    """Fetch articles from NewsAPI (newsapi.org)."""

    def __init__(
        self,
        api_key: str,
        query: str = "",
        category: str = "",
        country: str = "us",
        max_items: int = 25,
        timeout: int = 15,
    ) -> None:
        super().__init__(timeout=timeout)
        self.api_key = api_key
        self.query = query
        self.category = category
        self.country = country
        self.max_items = max_items

    @property
    def name(self) -> str:
        label = self.query or self.category or "headlines"
        return f"newsapi:{label}"

    def _build_url(self) -> str:
        if self.query:
            return (
                f"{NEWSAPI_EVERYTHING}"
                f"?q={self.query}"
                f"&apiKey={self.api_key}"
                f"&pageSize={self.max_items}"
                f"&sortBy=publishedAt"
                f"&language=en"
            )
        return (
            f"{NEWSAPI_HEADLINES}"
            f"?apiKey={self.api_key}"
            f"&pageSize={self.max_items}"
            f"&country={self.country}"
            + (f"&category={self.category}" if self.category else "")
        )

    async def fetch(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()

            resp = await client.get(self._build_url())
            resp.raise_for_status()
            data: dict = resp.json()

            if data.get("status") != "ok":
                msg = data.get("message", "unknown error")
                raise SourceError(f"NewsAPI error: {msg}")

            items: list[InfoItem] = []
            for article in data.get("articles", []):
                title = article.get("title", "")
                description = article.get("description") or article.get("content") or ""
                url = article.get("url", "")

                ts = parse_date(article.get("publishedAt"))

                news_source = article.get("source") or {}
                author = article.get("author") or ""

                items.append(
                    InfoItem(
                        source=self.name,
                        content=description,
                        title=title,
                        url=url,
                        timestamp=ts,
                        metadata={
                            "news_source": news_source.get("name", ""),
                            "author": author,
                        },
                    )
                )
            return items

        except httpx.HTTPError as e:
            raise SourceError(f"NewsAPI request failed: {e}") from e
