"""Tavily search source — AI-optimized search API, free tier: 1000 req/month."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

TAVILY_API = "https://api.tavily.com/search"


class TavilySource(Source):
    """Fetch search results from the Tavily API."""

    def __init__(
        self,
        api_key: str,
        query: str,
        search_depth: str = "basic",
        max_results: int = 10,
        include_answer: bool = True,
    ) -> None:
        self.api_key = api_key
        self.query = query
        self.search_depth = search_depth
        self.max_results = max_results
        self.include_answer = include_answer
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"tavily:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            resp = await self._client.post(
                TAVILY_API,
                json={
                    "api_key": self.api_key,
                    "query": self.query,
                    "search_depth": self.search_depth,
                    "max_results": self.max_results,
                    "include_answer": self.include_answer,
                },
            )
            resp.raise_for_status()
            data: dict = resp.json()

            items: list[InfoItem] = []

            # Prepend AI answer summary if available.
            if self.include_answer and data.get("answer"):
                items.append(
                    InfoItem(
                        source=self.name,
                        title="Tavily AI Answer",
                        content=data["answer"],
                        url="",
                    )
                )

            for result in data.get("results", []):
                title = result.get("title", "")
                content = result.get("content", "")
                url = result.get("url", "")
                score = result.get("score", 0.0)
                published_date = result.get("published_date")

                if published_date:
                    try:
                        ts = datetime.strptime(published_date, "%Y-%m-%d").replace(
                            tzinfo=timezone.utc,
                        )
                    except ValueError:
                        ts = datetime.now(timezone.utc)
                else:
                    ts = datetime.now(timezone.utc)

                items.append(
                    InfoItem(
                        source=self.name,
                        title=title,
                        content=content,
                        url=url,
                        timestamp=ts,
                        metadata={"relevance_score": score},
                    )
                )

            return items

        except httpx.HTTPError as e:
            raise SourceError(f"Tavily API failed: {e}") from e

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
