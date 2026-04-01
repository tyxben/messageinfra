"""Alpha Vantage financial news sentiment source — free tier: 25 req/day."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

ALPHAVANTAGE_API = "https://www.alphavantage.co/query"


class AlphaVantageSource(Source):
    """Fetch financial news sentiment from the Alpha Vantage API."""

    def __init__(
        self,
        api_key: str,
        topics: str = "technology",
        tickers: str = "",
        max_items: int = 25,
    ) -> None:
        self.api_key = api_key
        self.topics = topics
        self.tickers = tickers
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"alphavantage:{self.topics}"

    def _build_url(self) -> str:
        url = (
            f"{ALPHAVANTAGE_API}?function=NEWS_SENTIMENT"
            f"&topics={self.topics}"
            f"&limit={self.max_items}"
            f"&apikey={self.api_key}"
        )
        if self.tickers:
            url += f"&tickers={self.tickers}"
        return url

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            resp = await self._client.get(self._build_url())
            resp.raise_for_status()
            data: dict = resp.json()

            if "Error Message" in data:
                raise SourceError(
                    f"Alpha Vantage API error: {data['Error Message']}"
                )
            if "Note" in data:
                raise SourceError(
                    f"Alpha Vantage rate limit: {data['Note']}"
                )

            feed: list[dict] = data.get("feed", [])

            items: list[InfoItem] = []
            for entry in feed:
                title = entry.get("title", "")
                summary = entry.get("summary", "")
                url = entry.get("url", "")
                time_published = entry.get("time_published", "")

                if time_published:
                    ts = datetime.strptime(
                        time_published, "%Y%m%dT%H%M%S"
                    ).replace(tzinfo=timezone.utc)
                else:
                    ts = datetime.now(timezone.utc)

                items.append(
                    InfoItem(
                        source=self.name,
                        title=title,
                        content=summary,
                        url=url,
                        timestamp=ts,
                        metadata={
                            "news_source": entry.get("source", ""),
                            "sentiment_score": float(
                                entry.get("overall_sentiment_score", 0)
                            ),
                            "sentiment_label": entry.get(
                                "overall_sentiment_label", ""
                            ),
                            "topics": entry.get("topics", []),
                            "tickers": entry.get("ticker_sentiment", []),
                        },
                    )
                )
            return items

        except httpx.HTTPError as e:
            raise SourceError(f"Alpha Vantage API failed: {e}") from e

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
