"""Hacker News source — free, structured, no API key needed."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError

HN_API = "https://hacker-news.firebaseio.com/v0"
HN_ALGOLIA = "https://hn.algolia.com/api/v1/search_by_date"


class HackerNewsSource(BaseHTTPSource):
    """Fetch stories from Hacker News API (free, no key).

    Two modes:
    - story_type mode (default): top/new/best/ask/show stories.
    - query mode (``query=...``): keyword search via the Algolia HN API,
      newest first — useful for topic subscriptions.
    """

    def __init__(
        self,
        story_type: str = "top",  # top, new, best, ask, show
        max_items: int = 30,
        timeout: int = 15,
        query: str = "",
    ) -> None:
        super().__init__(timeout=timeout)
        self.story_type = story_type
        self.max_items = max_items
        self.query = query

    @property
    def name(self) -> str:
        if self.query:
            return f"hackernews:search:{self.query}"
        return f"hackernews:{self.story_type}"

    async def fetch(self) -> list[InfoItem]:
        if self.query:
            return await self._fetch_search()
        return await self._fetch_stories()

    async def _fetch_search(self) -> list[InfoItem]:
        """Keyword search via the Algolia HN API (free, no key)."""
        try:
            resp = await self._request_with_retry(
                "GET",
                HN_ALGOLIA,
                params={"query": self.query, "tags": "story", "hitsPerPage": self.max_items},
            )
            hits = resp.json().get("hits", [])
            items: list[InfoItem] = []
            for hit in hits:
                title = hit.get("title", "")
                url = hit.get("url", "") or f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}"
                content = hit.get("story_text") or title
                if hit.get("url"):
                    content = f"{content}\n\nURL: {hit['url']}"
                ts = hit.get("created_at_i", 0)
                items.append(
                    InfoItem(
                        source=self.name,
                        content=content,
                        title=title,
                        url=url,
                        timestamp=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc),
                        metadata={
                            "hn_id": hit.get("objectID"),
                            "score": hit.get("points", 0),
                            "comments": hit.get("num_comments", 0),
                            "author": hit.get("author", ""),
                        },
                    )
                )
            return items
        except httpx.HTTPError as e:
            raise SourceError(f"Hacker News Algolia API failed: {e}") from e

    async def _fetch_stories(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()

            # Get story IDs (retry on 429/5xx)
            resp = await self._request_with_retry(
                "GET", f"{HN_API}/{self.story_type}stories.json"
            )
            story_ids: list[int] = resp.json()[: self.max_items]

            # Fetch each story (parallel, batch of 10)
            items: list[InfoItem] = []
            for i in range(0, len(story_ids), 10):
                batch = story_ids[i : i + 10]
                results = []
                for sid in batch:
                    r = await client.get(f"{HN_API}/item/{sid}.json")
                    if r.status_code == 200:
                        results.append(r.json())

                for story in results:
                    if not story or story.get("type") != "story":
                        continue
                    title = story.get("title", "")
                    url = story.get("url", "")
                    text = story.get("text", "")
                    score = story.get("score", 0)
                    ts = story.get("time", 0)

                    content = text or title
                    if url:
                        content = f"{content}\n\nURL: {url}"

                    items.append(
                        InfoItem(
                            source=self.name,
                            content=content,
                            title=title,
                            url=url,
                            timestamp=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc),
                            metadata={
                                "hn_id": story.get("id"),
                                "score": score,
                                "comments": story.get("descendants", 0),
                                "author": story.get("by", ""),
                            },
                        )
                    )
            return items

        except httpx.HTTPError as e:
            raise SourceError(f"Hacker News API failed: {e}") from e
