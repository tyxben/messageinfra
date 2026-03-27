"""Hacker News source — free, structured, no API key needed."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

HN_API = "https://hacker-news.firebaseio.com/v0"


class HackerNewsSource(Source):
    """Fetch stories from Hacker News API (free, no key)."""

    def __init__(
        self,
        story_type: str = "top",  # top, new, best, ask, show
        max_items: int = 30,
    ) -> None:
        self.story_type = story_type
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"hackernews:{self.story_type}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            # Get story IDs
            resp = await self._client.get(f"{HN_API}/{self.story_type}stories.json")
            resp.raise_for_status()
            story_ids: list[int] = resp.json()[: self.max_items]

            # Fetch each story (parallel, batch of 10)
            items: list[InfoItem] = []
            for i in range(0, len(story_ids), 10):
                batch = story_ids[i : i + 10]
                results = []
                for sid in batch:
                    r = await self._client.get(f"{HN_API}/item/{sid}.json")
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

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
