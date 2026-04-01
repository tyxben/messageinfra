"""Lobste.rs source — curated tech link aggregator, free JSON API."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

LOBSTERS_BASE = "https://lobste.rs"


class LobstersSource(Source):
    """Fetch stories from Lobste.rs JSON API (free, no key)."""

    def __init__(
        self,
        feed: str = "hottest",  # hottest, newest
        tag: str = "",
        max_items: int = 30,
    ) -> None:
        self.feed = feed
        self.tag = tag
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        if self.tag:
            return f"lobsters:t/{self.tag}"
        return f"lobsters:{self.feed}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=15)

            if self.tag:
                url = f"{LOBSTERS_BASE}/t/{self.tag}.json"
            else:
                url = f"{LOBSTERS_BASE}/{self.feed}.json"

            resp = await self._client.get(url)
            resp.raise_for_status()
            stories: list[dict] = resp.json()[: self.max_items]

            items: list[InfoItem] = []
            for story in stories:
                title = story.get("title", "")
                story_url = story.get("url", "")
                description = story.get("description", "")
                score = story.get("score", 0)
                comment_count = story.get("comment_count", 0)
                tags = story.get("tags", [])
                submitter = story.get("submitter_user", {})
                username = submitter.get("username", "") if isinstance(submitter, dict) else ""
                created_at = story.get("created_at", "")
                comments_url = story.get("comments_url", "")
                short_id = story.get("short_id", "")

                # Build content
                if description and story_url:
                    content = f"{description}\n\nURL: {story_url}"
                elif story_url:
                    content = f"{title}\n\nURL: {story_url}"
                else:
                    content = description or title

                # Parse timestamp
                if created_at:
                    try:
                        timestamp = datetime.fromisoformat(created_at)
                        if timestamp.tzinfo is None:
                            timestamp = timestamp.replace(tzinfo=timezone.utc)
                    except (ValueError, TypeError):
                        timestamp = datetime.now(timezone.utc)
                else:
                    timestamp = datetime.now(timezone.utc)

                items.append(
                    InfoItem(
                        source=self.name,
                        content=content,
                        title=title,
                        url=story_url,
                        timestamp=timestamp,
                        metadata={
                            "score": score,
                            "comment_count": comment_count,
                            "tags": tags,
                            "submitter": username,
                            "comments_url": comments_url,
                            "short_id": short_id,
                        },
                    )
                )
            return items

        except httpx.HTTPError as e:
            raise SourceError(f"Lobste.rs API failed: {e}") from e

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
