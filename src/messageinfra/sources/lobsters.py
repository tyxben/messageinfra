"""Lobste.rs source — curated tech link aggregator, free JSON API."""

from __future__ import annotations

import httpx

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

LOBSTERS_BASE = "https://lobste.rs"


class LobstersSource(BaseHTTPSource):
    """Fetch stories from Lobste.rs JSON API (free, no key)."""

    def __init__(
        self,
        feed: str = "hottest",  # hottest, newest
        tag: str = "",
        max_items: int = 30,
        timeout: int = 15,
    ) -> None:
        super().__init__(timeout=timeout)
        self.feed = feed
        self.tag = tag
        self.max_items = max_items

    @property
    def name(self) -> str:
        if self.tag:
            return f"lobsters:t/{self.tag}"
        return f"lobsters:{self.feed}"

    async def fetch(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()

            if self.tag:
                url = f"{LOBSTERS_BASE}/t/{self.tag}.json"
            else:
                url = f"{LOBSTERS_BASE}/{self.feed}.json"

            resp = await client.get(url)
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
                comments_url = story.get("comments_url", "")
                short_id = story.get("short_id", "")

                # Build content
                if description and story_url:
                    content = f"{description}\n\nURL: {story_url}"
                elif story_url:
                    content = f"{title}\n\nURL: {story_url}"
                else:
                    content = description or title

                timestamp = parse_date(story.get("created_at"))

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
