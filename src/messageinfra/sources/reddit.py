"""Reddit source — public JSON API, no API key needed."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

REDDIT_BASE = "https://www.reddit.com"


class RedditSource(Source):
    """Fetch posts from a subreddit via Reddit's public JSON API."""

    def __init__(
        self,
        subreddit: str = "programming",
        sort: str = "hot",  # hot, new, top, rising
        time_filter: str = "day",  # hour, day, week, month, year, all (only for sort=top)
        max_items: int = 25,
    ) -> None:
        self.subreddit = subreddit
        self.sort = sort
        self.time_filter = time_filter
        self.max_items = max_items
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"reddit:r/{self.subreddit}/{self.sort}"

    async def fetch(self) -> list[InfoItem]:
        try:
            if self._client is None:
                self._client = httpx.AsyncClient(
                    timeout=15,
                    headers={"User-Agent": "messageinfra/0.1 (info-radar)"},
                )

            url = f"{REDDIT_BASE}/r/{self.subreddit}/{self.sort}.json?limit={self.max_items}&raw_json=1"
            if self.sort == "top":
                url += f"&t={self.time_filter}"

            resp = await self._client.get(url)
            resp.raise_for_status()

            children = resp.json()["data"]["children"]

            items: list[InfoItem] = []
            for child in children:
                post = child["data"]

                # Skip stickied posts
                if post.get("stickied"):
                    continue

                title = post.get("title", "")
                selftext = post.get("selftext", "")
                link_url = post.get("url", "")
                permalink = post.get("permalink", "")
                is_self = post.get("is_self", False)
                created_utc = post.get("created_utc", 0)

                content = selftext if is_self else f"{title}\n\nURL: {link_url}"

                items.append(
                    InfoItem(
                        source=self.name,
                        content=content,
                        title=title,
                        url=f"https://reddit.com{permalink}",
                        timestamp=(
                            datetime.fromtimestamp(created_utc, tz=timezone.utc)
                            if created_utc
                            else datetime.now(timezone.utc)
                        ),
                        metadata={
                            "score": post.get("score", 0),
                            "num_comments": post.get("num_comments", 0),
                            "author": post.get("author", ""),
                            "subreddit": post.get("subreddit", ""),
                            "flair": post.get("link_flair_text", ""),
                            "is_self": is_self,
                        },
                    )
                )

            return items

        except httpx.HTTPError as e:
            raise SourceError(f"Reddit API failed: {e}") from e

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
