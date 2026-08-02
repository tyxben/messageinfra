"""Reddit source — public JSON API, no API key needed."""

from __future__ import annotations

import html as html_mod
import re
from datetime import datetime, timezone

import feedparser
import httpx

from ..models import InfoItem
from ._dateutil import parse_date
from .base import BaseHTTPSource, SourceError
from .rss import USER_AGENT as BROWSER_UA

REDDIT_BASE = "https://www.reddit.com"


class RedditBlockedError(SourceError):
    """The JSON API returned 403 (typically IP-blocked from datacenters)."""


class RedditSource(BaseHTTPSource):
    """Fetch posts from a subreddit via Reddit's public JSON API.

    Reddit 403s the JSON API from datacenter IPs. On a 403 we fall back to
    the public ``.rss`` endpoint with a browser User-Agent, which Reddit
    still serves (with reduced metadata: no score/comment counts).
    """

    def __init__(
        self,
        subreddit: str = "programming",
        sort: str = "hot",  # hot, new, top, rising
        time_filter: str = "day",  # hour, day, week, month, year, all (only for sort=top)
        max_items: int = 25,
        timeout: int = 15,
    ) -> None:
        super().__init__(
            timeout=timeout,
            headers={"User-Agent": "messageinfra/0.1 (info-radar)"},
        )
        self.subreddit = subreddit
        self.sort = sort
        self.time_filter = time_filter
        self.max_items = max_items

    @property
    def name(self) -> str:
        return f"reddit:r/{self.subreddit}/{self.sort}"

    async def fetch(self) -> list[InfoItem]:
        try:
            return await self._fetch_json()
        except RedditBlockedError:
            # JSON API is IP-blocked (403) from datacenters; the .rss
            # endpoint with a browser UA still works as a degraded fallback.
            return await self._fetch_rss()

    async def _fetch_json(self) -> list[InfoItem]:
        try:
            client = self._ensure_client()

            url = f"{REDDIT_BASE}/r/{self.subreddit}/{self.sort}.json?limit={self.max_items}&raw_json=1"
            if self.sort == "top":
                url += f"&t={self.time_filter}"

            resp = await self._request_with_retry("GET", url)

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

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 403:
                raise RedditBlockedError(f"Reddit API blocked (403): {e}") from e
            raise SourceError(f"Reddit API failed: {e}") from e
        except httpx.HTTPError as e:
            raise SourceError(f"Reddit API failed: {e}") from e

    async def _fetch_rss(self) -> list[InfoItem]:
        """Degraded fallback via the public .rss endpoint (browser UA)."""
        client = self._ensure_client()
        url = f"{REDDIT_BASE}/r/{self.subreddit}/{self.sort}/.rss?limit={self.max_items}"
        if self.sort == "top":
            url += f"&t={self.time_filter}"
        try:
            resp = await client.get(url, headers={"User-Agent": BROWSER_UA})
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"Reddit RSS fallback failed: {e}") from e

        feed = feedparser.parse(resp.text)
        items: list[InfoItem] = []
        for entry in feed.entries[: self.max_items]:
            content = entry.get("summary", "") or entry.get("description", "")
            content = html_mod.unescape(re.sub(r"<[^>]+>", " ", content))
            content = re.sub(r"\s+", " ", content).strip()
            items.append(
                InfoItem(
                    source=self.name,
                    content=content,
                    title=entry.get("title", ""),
                    url=entry.get("link", ""),
                    timestamp=parse_date(None, "published", "updated", entry=entry),
                    metadata={
                        "subreddit": self.subreddit,
                        "author": entry.get("author", ""),
                        "via": "rss",
                    },
                )
            )
        return items
