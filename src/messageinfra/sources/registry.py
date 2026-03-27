"""Pre-configured source registry — zero-config information channels.

Usage:
    from messageinfra.sources.registry import SourceRegistry

    registry = SourceRegistry()
    sources = registry.by_topics(["ai", "tech"])  # ready-to-fetch sources
    for src in sources:
        items = await src.fetch()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import Source
from .rss import RssSource
from .hackernews import HackerNewsSource
from .search import DuckDuckGoSource


# ---------------------------------------------------------------------------
# Curated RSS feeds — all free, no API key needed
# ---------------------------------------------------------------------------

CURATED_FEEDS: dict[str, list[dict[str, str]]] = {
    "ai": [
        {"url": "https://openai.com/blog/rss.xml", "name": "OpenAI Blog"},
        {"url": "https://blog.google/technology/ai/rss", "name": "Google AI Blog"},
        {"url": "https://huggingface.co/blog/feed.xml", "name": "Hugging Face Blog"},
        {"url": "https://www.deepmind.com/blog/rss.xml", "name": "DeepMind Blog"},
        {"url": "https://rsshub.app/arxiv/search_query=cat:cs.AI&sortBy=submittedDate&sortOrder=descending", "name": "arXiv AI Papers"},
    ],
    "tech": [
        {"url": "https://news.ycombinator.com/rss", "name": "Hacker News"},
        {"url": "https://www.theverge.com/rss/index.xml", "name": "The Verge"},
        {"url": "https://arstechnica.com/feed/", "name": "Ars Technica"},
        {"url": "https://techcrunch.com/feed/", "name": "TechCrunch"},
        {"url": "https://www.wired.com/feed/rss", "name": "Wired"},
    ],
    "finance": [
        {"url": "https://feeds.reuters.com/reuters/businessNews", "name": "Reuters Business"},
        {"url": "https://rsshub.app/wsj/en-us", "name": "WSJ (via RSSHub)"},
        {"url": "https://rsshub.app/ft/myft/popular", "name": "FT Popular (via RSSHub)"},
    ],
    "crypto": [
        {"url": "https://cointelegraph.com/rss", "name": "CoinTelegraph"},
        {"url": "https://rsshub.app/coindesk/consensus-magazine", "name": "CoinDesk (via RSSHub)"},
        {"url": "https://www.reddit.com/r/cryptocurrency/.rss", "name": "r/cryptocurrency"},
    ],
    "china": [
        {"url": "https://rsshub.app/36kr/newsflashes", "name": "36氪快讯 (via RSSHub)"},
        {"url": "https://rsshub.app/sspai/matrix", "name": "少数派 Matrix (via RSSHub)"},
        {"url": "https://rsshub.app/zhihu/hot", "name": "知乎热榜 (via RSSHub)"},
        {"url": "https://rsshub.app/weibo/search/hot", "name": "微博热搜 (via RSSHub)"},
        {"url": "https://rsshub.app/cls/telegraph", "name": "财联社电报 (via RSSHub)"},
    ],
    "opensource": [
        {"url": "https://rsshub.app/github/trending/daily/any", "name": "GitHub Trending (via RSSHub)"},
        {"url": "https://www.reddit.com/r/opensource/.rss", "name": "r/opensource"},
        {"url": "https://rsshub.app/producthunt/today", "name": "Product Hunt (via RSSHub)"},
    ],
    "world": [
        {"url": "https://feeds.bbci.co.uk/news/rss.xml", "name": "BBC News"},
        {"url": "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml", "name": "NYT Top Stories"},
        {"url": "https://rsshub.app/apnews/topics/apf-topnews", "name": "AP News (via RSSHub)"},
    ],
    "science": [
        {"url": "https://www.nature.com/nature.rss", "name": "Nature"},
        {"url": "https://www.science.org/rss/news_current.xml", "name": "Science Magazine"},
        {"url": "https://rsshub.app/arxiv/search_query=cat:cs.LG&sortBy=submittedDate&sortOrder=descending", "name": "arXiv ML Papers"},
    ],
}

# All available topic keys
ALL_TOPICS = list(CURATED_FEEDS.keys())


@dataclass
class SourceRegistry:
    """Registry of pre-configured information sources.

    Zero-config: just pick topics and start fetching.
    """

    rsshub_base: str = "https://rsshub.app"
    max_items_per_source: int = 20
    custom_feeds: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    @property
    def topics(self) -> list[str]:
        """All available topic keys."""
        return list(set(ALL_TOPICS) | set(self.custom_feeds.keys()))

    def by_topics(self, topics: list[str]) -> list[Source]:
        """Get ready-to-fetch sources for the given topics."""
        sources: list[Source] = []
        seen_urls: set[str] = set()

        for topic in topics:
            feeds = CURATED_FEEDS.get(topic, []) + self.custom_feeds.get(topic, [])
            for feed in feeds:
                url = feed["url"]
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append(
                    RssSource(
                        url=url,
                        source_name=feed.get("name", f"rss:{url}"),
                        max_items=self.max_items_per_source,
                    )
                )

        return sources

    def all_sources(self) -> list[Source]:
        """Get all sources across all topics."""
        return self.by_topics(self.topics)

    def hackernews(self, story_type: str = "top", max_items: int = 30) -> HackerNewsSource:
        """Get a Hacker News source (top/new/best/ask/show)."""
        return HackerNewsSource(story_type=story_type, max_items=max_items)

    def search(self, query: str, max_results: int = 10) -> DuckDuckGoSource:
        """Get a DuckDuckGo search source for a query."""
        return DuckDuckGoSource(query=query, max_results=max_results)

    def reddit(self, subreddit: str, max_items: int = 20) -> RssSource:
        """Get a Reddit subreddit source (free RSS)."""
        return RssSource(
            url=f"https://www.reddit.com/r/{subreddit}/.rss",
            source_name=f"reddit:r/{subreddit}",
            max_items=max_items,
        )

    def rsshub(self, route: str, name: str = "") -> RssSource:
        """Get any RSSHub route as a source.

        RSSHub turns almost any website into RSS.
        See https://docs.rsshub.app for available routes.

        Example: registry.rsshub("twitter/user/elikihu") → twitter feed
        """
        url = f"{self.rsshub_base}/{route.lstrip('/')}"
        return RssSource(
            url=url,
            source_name=name or f"rsshub:{route}",
            max_items=self.max_items_per_source,
        )

    def add_feed(self, topic: str, url: str, name: str = "") -> None:
        """Add a custom feed to a topic."""
        if topic not in self.custom_feeds:
            self.custom_feeds[topic] = []
        self.custom_feeds[topic].append({"url": url, "name": name or url})
