"""Pre-configured source registry — zero-config information channels.

Usage:
    from messageinfra.sources.registry import SourceRegistry

    registry = SourceRegistry()
    sources = registry.by_topics(["ai", "tech"])  # ready-to-fetch sources
    for src in sources:
        items = await src.fetch()
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from ..models import InfoItem
from .alphavantage import AlphaVantageSource
from .arxiv import ArxivSource
from .base import Source
from .devto import DevToSource
from .github import GitHubSource
from .hackernews import HackerNewsSource
from .lobsters import LobstersSource
from .newsapi import NewsApiSource
from .reddit import RedditSource
from .rss import RssSource
from .search import DuckDuckGoSource
from .semanticscholar import SemanticScholarRecommendationsSource, SemanticScholarSource
from .serper import SerperSource
from .tavily import TavilySource

logger = logging.getLogger(__name__)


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
    "agent_safety": [
        {"url": "https://simonwillison.net/atom/everything/", "name": "Simon Willison"},
        {"url": "https://www.lesswrong.com/feed.xml", "name": "LessWrong"},
        {"url": "https://openai.com/blog/rss.xml", "name": "OpenAI Blog"},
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
        # Chinese AI-media subgroup — reputable domestic AI/tech outlets.
        {"url": "https://www.jiqizhixin.com/rss", "name": "机器之心"},
        {"url": "https://rsshub.app/qbitai/category/资讯", "name": "量子位 (via RSSHub)"},
        {"url": "https://www.ithome.com/rss/", "name": "IT之家"},
        {"url": "https://rsshub.app/huxiu/article", "name": "虎嗅 (via RSSHub)"},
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
    "web3": [
        # News
        {"url": "https://decrypt.co/feed", "name": "Decrypt"},
        # Public chains / core research
        {"url": "https://blog.ethereum.org/feed.xml", "name": "Ethereum Blog"},
        {"url": "https://vitalik.eth.limo/feed.xml", "name": "Vitalik Buterin"},
        {"url": "https://bitcoinops.org/feed.xml", "name": "Bitcoin Optech"},
        {"url": "https://medium.com/feed/solana-labs", "name": "Solana Labs"},
        {"url": "https://medium.com/feed/avalancheavax", "name": "Avalanche"},
        # Security / vulnerabilities
        {"url": "https://medium.com/feed/@slowmist", "name": "SlowMist"},
        {"url": "https://blog.trailofbits.com/feed/", "name": "Trail of Bits"},
        # Dev tutorials / learning
        {"url": "https://medium.com/feed/coinmonks", "name": "Coinmonks"},
    ],
    "world_model": [
        # Labs publishing world-model work (Genie, V-JEPA, video models)
        {"url": "https://deepmind.google/blog/rss.xml", "name": "DeepMind Blog"},
        {"url": "https://huggingface.co/blog/feed.xml", "name": "Hugging Face Blog"},
        {"url": "https://rsshub.app/arxiv/search_query=all:%22world%20model%22&sortBy=submittedDate&sortOrder=descending", "name": "arXiv World Model Papers"},
        {"url": "https://www.reddit.com/r/reinforcementlearning/.rss", "name": "r/reinforcementlearning"},
    ],
    "agent_identity": [
        # Agentic identity — vendors shipping agent authN/authZ (verified feeds)
        {"url": "https://auth0.com/blog/rss.xml", "name": "Auth0 Blog"},
        {"url": "https://devblogs.microsoft.com/identity/feed/", "name": "Microsoft Entra Identity"},
        {"url": "https://developer.okta.com/feed.xml", "name": "Okta Developer"},
        # Standards bodies (OAuth/OIDC for agents, A2A authorization)
        {"url": "https://openid.net/feed/", "name": "OpenID Foundation"},
        # Decentralized identity / verifiable credentials
        {"url": "https://indicio.tech/feed/", "name": "Indicio"},
        # Workload identity
        {"url": "https://spiffe.io/blog/index.xml", "name": "SPIFFE Blog"},
        # Identity security analysts / governance frameworks
        {"url": "https://www.kuppingercole.com/rss", "name": "KuppingerCole"},
        {"url": "https://cloudsecurityalliance.org/feed", "name": "Cloud Security Alliance"},
        # Agent security practice (prompt injection, agent privilege abuse, MCP)
        {"url": "https://embracethered.com/blog/index.xml", "name": "Embrace The Red"},
        # Identity vendors / infra
        {"url": "https://workos.com/blog/rss.xml", "name": "WorkOS Blog"},
        {"url": "https://fusionauth.io/blog/feed.xml", "name": "FusionAuth Blog"},
        {"url": "https://github.com/keycloak/keycloak/releases.atom", "name": "Keycloak Releases"},
        # Identity/security media
        {"url": "https://venturebeat.com/category/security/feed/", "name": "VentureBeat Security"},
        {"url": "https://www.darkreading.com/rss.xml", "name": "Dark Reading"},
        # Standards / government
        {"url": "https://www.nist.gov/blogs/cybersecurity-insights/rss.xml", "name": "NIST Cybersecurity Insights"},
        {"url": "https://www.cisa.gov/cybersecurity-advisories/all.xml", "name": "CISA Advisories"},
        # AI governance
        {"url": "https://importai.substack.com/feed", "name": "Import AI"},
    ],
}

# All available topic keys
ALL_TOPICS = list(CURATED_FEEDS.keys())


# ---------------------------------------------------------------------------
# Native (non-RSS) sources per topic — API-based or structured scrapers
# ---------------------------------------------------------------------------

NATIVE_SOURCES: dict[str, list[dict]] = {
    "ai": [
        {"type": "arxiv", "kwargs": {"query": "cat:cs.AI OR cat:cs.CL", "max_items": 15}},
        {"type": "semanticscholar", "kwargs": {"query": "AI agents tool use", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "semanticscholar", "kwargs": {"query": "large language model reasoning", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "s2_recommend", "kwargs": {"seed": "ARXIV:2210.03629", "max_items": 10}, "optional_key": "semanticscholar"},  # ReAct
        {"type": "lobsters", "kwargs": {"tag": "ai", "max_items": 15}},
        {"type": "reddit", "kwargs": {"subreddit": "MachineLearning", "sort": "hot", "max_items": 15}},
        {"type": "devto", "kwargs": {"tag": "ai", "max_items": 15}},
        {"type": "github", "kwargs": {"language": "python", "max_items": 8}},
        {"type": "newsapi", "kwargs": {"query": "artificial intelligence"}, "key": "newsapi"},
        {"type": "tavily", "kwargs": {"query": "latest AI breakthroughs"}, "key": "tavily"},
        {"type": "serper", "kwargs": {"query": "AI agents LLM", "search_type": "news"}, "key": "serper"},
    ],
    "agent_safety": [
        {"type": "arxiv", "kwargs": {"query": 'all:"AI agent" AND (all:safety OR all:security OR all:reliability)', "max_items": 10}},
        {"type": "arxiv", "kwargs": {"query": 'all:"prompt injection" OR all:"tool misuse" OR all:"LLM security"', "max_items": 10}},
        {"type": "semanticscholar", "kwargs": {"query": "AI agent safety reliability prompt injection tool use", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "semanticscholar", "kwargs": {"query": "LLM agent evaluation monitoring failure modes", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "serper", "kwargs": {"query": "AI agent security prompt injection tool misuse", "search_type": "news"}, "key": "serper"},
        {"type": "tavily", "kwargs": {"query": "AI agent reliability monitoring safety prompt injection"}, "key": "tavily"},
    ],
    "tech": [
        {"type": "lobsters", "kwargs": {"feed": "hottest", "max_items": 20}},
        {"type": "reddit", "kwargs": {"subreddit": "programming", "sort": "hot", "max_items": 20}},
        {"type": "devto", "kwargs": {"max_items": 15}},
        {"type": "github", "kwargs": {"max_items": 8}},
        {"type": "serper", "kwargs": {"query": "technology news", "search_type": "news"}, "key": "serper"},
    ],
    "crypto": [
        {"type": "reddit", "kwargs": {"subreddit": "cryptocurrency", "sort": "hot", "max_items": 20}},
        {"type": "alphavantage", "kwargs": {"topics": "blockchain", "max_items": 15}, "key": "alphavantage"},
    ],
    "finance": [
        {"type": "alphavantage", "kwargs": {"topics": "financial_markets,economy_fiscal"}, "key": "alphavantage"},
        {"type": "reddit", "kwargs": {"subreddit": "finance", "sort": "hot", "max_items": 15}},
    ],
    "science": [
        {"type": "arxiv", "kwargs": {"query": "cat:cs.LG OR cat:cs.CV", "max_items": 15}},
        {"type": "semanticscholar", "kwargs": {"query": "machine learning", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "reddit", "kwargs": {"subreddit": "science", "sort": "hot", "max_items": 15}},
    ],
    "opensource": [
        {"type": "github", "kwargs": {"max_items": 20}},
        {"type": "lobsters", "kwargs": {"feed": "hottest", "max_items": 15}},
        {"type": "reddit", "kwargs": {"subreddit": "opensource", "sort": "hot", "max_items": 15}},
    ],
    "web3": [
        {"type": "reddit", "kwargs": {"subreddit": "ethereum", "sort": "hot", "max_items": 15}},
        {"type": "reddit", "kwargs": {"subreddit": "ethdev", "sort": "hot", "max_items": 10}},
        {"type": "reddit", "kwargs": {"subreddit": "CryptoTechnology", "sort": "hot", "max_items": 10}},
        # web3 tech is largely open source — track new repos directly
        {"type": "github", "kwargs": {"language": "solidity", "max_items": 8}},
        {"type": "github", "kwargs": {"query": "topic:web3", "max_items": 10}},
        {"type": "serper", "kwargs": {"query": "web3 smart contract vulnerability exploit", "search_type": "news"}, "key": "serper"},
        {"type": "tavily", "kwargs": {"query": "ethereum layer2 wallet security technology"}, "key": "tavily"},
    ],
    "world_model": [
        {"type": "arxiv", "kwargs": {"query": 'all:"world model" OR all:"world simulator"', "max_items": 15}},
        {"type": "semanticscholar", "kwargs": {"query": "world models video prediction generation", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "semanticscholar", "kwargs": {"query": "world model reinforcement learning planning", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "s2_recommend", "kwargs": {"seed": "ARXIV:1803.10122", "max_items": 10}, "optional_key": "semanticscholar"},  # Ha & Schmidhuber, World Models
        {"type": "reddit", "kwargs": {"subreddit": "reinforcementlearning", "sort": "hot", "max_items": 15}},
        # world-model research is largely open source — track new repos directly
        {"type": "github", "kwargs": {"query": "topic:world-model", "max_items": 10}},
        {"type": "serper", "kwargs": {"query": "world model Genie Sora V-JEPA 世界模型", "search_type": "news"}, "key": "serper"},
        {"type": "tavily", "kwargs": {"query": "world model video generation spatial intelligence"}, "key": "tavily"},
    ],
    "agent_identity": [
        {"type": "arxiv", "kwargs": {"query": 'all:"agentic AI" AND (all:identity OR all:governance)', "max_items": 15}},
        {"type": "arxiv", "kwargs": {"query": 'all:"AI agent" AND (all:authentication OR all:authorization OR all:delegation)', "max_items": 10}},
        {"type": "semanticscholar", "kwargs": {"query": "agentic AI identity governance authentication delegation", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "semanticscholar", "kwargs": {"query": "AI agent authorization OAuth MCP access control", "max_items": 10}, "optional_key": "semanticscholar"},
        {"type": "s2_recommend", "kwargs": {"seed": "ARXIV:2501.09674", "max_items": 10}, "optional_key": "semanticscholar"},  # Authenticated Delegation and Authorized AI Agents
        {"type": "reddit", "kwargs": {"subreddit": "mcp", "sort": "hot", "max_items": 15}},
        {"type": "reddit", "kwargs": {"subreddit": "AI_Agents", "sort": "hot", "max_items": 10}},
        # agent identity tooling is largely open source — track new repos directly
        {"type": "github", "kwargs": {"query": "topic:verifiable-credentials", "max_items": 10}},
        {"type": "github", "kwargs": {"query": "topic:agent2agent", "max_items": 10}},
        # keyword subscriptions on HN (Algolia API — works where reddit JSON is IP-blocked)
        {"type": "hackernews", "kwargs": {"query": "agent identity", "max_items": 10}},
        {"type": "hackernews", "kwargs": {"query": "agentic AI governance", "max_items": 10}},
        {"type": "serper", "kwargs": {"query": "agent identity authentication agentic AI governance OAuth MCP", "search_type": "news"}, "key": "serper"},
        {"type": "tavily", "kwargs": {"query": "agentic AI identity governance delegation audit zero trust"}, "key": "tavily"},
    ],
}


@dataclass
class SourceRegistry:
    """Registry of pre-configured information sources.

    Zero-config: just pick topics and start fetching.
    """

    rsshub_base: str = "https://rsshub.app"
    max_items_per_source: int = 15
    custom_feeds: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    source_keys: dict[str, str] = field(default_factory=dict)

    @property
    def topics(self) -> list[str]:
        """All available topic keys."""
        return list(set(ALL_TOPICS) | set(self.custom_feeds.keys()))

    def _build_native_source(self, spec: dict) -> Source | None:
        """Build a native source from a spec dict.

        Returns None if a required key (``"key"``) is missing.  An
        ``"optional_key"`` is injected when configured but never skips the
        source — e.g. Semantic Scholar works keyless on a low shared quota.
        """
        key_name = spec.get("key")
        if key_name and key_name not in self.source_keys:
            return None  # Skip — API key not configured

        kwargs = dict(spec["kwargs"])
        if key_name:
            kwargs["api_key"] = self.source_keys[key_name]
        else:
            optional_key = spec.get("optional_key")
            if optional_key and optional_key in self.source_keys:
                kwargs["api_key"] = self.source_keys[optional_key]

        # Normalize the "limit" param — different sources use different names
        source_type = spec["type"]
        limit_key = {"tavily": "max_results", "serper": "num"}.get(source_type, "max_items")
        if limit_key not in kwargs:
            kwargs[limit_key] = self.max_items_per_source
        else:
            kwargs[limit_key] = min(kwargs[limit_key], self.max_items_per_source)

        # Map type name to class
        builders = {
            "arxiv": ArxivSource,
            "hackernews": HackerNewsSource,
            "lobsters": LobstersSource,
            "reddit": RedditSource,
            "devto": DevToSource,
            "github": GitHubSource,
            "newsapi": NewsApiSource,
            "tavily": TavilySource,
            "serper": SerperSource,
            "alphavantage": AlphaVantageSource,
            "semanticscholar": SemanticScholarSource,
            "s2_recommend": SemanticScholarRecommendationsSource,
        }
        cls = builders.get(source_type)
        if cls is None:
            return None
        return cls(**kwargs)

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

        # Add native (non-RSS) sources for each topic
        for topic in topics:
            for spec in NATIVE_SOURCES.get(topic, []):
                src = self._build_native_source(spec)
                if src is not None:
                    sources.append(src)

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

    def reddit(self, subreddit: str, sort: str = "hot", max_items: int = 25) -> RedditSource:
        """Get a Reddit subreddit source (structured JSON API)."""
        return RedditSource(subreddit=subreddit, sort=sort, max_items=max_items)

    def github(self, mode: str = "trending", language: str = "", max_items: int = 30) -> GitHubSource:
        """Get a GitHub source (trending repos or public events)."""
        return GitHubSource(mode=mode, language=language, max_items=max_items)

    def lobsters(self, feed: str = "hottest", tag: str = "", max_items: int = 30) -> LobstersSource:
        """Get a Lobste.rs source (curated tech link aggregator)."""
        return LobstersSource(feed=feed, tag=tag, max_items=max_items)

    def devto(self, tag: str = "", state: str = "", max_items: int = 25) -> DevToSource:
        """Get a DEV.to source (developer articles)."""
        return DevToSource(tag=tag, state=state, max_items=max_items)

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

    # ------------------------------------------------------------------
    # Sources requiring API keys (free tiers)
    # ------------------------------------------------------------------

    def arxiv(self, query: str = "cat:cs.AI", max_items: int = 20) -> ArxivSource:
        """Get an ArXiv paper source (free, no key)."""
        return ArxivSource(query=query, max_items=max_items)

    def newsapi(self, api_key: str, query: str = "", category: str = "", max_items: int = 25) -> NewsApiSource:
        """Get a NewsAPI source (100 req/day free). Key: newsapi.org"""
        return NewsApiSource(api_key=api_key, query=query, category=category, max_items=max_items)

    def tavily(self, api_key: str, query: str = "", max_results: int = 10) -> TavilySource:
        """Get a Tavily AI search source (1000 req/month free). Key: tavily.com"""
        return TavilySource(api_key=api_key, query=query, max_results=max_results)

    def serper(self, api_key: str, query: str = "", search_type: str = "search", num: int = 10) -> SerperSource:
        """Get a Serper Google Search source (2500 req/month free). Key: serper.dev"""
        return SerperSource(api_key=api_key, query=query, search_type=search_type, num=num)

    def alphavantage(self, api_key: str, topics: str = "technology", tickers: str = "") -> AlphaVantageSource:
        """Get an Alpha Vantage financial news source (25 req/day free). Key: alphavantage.co"""
        return AlphaVantageSource(api_key=api_key, topics=topics, tickers=tickers)

    # ------------------------------------------------------------------
    # Custom feeds
    # ------------------------------------------------------------------

    def add_feed(self, topic: str, url: str, name: str = "") -> None:
        """Add a custom feed to a topic."""
        if topic not in self.custom_feeds:
            self.custom_feeds[topic] = []
        self.custom_feeds[topic].append({"url": url, "name": name or url})

    # ------------------------------------------------------------------
    # Concurrent fetch helper
    # ------------------------------------------------------------------

    @staticmethod
    async def fetch_concurrent(sources: list[Source]) -> list[InfoItem]:
        """Fetch from multiple sources concurrently, with error handling.

        Returns all successfully fetched items. Failed sources are logged and skipped.
        """
        items, _health = await SourceRegistry.fetch_with_health(sources)
        return items

    @staticmethod
    async def fetch_with_health(
        sources: list[Source],
    ) -> tuple[list[InfoItem], list[dict]]:
        """Fetch concurrently while capturing per-source health metadata.

        Returns ``(items, health)`` where *items* is the flattened list of
        successfully fetched items (identical to :meth:`fetch_concurrent`)
        and *health* is a list of per-source dicts with keys ``source``,
        ``ok``, ``count``, ``error``, and ``fetched_at`` (ISO-8601 UTC).
        """
        import re
        from datetime import datetime, timezone

        def _safe_error(exc: BaseException) -> str:
            """Client-safe error string with URLs/credentials redacted.

            Raw exception text can embed request URLs carrying API keys
            (NewsAPI / AlphaVantage put the key in the query string), so this
            is surfaced via /api/v1/sources only after scrubbing.
            """
            msg = re.sub(r"https?://\S+", "<url>", str(exc))
            msg = re.sub(
                r"(?i)(api[_-]?key|token|secret|password)=[^\s&]+",
                r"\1=<redacted>",
                msg,
            ).strip()[:200]
            return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

        async def _fetch_one(src: Source) -> tuple[list[InfoItem], dict]:
            health = {
                "source": src.name,
                "ok": True,
                "count": 0,
                "error": "",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                items = await src.fetch()
                health["count"] = len(items)
                return items, health
            except Exception as exc:
                logger.warning("Failed to fetch from %s: %s", src.name, exc)
                health["ok"] = False
                health["error"] = _safe_error(exc)
                health["fetched_at"] = datetime.now(timezone.utc).isoformat()
                return [], health
            finally:
                # A source's close() must never sink the whole batch.
                try:
                    await src.close()
                except Exception as close_exc:
                    logger.warning("Error closing source %s: %s", src.name, close_exc)

        results = await asyncio.gather(
            *[_fetch_one(s) for s in sources], return_exceptions=True
        )
        all_items: list[InfoItem] = []
        health_list: list[dict] = []
        for src, res in zip(sources, results):
            if isinstance(res, BaseException):
                # _fetch_one shouldn't raise (it guards fetch + close), but keep
                # the batch alive even if it ever does.
                logger.warning("Source %s crashed unexpectedly: %s", src.name, res)
                health_list.append({
                    "source": src.name,
                    "ok": False,
                    "count": 0,
                    "error": _safe_error(res),
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                })
                continue
            items, health = res
            all_items.extend(items)
            health_list.append(health)
        return all_items, health_list
