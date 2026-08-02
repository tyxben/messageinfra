"""Tests for messageinfra.sources.registry — SourceRegistry."""

from __future__ import annotations

import logging

import pytest

from messageinfra.sources.registry import (
    ALL_TOPICS,
    CURATED_FEEDS,
    NATIVE_SOURCES,
    SourceRegistry,
)
from messageinfra.sources.alphavantage import AlphaVantageSource
from messageinfra.sources.arxiv import ArxivSource
from messageinfra.sources.base import Source
from messageinfra.sources.devto import DevToSource
from messageinfra.sources.github import GitHubSource
from messageinfra.sources.hackernews import HackerNewsSource
from messageinfra.sources.lobsters import LobstersSource
from messageinfra.sources.newsapi import NewsApiSource
from messageinfra.sources.reddit import RedditSource
from messageinfra.sources.rss import RssSource
from messageinfra.sources.search import DuckDuckGoSource
from messageinfra.sources.semanticscholar import (
    SemanticScholarRecommendationsSource,
    SemanticScholarSource,
)
from messageinfra.sources.serper import SerperSource
from messageinfra.sources.tavily import TavilySource


def _count_keyless_native(topic: str) -> int:
    """Count native sources for a topic that require no API key."""
    return sum(1 for spec in NATIVE_SOURCES.get(topic, []) if "key" not in spec)


# ---------------------------------------------------------------------------
# SourceRegistry.topics
# ---------------------------------------------------------------------------


class TestRegistryTopics:
    def test_topics_includes_all_curated(self):
        reg = SourceRegistry()
        for topic in ALL_TOPICS:
            assert topic in reg.topics

    def test_topics_includes_custom_feed_topics(self):
        reg = SourceRegistry()
        reg.add_feed("custom_topic", "https://example.com/feed.xml", "Custom")
        assert "custom_topic" in reg.topics

    def test_topics_no_duplicates_with_overlapping_custom(self):
        """Adding a custom feed under an existing topic should not duplicate it."""
        reg = SourceRegistry()
        reg.add_feed("ai", "https://example.com/extra.xml", "Extra AI")
        topic_counts = {}
        for t in reg.topics:
            topic_counts[t] = topic_counts.get(t, 0) + 1
        assert topic_counts["ai"] == 1


# ---------------------------------------------------------------------------
# SourceRegistry.by_topics
# ---------------------------------------------------------------------------


class TestByTopics:
    def test_returns_sources_for_single_topic(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai"])
        expected = len(CURATED_FEEDS["ai"]) + _count_keyless_native("ai")
        assert len(sources) == expected
        for s in sources:
            assert isinstance(s, Source)

    def test_returns_sources_for_multiple_topics(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai", "tech"])
        expected_count = (
            len(CURATED_FEEDS["ai"]) + len(CURATED_FEEDS["tech"])
            + _count_keyless_native("ai") + _count_keyless_native("tech")
        )
        assert len(sources) == expected_count

    def test_deduplicates_urls_across_topics(self):
        """If two topics share the same feed URL, it should appear only once."""
        reg = SourceRegistry()
        # Add same URL to two custom topics
        reg.add_feed("topicA", "https://dupe.example.com/feed", "Dupe Feed")
        reg.add_feed("topicB", "https://dupe.example.com/feed", "Dupe Feed")
        sources = reg.by_topics(["topicA", "topicB"])
        urls = [s.url for s in sources]
        assert urls.count("https://dupe.example.com/feed") == 1

    def test_empty_topic_list_returns_empty(self):
        reg = SourceRegistry()
        sources = reg.by_topics([])
        assert sources == []

    def test_unknown_topic_returns_empty(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["nonexistent_topic_xyz"])
        assert sources == []

    def test_sources_are_source_instances(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["tech"])
        for s in sources:
            assert isinstance(s, Source)
        # RSS portion should still be RssSource
        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        assert len(rss_sources) == len(CURATED_FEEDS["tech"])

    def test_max_items_per_source_is_set(self):
        reg = SourceRegistry(max_items_per_source=15)
        sources = reg.by_topics(["ai"])
        for s in sources:
            # Sources may have explicit lower limits (e.g. github=8)
            assert s.max_items <= 15

    def test_source_names_from_curated_feeds(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai"])
        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        names = [s.name for s in rss_sources]
        expected_names = [f["name"] for f in CURATED_FEEDS["ai"]]
        assert names == expected_names

    def test_agent_safety_topic_has_curated_and_native_sources(self):
        reg = SourceRegistry(source_keys={"serper": "serp", "tavily": "tvly"})
        sources = reg.by_topics(["agent_safety"])

        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        assert [s.name for s in rss_sources] == [
            feed["name"] for feed in CURATED_FEEDS["agent_safety"]
        ]
        names = [s.name for s in sources]
        assert any(name.startswith("arxiv:") for name in names)
        assert any(name.startswith("s2:") for name in names)
        assert any(name.startswith("serper:") for name in names)
        assert any(name.startswith("tavily:") for name in names)

    def test_agent_safety_topic_is_available(self):
        reg = SourceRegistry()
        assert "agent_safety" in reg.topics
        assert "agent_safety" in ALL_TOPICS


# ---------------------------------------------------------------------------
# Domestic (China) feeds
# ---------------------------------------------------------------------------


class TestChinaFeeds:
    def test_china_group_exists_and_is_available(self):
        reg = SourceRegistry()
        assert "china" in CURATED_FEEDS
        assert "china" in reg.topics
        assert "china" in ALL_TOPICS

    def test_china_includes_cn_ai_media_feeds(self):
        """The new Chinese AI-media subgroup is registered under china."""
        names = [feed["name"] for feed in CURATED_FEEDS["china"]]
        assert "机器之心" in names
        assert any(n.startswith("量子位") for n in names)
        # The classic china flashes are still present alongside the AI media.
        assert any("36氪" in n for n in names)

    def test_china_feeds_build_into_rss_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["china"])
        rss_urls = {s.url for s in sources if isinstance(s, RssSource)}
        assert "https://www.jiqizhixin.com/rss" in rss_urls
        assert "https://rsshub.app/qbitai/category/资讯" in rss_urls
        # Every curated china feed is represented.
        for feed in CURATED_FEEDS["china"]:
            assert feed["url"] in rss_urls


# ---------------------------------------------------------------------------
# SourceRegistry.all_sources
# ---------------------------------------------------------------------------


class TestAllSources:
    def test_all_sources_returns_non_empty(self):
        reg = SourceRegistry()
        sources = reg.all_sources()
        assert len(sources) > 0

    def test_all_sources_covers_all_topics(self):
        """All curated feed URLs should appear in all_sources."""
        reg = SourceRegistry()
        sources = reg.all_sources()
        rss_urls = {s.url for s in sources if isinstance(s, RssSource)}
        for topic_feeds in CURATED_FEEDS.values():
            for feed in topic_feeds:
                assert feed["url"] in rss_urls


# ---------------------------------------------------------------------------
# SourceRegistry.hackernews
# ---------------------------------------------------------------------------


class TestHackerNews:
    def test_returns_hackernews_source(self):
        reg = SourceRegistry()
        src = reg.hackernews()
        assert isinstance(src, HackerNewsSource)

    def test_hackernews_default_story_type(self):
        reg = SourceRegistry()
        src = reg.hackernews()
        assert src.story_type == "top"

    def test_hackernews_custom_story_type(self):
        reg = SourceRegistry()
        src = reg.hackernews(story_type="best")
        assert src.story_type == "best"

    def test_hackernews_custom_max_items(self):
        reg = SourceRegistry()
        src = reg.hackernews(max_items=10)
        assert src.max_items == 10


# ---------------------------------------------------------------------------
# SourceRegistry.search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_returns_duckduckgo_source(self):
        reg = SourceRegistry()
        src = reg.search("test query")
        assert isinstance(src, DuckDuckGoSource)

    def test_search_query_set(self):
        reg = SourceRegistry()
        src = reg.search("python asyncio")
        assert src.query == "python asyncio"

    def test_search_max_results(self):
        reg = SourceRegistry()
        src = reg.search("test", max_results=5)
        assert src.max_results == 5


# ---------------------------------------------------------------------------
# SourceRegistry.reddit
# ---------------------------------------------------------------------------


class TestReddit:
    def test_returns_reddit_source(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert isinstance(src, RedditSource)

    def test_reddit_subreddit_correct(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert src.subreddit == "python"

    def test_reddit_name_correct(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert src.name == "reddit:r/python/hot"

    def test_reddit_custom_sort(self):
        reg = SourceRegistry()
        src = reg.reddit("python", sort="top")
        assert src.sort == "top"


# ---------------------------------------------------------------------------
# SourceRegistry.github
# ---------------------------------------------------------------------------


class TestGitHub:
    def test_returns_github_source(self):
        reg = SourceRegistry()
        src = reg.github()
        assert isinstance(src, GitHubSource)

    def test_github_default_mode(self):
        reg = SourceRegistry()
        src = reg.github()
        assert src.mode == "trending"

    def test_github_with_language(self):
        reg = SourceRegistry()
        src = reg.github(language="python")
        assert src.language == "python"

    def test_github_events_mode(self):
        reg = SourceRegistry()
        src = reg.github(mode="events")
        assert src.mode == "events"


# ---------------------------------------------------------------------------
# SourceRegistry.lobsters
# ---------------------------------------------------------------------------


class TestLobsters:
    def test_returns_lobsters_source(self):
        reg = SourceRegistry()
        src = reg.lobsters()
        assert isinstance(src, LobstersSource)

    def test_lobsters_default_feed(self):
        reg = SourceRegistry()
        src = reg.lobsters()
        assert src.feed == "hottest"

    def test_lobsters_with_tag(self):
        reg = SourceRegistry()
        src = reg.lobsters(tag="python")
        assert src.tag == "python"


# ---------------------------------------------------------------------------
# SourceRegistry.devto
# ---------------------------------------------------------------------------


class TestDevTo:
    def test_returns_devto_source(self):
        reg = SourceRegistry()
        src = reg.devto()
        assert isinstance(src, DevToSource)

    def test_devto_with_tag(self):
        reg = SourceRegistry()
        src = reg.devto(tag="python")
        assert src.tag == "python"

    def test_devto_with_state(self):
        reg = SourceRegistry()
        src = reg.devto(state="rising")
        assert src.state == "rising"


# ---------------------------------------------------------------------------
# SourceRegistry.arxiv
# ---------------------------------------------------------------------------


class TestArxiv:
    def test_returns_arxiv_source(self):
        reg = SourceRegistry()
        src = reg.arxiv()
        assert isinstance(src, ArxivSource)

    def test_arxiv_default_query(self):
        reg = SourceRegistry()
        src = reg.arxiv()
        assert src.query == "cat:cs.AI"

    def test_arxiv_custom_query(self):
        reg = SourceRegistry()
        src = reg.arxiv(query="cat:cs.LG")
        assert src.query == "cat:cs.LG"


# ---------------------------------------------------------------------------
# SourceRegistry — API key sources
# ---------------------------------------------------------------------------


class TestApiKeySources:
    def test_newsapi(self):
        reg = SourceRegistry()
        src = reg.newsapi(api_key="test-key", query="AI")
        assert isinstance(src, NewsApiSource)
        assert src.api_key == "test-key"
        assert src.query == "AI"

    def test_tavily(self):
        reg = SourceRegistry()
        src = reg.tavily(api_key="tvly-test", query="AI agents")
        assert isinstance(src, TavilySource)
        assert src.api_key == "tvly-test"
        assert src.query == "AI agents"

    def test_serper(self):
        reg = SourceRegistry()
        src = reg.serper(api_key="serp-key", query="LLM", search_type="news")
        assert isinstance(src, SerperSource)
        assert src.search_type == "news"

    def test_alphavantage(self):
        reg = SourceRegistry()
        src = reg.alphavantage(api_key="av-key", topics="technology", tickers="NVDA")
        assert isinstance(src, AlphaVantageSource)
        assert src.tickers == "NVDA"


# ---------------------------------------------------------------------------
# SourceRegistry.rsshub
# ---------------------------------------------------------------------------


class TestRssHub:
    def test_builds_correct_url(self):
        reg = SourceRegistry()
        src = reg.rsshub("twitter/user/elikihu")
        assert src.url == "https://rsshub.app/twitter/user/elikihu"

    def test_custom_rsshub_base(self):
        reg = SourceRegistry(rsshub_base="https://my-rsshub.example.com")
        src = reg.rsshub("github/trending")
        assert src.url == "https://my-rsshub.example.com/github/trending"

    def test_strips_leading_slash_from_route(self):
        reg = SourceRegistry()
        src = reg.rsshub("/twitter/user/test")
        assert src.url == "https://rsshub.app/twitter/user/test"

    def test_rsshub_custom_name(self):
        reg = SourceRegistry()
        src = reg.rsshub("twitter/user/test", name="Twitter Test")
        assert src.name == "Twitter Test"

    def test_rsshub_default_name(self):
        reg = SourceRegistry()
        src = reg.rsshub("twitter/user/test")
        assert src.name == "rsshub:twitter/user/test"


# ---------------------------------------------------------------------------
# SourceRegistry.add_feed
# ---------------------------------------------------------------------------


class TestAddFeed:
    def test_add_feed_to_new_topic(self):
        reg = SourceRegistry()
        reg.add_feed("my_topic", "https://example.com/rss", "My Feed")
        sources = reg.by_topics(["my_topic"])
        assert len(sources) == 1
        assert sources[0].url == "https://example.com/rss"
        assert sources[0].name == "My Feed"

    def test_add_feed_to_existing_topic(self):
        reg = SourceRegistry()
        original_count = len(reg.by_topics(["ai"]))
        reg.add_feed("ai", "https://example.com/extra-ai.xml", "Extra AI")
        new_count = len(reg.by_topics(["ai"]))
        assert new_count == original_count + 1

    def test_add_feed_default_name_is_url(self):
        reg = SourceRegistry()
        reg.add_feed("test_topic", "https://example.com/rss")
        sources = reg.by_topics(["test_topic"])
        assert sources[0].name == "https://example.com/rss"

    def test_add_multiple_feeds_to_same_topic(self):
        reg = SourceRegistry()
        reg.add_feed("custom", "https://example.com/1", "Feed 1")
        reg.add_feed("custom", "https://example.com/2", "Feed 2")
        sources = reg.by_topics(["custom"])
        assert len(sources) == 2


# ---------------------------------------------------------------------------
# SourceRegistry.fetch_with_health / fetch_concurrent
# ---------------------------------------------------------------------------


class _FakeSource(Source):
    """Minimal Source for exercising the concurrent fetch helpers."""

    def __init__(
        self,
        name: str,
        items: list | None = None,
        error: Exception | None = None,
    ) -> None:
        self._name = name
        self._items = items if items is not None else []
        self._error = error
        self.fetched = False
        self.closed = False

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self):
        self.fetched = True
        if self._error is not None:
            raise self._error
        return self._items

    async def close(self) -> None:
        self.closed = True


def _make_info_item(source: str, content: str):
    from messageinfra.models import InfoItem

    return InfoItem(source=source, content=content, title="t", url="https://x/1")


class TestFetchWithHealth:
    async def test_returns_items_and_health(self):
        a = _FakeSource("alpha", items=[_make_info_item("alpha", "a1"), _make_info_item("alpha", "a2")])
        b = _FakeSource("beta", items=[_make_info_item("beta", "b1")])

        items, health = await SourceRegistry.fetch_with_health([a, b])

        assert len(items) == 3
        assert len(health) == 2
        by_name = {h["source"]: h for h in health}
        assert by_name["alpha"]["ok"] is True
        assert by_name["alpha"]["count"] == 2
        assert by_name["alpha"]["error"] == ""
        assert by_name["beta"]["ok"] is True
        assert by_name["beta"]["count"] == 1
        # ISO-8601 UTC timestamp present
        assert by_name["alpha"]["fetched_at"].endswith("+00:00")
        # Sources were closed
        assert a.closed is True
        assert b.closed is True

    async def test_one_failing_source_does_not_abort_others(self):
        good = _FakeSource("good", items=[_make_info_item("good", "g1")])
        bad = _FakeSource("bad", error=RuntimeError("network down"))
        good2 = _FakeSource("good2", items=[_make_info_item("good2", "g2")])

        items, health = await SourceRegistry.fetch_with_health([good, bad, good2])

        # The two good sources still contribute their items.
        assert len(items) == 2
        contents = {it.content for it in items}
        assert contents == {"g1", "g2"}

        by_name = {h["source"]: h for h in health}
        assert by_name["bad"]["ok"] is False
        assert by_name["bad"]["count"] == 0
        assert "network down" in by_name["bad"]["error"]
        assert by_name["good"]["ok"] is True
        assert by_name["good2"]["ok"] is True
        # Failing source is still closed.
        assert bad.closed is True

    async def test_empty_source_list(self):
        items, health = await SourceRegistry.fetch_with_health([])
        assert items == []
        assert health == []

    async def test_all_sources_fail(self):
        bad1 = _FakeSource("bad1", error=RuntimeError("a"))
        bad2 = _FakeSource("bad2", error=TimeoutError("b"))

        items, health = await SourceRegistry.fetch_with_health([bad1, bad2])

        assert items == []
        assert len(health) == 2
        assert all(h["ok"] is False for h in health)


class TestFetchConcurrentBackCompat:
    async def test_returns_only_items(self):
        """fetch_concurrent preserves its original list[InfoItem] return type."""
        a = _FakeSource("a", items=[_make_info_item("a", "x")])
        b = _FakeSource("b", items=[_make_info_item("b", "y"), _make_info_item("b", "z")])

        result = await SourceRegistry.fetch_concurrent([a, b])

        # A flat list of items — no health tuple leakage.
        assert isinstance(result, list)
        assert len(result) == 3
        for it in result:
            assert hasattr(it, "content")

    async def test_failing_source_skipped(self):
        good = _FakeSource("good", items=[_make_info_item("good", "g")])
        bad = _FakeSource("bad", error=RuntimeError("boom"))

        result = await SourceRegistry.fetch_concurrent([good, bad])

        assert len(result) == 1
        assert result[0].content == "g"


class TestFetchLogRedaction:
    """Log lines must never leak API keys embedded in exception text."""

    async def test_failed_fetch_log_is_redacted(self, caplog):
        secret_error = RuntimeError(
            "Client error '403 Forbidden' for url "
            "'https://newsapi.org/v2/everything?q=ai&apiKey=SECRET123'"
        )
        bad = _FakeSource("newsapi", error=secret_error)

        with caplog.at_level(logging.WARNING, logger="messageinfra.sources.registry"):
            _items, health = await SourceRegistry.fetch_with_health([bad])

        assert "SECRET123" not in caplog.text
        assert "Failed to fetch from newsapi" in caplog.text
        # Health payload stays redacted as before.
        assert "SECRET123" not in health[0]["error"]

    async def test_unexpected_crash_log_is_redacted(self, caplog):
        """The 'crashed unexpectedly' path (BaseException escaping _fetch_one)
        must scrub credentials too."""

        class _CrashError(BaseException):
            pass

        class _CrashyCloseSource(_FakeSource):
            async def close(self) -> None:
                raise _CrashError("close failed: token=SECRET123")

        bad = _CrashyCloseSource("crashy", items=[])

        with caplog.at_level(logging.WARNING, logger="messageinfra.sources.registry"):
            _items, health = await SourceRegistry.fetch_with_health([bad])

        assert "crashed unexpectedly" in caplog.text
        assert "SECRET123" not in caplog.text
        assert "token=<redacted>" in caplog.text
        assert health[0]["ok"] is False
        assert "SECRET123" not in health[0]["error"]


# ---------------------------------------------------------------------------
# Web3 feeds
# ---------------------------------------------------------------------------


class TestWeb3Feeds:
    def test_web3_topic_is_available(self):
        reg = SourceRegistry()
        assert "web3" in CURATED_FEEDS
        assert "web3" in reg.topics
        assert "web3" in ALL_TOPICS

    def test_web3_feeds_build_into_rss_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["web3"])
        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        names = [s.name for s in rss_sources]
        assert names == [f["name"] for f in CURATED_FEEDS["web3"]]
        assert "Ethereum Blog" in names
        assert "SlowMist" in names
        assert "Bitcoin Optech" in names

    def test_web3_feed_urls_unique(self):
        urls = [f["url"] for f in CURATED_FEEDS["web3"]]
        assert len(urls) == len(set(urls))

    def test_web3_native_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["web3"])
        names = [s.name for s in sources]
        assert any(n.startswith("reddit:r/ethereum") for n in names)
        assert any(n.startswith("reddit:r/ethdev") for n in names)
        assert "github:topic:web3" in names


# ---------------------------------------------------------------------------
# World model feeds
# ---------------------------------------------------------------------------


class TestWorldModelFeeds:
    def test_world_model_topic_is_available(self):
        reg = SourceRegistry()
        assert "world_model" in CURATED_FEEDS
        assert "world_model" in reg.topics
        assert "world_model" in ALL_TOPICS

    def test_world_model_feeds_build_into_rss_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["world_model"])
        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        names = [s.name for s in rss_sources]
        assert names == [f["name"] for f in CURATED_FEEDS["world_model"]]
        assert "DeepMind Blog" in names
        assert "arXiv World Model Papers" in names

    def test_world_model_feed_urls_unique(self):
        urls = [f["url"] for f in CURATED_FEEDS["world_model"]]
        assert len(urls) == len(set(urls))

    def test_world_model_native_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["world_model"])
        names = [s.name for s in sources]
        assert any(n.startswith("arxiv:") for n in names)
        assert any(n.startswith("reddit:r/reinforcementlearning") for n in names)
        assert "github:topic:world-model" in names


# ---------------------------------------------------------------------------
# Agent identity & governance feeds
# ---------------------------------------------------------------------------


class TestAgentIdentityFeeds:
    def test_agent_identity_topic_is_available(self):
        reg = SourceRegistry()
        assert "agent_identity" in CURATED_FEEDS
        assert "agent_identity" in reg.topics
        assert "agent_identity" in ALL_TOPICS

    def test_agent_identity_feeds_build_into_rss_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["agent_identity"])
        rss_sources = [s for s in sources if isinstance(s, RssSource)]
        names = [s.name for s in rss_sources]
        assert names == [f["name"] for f in CURATED_FEEDS["agent_identity"]]
        assert "Auth0 Blog" in names
        assert "OpenID Foundation" in names
        assert "SPIFFE Blog" in names

    def test_agent_identity_feed_urls_unique(self):
        urls = [f["url"] for f in CURATED_FEEDS["agent_identity"]]
        assert len(urls) == len(set(urls))

    def test_agent_identity_native_sources(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["agent_identity"])
        names = [s.name for s in sources]
        assert any(n.startswith("arxiv:") for n in names)
        assert any(n.startswith("reddit:r/mcp") for n in names)
        assert any(n.startswith("reddit:r/AI_Agents") for n in names)
        assert "github:topic:verifiable-credentials" in names
        assert "github:topic:agent2agent" in names
        assert "hackernews:search:agent identity" in names


# ---------------------------------------------------------------------------
# Semantic Scholar — optional API key & recommendations source
# ---------------------------------------------------------------------------


class TestSemanticScholarOptionalKey:
    def test_s2_sources_build_without_key(self):
        """optional_key never skips the source — S2 works keyless (low quota)."""
        reg = SourceRegistry()
        names = [s.name for s in reg.by_topics(["ai"])]
        assert any(n.startswith("s2:") for n in names)

    def test_s2_recommend_builds_without_key(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai"])
        rec = [s for s in sources if s.name == "s2rec:ARXIV:2210.03629"]
        assert len(rec) == 1
        assert isinstance(rec[0], SemanticScholarRecommendationsSource)
        assert rec[0].seed == "ARXIV:2210.03629"
        assert rec[0].max_items == 10
        assert rec[0].api_key == ""

    def test_api_key_injected_when_configured(self):
        reg = SourceRegistry(source_keys={"semanticscholar": "s2-key"})
        sources = reg.by_topics(["ai"])
        s2_sources = [
            s
            for s in sources
            if isinstance(
                s, (SemanticScholarSource, SemanticScholarRecommendationsSource)
            )
        ]
        assert s2_sources
        assert all(s.api_key == "s2-key" for s in s2_sources)

    def test_world_model_seed(self):
        reg = SourceRegistry()
        names = [s.name for s in reg.by_topics(["world_model"])]
        assert "s2rec:ARXIV:1803.10122" in names

    def test_agent_identity_seed(self):
        reg = SourceRegistry()
        names = [s.name for s in reg.by_topics(["agent_identity"])]
        assert "s2rec:ARXIV:2501.09674" in names
