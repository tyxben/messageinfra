"""Tests for messageinfra.sources.registry — SourceRegistry."""

from __future__ import annotations

import pytest

from messageinfra.sources.registry import (
    ALL_TOPICS,
    CURATED_FEEDS,
    SourceRegistry,
)
from messageinfra.sources.base import Source
from messageinfra.sources.hackernews import HackerNewsSource
from messageinfra.sources.rss import RssSource
from messageinfra.sources.search import DuckDuckGoSource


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
        assert len(sources) == len(CURATED_FEEDS["ai"])
        for s in sources:
            assert isinstance(s, Source)

    def test_returns_sources_for_multiple_topics(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai", "tech"])
        expected_count = len(CURATED_FEEDS["ai"]) + len(CURATED_FEEDS["tech"])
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

    def test_sources_are_rss_source_instances(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["tech"])
        for s in sources:
            assert isinstance(s, RssSource)

    def test_max_items_per_source_is_set(self):
        reg = SourceRegistry(max_items_per_source=15)
        sources = reg.by_topics(["ai"])
        for s in sources:
            assert s.max_items == 15

    def test_source_names_from_curated_feeds(self):
        reg = SourceRegistry()
        sources = reg.by_topics(["ai"])
        names = [s.name for s in sources]
        expected_names = [f["name"] for f in CURATED_FEEDS["ai"]]
        assert names == expected_names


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
        source_urls = {s.url for s in sources}
        for topic_feeds in CURATED_FEEDS.values():
            for feed in topic_feeds:
                assert feed["url"] in source_urls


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
    def test_returns_rss_source(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert isinstance(src, RssSource)

    def test_reddit_url_correct(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert src.url == "https://www.reddit.com/r/python/.rss"

    def test_reddit_name_correct(self):
        reg = SourceRegistry()
        src = reg.reddit("python")
        assert src.name == "reddit:r/python"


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
