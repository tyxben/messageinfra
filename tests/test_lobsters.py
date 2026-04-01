"""Tests for messageinfra.sources.lobsters — LobstersSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.lobsters import LOBSTERS_BASE, LobstersSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_STORIES = [
    {
        "short_id": "abc123",
        "title": "Cool Project",
        "url": "https://example.com/cool",
        "description": "",
        "score": 42,
        "comment_count": 10,
        "tags": ["python", "ai"],
        "submitter_user": {"username": "alice"},
        "created_at": "2024-01-15T10:30:00.000-06:00",
        "comments_url": "https://lobste.rs/s/abc123/cool_project",
    },
    {
        "short_id": "def456",
        "title": "Text Post About Rust",
        "url": "https://example.com/rust",
        "description": "Rust is great for systems programming.",
        "score": 88,
        "comment_count": 25,
        "tags": ["rust", "systems"],
        "submitter_user": {"username": "bob"},
        "created_at": "2024-01-15T11:00:00.000-06:00",
        "comments_url": "https://lobste.rs/s/def456/text_post_about_rust",
    },
]


# ---------------------------------------------------------------------------
# LobstersSource tests
# ---------------------------------------------------------------------------


class TestLobstersSource:
    def test_name_property_hottest(self):
        src = LobstersSource(feed="hottest")
        assert src.name == "lobsters:hottest"

    def test_name_property_newest(self):
        src = LobstersSource(feed="newest")
        assert src.name == "lobsters:newest"

    def test_name_property_tag(self):
        src = LobstersSource(tag="python")
        assert src.name == "lobsters:t/python"

    @respx.mock
    async def test_fetch_hottest_basic(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_STORIES)
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "Cool Project"
        assert items[0].source == "lobsters:hottest"
        await src.close()

    @respx.mock
    async def test_fetch_newest(self):
        respx.get(f"{LOBSTERS_BASE}/newest.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_STORIES)
        )
        src = LobstersSource(feed="newest", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        await src.close()

    @respx.mock
    async def test_fetch_by_tag(self):
        respx.get(f"{LOBSTERS_BASE}/t/python.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_STORIES)
        )
        src = LobstersSource(tag="python", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        assert src.name == "lobsters:t/python"
        await src.close()

    @respx.mock
    async def test_content_link_post(self):
        """Story with url but no description should use title + URL as content."""
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=[SAMPLE_STORIES[0]])
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        # Empty description + has url => content is "title\n\nURL: url"
        assert "URL: https://example.com/cool" in items[0].content
        assert items[0].url == "https://example.com/cool"
        await src.close()

    @respx.mock
    async def test_content_text_post(self):
        """Story with description and url should use description + URL."""
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=[SAMPLE_STORIES[1]])
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        assert "Rust is great for systems programming." in items[0].content
        assert "URL: https://example.com/rust" in items[0].content
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=[SAMPLE_STORIES[0]])
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["score"] == 42
        assert meta["comment_count"] == 10
        assert meta["tags"] == ["python", "ai"]
        assert meta["submitter"] == "alice"
        assert meta["comments_url"] == "https://lobste.rs/s/abc123/cool_project"
        assert meta["short_id"] == "abc123"
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = LobstersSource(feed="hottest")
        with pytest.raises(SourceError, match="Lobste.rs API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = LobstersSource(feed="hottest")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_results(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=[])
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_max_items_limit(self):
        """Should only return up to max_items stories."""
        many_stories = [
            {
                "short_id": f"id{i}",
                "title": f"Story {i}",
                "url": f"https://example.com/{i}",
                "description": "",
                "score": i,
                "comment_count": 0,
                "tags": [],
                "submitter_user": {"username": "user"},
                "created_at": "2024-01-15T10:30:00.000-06:00",
                "comments_url": f"https://lobste.rs/s/id{i}",
            }
            for i in range(20)
        ]
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=many_stories)
        )
        src = LobstersSource(feed="hottest", max_items=5)
        items = await src.fetch()
        assert len(items) == 5
        await src.close()

    @respx.mock
    async def test_timestamp_parsed(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=[SAMPLE_STORIES[0]])
        )
        src = LobstersSource(feed="hottest", max_items=10)
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        await src.close()

    async def test_close_without_client(self):
        src = LobstersSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(f"{LOBSTERS_BASE}/hottest.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_STORIES)
        )
        src = LobstersSource(feed="hottest", max_items=10)
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
