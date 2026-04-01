"""Tests for messageinfra.sources.devto — DevToSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.devto import DEVTO_API, DevToSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_ARTICLES = [
    {
        "id": 123,
        "title": "Getting Started with Python",
        "description": "A beginner guide to Python",
        "url": "https://dev.to/alice/getting-started-python",
        "published_at": "2024-01-15T10:30:00Z",
        "tag_list": ["python", "tutorial"],
        "positive_reactions_count": 42,
        "comments_count": 10,
        "reading_time_minutes": 5,
        "user": {"username": "alice", "name": "Alice Smith"},
    },
    {
        "id": 456,
        "title": "Rust for Web Development",
        "description": "How to use Rust with WASM",
        "url": "https://dev.to/bob/rust-web",
        "published_at": "2024-01-14T08:00:00Z",
        "tag_list": ["rust", "webdev", "wasm"],
        "positive_reactions_count": 100,
        "comments_count": 25,
        "reading_time_minutes": 12,
        "user": {"username": "bob", "name": "Bob Jones"},
    },
]


# ---------------------------------------------------------------------------
# DevToSource tests
# ---------------------------------------------------------------------------


class TestDevToSource:
    def test_name_property_default(self):
        src = DevToSource()
        assert src.name == "devto:top"

    def test_name_property_tag(self):
        src = DevToSource(tag="python")
        assert src.name == "devto:python"

    def test_name_property_state(self):
        src = DevToSource(state="rising")
        assert src.name == "devto:rising"

    def test_build_url_default(self):
        src = DevToSource(max_items=25)
        url = src._build_url()
        assert url.startswith(DEVTO_API)
        assert "per_page=25" in url
        assert "top=7" in url
        assert "tag=" not in url
        assert "state=" not in url

    def test_build_url_tag(self):
        src = DevToSource(tag="python", max_items=10)
        url = src._build_url()
        assert "tag=python" in url
        assert "top=7" in url
        assert "per_page=10" in url

    def test_build_url_state(self):
        """When state is set, tag and top should NOT be added."""
        src = DevToSource(state="rising", max_items=15)
        url = src._build_url()
        assert "state=rising" in url
        assert "per_page=15" in url
        assert "top=" not in url
        assert "tag=" not in url

    @respx.mock
    async def test_fetch_basic(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "Getting Started with Python"
        assert items[0].source == "devto:top"
        assert items[0].content == "A beginner guide to Python"
        await src.close()

    @respx.mock
    async def test_fetch_with_tag(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(tag="python", max_items=25)
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].source == "devto:python"
        await src.close()

    @respx.mock
    async def test_fetch_with_state(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(state="rising", max_items=25)
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].source == "devto:rising"
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["reactions"] == 42
        assert meta["comments"] == 10
        assert meta["reading_time"] == 5
        assert meta["tags"] == ["python", "tutorial"]
        assert meta["author"] == "alice"
        assert meta["author_name"] == "Alice Smith"
        await src.close()

    @respx.mock
    async def test_url_populated(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        assert items[0].url == "https://dev.to/alice/getting-started-python"
        await src.close()

    @respx.mock
    async def test_timestamp_parsed(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = DevToSource()
        with pytest.raises(SourceError, match="DEV.to API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(DEVTO_API).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = DevToSource()
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_results(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=[])
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_article_without_user(self):
        """Articles with null/missing user should not crash."""
        article = {
            "id": 789,
            "title": "No Author",
            "description": "Anonymous post",
            "url": "https://dev.to/anon/no-author",
            "published_at": "2024-01-15T10:00:00Z",
            "tag_list": [],
            "positive_reactions_count": 0,
            "comments_count": 0,
            "reading_time_minutes": 1,
            "user": None,
        }
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=[article])
        )
        src = DevToSource(max_items=25)
        items = await src.fetch()
        assert len(items) == 1
        assert items[0].metadata["author"] == ""
        assert items[0].metadata["author_name"] == ""
        await src.close()

    async def test_close_without_client(self):
        src = DevToSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(DEVTO_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ARTICLES)
        )
        src = DevToSource(max_items=25)
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
