"""Tests for messageinfra.sources.newsapi — NewsApiSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.newsapi import (
    NEWSAPI_EVERYTHING,
    NEWSAPI_HEADLINES,
    NewsApiSource,
)


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_RESPONSE = {
    "status": "ok",
    "totalResults": 1,
    "articles": [
        {
            "source": {"id": None, "name": "TechCrunch"},
            "author": "Alice",
            "title": "AI Breakthrough",
            "description": "A new model...",
            "url": "https://example.com/1",
            "publishedAt": "2024-01-15T10:30:00Z",
            "content": "Full content...",
        },
    ],
}

SAMPLE_MULTI = {
    "status": "ok",
    "totalResults": 2,
    "articles": [
        {
            "source": {"id": None, "name": "TechCrunch"},
            "author": "Alice",
            "title": "AI Breakthrough",
            "description": "A new model...",
            "url": "https://example.com/1",
            "publishedAt": "2024-01-15T10:30:00Z",
            "content": "Full content...",
        },
        {
            "source": {"id": None, "name": "Wired"},
            "author": "Bob",
            "title": "Quantum Computing Update",
            "description": "Qubits are improving...",
            "url": "https://example.com/2",
            "publishedAt": "2024-01-14T08:00:00Z",
            "content": "Detailed content...",
        },
    ],
}


# ---------------------------------------------------------------------------
# NewsApiSource tests
# ---------------------------------------------------------------------------


class TestNewsApiSource:
    def test_name_property_query(self):
        src = NewsApiSource(api_key="key", query="AI")
        assert src.name == "newsapi:AI"

    def test_name_property_category(self):
        src = NewsApiSource(api_key="key", category="technology")
        assert src.name == "newsapi:technology"

    def test_name_property_headlines(self):
        src = NewsApiSource(api_key="key")
        assert src.name == "newsapi:headlines"

    def test_build_url_everything(self):
        """Query set => uses everything endpoint."""
        src = NewsApiSource(api_key="test-key", query="AI", max_items=10)
        url = src._build_url()
        assert url.startswith(NEWSAPI_EVERYTHING)
        assert "q=AI" in url
        assert "apiKey=test-key" in url
        assert "pageSize=10" in url
        assert "sortBy=publishedAt" in url
        assert "language=en" in url

    def test_build_url_headlines(self):
        """No query => uses headlines endpoint."""
        src = NewsApiSource(api_key="test-key", country="us", max_items=5)
        url = src._build_url()
        assert url.startswith(NEWSAPI_HEADLINES)
        assert "apiKey=test-key" in url
        assert "pageSize=5" in url
        assert "country=us" in url

    def test_build_url_headlines_with_category(self):
        src = NewsApiSource(api_key="test-key", category="technology")
        url = src._build_url()
        assert url.startswith(NEWSAPI_HEADLINES)
        assert "category=technology" in url

    @respx.mock
    async def test_fetch_basic(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = NewsApiSource(api_key="key", query="AI", max_items=25)
        items = await src.fetch()
        assert len(items) == 1
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "AI Breakthrough"
        assert items[0].content == "A new model..."
        assert items[0].url == "https://example.com/1"
        assert items[0].source == "newsapi:AI"
        await src.close()

    @respx.mock
    async def test_fetch_headlines(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=SAMPLE_MULTI)
        )
        src = NewsApiSource(api_key="key", max_items=25)
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].source == "newsapi:headlines"
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = NewsApiSource(api_key="key", query="AI")
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["news_source"] == "TechCrunch"
        assert meta["author"] == "Alice"
        await src.close()

    @respx.mock
    async def test_timestamp_parsed(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = NewsApiSource(api_key="key", query="AI")
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        await src.close()

    @respx.mock
    async def test_error_status_response(self):
        """Non-ok status in JSON body should raise SourceError."""
        error_resp = {
            "status": "error",
            "code": "apiKeyInvalid",
            "message": "Your API key is invalid.",
        }
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=error_resp)
        )
        src = NewsApiSource(api_key="bad-key", query="AI")
        with pytest.raises(SourceError, match="NewsAPI error"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = NewsApiSource(api_key="key", query="AI")
        with pytest.raises(SourceError, match="NewsAPI request failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = NewsApiSource(api_key="key", query="AI")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_articles(self):
        empty_resp = {"status": "ok", "totalResults": 0, "articles": []}
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=empty_resp)
        )
        src = NewsApiSource(api_key="key", query="AI")
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_article_without_description_uses_content(self):
        """If description is None, should fall back to content field."""
        resp = {
            "status": "ok",
            "totalResults": 1,
            "articles": [
                {
                    "source": {"id": None, "name": "Test"},
                    "author": None,
                    "title": "Fallback Test",
                    "description": None,
                    "url": "https://example.com/fb",
                    "publishedAt": "2024-01-15T10:00:00Z",
                    "content": "Fallback content here",
                },
            ],
        }
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=resp)
        )
        src = NewsApiSource(api_key="key", query="test")
        items = await src.fetch()
        assert items[0].content == "Fallback content here"
        await src.close()

    async def test_close_without_client(self):
        src = NewsApiSource(api_key="key")
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(url__startswith="https://newsapi.org/v2/").mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = NewsApiSource(api_key="key", query="AI")
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
