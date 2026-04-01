"""Tests for messageinfra.sources.serper — SerperSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.serper import SERPER_NEWS_URL, SERPER_SEARCH_URL, SerperSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_SEARCH_RESPONSE = {
    "organic": [
        {
            "title": "Result 1",
            "link": "https://example.com/1",
            "snippet": "Some snippet",
            "position": 1,
        },
        {
            "title": "Result 2",
            "link": "https://example.com/2",
            "snippet": "Another snippet",
            "position": 2,
        },
    ],
}

SAMPLE_NEWS_RESPONSE = {
    "news": [
        {
            "title": "News 1",
            "link": "https://example.com/1",
            "snippet": "News snippet",
            "date": "2 hours ago",
            "source": "TechCrunch",
        },
        {
            "title": "News 2",
            "link": "https://example.com/2",
            "snippet": "Another news",
            "date": "5 hours ago",
            "source": "Wired",
        },
    ],
}


# ---------------------------------------------------------------------------
# SerperSource tests
# ---------------------------------------------------------------------------


class TestSerperSource:
    def test_name_property_search(self):
        src = SerperSource(api_key="key", query="AI trends")
        assert src.name == "serper:search:AI trends"

    def test_name_property_news(self):
        src = SerperSource(api_key="key", query="AI trends", search_type="news")
        assert src.name == "serper:news:AI trends"

    def test_invalid_search_type_raises(self):
        with pytest.raises(ValueError, match="search_type must be"):
            SerperSource(api_key="key", query="AI", search_type="images")

    @respx.mock
    async def test_fetch_search(self):
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_SEARCH_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI")
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "Result 1"
        assert items[0].content == "Some snippet"
        assert items[0].url == "https://example.com/1"
        assert items[0].source == "serper:search:AI"
        await src.close()

    @respx.mock
    async def test_fetch_news(self):
        respx.post(SERPER_NEWS_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_NEWS_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI", search_type="news")
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "News 1"
        assert items[0].content == "News snippet"
        assert items[0].url == "https://example.com/1"
        assert items[0].source == "serper:news:AI"
        await src.close()

    @respx.mock
    async def test_search_metadata_position(self):
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_SEARCH_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI")
        items = await src.fetch()
        assert items[0].metadata["position"] == 1
        assert items[1].metadata["position"] == 2
        await src.close()

    @respx.mock
    async def test_news_metadata_date_and_source(self):
        respx.post(SERPER_NEWS_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_NEWS_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI", search_type="news")
        items = await src.fetch()
        assert items[0].metadata["date"] == "2 hours ago"
        assert items[0].metadata["news_source"] == "TechCrunch"
        assert items[1].metadata["news_source"] == "Wired"
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = SerperSource(api_key="key", query="AI")
        with pytest.raises(SourceError, match="Serper API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_http_error_news(self):
        respx.post(SERPER_NEWS_URL).mock(
            return_value=httpx.Response(403, text="Forbidden")
        )
        src = SerperSource(api_key="key", query="AI", search_type="news")
        with pytest.raises(SourceError, match="Serper API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.post(SERPER_SEARCH_URL).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = SerperSource(api_key="key", query="AI")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_search_results(self):
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(200, json={"organic": []})
        )
        src = SerperSource(api_key="key", query="AI")
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_empty_news_results(self):
        respx.post(SERPER_NEWS_URL).mock(
            return_value=httpx.Response(200, json={"news": []})
        )
        src = SerperSource(api_key="key", query="AI", search_type="news")
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_timestamp_is_set(self):
        """Both search and news use datetime.now(utc); just verify it's populated."""
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_SEARCH_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI")
        items = await src.fetch()
        assert items[0].timestamp is not None
        await src.close()

    async def test_close_without_client(self):
        src = SerperSource(api_key="key", query="AI")
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.post(SERPER_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=SAMPLE_SEARCH_RESPONSE)
        )
        src = SerperSource(api_key="key", query="AI")
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
