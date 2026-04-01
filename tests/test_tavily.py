"""Tests for messageinfra.sources.tavily — TavilySource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.tavily import TAVILY_API, TavilySource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_RESPONSE = {
    "answer": "AI is advancing...",
    "results": [
        {
            "title": "AI News",
            "url": "https://example.com/1",
            "content": "Latest AI developments",
            "score": 0.95,
            "published_date": "2024-01-15",
        },
    ],
}

SAMPLE_NO_ANSWER = {
    "results": [
        {
            "title": "AI News",
            "url": "https://example.com/1",
            "content": "Latest AI developments",
            "score": 0.95,
            "published_date": "2024-01-15",
        },
    ],
}

SAMPLE_MULTI = {
    "answer": "Summary here",
    "results": [
        {
            "title": "Result 1",
            "url": "https://example.com/1",
            "content": "Content 1",
            "score": 0.90,
            "published_date": "2024-01-15",
        },
        {
            "title": "Result 2",
            "url": "https://example.com/2",
            "content": "Content 2",
            "score": 0.85,
            "published_date": "2024-01-14",
        },
    ],
}


# ---------------------------------------------------------------------------
# TavilySource tests
# ---------------------------------------------------------------------------


class TestTavilySource:
    def test_name_property(self):
        src = TavilySource(api_key="key", query="AI trends")
        assert src.name == "tavily:AI trends"

    @respx.mock
    async def test_fetch_basic(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI")
        items = await src.fetch()
        # 1 answer + 1 result = 2
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        await src.close()

    @respx.mock
    async def test_ai_answer_prepended(self):
        """When include_answer=True and answer present, it is prepended."""
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI", include_answer=True)
        items = await src.fetch()
        assert items[0].title == "Tavily AI Answer"
        assert items[0].content == "AI is advancing..."
        assert items[0].url == ""
        await src.close()

    @respx.mock
    async def test_no_answer_when_disabled(self):
        """When include_answer=False, no AI answer item is created even if response has one."""
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI", include_answer=False)
        items = await src.fetch()
        # Only the 1 result, no answer item
        assert len(items) == 1
        assert items[0].title == "AI News"
        await src.close()

    @respx.mock
    async def test_no_answer_in_response(self):
        """When include_answer=True but response has no 'answer' key."""
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_NO_ANSWER)
        )
        src = TavilySource(api_key="key", query="AI", include_answer=True)
        items = await src.fetch()
        assert len(items) == 1
        assert items[0].title == "AI News"
        await src.close()

    @respx.mock
    async def test_result_fields(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI")
        items = await src.fetch()
        result = items[1]  # skip answer item
        assert result.title == "AI News"
        assert result.content == "Latest AI developments"
        assert result.url == "https://example.com/1"
        assert result.source == "tavily:AI"
        await src.close()

    @respx.mock
    async def test_metadata_score(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI")
        items = await src.fetch()
        result = items[1]  # skip answer item
        assert result.metadata["relevance_score"] == 0.95
        await src.close()

    @respx.mock
    async def test_timestamp_parsed(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI")
        items = await src.fetch()
        result = items[1]
        ts = result.timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        await src.close()

    @respx.mock
    async def test_timestamp_fallback_invalid_date(self):
        """Invalid published_date should fall back to now()."""
        resp = {
            "results": [
                {
                    "title": "Test",
                    "url": "https://example.com",
                    "content": "...",
                    "score": 0.5,
                    "published_date": "not-a-date",
                },
            ],
        }
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=resp)
        )
        src = TavilySource(api_key="key", query="test", include_answer=False)
        items = await src.fetch()
        assert len(items) == 1
        # Should not crash — ts is datetime.now(utc)
        assert items[0].timestamp is not None
        await src.close()

    @respx.mock
    async def test_multiple_results(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_MULTI)
        )
        src = TavilySource(api_key="key", query="AI")
        items = await src.fetch()
        # 1 answer + 2 results = 3
        assert len(items) == 3
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = TavilySource(api_key="key", query="AI")
        with pytest.raises(SourceError, match="Tavily API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.post(TAVILY_API).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = TavilySource(api_key="key", query="AI")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_results(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        src = TavilySource(api_key="key", query="AI", include_answer=False)
        items = await src.fetch()
        assert items == []
        await src.close()

    async def test_close_without_client(self):
        src = TavilySource(api_key="key", query="AI")
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.post(TAVILY_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = TavilySource(api_key="key", query="AI")
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
