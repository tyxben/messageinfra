"""Tests for messageinfra.sources.alphavantage — AlphaVantageSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.alphavantage import ALPHAVANTAGE_API, AlphaVantageSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_RESPONSE = {
    "feed": [
        {
            "title": "Tech Rally",
            "url": "https://example.com/1",
            "summary": "Markets up...",
            "source": "CNBC",
            "time_published": "20240115T103000",
            "overall_sentiment_score": 0.15,
            "overall_sentiment_label": "Somewhat-Bullish",
            "topics": [{"topic": "Technology", "relevance_score": "0.9"}],
            "ticker_sentiment": [],
        },
    ],
}

SAMPLE_MULTI = {
    "feed": [
        {
            "title": "Tech Rally",
            "url": "https://example.com/1",
            "summary": "Markets up...",
            "source": "CNBC",
            "time_published": "20240115T103000",
            "overall_sentiment_score": 0.15,
            "overall_sentiment_label": "Somewhat-Bullish",
            "topics": [{"topic": "Technology", "relevance_score": "0.9"}],
            "ticker_sentiment": [],
        },
        {
            "title": "Earnings Beat",
            "url": "https://example.com/2",
            "summary": "Q4 earnings exceeded...",
            "source": "Bloomberg",
            "time_published": "20240115T120000",
            "overall_sentiment_score": 0.30,
            "overall_sentiment_label": "Bullish",
            "topics": [{"topic": "Earnings", "relevance_score": "0.8"}],
            "ticker_sentiment": [{"ticker": "AAPL", "ticker_sentiment_score": "0.25"}],
        },
    ],
}


# ---------------------------------------------------------------------------
# AlphaVantageSource tests
# ---------------------------------------------------------------------------


class TestAlphaVantageSource:
    def test_name_property(self):
        src = AlphaVantageSource(api_key="key", topics="technology")
        assert src.name == "alphavantage:technology"

    def test_name_property_custom_topic(self):
        src = AlphaVantageSource(api_key="key", topics="earnings")
        assert src.name == "alphavantage:earnings"

    def test_build_url_without_tickers(self):
        src = AlphaVantageSource(api_key="test-key", topics="technology", max_items=10)
        url = src._build_url()
        assert url.startswith(ALPHAVANTAGE_API)
        assert "function=NEWS_SENTIMENT" in url
        assert "topics=technology" in url
        assert "limit=10" in url
        assert "apikey=test-key" in url
        assert "tickers=" not in url

    def test_build_url_with_tickers(self):
        src = AlphaVantageSource(
            api_key="test-key", topics="technology", tickers="AAPL,MSFT"
        )
        url = src._build_url()
        assert "tickers=AAPL,MSFT" in url

    @respx.mock
    async def test_fetch_basic(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        assert len(items) == 1
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "Tech Rally"
        assert items[0].content == "Markets up..."
        assert items[0].url == "https://example.com/1"
        assert items[0].source == "alphavantage:technology"
        await src.close()

    @respx.mock
    async def test_fetch_multiple(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_MULTI)
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        assert len(items) == 2
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["news_source"] == "CNBC"
        assert meta["sentiment_score"] == 0.15
        assert meta["sentiment_label"] == "Somewhat-Bullish"
        assert meta["topics"] == [{"topic": "Technology", "relevance_score": "0.9"}]
        assert meta["tickers"] == []
        await src.close()

    @respx.mock
    async def test_timestamp_parsing(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        assert ts.hour == 10
        assert ts.minute == 30
        await src.close()

    @respx.mock
    async def test_timestamp_fallback_empty(self):
        """Entry with no time_published should fall back to now()."""
        resp = {
            "feed": [
                {
                    "title": "No Time",
                    "url": "https://example.com/x",
                    "summary": "...",
                    "source": "Test",
                    "time_published": "",
                    "overall_sentiment_score": 0,
                    "overall_sentiment_label": "",
                    "topics": [],
                    "ticker_sentiment": [],
                },
            ],
        }
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=resp)
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        assert items[0].timestamp is not None
        await src.close()

    @respx.mock
    async def test_error_message_response(self):
        """API error message in response body should raise SourceError."""
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(
                200,
                json={"Error Message": "Invalid API call."},
            )
        )
        src = AlphaVantageSource(api_key="bad-key")
        with pytest.raises(SourceError, match="Alpha Vantage API error"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_rate_limit_note_response(self):
        """Rate-limit Note in response body should raise SourceError."""
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(
                200,
                json={
                    "Note": "Thank you for using Alpha Vantage! Our standard API call frequency is 25 calls per day."
                },
            )
        )
        src = AlphaVantageSource(api_key="key")
        with pytest.raises(SourceError, match="Alpha Vantage rate limit"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = AlphaVantageSource(api_key="key")
        with pytest.raises(SourceError, match="Alpha Vantage API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = AlphaVantageSource(api_key="key")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_feed(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json={"feed": []})
        )
        src = AlphaVantageSource(api_key="key")
        items = await src.fetch()
        assert items == []
        await src.close()

    async def test_close_without_client(self):
        src = AlphaVantageSource(api_key="key")
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(url__startswith=ALPHAVANTAGE_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_RESPONSE)
        )
        src = AlphaVantageSource(api_key="key")
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
