"""Tests for messageinfra.sources — RSS and REST adapters with mocked HTTP."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import BaseHTTPSource, Source, SourceError
from messageinfra.sources.rest import RestSource, default_extractor
from messageinfra.sources.rss import RssSource
from messageinfra.sources._dateutil import parse_date


# ---------------------------------------------------------------------------
# RSS feed fixtures
# ---------------------------------------------------------------------------

SAMPLE_RSS = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>Article One</title>
      <link>https://example.com/1</link>
      <description>First article content.</description>
      <pubDate>Mon, 01 Jan 2024 12:00:00 GMT</pubDate>
      <author>Alice</author>
    </item>
    <item>
      <title>Article Two</title>
      <link>https://example.com/2</link>
      <description><![CDATA[<p>Second article <b>with HTML</b>.</p>]]></description>
      <pubDate>Tue, 02 Jan 2024 12:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

EMPTY_RSS = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Empty</title></channel></rss>
"""

MALFORMED_XML = "<rss><channel><title>Broken</"


# ---------------------------------------------------------------------------
# RssSource
# ---------------------------------------------------------------------------


class TestRssSource:
    @respx.mock
    async def test_fetch_basic(self):
        respx.get("https://feed.test/rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_RSS)
        )
        src = RssSource("https://feed.test/rss", source_name="test-rss")
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].title == "Article One"
        assert items[0].source == "test-rss"
        assert items[0].url == "https://example.com/1"
        assert "First article" in items[0].content

    @respx.mock
    async def test_html_stripped_from_content(self):
        respx.get("https://feed.test/rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_RSS)
        )
        src = RssSource("https://feed.test/rss")
        items = await src.fetch()
        # Second item has HTML in description
        assert "<p>" not in items[1].content
        assert "<b>" not in items[1].content
        assert "Second article" in items[1].content

    @respx.mock
    async def test_empty_feed(self):
        respx.get("https://feed.test/empty").mock(
            return_value=httpx.Response(200, text=EMPTY_RSS)
        )
        src = RssSource("https://feed.test/empty")
        items = await src.fetch()
        assert items == []

    @respx.mock
    async def test_malformed_xml_returns_empty(self):
        respx.get("https://feed.test/bad").mock(
            return_value=httpx.Response(200, text=MALFORMED_XML)
        )
        src = RssSource("https://feed.test/bad")
        items = await src.fetch()
        # feedparser is lenient; may return empty entries
        assert isinstance(items, list)

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get("https://feed.test/fail").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = RssSource("https://feed.test/fail")
        with pytest.raises(SourceError, match="Failed to fetch"):
            await src.fetch()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get("https://feed.test/down").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = RssSource("https://feed.test/down")
        with pytest.raises(SourceError):
            await src.fetch()

    @respx.mock
    async def test_max_items_limit(self):
        # Build RSS with many items
        entries = "\n".join(
            f"<item><title>Item {i}</title><description>Content {i}</description></item>"
            for i in range(100)
        )
        big_rss = f'<?xml version="1.0"?><rss version="2.0"><channel><title>Big</title>{entries}</channel></rss>'
        respx.get("https://feed.test/big").mock(
            return_value=httpx.Response(200, text=big_rss)
        )
        src = RssSource("https://feed.test/big", max_items=5)
        items = await src.fetch()
        assert len(items) == 5

    def test_name_property_default(self):
        src = RssSource("https://example.com/feed.xml")
        assert "rss:" in src.name

    def test_name_property_custom(self):
        src = RssSource("https://example.com/feed.xml", source_name="my-feed")
        assert src.name == "my-feed"

    @respx.mock
    async def test_metadata_contains_feed_title(self):
        respx.get("https://feed.test/rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_RSS)
        )
        src = RssSource("https://feed.test/rss")
        items = await src.fetch()
        assert items[0].metadata["feed_title"] == "Test Feed"
        assert items[0].metadata["author"] == "Alice"

    async def test_close_without_client(self):
        src = RssSource("https://example.com/feed")
        await src.close()  # should not raise

    def test_parse_date_iso_format(self):
        entry = {"published": "2024-01-15T10:00:00Z"}
        dt = parse_date(None, "published", "updated", "created", entry=entry)
        assert dt.year == 2024
        assert dt.month == 1

    def test_parse_date_no_date_fields(self):
        entry = {}
        dt = parse_date(None, "published", "updated", "created", entry=entry)
        # Falls back to now
        assert dt is not None


# ---------------------------------------------------------------------------
# BaseHTTPSource._ensure_client
# ---------------------------------------------------------------------------


class TestBaseHTTPSourceClient:
    """Verify _ensure_client returns the same client and honours kwargs."""

    def test_ensure_client_returns_same_instance(self):
        src = RssSource("https://example.com/feed")
        c1 = src._ensure_client()
        c2 = src._ensure_client()
        assert c1 is c2, "_ensure_client() should return the same client on repeated calls"

    def test_client_kwargs_applied(self):
        """Client kwargs passed via __init__ are forwarded to httpx.AsyncClient."""

        class _TestSource(BaseHTTPSource):
            @property
            def name(self) -> str:
                return "test"

            async def fetch(self):
                return []

        src = _TestSource(timeout=10, headers={"X-Custom": "val"}, follow_redirects=True)
        client = src._ensure_client()
        assert client.headers.get("X-Custom") == "val"
        assert client.timeout.connect == 10
        # follow_redirects is set at client level
        assert client.follow_redirects is True

    async def test_close_resets_client(self):
        src = RssSource("https://example.com/feed")
        src._ensure_client()
        assert src._client is not None
        await src.close()
        assert src._client is None


# ---------------------------------------------------------------------------
# REST default_extractor
# ---------------------------------------------------------------------------


class TestDefaultExtractor:
    def test_list_of_objects(self):
        data = [
            {"content": "Hello", "title": "T1"},
            {"content": "World", "title": "T2"},
        ]
        items = default_extractor(data, "test")
        assert len(items) == 2
        assert items[0].content == "Hello"

    def test_dict_with_items_key(self):
        data = {"items": [{"content": "Hello"}]}
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_dict_with_data_key(self):
        data = {"data": [{"content": "Hello"}]}
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_dict_with_results_key(self):
        data = {"results": [{"text": "Hello"}]}
        items = default_extractor(data, "test")
        assert len(items) == 1
        assert items[0].content == "Hello"

    def test_single_dict_object(self):
        data = {"content": "Solo item", "title": "T"}
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_dict_without_known_wrapper_wraps_to_list(self):
        data = {"body": "Something"}
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_non_list_non_dict_returns_empty(self):
        items = default_extractor("just a string", "test")
        assert items == []

    def test_list_with_non_dict_entries_skipped(self):
        data = [{"content": "ok"}, "not a dict", 42]
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_objects_without_content_skipped(self):
        data = [{"title": "no content field"}, {"content": "has content"}]
        items = default_extractor(data, "test")
        assert len(items) == 1

    def test_empty_list(self):
        items = default_extractor([], "test")
        assert items == []

    def test_text_field_used_as_content(self):
        data = [{"text": "Text content"}]
        items = default_extractor(data, "test")
        assert items[0].content == "Text content"

    def test_body_field_used_as_content(self):
        data = [{"body": "Body content"}]
        items = default_extractor(data, "test")
        assert items[0].content == "Body content"


# ---------------------------------------------------------------------------
# RestSource
# ---------------------------------------------------------------------------


class TestRestSource:
    @respx.mock
    async def test_fetch_get_basic(self):
        data = [{"content": "Hello", "title": "T1"}]
        respx.get("https://api.test/items").mock(
            return_value=httpx.Response(200, json=data)
        )
        src = RestSource("https://api.test/items", source_name="test-api")
        items = await src.fetch()
        assert len(items) == 1
        assert items[0].content == "Hello"
        assert items[0].source == "test-api"

    @respx.mock
    async def test_fetch_post(self):
        data = {"data": [{"content": "Response"}]}
        respx.post("https://api.test/search").mock(
            return_value=httpx.Response(200, json=data)
        )
        src = RestSource(
            "https://api.test/search",
            method="POST",
            body={"query": "test"},
        )
        items = await src.fetch()
        assert len(items) == 1

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get("https://api.test/fail").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        src = RestSource("https://api.test/fail")
        with pytest.raises(SourceError, match="REST request failed"):
            await src.fetch()

    @respx.mock
    async def test_invalid_json_raises_source_error(self):
        respx.get("https://api.test/badjson").mock(
            return_value=httpx.Response(200, text="not json {{{")
        )
        src = RestSource("https://api.test/badjson")
        with pytest.raises(SourceError, match="Invalid JSON"):
            await src.fetch()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get("https://api.test/down").mock(
            side_effect=httpx.ConnectError("refused")
        )
        src = RestSource("https://api.test/down")
        with pytest.raises(SourceError):
            await src.fetch()

    @respx.mock
    async def test_empty_response_returns_empty(self):
        respx.get("https://api.test/empty").mock(
            return_value=httpx.Response(200, json=[])
        )
        src = RestSource("https://api.test/empty")
        items = await src.fetch()
        assert items == []

    @respx.mock
    async def test_max_items_limit(self):
        data = [{"content": f"item {i}"} for i in range(100)]
        respx.get("https://api.test/many").mock(
            return_value=httpx.Response(200, json=data)
        )
        src = RestSource("https://api.test/many", max_items=3)
        items = await src.fetch()
        assert len(items) == 3

    @respx.mock
    async def test_custom_extractor(self):
        def custom(data, name):
            return [InfoItem(source=name, content=data["message"])]

        respx.get("https://api.test/custom").mock(
            return_value=httpx.Response(200, json={"message": "Custom!"})
        )
        src = RestSource("https://api.test/custom", extractor=custom)
        items = await src.fetch()
        assert len(items) == 1
        assert items[0].content == "Custom!"

    async def test_unsupported_method_raises(self):
        src = RestSource("https://api.test/x", method="DELETE")
        with pytest.raises(SourceError, match="Unsupported method"):
            await src.fetch()

    def test_name_property_default(self):
        src = RestSource("https://api.test/items")
        assert "rest:" in src.name

    def test_name_property_custom(self):
        src = RestSource("https://api.test/items", source_name="my-api")
        assert src.name == "my-api"

    @respx.mock
    async def test_headers_and_params_sent(self):
        route = respx.get("https://api.test/auth").mock(
            return_value=httpx.Response(200, json=[{"content": "ok"}])
        )
        src = RestSource(
            "https://api.test/auth",
            headers={"Authorization": "Bearer tok"},
            params={"page": "1"},
        )
        items = await src.fetch()
        assert len(items) == 1
        # Verify the request was made (respx would fail if route not matched)
        assert route.called


# ---------------------------------------------------------------------------
# _request_with_retry (BaseHTTPSource)
# ---------------------------------------------------------------------------


class _DummySource(BaseHTTPSource):
    """Minimal concrete subclass for testing retry logic."""

    @property
    def name(self) -> str:
        return "dummy"

    async def fetch(self) -> list[InfoItem]:
        return []


class TestRequestWithRetry:
    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_retry_on_429(self, mock_sleep):
        """429 on first attempt, 200 on retry -> success."""
        route = respx.get("https://api.test/limited").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "1"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        src = _DummySource()
        resp = await src._request_with_retry("GET", "https://api.test/limited")
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert route.call_count == 2
        mock_sleep.assert_called_once()

    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_retry_on_500(self, mock_sleep):
        """500 on first attempt, 200 on retry -> success."""
        route = respx.get("https://api.test/error").mock(
            side_effect=[
                httpx.Response(500, text="Internal Server Error"),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        src = _DummySource()
        resp = await src._request_with_retry("GET", "https://api.test/error")
        assert resp.status_code == 200
        assert route.call_count == 2
        mock_sleep.assert_called_once()

    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_no_retry_on_success(self, mock_sleep):
        """200 on first attempt -> no retry at all."""
        route = respx.get("https://api.test/ok").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        src = _DummySource()
        resp = await src._request_with_retry("GET", "https://api.test/ok")
        assert resp.status_code == 200
        assert route.call_count == 1
        mock_sleep.assert_not_called()

    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_max_retries_exceeded(self, mock_sleep):
        """Always 500 -> raises HTTPStatusError after exhausting retries."""
        respx.get("https://api.test/down").mock(
            return_value=httpx.Response(500, text="Server Error")
        )
        src = _DummySource()
        with pytest.raises(httpx.HTTPStatusError):
            await src._request_with_retry(
                "GET", "https://api.test/down", max_retries=2
            )

    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_retry_after_header_capped_at_5(self, mock_sleep):
        """Retry-After value above 5 is capped to 5 seconds."""
        respx.get("https://api.test/slow").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "60"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        src = _DummySource()
        resp = await src._request_with_retry("GET", "https://api.test/slow")
        assert resp.status_code == 200
        # sleep should have been called with min(60, 5) = 5
        mock_sleep.assert_called_once_with(5)

    @respx.mock
    @patch("messageinfra.sources.base.asyncio.sleep", return_value=None)
    async def test_retry_on_connection_error(self, mock_sleep):
        """Connection error on first attempt, success on retry."""
        route = respx.get("https://api.test/flaky").mock(
            side_effect=[
                httpx.ConnectError("connection refused"),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        src = _DummySource()
        resp = await src._request_with_retry("GET", "https://api.test/flaky")
        assert resp.status_code == 200
        assert route.call_count == 2
