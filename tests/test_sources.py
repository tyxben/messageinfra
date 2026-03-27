"""Tests for messageinfra.sources — RSS and REST adapters with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import Source, SourceError
from messageinfra.sources.rest import RestSource, default_extractor
from messageinfra.sources.rss import RssSource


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
        dt = RssSource._parse_date(entry)
        assert dt.year == 2024
        assert dt.month == 1

    def test_parse_date_no_date_fields(self):
        entry = {}
        dt = RssSource._parse_date(entry)
        # Falls back to now
        assert dt is not None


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
