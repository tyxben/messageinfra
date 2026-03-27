"""Tests for messageinfra.sources.search — DuckDuckGoSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.search import DDG_HTML_URL, DuckDuckGoSource


# ---------------------------------------------------------------------------
# Sample DDG HTML response
# ---------------------------------------------------------------------------

SAMPLE_DDG_HTML = """\
<html>
<body>
<div class="result results_links results_links_deep web-result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle1&rut=abc">
    First <b>Result</b> Title
  </a>
  <a class="result__snippet">This is the first snippet about <b>testing</b>.</a>
</div>
<div class="result results_links results_links_deep web-result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle2&rut=def">
    Second Result Title
  </a>
  <a class="result__snippet">This is the second snippet with details.</a>
</div>
<div class="result results_links results_links_deep web-result">
  <a class="result__a" href="https://direct-url.example.com/page">
    Direct URL Result
  </a>
  <a class="result__snippet">A result with a direct URL, no uddg redirect.</a>
</div>
</body>
</html>
"""

EMPTY_DDG_HTML = """\
<html>
<body>
<div class="no-results">No results found.</div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# DuckDuckGoSource tests
# ---------------------------------------------------------------------------


class TestDuckDuckGoSource:
    def test_name_property(self):
        src = DuckDuckGoSource(query="python asyncio")
        assert src.name == "search:python asyncio"

    @respx.mock
    async def test_basic_search(self):
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test query", max_results=10)
        items = await src.fetch()
        assert len(items) == 3
        assert all(isinstance(i, InfoItem) for i in items)

    @respx.mock
    async def test_url_extraction_from_ddg_redirect(self):
        """URLs with uddg= parameter should be decoded to the actual URL."""
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test")
        items = await src.fetch()
        assert items[0].url == "https://example.com/article1"
        assert items[1].url == "https://example.com/article2"

    @respx.mock
    async def test_direct_url_preserved(self):
        """URLs without uddg= should be kept as-is."""
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test")
        items = await src.fetch()
        assert items[2].url == "https://direct-url.example.com/page"

    @respx.mock
    async def test_html_stripping_in_results(self):
        """HTML tags in titles and snippets should be stripped."""
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test")
        items = await src.fetch()
        # Title should have HTML <b> tags stripped
        assert "<b>" not in items[0].title
        assert "First Result Title" == items[0].title
        # Snippet should have HTML tags stripped
        assert "<b>" not in items[0].content
        assert "testing" in items[0].content

    @respx.mock
    async def test_empty_results(self):
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=EMPTY_DDG_HTML)
        )
        src = DuckDuckGoSource(query="xyznonexistent")
        items = await src.fetch()
        assert items == []

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        src = DuckDuckGoSource(query="test")
        with pytest.raises(SourceError, match="DuckDuckGo search failed"):
            await src.fetch()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.post(DDG_HTML_URL).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = DuckDuckGoSource(query="test")
        with pytest.raises(SourceError):
            await src.fetch()

    @respx.mock
    async def test_max_results_limit(self):
        """Should only return up to max_results items."""
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test", max_results=1)
        items = await src.fetch()
        assert len(items) == 1

    @respx.mock
    async def test_metadata_contains_query(self):
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="my search query")
        items = await src.fetch()
        for item in items:
            assert item.metadata["query"] == "my search query"

    @respx.mock
    async def test_source_name_in_items(self):
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query="test")
        items = await src.fetch()
        for item in items:
            assert item.source == "search:test"

    @respx.mock
    async def test_query_with_special_characters(self):
        """Queries with special characters should work without errors."""
        respx.post(DDG_HTML_URL).mock(
            return_value=httpx.Response(200, text=SAMPLE_DDG_HTML)
        )
        src = DuckDuckGoSource(query='python "async" & <io>')
        items = await src.fetch()
        assert len(items) == 3
        assert items[0].metadata["query"] == 'python "async" & <io>'

    def test_parse_results_empty_string(self):
        """_parse_results with empty HTML returns empty list."""
        src = DuckDuckGoSource(query="test")
        items = src._parse_results("")
        assert items == []

    def test_parse_results_no_match_pattern(self):
        """HTML without matching result patterns returns empty list."""
        src = DuckDuckGoSource(query="test")
        items = src._parse_results("<html><body>No results here</body></html>")
        assert items == []
