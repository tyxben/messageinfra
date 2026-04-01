"""Tests for messageinfra.sources.arxiv — ArxivSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.arxiv import ARXIV_API, ArxivSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_ARXIV_ATOM = '''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <title>Attention Is All You Need Revisited</title>
    <summary>We revisit the transformer architecture and propose improvements...</summary>
    <published>2024-01-15T10:00:00Z</published>
    <link href="http://arxiv.org/abs/2401.12345v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v1" rel="related" type="application/pdf"/>
    <author><name>Alice Smith</name></author>
    <author><name>Bob Jones</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
    <category term="cs.LG"/>
  </entry>
</feed>'''

SAMPLE_MULTI_ATOM = '''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <title>Paper One</title>
    <summary>Abstract one.</summary>
    <published>2024-01-15T10:00:00Z</published>
    <link href="http://arxiv.org/abs/2401.12345v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v1" rel="related" type="application/pdf"/>
    <author><name>Alice</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.67890v1</id>
    <title>Paper Two</title>
    <summary>Abstract two.</summary>
    <published>2024-01-14T08:00:00Z</published>
    <link href="http://arxiv.org/abs/2401.67890v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.67890v1" rel="related" type="application/pdf"/>
    <author><name>Bob</name></author>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/>
  </entry>
</feed>'''

SAMPLE_WHITESPACE_ATOM = '''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.99999v1</id>
    <title>  Lots   of
    whitespace   here  </title>
    <summary>  This   has
    many   spaces   and   newlines  </summary>
    <published>2024-01-15T10:00:00Z</published>
    <link href="http://arxiv.org/abs/2401.99999v1" rel="alternate" type="text/html"/>
    <author><name>Test Author</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
  </entry>
</feed>'''

SAMPLE_EMPTY_ATOM = '''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>'''


# ---------------------------------------------------------------------------
# ArxivSource tests
# ---------------------------------------------------------------------------


class TestArxivSource:
    def test_name_property(self):
        src = ArxivSource(query="cat:cs.AI")
        assert src.name == "arxiv:cat:cs.AI"

    def test_name_property_custom_query(self):
        src = ArxivSource(query="all:transformer+AND+all:attention")
        assert src.name == "arxiv:all:transformer+AND+all:attention"

    @respx.mock
    async def test_fetch_basic(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(
                200,
                text=SAMPLE_ARXIV_ATOM,
                headers={"content-type": "application/atom+xml"},
            )
        )
        src = ArxivSource(query="cat:cs.AI", max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].source == "arxiv:cat:cs.AI"
        await src.close()

    @respx.mock
    async def test_title_cleaned(self):
        """Title should have whitespace collapsed."""
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_WHITESPACE_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].title == "Lots of whitespace here"
        await src.close()

    @respx.mock
    async def test_abstract_cleaned(self):
        """Abstract should have whitespace collapsed."""
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_WHITESPACE_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].content == "This has many spaces and newlines"
        await src.close()

    @respx.mock
    async def test_authors_joined(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].metadata["authors"] == "Alice Smith, Bob Jones"
        await src.close()

    @respx.mock
    async def test_categories_extracted(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        cats = items[0].metadata["categories"]
        assert "cs.AI" in cats
        assert "cs.LG" in cats
        await src.close()

    @respx.mock
    async def test_primary_category(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].metadata["primary_category"] == "cs.AI"
        await src.close()

    @respx.mock
    async def test_pdf_url_extracted(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].metadata["pdf_url"] == "http://arxiv.org/pdf/2401.12345v1"
        await src.close()

    @respx.mock
    async def test_arxiv_id_extracted(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].metadata["arxiv_id"] == "2401.12345"
        await src.close()

    @respx.mock
    async def test_url_is_abs_page(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items[0].url == "http://arxiv.org/abs/2401.12345v1"
        await src.close()

    @respx.mock
    async def test_timestamp_parsed(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2024
        assert ts.month == 1
        assert ts.day == 15
        await src.close()

    @respx.mock
    async def test_multiple_entries(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_MULTI_ATOM)
        )
        src = ArxivSource(max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].title == "Paper One"
        assert items[1].title == "Paper Two"
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = ArxivSource()
        with pytest.raises(SourceError, match="ArXiv API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(ARXIV_API).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = ArxivSource()
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_feed(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_EMPTY_ATOM)
        )
        src = ArxivSource()
        items = await src.fetch()
        assert items == []
        await src.close()

    async def test_close_without_client(self):
        src = ArxivSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(ARXIV_API).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARXIV_ATOM)
        )
        src = ArxivSource()
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None
