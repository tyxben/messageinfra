"""Tests for Semantic Scholar source."""
import pytest
from unittest.mock import AsyncMock, MagicMock
import httpx

from messageinfra.sources.semanticscholar import SemanticScholarSource


class TestSemanticScholarSource:
    def test_name(self):
        src = SemanticScholarSource(query="AI agents")
        assert src.name == "s2:AI agents"

    def test_default_query(self):
        src = SemanticScholarSource()
        assert src.query == "AI agents"

    @pytest.mark.asyncio
    async def test_fetch_parses_response(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {
                    "title": "Test Paper",
                    "abstract": "This paper presents...",
                    "url": "https://semanticscholar.org/paper/123",
                    "year": 2025,
                    "citationCount": 42,
                    "influentialCitationCount": 5,
                    "venue": "NeurIPS",
                    "authors": [{"name": "Alice"}, {"name": "Bob"}],
                    "tldr": {"text": "A new method for X"},
                    "publicationDate": "2025-01-15",
                    "externalIds": {"ArXiv": "2501.12345"},
                }
            ]
        }
        mock_response.status_code = 200

        src = SemanticScholarSource(query="test", max_items=5)
        src._request_with_retry = AsyncMock(return_value=mock_response)

        items = await src.fetch()
        assert len(items) == 1
        assert items[0].title == "Test Paper"
        assert items[0].metadata["citations"] == 42
        assert items[0].metadata["paper"] is True
        assert "TLDR: A new method for X" in items[0].content

    @pytest.mark.asyncio
    async def test_fetch_skips_items_without_abstract(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {"title": "No Abstract", "abstract": None, "url": ""},
                {
                    "title": "Has Abstract",
                    "abstract": "Content here",
                    "url": "http://example.com",
                    "authors": [],
                    "publicationDate": "2025-01-01",
                    "externalIds": {},
                },
            ]
        }
        mock_response.status_code = 200

        src = SemanticScholarSource()
        src._request_with_retry = AsyncMock(return_value=mock_response)

        items = await src.fetch()
        assert len(items) == 1
        assert items[0].title == "Has Abstract"

    @pytest.mark.asyncio
    async def test_fetch_empty_response(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": []}
        mock_response.status_code = 200

        src = SemanticScholarSource()
        src._request_with_retry = AsyncMock(return_value=mock_response)

        items = await src.fetch()
        assert items == []

    @pytest.mark.asyncio
    async def test_fetch_uses_arxiv_url_fallback(self):
        """When url is empty but ArXiv ID exists, build arxiv URL."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {
                    "title": "ArXiv Paper",
                    "abstract": "Some abstract.",
                    "url": "",
                    "year": 2025,
                    "citationCount": 10,
                    "influentialCitationCount": 1,
                    "venue": "",
                    "authors": [{"name": "Charlie"}],
                    "tldr": None,
                    "publicationDate": "2025-03-01",
                    "externalIds": {"ArXiv": "2503.99999"},
                }
            ]
        }
        mock_response.status_code = 200

        src = SemanticScholarSource()
        src._request_with_retry = AsyncMock(return_value=mock_response)

        items = await src.fetch()
        assert len(items) == 1
        assert items[0].url == "https://arxiv.org/abs/2503.99999"
        assert items[0].metadata["arxiv_id"] == "2503.99999"

    @pytest.mark.asyncio
    async def test_fetch_api_error_raises_source_error(self):
        src = SemanticScholarSource()
        src._request_with_retry = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "429", request=MagicMock(), response=MagicMock()
            )
        )

        from messageinfra.sources.base import SourceError

        with pytest.raises(SourceError, match="Semantic Scholar API failed"):
            await src.fetch()

    @pytest.mark.asyncio
    async def test_fetch_authors_truncated_to_five(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {
                    "title": "Many Authors",
                    "abstract": "Paper with many authors.",
                    "url": "http://example.com",
                    "year": 2025,
                    "citationCount": 0,
                    "influentialCitationCount": 0,
                    "venue": "ICML",
                    "authors": [{"name": f"Author{i}"} for i in range(10)],
                    "tldr": None,
                    "publicationDate": "2025-06-01",
                    "externalIds": {},
                }
            ]
        }
        mock_response.status_code = 200

        src = SemanticScholarSource()
        src._request_with_retry = AsyncMock(return_value=mock_response)

        items = await src.fetch()
        assert len(items) == 1
        authors = items[0].metadata["authors"]
        # Only first 5 authors should be included
        assert "Author0" in authors
        assert "Author4" in authors
        assert "Author5" not in authors
