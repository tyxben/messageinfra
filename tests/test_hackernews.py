"""Tests for messageinfra.sources.hackernews — HackerNewsSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.hackernews import HN_API, HackerNewsSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_STORY_IDS = [100, 101, 102]

SAMPLE_STORIES = {
    100: {
        "id": 100,
        "type": "story",
        "title": "Show HN: A cool project",
        "url": "https://example.com/cool",
        "text": "",
        "score": 150,
        "by": "alice",
        "descendants": 42,
        "time": 1700000000,
    },
    101: {
        "id": 101,
        "type": "story",
        "title": "Ask HN: What are you working on?",
        "url": "",
        "text": "I am building a tool for...",
        "score": 80,
        "by": "bob",
        "descendants": 20,
        "time": 1700001000,
    },
    102: {
        "id": 102,
        "type": "story",
        "title": "Tech News Article",
        "url": "https://example.com/tech",
        "text": "Some extra text here.",
        "score": 200,
        "by": "charlie",
        "descendants": 100,
        "time": 1700002000,
    },
}


def _mock_hn_routes(
    story_ids: list[int] | None = None,
    stories: dict | None = None,
    story_type: str = "top",
):
    """Set up respx routes for HN API."""
    ids = story_ids if story_ids is not None else SAMPLE_STORY_IDS
    st = stories if stories is not None else SAMPLE_STORIES

    respx.get(f"{HN_API}/{story_type}stories.json").mock(
        return_value=httpx.Response(200, json=ids)
    )
    for sid in ids:
        if sid in st:
            respx.get(f"{HN_API}/item/{sid}.json").mock(
                return_value=httpx.Response(200, json=st[sid])
            )
        else:
            respx.get(f"{HN_API}/item/{sid}.json").mock(
                return_value=httpx.Response(404, text="Not found")
            )


# ---------------------------------------------------------------------------
# HackerNewsSource tests
# ---------------------------------------------------------------------------


class TestHackerNewsSource:
    def test_name_property_default(self):
        src = HackerNewsSource()
        assert src.name == "hackernews:top"

    def test_name_property_custom_story_type(self):
        src = HackerNewsSource(story_type="new")
        assert src.name == "hackernews:new"

    def test_name_property_best(self):
        src = HackerNewsSource(story_type="best")
        assert src.name == "hackernews:best"

    @respx.mock
    async def test_basic_fetch(self):
        _mock_hn_routes()
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        assert len(items) == 3
        assert all(isinstance(i, InfoItem) for i in items)
        await src.close()

    @respx.mock
    async def test_story_with_url(self):
        """Link posts should have URL in content."""
        _mock_hn_routes(story_ids=[100], stories=SAMPLE_STORIES)
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        assert "URL: https://example.com/cool" in items[0].content
        assert items[0].url == "https://example.com/cool"
        assert items[0].title == "Show HN: A cool project"
        await src.close()

    @respx.mock
    async def test_story_without_url_text_post(self):
        """Text posts (Ask HN) should use text as content."""
        _mock_hn_routes(story_ids=[101], stories=SAMPLE_STORIES)
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        assert "I am building a tool for..." in items[0].content
        assert items[0].url == ""
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        _mock_hn_routes(story_ids=[100], stories=SAMPLE_STORIES)
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["hn_id"] == 100
        assert meta["score"] == 150
        assert meta["comments"] == 42
        assert meta["author"] == "alice"
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(f"{HN_API}/topstories.json").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = HackerNewsSource()
        with pytest.raises(SourceError, match="Hacker News API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(f"{HN_API}/topstories.json").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = HackerNewsSource()
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_story_list(self):
        _mock_hn_routes(story_ids=[])
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_malformed_story_data_skipped(self):
        """Stories with wrong type or missing data are skipped."""
        bad_story = {
            "id": 999,
            "type": "comment",  # not a "story"
            "title": "This is a comment",
        }
        respx.get(f"{HN_API}/topstories.json").mock(
            return_value=httpx.Response(200, json=[999])
        )
        respx.get(f"{HN_API}/item/999.json").mock(
            return_value=httpx.Response(200, json=bad_story)
        )
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_null_story_response_skipped(self):
        """If a story endpoint returns a null JSON body, it is skipped."""
        respx.get(f"{HN_API}/topstories.json").mock(
            return_value=httpx.Response(200, json=[888])
        )
        # Simulate the HN API returning JSON `null` for a deleted story
        respx.get(f"{HN_API}/item/888.json").mock(
            return_value=httpx.Response(200, text="null", headers={"content-type": "application/json"})
        )
        src = HackerNewsSource(max_items=10)
        items = await src.fetch()
        # json() returns None, which is falsy, so `if not story` skips it
        assert items == []
        await src.close()

    @respx.mock
    async def test_max_items_limit(self):
        """Should only fetch up to max_items stories."""
        many_ids = list(range(200, 220))
        stories = {}
        for sid in many_ids:
            stories[sid] = {
                "id": sid,
                "type": "story",
                "title": f"Story {sid}",
                "url": f"https://example.com/{sid}",
                "text": "",
                "score": 10,
                "by": "user",
                "descendants": 0,
                "time": 1700000000,
            }
        _mock_hn_routes(story_ids=many_ids, stories=stories)
        src = HackerNewsSource(max_items=5)
        items = await src.fetch()
        assert len(items) == 5
        await src.close()

    @respx.mock
    async def test_story_type_new(self):
        """Fetch 'new' stories uses correct endpoint."""
        _mock_hn_routes(story_ids=[100], stories=SAMPLE_STORIES, story_type="new")
        src = HackerNewsSource(story_type="new", max_items=10)
        items = await src.fetch()
        assert len(items) == 1
        await src.close()

    async def test_close_without_client(self):
        src = HackerNewsSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        _mock_hn_routes(story_ids=[100], stories=SAMPLE_STORIES)
        src = HackerNewsSource(max_items=10)
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None


# ---------------------------------------------------------------------------
# Algolia keyword-search mode (query=...)
# ---------------------------------------------------------------------------

ALGOLIA_API = "https://hn.algolia.com/api/v1/search_by_date"

SAMPLE_ALGOLIA_RESPONSE = {
    "hits": [
        {
            "objectID": "3001",
            "title": "Agent identity is the new IAM frontier",
            "url": "https://example.com/agent-identity",
            "story_text": None,
            "points": 120,
            "num_comments": 55,
            "author": "dave",
            "created_at_i": 1754000000,
        },
        {
            "objectID": "3002",
            "title": "Ask HN: How do you audit AI agent delegation?",
            "url": None,
            "story_text": "We are struggling with...",
            "points": 45,
            "num_comments": 30,
            "author": "erin",
            "created_at_i": 1754100000,
        },
    ]
}


class TestHackerNewsSearch:
    def test_name_property_with_query(self):
        src = HackerNewsSource(query="agent identity")
        assert src.name == "hackernews:search:agent identity"

    def test_name_property_without_query_unchanged(self):
        src = HackerNewsSource(story_type="best")
        assert src.name == "hackernews:best"

    @respx.mock
    async def test_search_fetch(self):
        respx.get(ALGOLIA_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ALGOLIA_RESPONSE)
        )
        src = HackerNewsSource(query="agent identity", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].title == "Agent identity is the new IAM frontier"
        assert items[0].source == "hackernews:search:agent identity"
        assert items[0].metadata["score"] == 120
        assert items[0].metadata["hn_id"] == "3001"
        await src.close()

    @respx.mock
    async def test_search_self_post_uses_hn_url(self):
        respx.get(ALGOLIA_API).mock(
            return_value=httpx.Response(200, json=SAMPLE_ALGOLIA_RESPONSE)
        )
        src = HackerNewsSource(query="agent identity", max_items=10)
        items = await src.fetch()
        assert items[1].url == "https://news.ycombinator.com/item?id=3002"
        assert "We are struggling with" in items[1].content
        await src.close()

    @respx.mock
    async def test_search_error_raises_source_error(self):
        respx.get(ALGOLIA_API).mock(return_value=httpx.Response(500))
        src = HackerNewsSource(query="agent identity")
        with pytest.raises(SourceError, match="Algolia"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_search_empty_hits(self):
        respx.get(ALGOLIA_API).mock(
            return_value=httpx.Response(200, json={"hits": []})
        )
        src = HackerNewsSource(query="nonexistenttopic123")
        items = await src.fetch()
        assert items == []
        await src.close()
