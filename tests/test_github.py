"""Tests for messageinfra.sources.github — GitHubSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.github import GH_API, GitHubSource, INTERESTING_EVENTS


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_TRENDING_RESPONSE = {
    "total_count": 2,
    "items": [
        {
            "full_name": "user/repo",
            "description": "A cool tool",
            "language": "Python",
            "stargazers_count": 100,
            "forks_count": 20,
            "html_url": "https://github.com/user/repo",
            "owner": {"login": "user"},
            "open_issues_count": 5,
            "created_at": "2024-01-15T10:00:00Z",
        },
        {
            "full_name": "org/project",
            "description": "Another project",
            "language": "Rust",
            "stargazers_count": 500,
            "forks_count": 80,
            "html_url": "https://github.com/org/project",
            "owner": {"login": "org"},
            "open_issues_count": 12,
            "created_at": "2024-01-14T08:00:00Z",
        },
    ],
}

SAMPLE_EVENTS = [
    {
        "type": "PushEvent",
        "actor": {"login": "alice"},
        "repo": {"name": "alice/proj"},
        "payload": {"commits": [{"message": "fix bug"}]},
        "created_at": "2024-01-15T10:00:00Z",
    },
    {
        "type": "IssuesEvent",
        "actor": {"login": "bob"},
        "repo": {"name": "bob/lib"},
        "payload": {},
        "created_at": "2024-01-15T11:00:00Z",
    },
    {
        "type": "WatchEvent",
        "actor": {"login": "carol"},
        "repo": {"name": "carol/tool"},
        "payload": {},
        "created_at": "2024-01-15T12:00:00Z",
    },
]


# ---------------------------------------------------------------------------
# GitHubSource tests
# ---------------------------------------------------------------------------


class TestGitHubSource:
    def test_name_property_trending(self):
        src = GitHubSource(mode="trending")
        assert src.name == "github:trending"

    def test_name_property_events(self):
        src = GitHubSource(mode="events")
        assert src.name == "github:events"

    @respx.mock
    async def test_fetch_trending_basic(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(mode="trending", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "user/repo"
        assert items[0].source == "github:trending"
        assert "A cool tool" in items[0].content
        await src.close()

    @respx.mock
    async def test_fetch_trending_with_language(self):
        """Language filter should be passed in the query."""
        route = respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(mode="trending", language="python", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        # Verify the request was made with language in query params
        # URL is percent-encoded so colon becomes %3A
        request = route.calls[0].request
        url_str = str(request.url)
        assert "language%3Apython" in url_str or "language:python" in url_str
        await src.close()

    @respx.mock
    async def test_fetch_events_basic(self):
        respx.get(f"{GH_API}/events").mock(
            return_value=httpx.Response(200, json=SAMPLE_EVENTS)
        )
        src = GitHubSource(mode="events", max_items=10)
        items = await src.fetch()
        # IssuesEvent is not in INTERESTING_EVENTS, so only 2 items
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].source == "github:events"
        await src.close()

    @respx.mock
    async def test_fetch_events_filters_uninteresting(self):
        """Events not in INTERESTING_EVENTS should be skipped."""
        events = [
            {
                "type": "IssuesEvent",
                "actor": {"login": "bob"},
                "repo": {"name": "bob/lib"},
                "payload": {},
                "created_at": "2024-01-15T11:00:00Z",
            },
            {
                "type": "PullRequestEvent",
                "actor": {"login": "dave"},
                "repo": {"name": "dave/app"},
                "payload": {},
                "created_at": "2024-01-15T12:00:00Z",
            },
        ]
        respx.get(f"{GH_API}/events").mock(
            return_value=httpx.Response(200, json=events)
        )
        src = GitHubSource(mode="events", max_items=10)
        items = await src.fetch()
        assert items == []
        await src.close()

    @respx.mock
    async def test_trending_metadata(self):
        """Trending items should have stars/forks/language/owner in metadata."""
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(mode="trending", max_items=10)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["stars"] == 100
        assert meta["forks"] == 20
        assert meta["language"] == "Python"
        assert meta["owner"] == "user"
        assert meta["open_issues"] == 5
        await src.close()

    @respx.mock
    async def test_events_metadata(self):
        """Event items should have event_type/actor/repo in metadata."""
        respx.get(f"{GH_API}/events").mock(
            return_value=httpx.Response(200, json=SAMPLE_EVENTS)
        )
        src = GitHubSource(mode="events", max_items=10)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["event_type"] == "PushEvent"
        assert meta["actor"] == "alice"
        assert meta["repo"] == "alice/proj"
        await src.close()

    @respx.mock
    async def test_push_event_content(self):
        """PushEvent should show commit messages in content."""
        respx.get(f"{GH_API}/events").mock(
            return_value=httpx.Response(200, json=SAMPLE_EVENTS)
        )
        src = GitHubSource(mode="events", max_items=10)
        items = await src.fetch()
        assert "fix bug" in items[0].content
        assert "alice pushed" in items[0].content
        await src.close()

    @respx.mock
    async def test_trending_url_populated(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(mode="trending", max_items=10)
        items = await src.fetch()
        assert items[0].url == "https://github.com/user/repo"
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = GitHubSource(mode="trending")
        with pytest.raises(SourceError, match="GitHub API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = GitHubSource(mode="trending")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_results(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json={"total_count": 0, "items": []})
        )
        src = GitHubSource(mode="trending", max_items=10)
        items = await src.fetch()
        assert items == []
        await src.close()

    async def test_unknown_mode_raises(self):
        src = GitHubSource(mode="unknown")
        with pytest.raises(SourceError, match="Unknown GitHub mode"):
            await src.fetch()

    async def test_close_without_client(self):
        src = GitHubSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(mode="trending", max_items=10)
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None


class TestQueryParam:
    def test_name_property_query(self):
        src = GitHubSource(query="topic:web3")
        assert src.name == "github:topic:web3"

    @respx.mock
    async def test_fetch_trending_with_query(self):
        """Custom query should be used as the search base."""
        route = respx.get(f"{GH_API}/search/repositories").mock(
            return_value=httpx.Response(200, json=SAMPLE_TRENDING_RESPONSE)
        )
        src = GitHubSource(query="topic:web3", max_items=10)
        items = await src.fetch()
        assert len(items) == 2
        url_str = str(route.calls[0].request.url)
        assert "topic%3Aweb3" in url_str or "topic:web3" in url_str
        assert items[0].source == "github:topic:web3"
        await src.close()
