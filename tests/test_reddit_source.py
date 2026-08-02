"""Tests for messageinfra.sources.reddit — RedditSource with mocked HTTP."""

from __future__ import annotations

import pytest
import httpx
import respx

from messageinfra.models import InfoItem
from messageinfra.sources.base import SourceError
from messageinfra.sources.reddit import REDDIT_BASE, RedditSource


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_REDDIT_RESPONSE = {
    "data": {
        "children": [
            {
                "data": {
                    "title": "Cool post",
                    "selftext": "Check this out",
                    "url": "https://reddit.com/r/prog/1",
                    "permalink": "/r/programming/comments/abc/cool_post/",
                    "score": 100,
                    "num_comments": 20,
                    "author": "user1",
                    "subreddit": "programming",
                    "created_utc": 1700000000,
                    "is_self": True,
                    "stickied": False,
                    "link_flair_text": "Discussion",
                }
            },
            {
                "data": {
                    "title": "External Link",
                    "selftext": "",
                    "url": "https://example.com/article",
                    "permalink": "/r/programming/comments/def/external_link/",
                    "score": 250,
                    "num_comments": 45,
                    "author": "user2",
                    "subreddit": "programming",
                    "created_utc": 1700001000,
                    "is_self": False,
                    "stickied": False,
                    "link_flair_text": None,
                }
            },
        ]
    }
}

STICKIED_RESPONSE = {
    "data": {
        "children": [
            {
                "data": {
                    "title": "Weekly Thread",
                    "selftext": "Ask anything",
                    "url": "https://reddit.com/r/prog/sticky",
                    "permalink": "/r/programming/comments/xyz/weekly/",
                    "score": 50,
                    "num_comments": 200,
                    "author": "automoderator",
                    "subreddit": "programming",
                    "created_utc": 1700000000,
                    "is_self": True,
                    "stickied": True,
                    "link_flair_text": "Megathread",
                }
            },
            {
                "data": {
                    "title": "Normal post",
                    "selftext": "Content here",
                    "url": "https://reddit.com/r/prog/2",
                    "permalink": "/r/programming/comments/ghi/normal/",
                    "score": 80,
                    "num_comments": 15,
                    "author": "user3",
                    "subreddit": "programming",
                    "created_utc": 1700002000,
                    "is_self": True,
                    "stickied": False,
                    "link_flair_text": None,
                }
            },
        ]
    }
}


# ---------------------------------------------------------------------------
# RedditSource tests
# ---------------------------------------------------------------------------


class TestRedditSource:
    def test_name_property(self):
        src = RedditSource(subreddit="programming", sort="hot")
        assert src.name == "reddit:r/programming/hot"

    def test_name_property_top(self):
        src = RedditSource(subreddit="python", sort="top")
        assert src.name == "reddit:r/python/top"

    @respx.mock
    async def test_fetch_hot_basic(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        assert len(items) == 2
        assert all(isinstance(i, InfoItem) for i in items)
        assert items[0].title == "Cool post"
        assert items[0].source == "reddit:r/programming/hot"
        await src.close()

    @respx.mock
    async def test_fetch_top_adds_time_filter(self):
        """Sort=top should include time filter parameter in URL."""
        route = respx.get(f"{REDDIT_BASE}/r/programming/top.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="top", time_filter="week")
        items = await src.fetch()
        assert len(items) == 2
        request = route.calls[0].request
        assert "t=week" in str(request.url)
        await src.close()

    @respx.mock
    async def test_stickied_posts_skipped(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=STICKIED_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        assert len(items) == 1
        assert items[0].title == "Normal post"
        await src.close()

    @respx.mock
    async def test_self_post_uses_selftext(self):
        """Self posts (is_self=True) should use selftext as content."""
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        # First item is a self post
        assert items[0].content == "Check this out"
        await src.close()

    @respx.mock
    async def test_link_post_uses_url(self):
        """Link posts (is_self=False) should have URL in content."""
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        # Second item is a link post
        assert "URL: https://example.com/article" in items[1].content
        await src.close()

    @respx.mock
    async def test_metadata_populated(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        meta = items[0].metadata
        assert meta["score"] == 100
        assert meta["num_comments"] == 20
        assert meta["author"] == "user1"
        assert meta["subreddit"] == "programming"
        assert meta["flair"] == "Discussion"
        assert meta["is_self"] is True
        await src.close()

    @respx.mock
    async def test_url_uses_permalink(self):
        """Item URL should be built from permalink."""
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        assert items[0].url == "https://reddit.com/r/programming/comments/abc/cool_post/"
        await src.close()

    @respx.mock
    async def test_timestamp_from_created_utc(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        ts = items[0].timestamp
        assert ts.year == 2023  # 1700000000 is Nov 2023
        await src.close()

    @respx.mock
    async def test_http_error_raises_source_error(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        src = RedditSource(subreddit="programming", sort="hot")
        with pytest.raises(SourceError, match="Reddit API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_connection_error_raises_source_error(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        src = RedditSource(subreddit="programming", sort="hot")
        with pytest.raises(SourceError):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_empty_results(self):
        empty_response = {"data": {"children": []}}
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=empty_response)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        items = await src.fetch()
        assert items == []
        await src.close()

    async def test_close_without_client(self):
        src = RedditSource()
        await src.close()  # should not raise

    @respx.mock
    async def test_close_after_fetch(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(200, json=SAMPLE_REDDIT_RESPONSE)
        )
        src = RedditSource(subreddit="programming", sort="hot", max_items=25)
        await src.fetch()
        assert src._client is not None
        await src.close()
        assert src._client is None


# ---------------------------------------------------------------------------
# .rss fallback when the JSON API is IP-blocked (403)
# ---------------------------------------------------------------------------

SAMPLE_REDDIT_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>r/programming</title>
  <entry>
    <title>Fallback post</title>
    <link href="https://www.reddit.com/r/programming/comments/abc/fallback_post/"/>
    <summary>&lt;p&gt;Some &lt;b&gt;HTML&lt;/b&gt; content&lt;/p&gt;</summary>
    <author><name>user3</name></author>
    <published>2026-08-01T10:00:00+00:00</published>
    <updated>2026-08-01T10:00:00+00:00</updated>
  </entry>
  <entry>
    <title>Second post</title>
    <link href="https://www.reddit.com/r/programming/comments/def/second_post/"/>
    <summary>&lt;p&gt;More content&lt;/p&gt;</summary>
    <published>2026-08-01T09:00:00+00:00</published>
    <updated>2026-08-01T09:00:00+00:00</updated>
  </entry>
</feed>
"""


class TestRedditRssFallback:
    @respx.mock
    async def test_403_falls_back_to_rss(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(403, text="Blocked")
        )
        respx.get(f"{REDDIT_BASE}/r/programming/hot/.rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_REDDIT_RSS)
        )
        src = RedditSource(subreddit="programming", sort="hot")
        items = await src.fetch()
        assert len(items) == 2
        assert items[0].title == "Fallback post"
        assert "Some HTML content" in items[0].content
        assert "<" not in items[0].content
        assert items[0].metadata["via"] == "rss"
        assert items[0].metadata["subreddit"] == "programming"
        await src.close()

    @respx.mock
    async def test_non_403_error_does_not_fallback(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(500, text="Server Error")
        )
        src = RedditSource(subreddit="programming", sort="hot")
        with pytest.raises(SourceError, match="Reddit API failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_rss_fallback_failure_raises(self):
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(403, text="Blocked")
        )
        respx.get(f"{REDDIT_BASE}/r/programming/hot/.rss").mock(
            return_value=httpx.Response(403, text="Blocked")
        )
        src = RedditSource(subreddit="programming", sort="hot")
        with pytest.raises(SourceError, match="Reddit RSS fallback failed"):
            await src.fetch()
        await src.close()

    @respx.mock
    async def test_fallback_preserves_source_name(self):
        respx.get(f"{REDDIT_BASE}/r/mcp/hot.json").mock(
            return_value=httpx.Response(403, text="Blocked")
        )
        respx.get(f"{REDDIT_BASE}/r/mcp/hot/.rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_REDDIT_RSS)
        )
        src = RedditSource(subreddit="mcp", sort="hot")
        items = await src.fetch()
        assert items[0].source == "reddit:r/mcp/hot"
        await src.close()

    @respx.mock
    async def test_top_fallback_rss_includes_time_filter(self):
        """sort=top must carry its time range (t=...) into the .rss fallback,
        otherwise the degraded path silently returns the wrong window."""
        respx.get(f"{REDDIT_BASE}/r/programming/top.json").mock(
            return_value=httpx.Response(403, text="Blocked")
        )
        rss_route = respx.get(f"{REDDIT_BASE}/r/programming/top/.rss").mock(
            return_value=httpx.Response(200, text=SAMPLE_REDDIT_RSS)
        )
        src = RedditSource(subreddit="programming", sort="top", time_filter="week")
        items = await src.fetch()
        assert len(items) == 2
        request = rss_route.calls[0].request
        assert "t=week" in str(request.url)
        await src.close()

    @respx.mock
    async def test_403_detection_uses_status_code_not_message(self):
        """A non-403 error whose message merely mentions '403' must NOT
        trigger the degraded RSS fallback."""
        respx.get(f"{REDDIT_BASE}/r/programming/hot.json").mock(
            return_value=httpx.Response(500, text="upstream returned 403 from origin")
        )
        src = RedditSource(subreddit="programming", sort="hot")
        with pytest.raises(SourceError, match="Reddit API failed"):
            await src.fetch()
        await src.close()
