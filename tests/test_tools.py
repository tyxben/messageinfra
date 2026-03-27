"""Tests for messageinfra.tools — all tool functions including edge cases."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from messageinfra.tools import assess_freshness, content_stats, hash_content, strip_html


# ---------------------------------------------------------------------------
# hash_content
# ---------------------------------------------------------------------------


class TestHashContent:
    def test_basic_hash(self):
        result = hash_content("hello world")
        assert isinstance(result, str)
        assert len(result) == 32

    def test_empty_string_returns_empty_marker(self):
        assert hash_content("") == "EMPTY"

    def test_whitespace_only_returns_empty_marker(self):
        assert hash_content("   \t\n  ") == "EMPTY"

    def test_normalization_collapses_whitespace(self):
        a = hash_content("hello   world")
        b = hash_content("hello world")
        assert a == b

    def test_normalization_is_case_insensitive(self):
        a = hash_content("Hello World")
        b = hash_content("hello world")
        assert a == b

    def test_different_content_different_hash(self):
        a = hash_content("alpha")
        b = hash_content("beta")
        assert a != b

    def test_unicode_content(self):
        result = hash_content("Unicode: \u00e9\u00e0\u00fc \u4e16\u754c \U0001f600")
        assert isinstance(result, str)
        assert len(result) == 32

    def test_very_long_content(self):
        text = "word " * 100_000
        result = hash_content(text)
        assert len(result) == 32

    def test_leading_trailing_whitespace_stripped(self):
        a = hash_content("  hello  ")
        b = hash_content("hello")
        assert a == b


# ---------------------------------------------------------------------------
# assess_freshness
# ---------------------------------------------------------------------------


class TestAssessFreshness:
    def test_fresh_timestamp(self):
        now = datetime.now(timezone.utc)
        result = assess_freshness(now.isoformat())
        assert "fresh" in result
        assert "age_hours=" in result

    def test_recent_timestamp(self):
        ts = datetime.now(timezone.utc) - timedelta(hours=5)
        result = assess_freshness(ts.isoformat())
        assert "recent" in result

    def test_stale_timestamp(self):
        ts = datetime.now(timezone.utc) - timedelta(days=3)
        result = assess_freshness(ts.isoformat())
        assert "stale" in result

    def test_old_timestamp(self):
        ts = datetime.now(timezone.utc) - timedelta(days=30)
        result = assess_freshness(ts.isoformat())
        assert "old" in result

    def test_zulu_suffix(self):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        result = assess_freshness(ts)
        assert "age_hours=" in result

    def test_invalid_timestamp_returns_error(self):
        result = assess_freshness("not-a-date")
        assert "error" in result.lower()

    def test_empty_string_returns_error(self):
        result = assess_freshness("")
        assert "error" in result.lower()

    def test_naive_datetime_treated_as_utc(self):
        ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        result = assess_freshness(ts)
        assert "age_hours=" in result

    def test_boundary_one_hour(self):
        ts = datetime.now(timezone.utc) - timedelta(hours=1, seconds=1)
        result = assess_freshness(ts.isoformat())
        assert "recent" in result

    def test_boundary_24_hours(self):
        ts = datetime.now(timezone.utc) - timedelta(hours=24, seconds=1)
        result = assess_freshness(ts.isoformat())
        assert "stale" in result


# ---------------------------------------------------------------------------
# strip_html
# ---------------------------------------------------------------------------


class TestStripHtml:
    def test_basic_html(self):
        assert strip_html("<p>Hello</p>") == "Hello"

    def test_nested_tags(self):
        result = strip_html("<div><span>Hello</span> <b>World</b></div>")
        assert "Hello" in result
        assert "World" in result

    def test_empty_string(self):
        assert strip_html("") == ""

    def test_no_tags(self):
        assert strip_html("plain text") == "plain text"

    def test_self_closing_tags(self):
        result = strip_html("Hello<br/>World")
        assert "Hello" in result
        assert "World" in result

    def test_whitespace_collapsed(self):
        result = strip_html("<p>  Hello   World  </p>")
        assert result == "Hello World"

    def test_special_chars_preserved(self):
        result = strip_html("<p>&amp; &lt; &gt;</p>")
        # HTML entities are not decoded by regex-based stripping, just tags removed
        assert "&amp;" in result or "&" in result


# ---------------------------------------------------------------------------
# content_stats
# ---------------------------------------------------------------------------


class TestContentStats:
    def test_basic_stats(self):
        result = content_stats("Hello world test")
        assert "words=3" in result
        assert "reading_time_min=1" in result

    def test_empty_string(self):
        result = content_stats("")
        assert "words=0" in result

    def test_whitespace_only(self):
        result = content_stats("   \t\n  ")
        assert "words=0" in result

    def test_long_content_reading_time(self):
        text = " ".join(["word"] * 1000)
        result = content_stats(text)
        assert "words=1000" in result
        assert "reading_time_min=5" in result

    def test_single_word(self):
        result = content_stats("hello")
        assert "words=1" in result
        assert "reading_time_min=1" in result

    def test_reading_time_rounds(self):
        # 200 words -> 1 min, 201 -> 1 min (rounds), 400 -> 2 min
        text200 = " ".join(["w"] * 200)
        result200 = content_stats(text200)
        assert "reading_time_min=1" in result200

        text400 = " ".join(["w"] * 400)
        result400 = content_stats(text400)
        assert "reading_time_min=2" in result400
