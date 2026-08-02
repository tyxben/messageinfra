"""Tests for messageinfra.prefilter — keyword pre-filter and dedup."""

import pytest
from messageinfra.models import InfoItem, UserProfile
from messageinfra.prefilter import prefilter_items, dedup_items


class TestPrefilterItems:
    def _make_profile(self):
        return UserProfile(
            interests=[
                {"topic": "AI agents", "weight": 1.0, "note": "building arcana framework"},
                {"topic": "Python", "weight": 0.7},
            ],
            current_focus=["arcana v0.2"],
            preferred_sources=["Hacker News"],
        )

    def test_no_profile_keeps_all(self):
        items = [InfoItem(source="test", content=f"item {i}") for i in range(10)]
        keep, skip = prefilter_items(items, profile=None, max_items=5)
        assert len(keep) == 5
        assert len(skip) == 5

    def test_relevant_items_kept(self):
        profile = self._make_profile()
        items = [
            InfoItem(source="test", content="New AI agent framework released", title="AI Agents"),
            InfoItem(source="test", content="Recipe for chocolate cake", title="Cooking"),
            InfoItem(source="test", content="Python asyncio tutorial", title="Python"),
        ]
        keep, skip = prefilter_items(items, profile, max_items=10)
        assert any("AI" in i.title for i in keep)
        assert any("Python" in i.title for i in keep)

    def test_irrelevant_items_skipped(self):
        profile = self._make_profile()
        items = [
            InfoItem(source="test", content="Football match results today"),
            InfoItem(source="test", content="New cooking show on TV"),
        ] + [InfoItem(source="test", content="AI agents tool use pattern with Python", title=f"AI {i}") for i in range(5)]
        keep, skip = prefilter_items(items, profile, max_items=5)
        # AI items should be kept, cooking/football should be lower priority
        kept_titles = " ".join(i.title or i.content for i in keep)
        assert "AI" in kept_titles

    def test_preferred_source_bonus(self):
        profile = self._make_profile()
        items = [
            InfoItem(source="hackernews:top", content="Some tech news"),
            InfoItem(source="random_blog", content="Some tech news"),
        ]
        keep, _ = prefilter_items(items, profile, max_items=10)
        # Both may be kept, but HN should score higher

    def test_max_items_limit(self):
        profile = self._make_profile()
        items = [InfoItem(source="test", content=f"AI agent item {i}", title=f"AI {i}") for i in range(100)]
        keep, skip = prefilter_items(items, profile, max_items=20)
        assert len(keep) <= 20

    def test_empty_items(self):
        keep, skip = prefilter_items([], profile=None)
        assert keep == []
        assert skip == []

    def test_backfilled_items_not_also_in_skip(self):
        """Zero-score items backfilled into keep must be removed from skip —
        keep/skip are a disjoint partition of the input."""
        profile = UserProfile(interests=[{"topic": "agents", "weight": 1.0}])
        items = [
            InfoItem(source="test", content="agents everywhere", title="i0"),
            InfoItem(source="test", content="cooking recipe", title="i1"),
            InfoItem(source="test", content="football results", title="i2"),
            InfoItem(source="test", content="weather forecast", title="i3"),
        ]
        keep, skip = prefilter_items(items, profile, max_items=4)
        # 1 keyword-scored item + 1 backfilled zero-score item
        assert [i.title for i in keep] == ["i0", "i1"]
        assert [i.title for i in skip] == ["i2", "i3"]
        keep_ids = {id(i) for i in keep}
        assert all(id(i) not in keep_ids for i in skip)
        assert len(keep) + len(skip) == len(items)


class TestDedupItems:
    def test_removes_exact_duplicates(self):
        items = [
            InfoItem(source="a", content="Same content here"),
            InfoItem(source="b", content="Same content here"),
            InfoItem(source="c", content="Different content"),
        ]
        result = dedup_items(items)
        assert len(result) == 2

    def test_keeps_unique_items(self):
        items = [InfoItem(source="test", content=f"Unique {i}") for i in range(5)]
        result = dedup_items(items)
        assert len(result) == 5

    def test_empty_list(self):
        assert dedup_items([]) == []

    def test_with_existing_seen_hashes(self):
        items = [
            InfoItem(source="test", content="New item"),
            InfoItem(source="test", content="Already seen"),
        ]
        seen = {items[1].content_hash}
        result = dedup_items(items, seen_hashes=seen)
        assert len(result) == 1
        assert result[0].content == "New item"


class TestCJKKeywords:
    def test_two_char_cjk_keywords_kept(self):
        """2-char Chinese words (公链/钱包/漏洞) are valid relevance keywords."""
        profile = UserProfile(interests=[{"topic": "公链 钱包", "weight": 0.8}])
        items = [
            InfoItem(source="test", title="以太坊主网升级", content="公链性能提升"),
            InfoItem(source="test", title="random news", content="nothing relevant here"),
        ]
        keep, skip = prefilter_items(items, profile, max_items=len(items))
        assert [i.title for i in keep] == ["以太坊主网升级"]

    def test_two_char_latin_keywords_still_dropped(self):
        """Short latin tokens like 'ai' remain excluded to avoid noise."""
        profile = UserProfile(interests=[{"topic": "ai", "weight": 0.8}])
        items = [
            InfoItem(source="test", title="ai news", content="ai everywhere"),
            InfoItem(source="test", title="another", content="more ai"),
        ]
        keep, _ = prefilter_items(items, profile, max_items=2)
        # "ai" is not a usable keyword → both score 0 → backfill caps at max//2
        assert len(keep) == 1
