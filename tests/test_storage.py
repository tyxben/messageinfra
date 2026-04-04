"""Tests for messageinfra.storage — CRUD, dedup, empty db, memory helpers."""

from __future__ import annotations

import pytest

from messageinfra.models import (
    Analysis,
    Classification,
    Entity,
    FilterResult,
    InfoItem,
    IntegrationResult,
    PersonalizationResult,
    ProcessedItem,
    Sentiment,
    Urgency,
)
from messageinfra.storage import Storage

from .conftest import make_item, make_processed_item


# ---------------------------------------------------------------------------
# Open / Close lifecycle
# ---------------------------------------------------------------------------


class TestStorageLifecycle:
    async def test_context_manager(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            assert store._db is not None
        assert store._db is None

    async def test_open_close_explicit(self, tmp_db_path):
        store = Storage(tmp_db_path)
        await store.open()
        assert store._db is not None
        await store.close()
        assert store._db is None

    async def test_db_property_raises_when_not_opened(self, tmp_db_path):
        store = Storage(tmp_db_path)
        with pytest.raises(RuntimeError, match="not opened"):
            _ = store.db

    async def test_double_close_is_safe(self, tmp_db_path):
        store = Storage(tmp_db_path)
        await store.open()
        await store.close()
        await store.close()  # should not raise


# ---------------------------------------------------------------------------
# save_item / save_batch
# ---------------------------------------------------------------------------


class TestStorageSave:
    async def test_save_single_item(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_save_batch(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            items = [make_processed_item(content=f"item {i}") for i in range(5)]
            count = await store.save_batch(items)
            assert count == 5
            counts = await store.count_items()
            assert counts["total"] == 5

    async def test_save_item_with_classification(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.classification = Classification(
                topics=["tech", "ai"],
                urgency=Urgency.HIGH,
                confidence=0.95,
            )
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_save_item_with_analysis(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.analysis = Analysis(
                entities=[Entity(text="Acme", entity_type="org")],
                sentiment=Sentiment.POSITIVE,
                intent="inform",
                summary_short="A short summary",
            )
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_save_item_with_integration(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.integration = IntegrationResult(
                cluster_id="cluster-1",
                related_item_ids=["abc", "def"],
                unified_summary="Unified view.",
            )
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_duplicate_insert_replaces(self, tmp_db_path):
        """INSERT OR REPLACE means saving with same ID overwrites."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="first version")
            await store.save_item(item)
            # Save again with same ID but different content
            item2 = make_processed_item(content="second version")
            item2.id = item.id  # force same ID
            await store.save_item(item2)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_save_empty_batch(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            count = await store.save_batch([])
            assert count == 0

    async def test_save_filtered_out_item(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(passed=False, score=0.1)
            await store.save_item(item)
            counts = await store.count_items()
            assert counts["total"] == 1
            assert counts["passed"] == 0
            assert counts["filtered_out"] == 1


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


class TestStorageQueries:
    async def test_find_by_hash_empty_db(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            results = await store.find_by_hash("nonexistent")
            assert results == []

    async def test_find_by_hash_returns_matches(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="unique content")
            await store.save_item(item)
            content_hash = item.original.content_hash
            results = await store.find_by_hash(content_hash)
            assert len(results) == 1
            assert results[0]["id"] == item.id

    async def test_find_by_hash_dedup_detection(self, tmp_db_path):
        """Two items with identical content should match by hash."""
        async with Storage(tmp_db_path) as store:
            item1 = make_processed_item(content="duplicate content")
            item2 = make_processed_item(content="duplicate content")
            await store.save_item(item1)
            await store.save_item(item2)
            content_hash = item1.original.content_hash
            results = await store.find_by_hash(content_hash)
            assert len(results) == 2

    async def test_find_by_cluster_empty(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            results = await store.find_by_cluster("no-such-cluster")
            assert results == []

    async def test_find_by_cluster_returns_matches(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.integration = IntegrationResult(cluster_id="c1")
            await store.save_item(item)
            results = await store.find_by_cluster("c1")
            assert len(results) == 1

    async def test_recent_items_empty_db(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            results = await store.recent_items()
            assert results == []

    async def test_recent_items_returns_passed_only(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            passed = make_processed_item(passed=True, score=0.8, content="pass")
            failed = make_processed_item(passed=False, score=0.1, content="fail")
            await store.save_item(passed)
            await store.save_item(failed)
            results = await store.recent_items()
            assert len(results) == 1

    async def test_recent_items_limit(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            for i in range(10):
                item = make_processed_item(passed=True, content=f"item {i}")
                await store.save_item(item)
            results = await store.recent_items(limit=3)
            assert len(results) == 3

    async def test_recent_items_filter_by_source(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item1 = ProcessedItem(
                original=make_item(source="rss", content="rss item"),
                filter_result=FilterResult(passed=True, score=0.8),
            )
            item2 = ProcessedItem(
                original=make_item(source="rest", content="rest item"),
                filter_result=FilterResult(passed=True, score=0.8),
            )
            await store.save_item(item1)
            await store.save_item(item2)
            results = await store.recent_items(source="rss")
            assert len(results) == 1
            assert results[0]["source"] == "rss"

    async def test_count_items_empty_db(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            counts = await store.count_items()
            assert counts == {"total": 0, "passed": 0, "filtered_out": 0}


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------


class TestStorageMemory:
    async def test_memory_get_nonexistent(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            val = await store.memory_get("no_such_key")
            assert val is None

    async def test_memory_set_and_get(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("key1", "value1")
            val = await store.memory_get("key1")
            assert val == "value1"

    async def test_memory_overwrite(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("k", "v1")
            await store.memory_set("k", "v2")
            val = await store.memory_get("k")
            assert val == "v2"

    async def test_memory_multiple_keys(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("a", "1")
            await store.memory_set("b", "2")
            assert await store.memory_get("a") == "1"
            assert await store.memory_get("b") == "2"

    async def test_memory_empty_value(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("empty", "")
            val = await store.memory_get("empty")
            assert val == ""

    async def test_memory_unicode_value(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            await store.memory_set("uni", "\u4f60\u597d\U0001f600")
            val = await store.memory_get("uni")
            assert val == "\u4f60\u597d\U0001f600"


# ---------------------------------------------------------------------------
# Feedback helpers
# ---------------------------------------------------------------------------


class TestFeedback:
    async def test_mark_feedback_useful(self, tmp_db_path):
        async with Storage(tmp_db_path) as s:
            await s.mark_feedback("item-1", useful=True, comment="great")
            fb = await s.recent_feedback(limit=10)
            assert len(fb) == 1
            assert fb[0]["item_id"] == "item-1"
            assert fb[0]["useful"] is True
            assert fb[0]["comment"] == "great"

    async def test_mark_feedback_not_useful(self, tmp_db_path):
        async with Storage(tmp_db_path) as s:
            await s.mark_feedback("item-2", useful=False)
            fb = await s.recent_feedback()
            assert fb[0]["useful"] is False

    async def test_mark_feedback_overwrites(self, tmp_db_path):
        async with Storage(tmp_db_path) as s:
            await s.mark_feedback("item-1", useful=True)
            await s.mark_feedback("item-1", useful=False, comment="changed mind")
            fb = await s.recent_feedback()
            assert len(fb) == 1
            assert fb[0]["useful"] is False
            assert fb[0]["comment"] == "changed mind"

    async def test_recent_feedback_empty(self, tmp_db_path):
        async with Storage(tmp_db_path) as s:
            fb = await s.recent_feedback()
            assert fb == []

    async def test_recent_feedback_limit(self, tmp_db_path):
        async with Storage(tmp_db_path) as s:
            for i in range(10):
                await s.mark_feedback(f"item-{i}", useful=True)
            fb = await s.recent_feedback(limit=3)
            assert len(fb) == 3


# ---------------------------------------------------------------------------
# Personalization persistence
# ---------------------------------------------------------------------------


class TestPersonalizationStorage:
    async def test_save_item_without_personalization(self, tmp_db_path):
        """Item with personalization=None gets default values on read-back."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            assert item.personalization is None
            await store.save_item(item)
            rows = await store.recent_items()
            assert len(rows) == 1
            assert rows[0]["relevance_score"] == 0.0
            assert rows[0]["priority"] == 3
            assert rows[0]["action"] == "skim"

    async def test_save_item_with_personalization(self, tmp_db_path):
        """Explicit personalization fields round-trip through the DB."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.personalization = PersonalizationResult(
                relevance_score=0.95,
                priority=1,
                action="must_read",
                opinion="Very relevant",
                connection="Related to project X",
            )
            await store.save_item(item)
            rows = await store.recent_items()
            assert len(rows) == 1
            assert rows[0]["relevance_score"] == pytest.approx(0.95)
            assert rows[0]["priority"] == 1
            assert rows[0]["action"] == "must_read"

    async def test_save_batch_mixed_personalization(self, tmp_db_path):
        """Batch with mixed personalization states stores correct values."""
        async with Storage(tmp_db_path) as store:
            item_with = make_processed_item(content="with personalization")
            item_with.personalization = PersonalizationResult(
                relevance_score=0.9,
                priority=1,
                action="must_read",
                opinion="Important",
                connection="Direct link",
            )

            item_without = make_processed_item(content="without personalization")
            # personalization stays None

            item_other = make_processed_item(content="other personalization")
            item_other.personalization = PersonalizationResult(
                relevance_score=0.3,
                priority=4,
                action="skip",
                opinion="Low interest",
                connection="",
            )

            count = await store.save_batch([item_with, item_without, item_other])
            assert count == 3

            rows = await store.recent_items(limit=10)
            assert len(rows) == 3

            # Build a lookup by id for stable assertions
            by_id = {r["id"]: r for r in rows}

            r_with = by_id[item_with.id]
            assert r_with["relevance_score"] == pytest.approx(0.9)
            assert r_with["priority"] == 1
            assert r_with["action"] == "must_read"

            r_without = by_id[item_without.id]
            assert r_without["relevance_score"] == 0.0
            assert r_without["priority"] == 3
            assert r_without["action"] == "skim"

            r_other = by_id[item_other.id]
            assert r_other["relevance_score"] == pytest.approx(0.3)
            assert r_other["priority"] == 4
            assert r_other["action"] == "skip"

    async def test_migration_idempotent(self, tmp_db_path):
        """Opening Storage twice (migrations re-run) does not crash."""
        async with Storage(tmp_db_path) as store:
            await store.save_item(make_processed_item())

        # Reopen — migrations run again, should be idempotent
        async with Storage(tmp_db_path) as store:
            items = await store.recent_items()
            assert len(items) == 1

    async def test_recent_items_returns_personalization_fields(self, tmp_db_path):
        """recent_items() dicts contain the personalization keys."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.personalization = PersonalizationResult(
                relevance_score=0.75,
                priority=2,
                action="save",
                opinion="Good stuff",
                connection="Linked to AI research",
            )
            await store.save_item(item)
            rows = await store.recent_items()
            assert len(rows) == 1
            row = rows[0]
            assert "relevance_score" in row
            assert "priority" in row
            assert "action" in row

    async def test_save_batch_empty_list(self, tmp_db_path):
        """save_batch([]) returns 0 and does not crash."""
        async with Storage(tmp_db_path) as store:
            count = await store.save_batch([])
            assert count == 0
            counts = await store.count_items()
            assert counts["total"] == 0

    async def test_recent_items_limit_clamping(self, tmp_db_path):
        """Limit is clamped to [1, 1000]."""
        async with Storage(tmp_db_path) as store:
            for i in range(5):
                await store.save_item(
                    make_processed_item(passed=True, content=f"item {i}")
                )

            # limit=0 should be clamped to 1
            rows = await store.recent_items(limit=0)
            assert len(rows) == 1

            # limit=99999 should be clamped to 1000 (but we only have 5)
            rows = await store.recent_items(limit=99999)
            assert len(rows) == 5
