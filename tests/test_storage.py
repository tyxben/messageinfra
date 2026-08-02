"""Tests for messageinfra.storage — CRUD, dedup, empty db, memory helpers."""

from __future__ import annotations

import gzip
import json
import os
from datetime import datetime, timedelta, timezone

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
# get_item (single-item detail)
# ---------------------------------------------------------------------------


class TestStorageGetItem:
    async def test_get_item_not_found(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            assert await store.get_item("no-such-id") is None

    async def test_get_item_empty_id(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            assert await store.get_item("") is None

    async def test_get_item_returns_merged_record(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="detail body")
            item.classification = Classification(
                topics=["ai", "tech"], urgency=Urgency.HIGH,
            )
            item.analysis = Analysis(
                entities=[Entity(text="Acme", entity_type="org")],
                sentiment=Sentiment.POSITIVE,
                intent="inform",
                summary_short="short sum",
                summary_long="much longer summary",
            )
            item.integration = IntegrationResult(cluster_id="c42")
            item.personalization = PersonalizationResult(
                relevance_score=0.7, priority=1, action="must_read",
                opinion="worth it", connection="ties to your work",
            )
            await store.save_item(item)

            rec = await store.get_item(item.id)
            assert rec is not None
            # Flat columns
            assert rec["id"] == item.id
            assert rec["source"] == item.original.source
            assert rec["urgency"] == "high"
            assert rec["summary_short"] == "short sum"
            assert rec["cluster_id"] == "c42"
            assert rec["action"] == "must_read"
            assert rec["priority"] == 1
            # Parsed topics list
            assert rec["topics"] == ["ai", "tech"]
            # original payload parsed from original_json (the InfoItem)
            assert rec["original"]["content"] == "detail body"
            assert rec["original"]["title"] == item.original.title
            # analysis payload parsed from analysis_json (the Analysis)
            assert rec["analysis"]["summary_long"] == "much longer summary"
            assert rec["analysis"]["entities"] == [
                {"text": "Acme", "entity_type": "org"}
            ]
            assert rec["analysis"]["intent"] == "inform"

    async def test_get_item_without_analysis_returns_empty_analysis(
        self, tmp_db_path
    ):
        """Items saved before/without an Analysis yield an empty analysis dict."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="no analysis")
            await store.save_item(item)

            rec = await store.get_item(item.id)
            assert rec is not None
            assert rec["analysis"] == {}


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


# ---------------------------------------------------------------------------
# existing_hashes (cross-run dedup)
# ---------------------------------------------------------------------------


class TestExistingHashes:
    async def test_empty_input(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            result = await store.existing_hashes([])
            assert result == set()

    async def test_no_matches(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            result = await store.existing_hashes(["abc123", "def456"])
            assert result == set()

    async def test_returns_matching_hashes(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(content="known content")
            await store.save_item(item)
            known_hash = item.original.content_hash

            result = await store.existing_hashes([known_hash, "unknown_hash"])
            assert result == {known_hash}

    async def test_multiple_matches(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item1 = make_processed_item(content="content A")
            item2 = make_processed_item(content="content B")
            await store.save_batch([item1, item2])

            h1 = item1.original.content_hash
            h2 = item2.original.content_hash
            result = await store.existing_hashes([h1, h2, "no_match"])
            assert result == {h1, h2}


# ---------------------------------------------------------------------------
# purge_old_items (data retention)
# ---------------------------------------------------------------------------


class TestPurgeOldItems:
    async def test_purge_old_items_no_op(self, tmp_db_path):
        """When item count <= max_items, nothing is deleted."""
        async with Storage(tmp_db_path) as store:
            items = [make_processed_item(content=f"item {i}") for i in range(3)]
            await store.save_batch(items)
            deleted = await store.purge_old_items(max_items=10)
            assert deleted == 0
            counts = await store.count_items()
            assert counts["total"] == 3

    async def test_purge_old_items_deletes_oldest(self, tmp_db_path):
        """Insert 10 items, purge with max_items=5, verify only 5 newest remain."""
        async with Storage(tmp_db_path) as store:
            base_time = datetime(2025, 1, 1, tzinfo=timezone.utc)
            items = []
            for i in range(10):
                item = make_processed_item(content=f"item {i}")
                # Override processed_at so ordering is deterministic
                item.processed_at = base_time + timedelta(hours=i)
                items.append(item)
            await store.save_batch(items)

            counts_before = await store.count_items()
            assert counts_before["total"] == 10

            deleted = await store.purge_old_items(max_items=5)
            assert deleted == 5

            counts_after = await store.count_items()
            assert counts_after["total"] == 5

            # Verify the 5 NEWEST items survived (hours 5-9)
            cursor = await store.db.execute(
                "SELECT processed_at FROM items ORDER BY processed_at ASC"
            )
            rows = await cursor.fetchall()
            timestamps = [r[0] for r in rows]
            for ts in timestamps:
                # All remaining items should have processed_at >= base_time + 5h
                assert ts >= (base_time + timedelta(hours=5)).isoformat()

    async def test_purge_old_items_empty_db(self, tmp_db_path):
        """Purging an empty database returns 0."""
        async with Storage(tmp_db_path) as store:
            deleted = await store.purge_old_items(max_items=100)
            assert deleted == 0


# ---------------------------------------------------------------------------
# search_items (text search)
# ---------------------------------------------------------------------------


class TestSearchItems:
    async def test_search_empty_db(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            results = await store.search_items("anything")
            assert results == []

    async def test_search_by_title(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(passed=True)
            item.original = make_item(title="AI breakthrough in 2025", content="details")
            await store.save_item(item)
            results = await store.search_items("breakthrough")
            assert len(results) == 1
            assert "breakthrough" in results[0]["title"].lower()

    async def test_search_no_match(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            item = make_processed_item(passed=True)
            await store.save_item(item)
            results = await store.search_items("xyznonexistent")
            assert results == []

    async def test_search_limit(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            for i in range(10):
                item = make_processed_item(passed=True, content=f"AI news item {i}")
                item.original = make_item(title=f"AI news {i}", content=f"AI content {i}")
                await store.save_item(item)
            results = await store.search_items("AI", limit=3)
            assert len(results) == 3


# ---------------------------------------------------------------------------
# Archive (archive / list_archives / restore_archive)
# ---------------------------------------------------------------------------


class TestArchive:
    async def test_archive_old_items(self, tmp_db_path, tmp_path):
        """Items older than retention_days are archived and removed from DB."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            # Insert items with old processed_at timestamps
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
            recent_time = datetime.now(timezone.utc).isoformat()

            old_item = make_processed_item(content="old item")
            old_item.processed_at = datetime.fromisoformat(old_time)
            recent_item = make_processed_item(content="recent item")
            recent_item.processed_at = datetime.fromisoformat(recent_time)

            await store.save_batch([old_item, recent_item])
            counts_before = await store.count_items()
            assert counts_before["total"] == 2

            stats = await store.archive(retention_days=30, archive_dir=archive_dir)

            assert stats["archived"] == 1
            assert stats["file"] is not None
            assert stats["file"].endswith(".json.gz")
            assert stats["size_bytes"] > 0

            # Old item removed, recent item remains
            counts_after = await store.count_items()
            assert counts_after["total"] == 1

            # Verify archive file content
            with gzip.open(stats["file"], "rb") as f:
                archived_items = json.loads(f.read().decode("utf-8"))
            assert len(archived_items) == 1
            assert archived_items[0]["id"] == old_item.id

    async def test_archive_no_old_items(self, tmp_db_path, tmp_path):
        """No archive file created when no items are older than retention period."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            recent_item = make_processed_item(content="recent")
            await store.save_item(recent_item)

            stats = await store.archive(retention_days=30, archive_dir=archive_dir)

            assert stats["archived"] == 0
            assert stats["file"] is None
            assert stats["size_bytes"] == 0

            # No archive directory should be created when nothing to archive
            # (makedirs is only called when there are items)
            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_archive_same_day_duplicate(self, tmp_db_path, tmp_path):
        """Multiple archives on the same day get incremented filenames."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

            # First archive
            item1 = make_processed_item(content="batch 1")
            item1.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item1)
            stats1 = await store.archive(retention_days=30, archive_dir=archive_dir)
            assert stats1["archived"] == 1

            # Second archive
            item2 = make_processed_item(content="batch 2")
            item2.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item2)
            stats2 = await store.archive(retention_days=30, archive_dir=archive_dir)
            assert stats2["archived"] == 1

            # Files should be different
            assert stats1["file"] != stats2["file"]
            assert "_2.json.gz" in stats2["file"]

    async def test_archive_keeps_rows_when_replace_fails(
        self, tmp_db_path, tmp_path, monkeypatch
    ):
        """If finalizing the archive file fails, rows must stay in the DB.

        Regression test: previously the rows were deleted (and committed)
        before ``os.replace`` ran, so a failure here meant permanent data loss
        with only an unlisted ``.tmp`` file left behind.
        """
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
            item = make_processed_item(content="old item")
            item.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item)

            def _failing_replace(src, dst):
                raise OSError("disk full")

            monkeypatch.setattr(os, "replace", _failing_replace)

            with pytest.raises(OSError, match="disk full"):
                await store.archive(retention_days=30, archive_dir=archive_dir)

            # No data loss: the row is still in the DB, and no finalized
            # archive file was left behind.
            counts = await store.count_items()
            assert counts["total"] == 1
            assert await store.list_archives(archive_dir=archive_dir) == []

    async def test_list_archives_empty(self, tmp_db_path, tmp_path):
        """list_archives returns empty list when directory doesn't exist."""
        archive_dir = str(tmp_path / "nonexistent")
        async with Storage(tmp_db_path) as store:
            result = await store.list_archives(archive_dir=archive_dir)
            assert result == []

    async def test_list_archives(self, tmp_db_path, tmp_path):
        """list_archives returns metadata for all .json.gz files."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

            item = make_processed_item(content="to archive")
            item.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item)

            await store.archive(retention_days=30, archive_dir=archive_dir)

            archives = await store.list_archives(archive_dir=archive_dir)
            assert len(archives) == 1
            assert archives[0]["file"].endswith(".json.gz")
            assert archives[0]["size_bytes"] > 0
            assert "created" in archives[0]

    async def test_restore_archive_round_trip(self, tmp_db_path, tmp_path):
        """Items archived and then restored end up back in the DB."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

            item = make_processed_item(content="round trip")
            item.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item)
            original_id = item.id

            # Archive
            stats = await store.archive(retention_days=30, archive_dir=archive_dir)
            assert stats["archived"] == 1
            counts = await store.count_items()
            assert counts["total"] == 0

            # Restore
            restored = await store.restore_archive(stats["file"])
            assert restored == 1
            counts = await store.count_items()
            assert counts["total"] == 1

            # Verify the item is the same
            cursor = await store.db.execute(
                "SELECT id FROM items WHERE id = ?", (original_id,)
            )
            row = await cursor.fetchone()
            assert row is not None

    async def test_restore_archive_ignores_duplicates(self, tmp_db_path, tmp_path):
        """Restoring an archive when items already exist does not crash."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

            item = make_processed_item(content="dup test")
            item.processed_at = datetime.fromisoformat(old_time)
            await store.save_item(item)

            stats = await store.archive(retention_days=30, archive_dir=archive_dir)

            # Restore once
            restored1 = await store.restore_archive(stats["file"])
            assert restored1 == 1

            # Restore again — should ignore duplicates
            restored2 = await store.restore_archive(stats["file"])
            assert restored2 == 0

            counts = await store.count_items()
            assert counts["total"] == 1

    async def test_archive_vacuum_runs(self, tmp_db_path, tmp_path):
        """Verify that VACUUM executes without error after archiving."""
        archive_dir = str(tmp_path / "archives")
        async with Storage(tmp_db_path) as store:
            old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

            items = []
            for i in range(10):
                item = make_processed_item(content=f"vacuum test item {i}")
                item.processed_at = datetime.fromisoformat(old_time)
                items.append(item)
            await store.save_batch(items)

            # Should not raise
            stats = await store.archive(retention_days=30, archive_dir=archive_dir)
            assert stats["archived"] == 10

            # DB should still be functional after VACUUM
            counts = await store.count_items()
            assert counts["total"] == 0

    async def test_restore_empty_archive(self, tmp_path):
        """Restoring an archive with an empty list returns 0."""
        archive_path = str(tmp_path / "empty_archive.json.gz")
        data = json.dumps([]).encode("utf-8")
        with gzip.open(archive_path, "wb") as f:
            f.write(data)

        db_path = str(tmp_path / "test.db")
        async with Storage(db_path) as store:
            restored = await store.restore_archive(archive_path)
            assert restored == 0


# ---------------------------------------------------------------------------
# URL backfill from original_json
# ---------------------------------------------------------------------------


class TestUrlBackfill:
    async def _row_url(self, store, item_id):
        cursor = await store.db.execute(
            "SELECT url FROM items WHERE id = ?", (item_id,)
        )
        row = await cursor.fetchone()
        return row[0] if row else None

    async def test_backfill_recovers_url_from_original_json(self, tmp_db_path):
        """Items with empty url get url restored from original_json on reopen."""
        # First open: save items, then manually wipe the url column.
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.original = make_item(
                url="https://example.com/restored", content="will lose url"
            )
            await store.save_item(item)
            target_id = item.id
            # Simulate legacy rows: clear url even though original_json has it.
            await store.db.execute(
                "UPDATE items SET url = '' WHERE id = ?", (target_id,)
            )
            await store.db.commit()
            assert await self._row_url(store, target_id) == ""

        # Reopen: backfill should run and restore the URL.
        async with Storage(tmp_db_path) as store:
            assert (
                await self._row_url(store, target_id)
                == "https://example.com/restored"
            )

    async def test_backfill_skips_items_with_url(self, tmp_db_path):
        """Items that already have a url are not touched."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.original = make_item(url="https://example.com/keep")
            await store.save_item(item)
            target_id = item.id

        async with Storage(tmp_db_path) as store:
            assert (
                await self._row_url(store, target_id)
                == "https://example.com/keep"
            )

    async def test_backfill_handles_missing_url_in_json(self, tmp_db_path):
        """Rows whose original_json lacks a url stay empty (no crash)."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.original = make_item(url="")  # no url to recover
            await store.save_item(item)
            target_id = item.id
            # Force empty url just in case
            await store.db.execute(
                "UPDATE items SET url = '' WHERE id = ?", (target_id,)
            )
            await store.db.commit()

        async with Storage(tmp_db_path) as store:
            assert await self._row_url(store, target_id) == ""

    async def test_backfill_handles_malformed_json(self, tmp_db_path):
        """Malformed original_json is skipped silently."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            await store.save_item(item)
            target_id = item.id
            await store.db.execute(
                "UPDATE items SET url = '', original_json = ? WHERE id = ?",
                ("{not valid json", target_id),
            )
            await store.db.commit()

        # Reopen should not raise.
        async with Storage(tmp_db_path) as store:
            assert await self._row_url(store, target_id) == ""

    async def test_backfill_is_idempotent(self, tmp_db_path):
        """Reopening multiple times does not corrupt or duplicate work."""
        async with Storage(tmp_db_path) as store:
            item = make_processed_item()
            item.original = make_item(url="https://example.com/loop")
            await store.save_item(item)
            target_id = item.id
            await store.db.execute(
                "UPDATE items SET url = '' WHERE id = ?", (target_id,)
            )
            await store.db.commit()

        # First reopen — backfills.
        async with Storage(tmp_db_path) as store:
            assert (
                await self._row_url(store, target_id)
                == "https://example.com/loop"
            )

        # Second reopen — nothing to do, still correct.
        async with Storage(tmp_db_path) as store:
            assert (
                await self._row_url(store, target_id)
                == "https://example.com/loop"
            )

    async def test_backfill_batch_multiple_items(self, tmp_db_path):
        """All eligible items are updated in a single sweep."""
        async with Storage(tmp_db_path) as store:
            ids = []
            for i in range(5):
                item = make_processed_item(content=f"item {i}")
                item.original = make_item(
                    url=f"https://example.com/{i}", content=f"item {i}"
                )
                await store.save_item(item)
                ids.append(item.id)
            # Wipe url column for all.
            await store.db.execute("UPDATE items SET url = ''")
            await store.db.commit()

        async with Storage(tmp_db_path) as store:
            for i, item_id in enumerate(ids):
                assert (
                    await self._row_url(store, item_id)
                    == f"https://example.com/{i}"
                )
