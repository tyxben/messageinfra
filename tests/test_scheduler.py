"""Tests for messageinfra.scheduler."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from .conftest import make_item, make_processed_item
from messageinfra.config import Config
from messageinfra.models import (
    FilterResult,
    InfoItem,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    TrendReport,
)
from messageinfra.scheduler import Scheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(
    n_items: int = 2,
    passed: bool = True,
) -> ProcessResponse:
    """Build a ProcessResponse with *n_items* results."""
    results = [make_processed_item(passed=passed) for _ in range(n_items)]
    return ProcessResponse(
        status="completed",
        results=results,
        stats=ProcessStats(
            total=n_items,
            filtered_in=n_items if passed else 0,
            filtered_out=0 if passed else n_items,
        ),
    )


def _make_source(
    name: str = "test-source",
    items: list[InfoItem] | None = None,
    error: Exception | None = None,
) -> MagicMock:
    """Return a mock Source with controllable fetch()."""
    source = MagicMock()
    source.name = name
    if error:
        source.fetch = AsyncMock(side_effect=error)
    else:
        source.fetch = AsyncMock(return_value=items if items is not None else [make_item()])
    source.close = AsyncMock()
    return source


# ---------------------------------------------------------------------------
# run_once() tests
# ---------------------------------------------------------------------------


class TestRunOnce:
    """Tests for a single fetch-process-store cycle."""

    @pytest.mark.asyncio
    async def test_fetches_and_processes(self, tmp_db_path: str) -> None:
        """run_once() fetches from sources, processes, and stores."""
        items = [make_item(source="s1"), make_item(source="s2")]
        source = _make_source(items=items)
        response = _make_response(n_items=2)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=2),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert result.stats.total == 2
        source.fetch.assert_awaited_once()
        source.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_source_failure_partial_success(self, tmp_db_path: str) -> None:
        """If one source fails, others still contribute items."""
        good_source = _make_source(name="good", items=[make_item(source="good")])
        bad_source = _make_source(name="bad", error=RuntimeError("network down"))
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[good_source, bad_source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        good_source.fetch.assert_awaited_once()
        bad_source.fetch.assert_awaited_once()
        # Both sources should be closed regardless of fetch outcome
        good_source.close.assert_awaited_once()
        bad_source.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_fetch_results(self, tmp_db_path: str) -> None:
        """run_once() with no items yields an empty response without calling pipeline."""
        source = _make_source(items=[])

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock) as mock_process,
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock) as mock_save,
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert result.stats.total == 0
        mock_process.assert_not_awaited()
        mock_save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_all_sources_fail(self, tmp_db_path: str) -> None:
        """If all sources fail, we still get a valid empty response."""
        bad1 = _make_source(name="bad1", error=RuntimeError("fail"))
        bad2 = _make_source(name="bad2", error=TimeoutError("timeout"))

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[bad1, bad2]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock) as mock_process,
        ):
            result = await scheduler.run_once()

        assert result.stats.total == 0
        mock_process.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_storage_failure_does_not_crash(self, tmp_db_path: str) -> None:
        """If storage.save_batch raises, run_once still returns the response."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, side_effect=RuntimeError("disk full")),
        ):
            result = await scheduler.run_once()

        # Should return successfully despite storage failure
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_only_passed_items_stored(self, tmp_db_path: str) -> None:
        """Only items that passed filtering are sent to storage."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=2, passed=False)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock) as mock_save,
        ):
            await scheduler.run_once()

        # No passed items => save_batch should not be called
        mock_save.assert_not_awaited()


# ---------------------------------------------------------------------------
# Start / Stop lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    """Tests for start/stop and the background loop."""

    @pytest.mark.asyncio
    async def test_start_and_stop(self, tmp_db_path: str) -> None:
        """Scheduler can be started and stopped cleanly."""
        scheduler = Scheduler(storage_path=tmp_db_path, interval_minutes=60)

        with (
            patch.object(scheduler, "run_once", new_callable=AsyncMock, return_value=_make_response()),
            patch.object(scheduler._storage, "open", new_callable=AsyncMock),
            patch.object(scheduler._storage, "close", new_callable=AsyncMock),
        ):
            await scheduler.start()
            assert scheduler.is_running is True
            assert scheduler._task is not None

            # Give the loop a moment to execute run_once
            await asyncio.sleep(0.05)

            await scheduler.stop()
            assert scheduler.is_running is False
            assert scheduler._task is None

    @pytest.mark.asyncio
    async def test_stop_when_not_running(self, tmp_db_path: str) -> None:
        """Calling stop() when not running is a no-op."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.is_running is False
        await scheduler.stop()  # should not raise
        assert scheduler.is_running is False

    @pytest.mark.asyncio
    async def test_double_start_is_noop(self, tmp_db_path: str) -> None:
        """Starting an already-running scheduler does nothing."""
        scheduler = Scheduler(storage_path=tmp_db_path, interval_minutes=60)

        with (
            patch.object(scheduler, "run_once", new_callable=AsyncMock, return_value=_make_response()),
            patch.object(scheduler._storage, "open", new_callable=AsyncMock) as mock_open,
            patch.object(scheduler._storage, "close", new_callable=AsyncMock),
        ):
            await scheduler.start()
            first_task = scheduler._task

            await scheduler.start()  # second call
            assert scheduler._task is first_task  # same task object
            assert mock_open.await_count == 1  # only opened once

            await scheduler.stop()


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Tests for is_running, run_count, last_run_at."""

    @pytest.mark.asyncio
    async def test_is_running_default(self) -> None:
        scheduler = Scheduler()
        assert scheduler.is_running is False

    @pytest.mark.asyncio
    async def test_run_count_increments(self, tmp_db_path: str) -> None:
        """run_count increases by 1 after each run_once()."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.run_count == 0

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[]),
        ):
            await scheduler.run_once()
            assert scheduler.run_count == 1

            await scheduler.run_once()
            assert scheduler.run_count == 2

    @pytest.mark.asyncio
    async def test_last_run_at_updates(self, tmp_db_path: str) -> None:
        """last_run_at is None initially, then set after run_once()."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.last_run_at is None

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[]),
        ):
            await scheduler.run_once()

        assert scheduler.last_run_at is not None
        assert isinstance(scheduler.last_run_at, datetime)
        assert scheduler.last_run_at.tzinfo is not None  # timezone-aware

    @pytest.mark.asyncio
    async def test_last_run_at_advances(self, tmp_db_path: str) -> None:
        """last_run_at moves forward with each run."""
        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[]),
        ):
            await scheduler.run_once()
            first = scheduler.last_run_at

            await scheduler.run_once()
            second = scheduler.last_run_at

        assert second >= first  # type: ignore[operator]


# ---------------------------------------------------------------------------
# get_digest()
# ---------------------------------------------------------------------------


class TestGetDigest:
    """Tests for the digest query."""

    @pytest.mark.asyncio
    async def test_digest_structure(self, tmp_db_path: str) -> None:
        """get_digest() returns a dict with the expected keys."""
        recent_items = [
            {
                "id": "abc",
                "title": "Test",
                "source": "rss",
                "urgency": "medium",
                "topics": ["ai", "tech"],
                "summary": "Summary",
                "processed_at": datetime.now(timezone.utc).isoformat(),
            },
        ]

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "recent_items",
                new_callable=AsyncMock,
                return_value=recent_items,
            ),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=24, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=24)

        assert "total_items" in digest
        assert "by_topic" in digest
        assert "by_urgency" in digest
        assert "by_source" in digest
        assert "items" in digest
        assert "hours" in digest
        assert "trends" in digest
        assert digest["hours"] == 24
        assert digest["total_items"] == 1
        assert digest["by_topic"]["ai"] == 1
        assert digest["by_topic"]["tech"] == 1
        assert digest["by_urgency"]["medium"] == 1
        assert digest["by_source"]["rss"] == 1

    @pytest.mark.asyncio
    async def test_digest_empty_storage(self, tmp_db_path: str) -> None:
        """get_digest() with no items returns zeroed-out summary."""
        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "recent_items",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=24, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest()

        assert digest["total_items"] == 0
        assert digest["by_topic"] == {}
        assert digest["by_urgency"] == {}
        assert digest["by_source"] == {}
        assert digest["items"] == []

    @pytest.mark.asyncio
    async def test_digest_filters_by_hours(self, tmp_db_path: str) -> None:
        """get_digest(hours=1) excludes items older than 1 hour."""
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        recent_item = {
            "id": "new",
            "title": "New",
            "source": "rss",
            "urgency": "low",
            "topics": ["tech"],
            "summary": "",
            "processed_at": now.isoformat(),
        }
        old_item = {
            "id": "old",
            "title": "Old",
            "source": "rss",
            "urgency": "high",
            "topics": ["finance"],
            "summary": "",
            "processed_at": (now - timedelta(hours=48)).isoformat(),
        }

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "recent_items",
                new_callable=AsyncMock,
                return_value=[recent_item, old_item],
            ),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=1, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=1)

        assert digest["total_items"] == 1
        assert digest["by_topic"] == {"tech": 1}


# ---------------------------------------------------------------------------
# Configuration / construction
# ---------------------------------------------------------------------------


class TestConstruction:
    """Tests for constructor options."""

    def test_default_topics(self) -> None:
        scheduler = Scheduler()
        assert scheduler._topics == ["tech", "ai"]

    def test_custom_topics(self) -> None:
        scheduler = Scheduler(topics=["finance", "crypto"])
        assert scheduler._topics == ["finance", "crypto"]

    def test_custom_interval(self) -> None:
        scheduler = Scheduler(interval_minutes=5)
        assert scheduler._interval_minutes == 5

    def test_default_interval(self) -> None:
        scheduler = Scheduler()
        assert scheduler._interval_minutes == 30

    def test_default_config(self) -> None:
        """Without an explicit config, Config.from_env() is used."""
        scheduler = Scheduler()
        assert isinstance(scheduler._config, Config)

    def test_custom_config(self) -> None:
        cfg = Config(max_batch_size=10)
        scheduler = Scheduler(config=cfg)
        assert scheduler._config.max_batch_size == 10

    def test_custom_storage_path(self) -> None:
        scheduler = Scheduler(storage_path="/tmp/custom.db")
        assert scheduler._storage.db_path == "/tmp/custom.db"

    def test_default_storage_path(self) -> None:
        scheduler = Scheduler()
        assert scheduler._storage.db_path == "messageinfra.db"


# ---------------------------------------------------------------------------
# Topics passed to registry
# ---------------------------------------------------------------------------


class TestTopicsRouting:
    """Verify that the configured topics are forwarded to the registry."""

    @pytest.mark.asyncio
    async def test_topics_forwarded_to_registry(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=["science"], storage_path=tmp_db_path)

        with patch.object(
            scheduler._registry,
            "by_topics",
            return_value=[],
        ) as mock_by_topics:
            await scheduler.run_once()

        mock_by_topics.assert_called_once_with(["science"])


# ---------------------------------------------------------------------------
# Profile support
# ---------------------------------------------------------------------------


class TestProfileSupport:
    """Tests for passing profile to Pipeline."""

    def test_profile_passed_to_pipeline(self) -> None:
        from messageinfra.models import UserProfile

        profile = UserProfile(name="Test", role="dev")
        scheduler = Scheduler(profile=profile)
        assert scheduler._pipeline._profile is profile

    def test_no_profile_by_default(self) -> None:
        scheduler = Scheduler()
        assert scheduler._pipeline._profile is None


# ---------------------------------------------------------------------------
# Digest includes trend data
# ---------------------------------------------------------------------------


class TestDigestTrends:
    """Tests for trend data in digest output."""

    @pytest.mark.asyncio
    async def test_digest_includes_trends(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        with (
            patch.object(scheduler._storage, "recent_items", new_callable=AsyncMock, return_value=[]),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=24, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=24)
        assert "trends" in digest
        assert "top_topics" in digest["trends"]
        assert "emerging" in digest["trends"]
        assert "high_urgency_count" in digest["trends"]

    @pytest.mark.asyncio
    async def test_digest_trend_analysis_failure(self, tmp_db_path: str) -> None:
        """get_digest() returns partial digest when analyze_trends() raises."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        with (
            patch.object(scheduler._storage, "recent_items", new_callable=AsyncMock, return_value=[]),
            patch.object(
                scheduler._trend,
                "analyze_trends",
                new_callable=AsyncMock,
                side_effect=RuntimeError("trend engine broke"),
            ),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=24)

        # Digest should still be returned with zeroed-out trend data
        assert digest["total_items"] == 0
        assert "trends" in digest
        assert digest["trends"]["top_topics"] == []
        assert digest["trends"]["high_urgency_count"] == 0

    @pytest.mark.asyncio
    async def test_digest_emerging_topics_failure(self, tmp_db_path: str) -> None:
        """get_digest() returns digest when only detect_emerging_topics() raises."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        with (
            patch.object(scheduler._storage, "recent_items", new_callable=AsyncMock, return_value=[]),
            patch.object(
                scheduler._trend,
                "analyze_trends",
                new_callable=AsyncMock,
                return_value=TrendReport(period_hours=24, total_items=0),
            ),
            patch.object(
                scheduler._trend,
                "detect_emerging_topics",
                new_callable=AsyncMock,
                side_effect=RuntimeError("emerging detection failed"),
            ),
        ):
            digest = await scheduler.get_digest(hours=24)

        # Trends should be present with top_topics from the successful report
        # but emerging should be empty
        assert "trends" in digest
        assert digest["trends"]["emerging"] == []
        assert digest["trends"]["high_urgency_count"] == 0


# ---------------------------------------------------------------------------
# Error paths in run_once()
# ---------------------------------------------------------------------------


class TestRunOnceErrors:
    """Error-path tests for run_once()."""

    @pytest.mark.asyncio
    async def test_run_once_pipeline_process_failure(self, tmp_db_path: str) -> None:
        """If pipeline.process() raises, run_once() propagates the error.

        The _loop() wrapper catches exceptions so the scheduler keeps running,
        but a direct run_once() call lets the error propagate.  In either case,
        run_count should NOT increment because the cycle did not complete.
        """
        source = _make_source(items=[make_item()])
        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(
                scheduler._pipeline,
                "process",
                new_callable=AsyncMock,
                side_effect=RuntimeError("LLM backend down"),
            ),
        ):
            with pytest.raises(RuntimeError, match="LLM backend down"):
                await scheduler.run_once()

        # run_count should not have incremented because process() raised
        # before the metadata-update step.
        assert scheduler.run_count == 0
        assert scheduler.last_run_at is None

    @pytest.mark.asyncio
    async def test_run_once_increments_count_on_empty(self, tmp_db_path: str) -> None:
        """run_once() with all sources returning empty still increments run_count."""
        source = _make_source(items=[])

        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.run_count == 0
        assert scheduler.last_run_at is None

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert result.stats.total == 0
        assert scheduler.run_count == 1
        assert scheduler.last_run_at is not None


# ---------------------------------------------------------------------------
# Malformed data edge cases
# ---------------------------------------------------------------------------


class TestDigestEdgeCases:
    """Edge-case tests for get_digest() data handling."""

    @pytest.mark.asyncio
    async def test_digest_malformed_timestamps(self, tmp_db_path: str) -> None:
        """Items with invalid/empty processed_at are excluded, not crashing."""
        now = datetime.now(timezone.utc)
        good_item = {
            "id": "good",
            "title": "Good",
            "source": "rss",
            "urgency": "low",
            "topics": ["tech"],
            "summary": "",
            "processed_at": now.isoformat(),
        }
        empty_ts_item = {
            "id": "empty-ts",
            "title": "Empty TS",
            "source": "rss",
            "urgency": "low",
            "topics": ["finance"],
            "summary": "",
            "processed_at": "",
        }
        missing_ts_item = {
            "id": "no-ts",
            "title": "Missing TS",
            "source": "rss",
            "urgency": "medium",
            "topics": ["crypto"],
            "summary": "",
            # no "processed_at" key at all
        }
        garbage_ts_item = {
            "id": "garbage-ts",
            "title": "Garbage TS",
            "source": "rss",
            "urgency": "high",
            "topics": ["sports"],
            "summary": "",
            "processed_at": "not-a-date",
        }

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "recent_items",
                new_callable=AsyncMock,
                return_value=[good_item, empty_ts_item, missing_ts_item, garbage_ts_item],
            ),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=24, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=24)

        # Should not crash. The good item should be included.
        assert digest["total_items"] >= 1
        # Empty string "" < any ISO cutoff string, so empty_ts and missing_ts are excluded.
        # "not-a-date" starts with 'n' which is < '2' in ISO dates, also excluded.
        assert digest["by_topic"].get("tech", 0) == 1


# ---------------------------------------------------------------------------
# Empty topics edge case
# ---------------------------------------------------------------------------


class TestEmptyTopics:
    """Edge cases for scheduler constructed with empty topic list."""

    @pytest.mark.asyncio
    async def test_scheduler_empty_topics(self, tmp_db_path: str) -> None:
        """Scheduler with topics=[] falls back to defaults due to `or` semantics.

        The constructor uses ``topics or ["tech", "ai"]``, so an empty list
        is treated as falsy and replaced with defaults.  run_once() still
        works even if the registry returns no sources for those topics.
        """
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        # Empty list is falsy — defaults kick in
        assert scheduler._topics == ["tech", "ai"]

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[]) as mock_by_topics,
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock) as mock_process,
        ):
            result = await scheduler.run_once()

        mock_by_topics.assert_called_once_with(["tech", "ai"])
        mock_process.assert_not_awaited()
        assert result.status == "completed"
        assert result.stats.total == 0
        assert scheduler.run_count == 1
