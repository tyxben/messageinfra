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
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert result.stats.total == 2
        source.fetch.assert_awaited_once()
        source.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_truncates_before_process_request_validation(
        self, tmp_db_path: str
    ) -> None:
        """Large fetch bursts are truncated before building ProcessRequest."""
        items = [make_item(source="burst", content=f"item {i}") for i in range(250)]
        source = _make_source(items=items)
        scheduler = Scheduler(config=Config(max_batch_size=500), storage_path=tmp_db_path)

        async def fake_process(request, feedback_examples=None):
            assert len(request.items) == 200
            return _make_response(n_items=0)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, side_effect=fake_process) as mock_process,
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        mock_process.assert_awaited_once()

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
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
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
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, side_effect=OSError("disk full")),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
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
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
        ):
            await scheduler.run_once()

        # No passed items => save_batch should not be called
        mock_save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_run_once_purges_old_items(self, tmp_db_path: str) -> None:
        """purge_old_items is called after save_batch."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0) as mock_purge,
        ):
            await scheduler.run_once()

        mock_purge.assert_awaited_once_with(scheduler._config.storage.max_items)

    @pytest.mark.asyncio
    async def test_run_once_purge_failure_does_not_crash(self, tmp_db_path: str) -> None:
        """If purge_old_items raises, run_once still completes."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, side_effect=OSError("disk error")),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert scheduler.run_count == 1

    @pytest.mark.asyncio
    async def test_cross_run_dedup_skips_known_items(self, tmp_db_path: str) -> None:
        """Items whose content_hash already exists in storage are skipped."""
        known_item = make_item(source="rss", content="already stored content")
        new_item = make_item(source="rss", content="brand new content")
        source = _make_source(items=[known_item, new_item])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(
                scheduler._storage,
                "existing_hashes",
                new_callable=AsyncMock,
                return_value={known_item.content_hash},
            ),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response) as mock_process,
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
        ):
            await scheduler.run_once()

        # Pipeline should only receive the new item
        call_args = mock_process.call_args[0][0]
        assert len(call_args.items) == 1
        assert call_args.items[0].content == "brand new content"

    @pytest.mark.asyncio
    async def test_cross_run_dedup_all_known(self, tmp_db_path: str) -> None:
        """If all fetched items are already stored, pipeline is not called."""
        item = make_item(source="rss", content="known")
        source = _make_source(items=[item])

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(
                scheduler._storage,
                "existing_hashes",
                new_callable=AsyncMock,
                return_value={item.content_hash},
            ),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock) as mock_process,
        ):
            result = await scheduler.run_once()

        assert result.stats.total == 0
        mock_process.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cross_run_dedup_failure_proceeds(self, tmp_db_path: str) -> None:
        """If existing_hashes raises, processing continues without dedup."""
        item = make_item(source="rss", content="some content")
        source = _make_source(items=[item])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(
                scheduler._storage,
                "existing_hashes",
                new_callable=AsyncMock,
                side_effect=OSError("db locked"),
            ),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response) as mock_process,
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
        ):
            result = await scheduler.run_once()

        # Should still process — dedup failure is non-fatal
        assert result.status == "completed"
        mock_process.assert_awaited_once()


# ---------------------------------------------------------------------------
# Start / Stop lifecycle
# ---------------------------------------------------------------------------


class TestBriefingSave:
    """Tests for saving briefing to storage during run_once."""

    @pytest.mark.asyncio
    async def test_run_once_saves_briefing(self, tmp_db_path: str) -> None:
        """memory_set is called with 'latest_briefing' when response has briefing."""
        from messageinfra.models import BriefingOverview

        source = _make_source(items=[make_item()])
        briefing = BriefingOverview(
            executive_summary="AI is evolving fast.",
            key_trends=["LLM agents", "Multimodal models"],
            action_items=["Review latest papers"],
        )
        response = _make_response(n_items=1)
        response.briefing = briefing

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock) as mock_memory_set,
            # Skip cache precompute so we can isolate the briefing memory_set call
            patch.object(scheduler, "_precompute_caches", new_callable=AsyncMock),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        # run_once now persists multiple memory keys per cycle (source_health,
        # latest_briefing, and the daily-summary markers). Locate the
        # latest_briefing call specifically rather than asserting a single call.
        import json
        briefing_calls = [
            c for c in mock_memory_set.await_args_list if c[0][0] == "latest_briefing"
        ]
        assert len(briefing_calls) == 1
        saved_data = json.loads(briefing_calls[0][0][1])
        assert saved_data["executive_summary"] == "AI is evolving fast."
        assert saved_data["key_trends"] == ["LLM agents", "Multimodal models"]
        assert saved_data["action_items"] == ["Review latest papers"]
        assert "generated_at" in saved_data
        assert saved_data["items_count"] == 1


class TestSourceHealthPersistence:
    """Tests for persisting per-source health metadata during run_once."""

    @pytest.mark.asyncio
    async def test_run_once_persists_source_health(self, tmp_db_path: str) -> None:
        """run_once writes a 'source_health' memory key describing each source."""
        import json

        good = _make_source(name="good-src", items=[make_item(source="good-src")])
        bad = _make_source(name="bad-src", error=RuntimeError("boom"))
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[good, bad]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler, "_check_and_run_daily_summary", new_callable=AsyncMock),
            patch.object(scheduler, "_precompute_caches", new_callable=AsyncMock),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock) as mock_memory_set,
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
        ):
            await scheduler.run_once()

        # Locate the source_health write specifically.
        health_calls = [
            c for c in mock_memory_set.await_args_list if c[0][0] == "source_health"
        ]
        assert len(health_calls) == 1
        health = json.loads(health_calls[0][0][1])
        # One health record per source, regardless of success/failure.
        assert len(health) == 2
        by_name = {h["source"]: h for h in health}
        assert by_name["good-src"]["ok"] is True
        assert by_name["good-src"]["count"] == 1
        assert by_name["good-src"]["error"] == ""
        assert by_name["bad-src"]["ok"] is False
        assert by_name["bad-src"]["count"] == 0
        assert "boom" in by_name["bad-src"]["error"]
        # ISO-8601 timestamp present on each record.
        assert by_name["good-src"]["fetched_at"]

    @pytest.mark.asyncio
    async def test_source_health_persist_failure_is_non_fatal(self, tmp_db_path: str) -> None:
        """A failure writing source_health must not abort the run."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        async def _failing_set(key, value):
            if key == "source_health":
                raise OSError("disk full")

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler, "_check_and_run_daily_summary", new_callable=AsyncMock),
            patch.object(scheduler, "_precompute_caches", new_callable=AsyncMock),
            patch.object(scheduler._storage, "memory_set", new=_failing_set),
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert scheduler.run_count == 1


class TestRunOnceDailySummary:
    """run_once should invoke the daily-summary maintenance (idempotent)."""

    @pytest.mark.asyncio
    async def test_run_once_invokes_daily_summary(self, tmp_db_path: str) -> None:
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(scheduler, "_precompute_caches", new_callable=AsyncMock),
            patch.object(
                scheduler, "_check_and_run_daily_summary", new_callable=AsyncMock,
            ) as mock_daily,
        ):
            await scheduler.run_once()

        mock_daily.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_daily_summary_failure_is_non_fatal(self, tmp_db_path: str) -> None:
        """If the daily-summary step raises, run_once still completes."""
        source = _make_source(items=[make_item()])
        response = _make_response(n_items=1)

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, return_value=response),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=1),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "purge_old_items", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(scheduler, "_precompute_caches", new_callable=AsyncMock),
            patch.object(
                scheduler,
                "_check_and_run_daily_summary",
                new_callable=AsyncMock,
                side_effect=RuntimeError("daily summary blew up"),
            ),
        ):
            result = await scheduler.run_once()

        assert result.status == "completed"
        assert scheduler.run_count == 1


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
                "items_in_window",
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
                "items_in_window",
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
        """get_digest(hours=1) delegates time filtering to items_in_window()."""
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

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=[recent_item],
            ) as mock_window,
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=1, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=1)

        # Verify items_in_window was called with the correct hours
        mock_window.assert_awaited_once_with(1)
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
        assert scheduler._interval_minutes == 720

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
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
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
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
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
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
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
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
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
    async def test_digest_malformed_items(self, tmp_db_path: str) -> None:
        """Items with missing fields are aggregated without crashing."""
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
        missing_fields_item = {
            "id": "sparse",
            "title": "Sparse",
            # no source, urgency, or topics keys
            "summary": "",
            "processed_at": now.isoformat(),
        }

        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=[good_item, missing_fields_item],
            ),
            patch.object(scheduler._trend, "analyze_trends", new_callable=AsyncMock, return_value=TrendReport(period_hours=24, total_items=0)),
            patch.object(scheduler._trend, "detect_emerging_topics", new_callable=AsyncMock, return_value=[]),
        ):
            digest = await scheduler.get_digest(hours=24)

        # Should not crash. Both items are counted since SQL did the filtering.
        assert digest["total_items"] == 2
        assert digest["by_topic"].get("tech", 0) == 1
        # Missing source defaults to "unknown"
        assert digest["by_source"].get("unknown", 0) == 1


# ---------------------------------------------------------------------------
# Empty topics edge case
# ---------------------------------------------------------------------------


def _make_fake_datetime(fixed_now: datetime) -> type:
    """Return a datetime subclass where ``now()`` returns *fixed_now* for
    naive calls and falls through to the real ``datetime.now(tz)`` for
    timezone-aware calls (used by ``datetime.now(timezone.utc)``)."""
    _real_datetime = datetime

    class _FakeDT(_real_datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is not None:
                return _real_datetime.now(tz)
            return fixed_now

    return _FakeDT


class TestDailySummary:
    """Tests for the daily summary feature."""

    @pytest.mark.asyncio
    async def test_generates_at_target_hour(self, tmp_db_path: str) -> None:
        """Daily summary generates when current hour >= target and not yet done today."""
        import json

        scheduler = Scheduler(storage_path=tmp_db_path)

        items = [
            {
                "id": "a",
                "title": "Item A",
                "source": "rss",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "",
                "processed_at": datetime.now(timezone.utc).isoformat(),
            },
        ]

        briefing_json = json.dumps({
            "executive_summary": "Big news today.",
            "must_read": [{"title": "X"}],
            "topic_insights": [{"topic": "ai", "summary": "s"}],
            "key_trends": ["trend1"],
            "action_items": ["do x"],
            "skip_summary": "skipped y",
        })

        memory: dict[str, str] = {"latest_briefing": briefing_json}

        async def fake_get(key):
            return memory.get(key)

        async def fake_set(key, value):
            memory[key] = value

        fixed_now = datetime(2026, 5, 28, 9, 30, 0)
        _FakeDT = _make_fake_datetime(fixed_now)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new=fake_set),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=items,
            ),
            patch("messageinfra.scheduler.datetime", _FakeDT),
        ):
            await scheduler._check_and_run_daily_summary()

        assert memory.get("last_daily_summary_date") == "2026-05-28"
        digest_raw = memory.get("daily_digest_2026-05-28")
        assert digest_raw is not None
        digest = json.loads(digest_raw)
        assert digest["date"] == "2026-05-28"
        assert digest["items_count"] == 1
        assert digest["executive_summary"] == "Big news today."
        assert digest["key_trends"] == ["trend1"]
        assert digest["action_items"] == ["do x"]
        assert digest["is_daily"] is True
        assert digest["stats"]["by_topic"] == {"ai": 1}
        assert digest["stats"]["by_urgency"] == {"high": 1}
        assert digest["stats"]["by_source"] == {"rss": 1}

    @pytest.mark.asyncio
    async def test_does_not_regenerate_same_day(self, tmp_db_path: str) -> None:
        """If last_daily_summary_date is today, do nothing."""
        scheduler = Scheduler(storage_path=tmp_db_path)

        today = datetime.now().strftime("%Y-%m-%d")
        memory: dict[str, str] = {"last_daily_summary_date": today}

        async def fake_get(key):
            return memory.get(key)

        fixed_now = datetime(2026, 5, 28, 14, 0, 0)
        today_local = fixed_now.strftime("%Y-%m-%d")
        memory["last_daily_summary_date"] = today_local
        _FakeDT = _make_fake_datetime(fixed_now)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock) as mock_set,
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock) as mock_items,
            patch("messageinfra.scheduler.datetime", _FakeDT),
        ):
            await scheduler._check_and_run_daily_summary()

        # Storage queries that signal "generate now" must NOT be called
        mock_items.assert_not_awaited()
        mock_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_does_not_run_before_target_hour(self, tmp_db_path: str) -> None:
        """Before configured hour (default 9), daily summary should not generate."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        memory: dict[str, str] = {}

        async def fake_get(key):
            return memory.get(key)

        fixed_now = datetime(2026, 5, 28, 7, 0, 0)  # 7am
        _FakeDT = _make_fake_datetime(fixed_now)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock) as mock_set,
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock) as mock_items,
            patch("messageinfra.scheduler.datetime", _FakeDT),
        ):
            await scheduler._check_and_run_daily_summary()

        mock_items.assert_not_awaited()
        mock_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_custom_summary_hour(self, tmp_db_path: str) -> None:
        """daily_summary_hour from config controls when the summary runs."""
        cfg = Config(daily_summary_hour=14)
        scheduler = Scheduler(config=cfg, storage_path=tmp_db_path)

        memory: dict[str, str] = {}

        async def fake_get(key):
            return memory.get(key)

        async def fake_set(key, value):
            memory[key] = value

        # At 13:00 — should NOT run
        fixed_early = datetime(2026, 5, 28, 13, 0, 0)
        _FakeDTEarly = _make_fake_datetime(fixed_early)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new=fake_set),
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
            patch("messageinfra.scheduler.datetime", _FakeDTEarly),
        ):
            await scheduler._check_and_run_daily_summary()

        assert "last_daily_summary_date" not in memory

        # At 14:30 — should run
        fixed_after = datetime(2026, 5, 28, 14, 30, 0)
        _FakeDTAfter = _make_fake_datetime(fixed_after)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new=fake_set),
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
            patch("messageinfra.scheduler.datetime", _FakeDTAfter),
        ):
            await scheduler._check_and_run_daily_summary()

        assert memory.get("last_daily_summary_date") == "2026-05-28"

    @pytest.mark.asyncio
    async def test_handles_missing_briefing(self, tmp_db_path: str) -> None:
        """Daily summary still generates with empty narrative when no latest_briefing."""
        import json

        scheduler = Scheduler(storage_path=tmp_db_path)
        memory: dict[str, str] = {}

        async def fake_get(key):
            return memory.get(key)

        async def fake_set(key, value):
            memory[key] = value

        fixed_now = datetime(2026, 5, 28, 9, 5, 0)
        _FakeDT = _make_fake_datetime(fixed_now)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new=fake_set),
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
            patch("messageinfra.scheduler.datetime", _FakeDT),
        ):
            await scheduler._check_and_run_daily_summary()

        digest_raw = memory.get("daily_digest_2026-05-28")
        assert digest_raw is not None
        digest = json.loads(digest_raw)
        assert digest["executive_summary"] == ""
        assert digest["must_read"] == []
        assert digest["items_count"] == 0


class TestPrecomputeCaches:
    """Tests for Scheduler._precompute_caches — populates dashboard caches."""

    @pytest.mark.asyncio
    async def test_writes_digest_and_trends_keys(self, tmp_db_path: str) -> None:
        """_precompute_caches writes cache:digest:24h, cache:digest:48h, cache:trends:168h."""
        import json

        scheduler = Scheduler(storage_path=tmp_db_path)

        sample_items = [
            {
                "id": "x",
                "title": "T",
                "source": "rss",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "",
                "filter_score": 0.9,
                "credibility_score": 0.8,
                "processed_at": datetime.now(timezone.utc).isoformat(),
            }
        ]

        memory: dict[str, str] = {}

        async def fake_set(key, value):
            memory[key] = value

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=sample_items,
            ),
            patch.object(
                scheduler._storage,
                "memory_set",
                new=fake_set,
            ),
            patch.object(
                scheduler._trend,
                "analyze_trends",
                new_callable=AsyncMock,
                return_value=TrendReport(period_hours=24, total_items=1, high_urgency_count=1),
            ),
            patch.object(
                scheduler._trend,
                "detect_emerging_topics",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            await scheduler._precompute_caches()

        # All three cache keys present
        assert "cache:digest:24h" in memory
        assert "cache:digest:48h" in memory
        assert "cache:trends:168h" in memory

        # Each payload is valid JSON with the expected shape
        digest_24 = json.loads(memory["cache:digest:24h"])
        assert digest_24["hours"] == 24
        assert digest_24["total_items"] == 1
        assert "items" in digest_24
        assert "trends" in digest_24
        assert "cached_at" in digest_24

        trends_168 = json.loads(memory["cache:trends:168h"])
        assert trends_168["hours"] == 168
        assert "top_topics" in trends_168
        assert "cached_at" in trends_168

    @pytest.mark.asyncio
    async def test_handles_trend_failure(self, tmp_db_path: str) -> None:
        """_precompute_caches still writes digest cache when trend analysis fails."""
        import json

        scheduler = Scheduler(storage_path=tmp_db_path)
        memory: dict[str, str] = {}

        async def fake_set(key, value):
            memory[key] = value

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch.object(
                scheduler._storage,
                "memory_set",
                new=fake_set,
            ),
            patch.object(
                scheduler._trend,
                "analyze_trends",
                new_callable=AsyncMock,
                side_effect=RuntimeError("trend engine down"),
            ),
            patch.object(
                scheduler._trend,
                "detect_emerging_topics",
                new_callable=AsyncMock,
                side_effect=RuntimeError("emerging down"),
            ),
        ):
            await scheduler._precompute_caches()

        # Digest caches still written with empty trend section
        assert "cache:digest:24h" in memory
        digest = json.loads(memory["cache:digest:24h"])
        assert digest["total_items"] == 0
        assert digest["trends"]["top_topics"] == []
        assert digest["trends"]["high_urgency_count"] == 0
        # Trends key skipped because analyze_trends raised
        assert "cache:trends:168h" not in memory

    @pytest.mark.asyncio
    async def test_storage_failure_is_non_fatal(self, tmp_db_path: str) -> None:
        """_precompute_caches swallows storage exceptions silently."""
        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                side_effect=OSError("disk gone"),
            ),
            patch.object(
                scheduler._storage,
                "memory_set",
                new_callable=AsyncMock,
            ),
            patch.object(
                scheduler._trend,
                "analyze_trends",
                new_callable=AsyncMock,
                side_effect=RuntimeError("also down"),
            ),
            patch.object(
                scheduler._trend,
                "detect_emerging_topics",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            # Should not raise even when everything below fails
            await scheduler._precompute_caches()

    @pytest.mark.asyncio
    async def test_run_once_invokes_precompute(self, tmp_db_path: str) -> None:
        """run_once calls _precompute_caches at the end of the cycle."""
        source = _make_source(items=[])
        scheduler = Scheduler(storage_path=tmp_db_path)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(
                scheduler,
                "_precompute_caches",
                new_callable=AsyncMock,
            ) as mock_precompute,
        ):
            await scheduler.run_once()

        mock_precompute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cache_survives_after_storage_close(
        self, tmp_db_path: str
    ) -> None:
        """Cache written to SQLite is readable after closing + reopening the
        same database file (i.e. it persists across scheduler restarts)."""
        from messageinfra.storage import Storage

        # First scheduler — write a cache via a real Storage instance
        scheduler = Scheduler(storage_path=tmp_db_path)
        await scheduler._storage.open()

        with (
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=[],
            ),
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
                return_value=[],
            ),
        ):
            await scheduler._precompute_caches()

        await scheduler._storage.close()

        # Second instance — read the value back
        storage2 = Storage(tmp_db_path)
        await storage2.open()
        try:
            raw = await storage2.memory_get("cache:digest:24h")
            assert raw is not None
            import json
            blob = json.loads(raw)
            assert blob["hours"] == 24
        finally:
            await storage2.close()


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
