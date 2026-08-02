"""Tests for messageinfra.scheduler."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from .conftest import make_item, make_processed_item
from messageinfra.config import BudgetConfig, Config, ProviderConfig, StorageConfig
from messageinfra.models import (
    FilterResult,
    InfoItem,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    TrendReport,
    UserProfile,
)
from messageinfra.scheduler import BEIJING_TIMEZONE, Scheduler, daily_digest_date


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


class TestDeepSeekPeakPricingPolicy:
    """Automatic DeepSeek cycles avoid the announced Beijing peak windows."""

    @pytest.fixture
    def scheduler(self) -> Scheduler:
        return Scheduler(config=Config(deepseek_offpeak_only=True))

    @pytest.mark.parametrize(
        ("hour", "minute", "expected"),
        [
            (8, 59, False),
            (9, 0, True),
            (11, 59, True),
            (12, 0, False),
            (13, 59, False),
            (14, 0, True),
            (17, 59, True),
            (18, 0, False),
        ],
    )
    def test_official_peak_boundaries(
        self, scheduler: Scheduler, hour: int, minute: int, expected: bool
    ) -> None:
        now = datetime(2026, 7, 10, hour, minute, tzinfo=ZoneInfo("Asia/Shanghai"))
        assert scheduler.is_deepseek_peak_pricing(now) is expected

    @pytest.mark.parametrize(
        ("hour", "minute", "allowed_hour", "allowed_minute"),
        [
            (8, 44, 8, 44),
            (8, 45, 12, 5),
            (9, 0, 12, 5),
            (12, 0, 12, 5),
            (12, 5, 12, 5),
            (13, 44, 13, 44),
            (13, 45, 18, 5),
            (14, 0, 18, 5),
            (18, 0, 18, 5),
            (18, 5, 18, 5),
        ],
    )
    def test_guard_and_resume_buffer(
        self,
        scheduler: Scheduler,
        hour: int,
        minute: int,
        allowed_hour: int,
        allowed_minute: int,
    ) -> None:
        tz = ZoneInfo("Asia/Shanghai")
        now = datetime(2026, 7, 10, hour, minute, tzinfo=tz)
        allowed = scheduler.next_automatic_run_allowed_at(now).astimezone(tz)
        assert (allowed.hour, allowed.minute) == (allowed_hour, allowed_minute)

    def test_policy_uses_explicit_beijing_timezone(self, scheduler: Scheduler) -> None:
        # 01:00 UTC is 09:00 Beijing time.
        now = datetime(2026, 7, 10, 1, 0, tzinfo=timezone.utc)
        assert scheduler.is_deepseek_peak_pricing(now) is True
        allowed = scheduler.next_automatic_run_allowed_at(now)
        assert allowed == datetime(2026, 7, 10, 4, 5, tzinfo=timezone.utc)

    def test_policy_disabled_for_non_deepseek_provider(self) -> None:
        cfg = Config(
            provider=ProviderConfig(name="openai"),
            deepseek_offpeak_only=True,
        )
        scheduler = Scheduler(config=cfg)
        now = datetime(2026, 7, 10, 9, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
        assert scheduler.deepseek_offpeak_policy_enabled is False
        assert scheduler.next_automatic_run_allowed_at(now) == now.astimezone(timezone.utc)

    def test_policy_covers_deepseek_fallback(self) -> None:
        cfg = Config(
            provider=ProviderConfig(name="openai"),
            extra_providers={"deepseek": "sk-test"},
            deepseek_offpeak_only=True,
        )
        scheduler = Scheduler(config=cfg)
        now = datetime(2026, 7, 10, 9, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
        assert scheduler.deepseek_may_be_used is True
        assert scheduler.deepseek_offpeak_policy_enabled is True
        allowed = scheduler.next_automatic_run_allowed_at(now)
        assert allowed == datetime(2026, 7, 10, 4, 5, tzinfo=timezone.utc)

    def test_naive_datetime_is_rejected(self, scheduler: Scheduler) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            scheduler.next_automatic_run_allowed_at(datetime(2026, 7, 10, 9, 0))

    def test_overlapping_custom_guards_are_merged(self) -> None:
        cfg = Config(
            deepseek_offpeak_only=True,
            deepseek_peak_guard_minutes=180,
        )
        scheduler = Scheduler(config=cfg)
        now = datetime(2026, 7, 10, 8, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        allowed = scheduler.next_automatic_run_allowed_at(now)
        assert allowed == datetime(2026, 7, 10, 10, 5, tzinfo=timezone.utc)

    @pytest.mark.parametrize(
        "windows",
        ["", "09:00", "25:00-26:00", "12:00-09:00"],
    )
    def test_invalid_peak_windows_fail_fast(self, windows: str) -> None:
        with pytest.raises(ValueError, match="peak window|clock value|At least"):
            Scheduler(config=Config(deepseek_peak_windows=windows))

    @pytest.mark.asyncio
    async def test_scheduled_run_waits_but_manual_method_remains_ungated(
        self, scheduler: Scheduler
    ) -> None:
        scheduler._running = True
        checks = 0

        def allowed_at(now: datetime) -> datetime:
            nonlocal checks
            checks += 1
            return now + timedelta(hours=1) if checks == 1 else now

        response = _make_response()
        with (
            patch.object(scheduler, "next_automatic_run_allowed_at", side_effect=allowed_at),
            patch.object(scheduler, "_run_once_impl", new_callable=AsyncMock, return_value=response) as impl,
            patch("messageinfra.scheduler.asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            result = await scheduler._run_scheduled_once()

        assert result is response
        sleep.assert_awaited_once()
        impl.assert_awaited_once()
        assert scheduler.deferred_reason is None

    @pytest.mark.asyncio
    async def test_policy_rechecks_after_acquiring_run_lock(
        self, scheduler: Scheduler
    ) -> None:
        scheduler._running = True
        checks = 0

        def allowed_at(now: datetime) -> datetime:
            nonlocal checks
            checks += 1
            # The first outer check passes, the first in-lock check defers,
            # and the following outer/in-lock checks pass.
            return now + timedelta(hours=1) if checks == 2 else now

        response = _make_response()
        with (
            patch.object(scheduler, "next_automatic_run_allowed_at", side_effect=allowed_at),
            patch.object(scheduler, "_run_once_impl", new_callable=AsyncMock, return_value=response) as impl,
        ):
            result = await scheduler._run_scheduled_once()

        assert result is response
        assert checks == 4
        impl.assert_awaited_once()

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
        assert scheduler._topics == ["ai", "tech", "agent_safety", "china", "web3", "world_model", "agent_identity"]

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
    naive calls and the same instant converted for timezone-aware calls.

    Existing daily-summary tests express *fixed_now* in Beijing local time.
    """
    _real_datetime = datetime
    fixed_aware = (
        fixed_now.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        if fixed_now.tzinfo is None
        else fixed_now
    )

    class _FakeDT(_real_datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is not None:
                return fixed_aware.astimezone(tz)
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


MINIMAX_CHAT_URL = "https://api.minimaxi.com/v1/chat/completions"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/v1/chat/completions"


def _briefing_payload(**overrides) -> dict:
    payload = {
        "executive_summary": "LLM 生成的早报",
        "must_read": [
            {
                "title": "Paper A",
                "url": "https://arxiv.org/abs/2401.12345",
                "source": "arxiv",
                "why": "与当前工作直接相关",
                "urgency": "high",
            }
        ],
        "key_trends": ["agent 框架升温"],
        "action_items": ["读 Paper A"],
        "skip_summary": "跳过 1 条",
    }
    payload.update(overrides)
    return payload


def _chat_response(payload: dict):
    import httpx
    import json as _json

    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": _json.dumps(payload, ensure_ascii=False),
                    }
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


class TestDailySummaryNarrative:
    """Tests for the dynamic LLM narrative in the daily summary."""

    def _make_scheduler(self, tmp_db_path: str) -> Scheduler:
        scheduler = Scheduler(storage_path=tmp_db_path)
        scheduler._config.provider.name = "minimax"
        scheduler._config.provider.api_key = "test-minimax-key"
        scheduler._config.provider.model = "MiniMax-M3"
        return scheduler

    def _window_items(self) -> list[dict]:
        return [
            {
                "id": "a",
                "title": "Paper A",
                "url": "https://arxiv.org/abs/2401.12345",
                "source": "arxiv",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "A paper about agents.",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "metadata": {"arxiv_id": "2401.12345"},
            },
            {
                "id": "b",
                "title": "News B",
                "url": "https://example.com/b",
                "source": "rss",
                "urgency": "low",
                "topics": ["tech"],
                "summary": "Some news.",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "metadata": {},
            },
        ]

    @pytest.mark.asyncio
    async def test_dynamic_narrative_from_window(self, tmp_db_path: str) -> None:
        """Window items -> fresh LLM narrative lands in the digest payload."""
        import json as _json

        import respx

        scheduler = self._make_scheduler(tmp_db_path)

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            respx.mock,
        ):
            route = respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(_briefing_payload())
            )
            digest = await scheduler._generate_daily_summary()

        assert route.called
        body = _json.loads(route.calls[0].request.content)
        assert body["model"] == "MiniMax-M3"
        assert digest is not None
        assert digest["executive_summary"] == "LLM 生成的早报"
        assert digest["key_trends"] == ["agent 框架升温"]
        assert digest["action_items"] == ["读 Paper A"]
        assert digest["must_read"][0]["title"] == "Paper A"
        assert digest["must_read"][0]["why"] == "与当前工作直接相关"
        # Stats still aggregated from the window
        assert digest["items_count"] == 2
        assert digest["stats"]["by_urgency"] == {"high": 1, "low": 1}

    @pytest.mark.asyncio
    async def test_provider_fallback_on_primary_failure(self, tmp_db_path: str) -> None:
        """Primary provider failure -> fallback provider with its own model."""
        import json as _json

        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.extra_providers = {"deepseek": "sk-test"}

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            respx.mock,
        ):
            minimax_route = respx.post(MINIMAX_CHAT_URL).mock(
                return_value=httpx.Response(500, json={"error": "boom"})
            )
            deepseek_route = respx.post(DEEPSEEK_CHAT_URL).mock(
                return_value=_chat_response(
                    _briefing_payload(executive_summary="fallback 生成的早报")
                )
            )
            digest = await scheduler._generate_daily_summary()

        assert minimax_route.called
        assert deepseek_route.called
        body = _json.loads(deepseek_route.calls[0].request.content)
        assert body["model"] == "deepseek-v4-flash"
        assert digest["executive_summary"] == "fallback 生成的早报"

    @pytest.mark.asyncio
    async def test_provider_fallback_on_unusable_result(self, tmp_db_path: str) -> None:
        """Primary answers with non-JSON (e.g. <think> text) -> fallback tried."""
        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.extra_providers = {"deepseek": "sk-test"}

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            respx.mock,
        ):
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"role": "assistant", "content": "<think>thinking..."}}
                        ]
                    },
                )
            )
            deepseek_route = respx.post(DEEPSEEK_CHAT_URL).mock(
                return_value=_chat_response(
                    _briefing_payload(executive_summary="fallback 早报")
                )
            )
            digest = await scheduler._generate_daily_summary()

        assert deepseek_route.called
        assert digest["executive_summary"] == "fallback 早报"

    @pytest.mark.asyncio
    async def test_all_providers_fail_returns_none(self, tmp_db_path: str) -> None:
        """Every provider failing -> narrative None."""
        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.extra_providers = {"deepseek": "sk-test"}

        with respx.mock:
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=httpx.Response(500, json={"error": "boom"})
            )
            respx.post(DEEPSEEK_CHAT_URL).mock(
                return_value=httpx.Response(500, json={"error": "boom"})
            )
            narrative = await scheduler._generate_narrative(self._window_items())

        assert narrative is None

    @pytest.mark.asyncio
    async def test_fallback_when_llm_fails(self, tmp_db_path: str) -> None:
        """LLM failure -> fall back to copying latest_briefing."""
        import json

        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path)

        briefing_json = json.dumps({
            "executive_summary": "old briefing",
            "must_read": [{"title": "X"}],
            "key_trends": ["trend1"],
        })

        async def fake_get(key):
            return briefing_json if key == "latest_briefing" else None

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            respx.mock,
        ):
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=httpx.Response(500, json={"error": "boom"})
            )
            digest = await scheduler._generate_daily_summary()

        assert digest is not None
        assert digest["executive_summary"] == "old briefing"
        assert digest["must_read"] == [{"title": "X"}]
        assert digest["key_trends"] == ["trend1"]
        assert digest["stats"]["by_topic"] == {"ai": 1, "tech": 1}

    @pytest.mark.asyncio
    async def test_empty_window_uses_fallback_without_llm(self, tmp_db_path: str) -> None:
        """Empty window -> no LLM call, latest_briefing fallback still works."""
        import json

        import respx

        scheduler = self._make_scheduler(tmp_db_path)

        briefing_json = json.dumps({"executive_summary": "briefing copy"})

        async def fake_get(key):
            return briefing_json if key == "latest_briefing" else None

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=[],
            ),
            respx.mock(assert_all_called=False) as mock_router,
        ):
            digest = await scheduler._generate_daily_summary()

        assert digest is not None
        assert digest["executive_summary"] == "briefing copy"
        assert digest["items_count"] == 0
        assert not mock_router.calls


class TestDailySummaryRelatedPapers:
    """Tests for Semantic Scholar related-paper enrichment on must_read."""

    def _make_scheduler(self, tmp_db_path: str, must_read_url: str) -> Scheduler:
        scheduler = Scheduler(storage_path=tmp_db_path)
        scheduler._config.provider.name = "minimax"
        scheduler._config.provider.api_key = "test-minimax-key"
        scheduler._config.provider.model = "MiniMax-M3"
        self._must_read_url = must_read_url
        return scheduler

    def _narrative_payload(self) -> dict:
        return _briefing_payload(
            executive_summary="摘要",
            must_read=[
                {
                    "title": "Paper A",
                    "url": self._must_read_url,
                    "source": "arxiv",
                    "why": "必读",
                }
            ],
        )

    def _window_items(self) -> list[dict]:
        return [
            {
                "id": "a",
                "title": "Paper A",
                "url": "https://arxiv.org/abs/2401.12345",
                "source": "arxiv",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "metadata": {"arxiv_id": "2401.12345"},
            },
        ]

    @pytest.mark.asyncio
    async def test_related_papers_attached(self, tmp_db_path: str) -> None:
        """must_read entry matching an arxiv window item gets related_papers."""
        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path, "https://arxiv.org/abs/2401.12345")

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            patch("messageinfra.scheduler.S2_POLITE_DELAY", 0),
            respx.mock,
        ):
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(self._narrative_payload())
            )
            route = respx.get(
                "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/ARXIV:2401.12345"
            ).mock(return_value=httpx.Response(200, json={
                "recommendedPapers": [
                    {"title": "Related One", "url": "https://www.semanticscholar.org/paper/1",
                     "year": 2025, "citationCount": 42},
                    {"title": "Related Two", "url": "https://www.semanticscholar.org/paper/2",
                     "year": 2024, "citationCount": 7},
                ],
            }))
            digest = await scheduler._generate_daily_summary()

        assert route.called
        related = digest["must_read"][0]["related_papers"]
        assert related == [
            {"title": "Related One", "url": "https://www.semanticscholar.org/paper/1",
             "year": 2025, "citation_count": 42},
            {"title": "Related Two", "url": "https://www.semanticscholar.org/paper/2",
             "year": 2024, "citation_count": 7},
        ]

    @pytest.mark.asyncio
    async def test_related_papers_s2_failure_nonfatal(self, tmp_db_path: str) -> None:
        """S2 failure leaves must_read intact and the digest is still generated."""
        import httpx
        import respx

        scheduler = self._make_scheduler(tmp_db_path, "https://arxiv.org/abs/2401.12345")

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            patch("messageinfra.scheduler.S2_POLITE_DELAY", 0),
            respx.mock,
        ):
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(self._narrative_payload())
            )
            respx.get(
                "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/ARXIV:2401.12345"
            ).mock(return_value=httpx.Response(500, json={"error": "boom"}))
            digest = await scheduler._generate_daily_summary()

        assert digest is not None
        assert digest["executive_summary"] == "摘要"
        assert "related_papers" not in digest["must_read"][0]

    @pytest.mark.asyncio
    async def test_no_arxiv_match_skips_lookup(self, tmp_db_path: str) -> None:
        """must_read URL with no arxiv window item -> no S2 call, no error."""
        import respx

        scheduler = self._make_scheduler(tmp_db_path, "https://example.com/not-a-paper")

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage, "items_in_window",
                new_callable=AsyncMock, return_value=self._window_items(),
            ),
            patch("messageinfra.scheduler.S2_POLITE_DELAY", 0),
            respx.mock(assert_all_called=False) as rsps,
        ):
            rsps.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(self._narrative_payload())
            )
            route = rsps.route(host="api.semanticscholar.org")
            digest = await scheduler._generate_daily_summary()

        assert digest is not None
        assert not route.called
        assert "related_papers" not in digest["must_read"][0]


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

        The constructor uses ``topics or [<defaults>]``, so an empty list is
        treated as falsy and replaced with defaults.  run_once() still works
        even if the registry returns no sources for those topics.
        """
        default_topics = ["ai", "tech", "agent_safety", "china", "web3", "world_model", "agent_identity"]
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        # Empty list is falsy — defaults kick in
        assert scheduler._topics == default_topics

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[]) as mock_by_topics,
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock) as mock_process,
        ):
            result = await scheduler.run_once()

        mock_by_topics.assert_called_once_with(default_topics)
        mock_process.assert_not_awaited()
        assert result.status == "completed"
        assert result.stats.total == 0
        assert scheduler.run_count == 1


class TestAsyncManualFetch:
    """trigger_manual / manual_task_status lifecycle and stage tracking."""

    async def _wait_done(self, scheduler, task_id, tries=200):
        for _ in range(tries):
            record = scheduler.manual_task_status(task_id)
            if record["status"] != "running":
                return record
            await asyncio.sleep(0.05)
        return scheduler.manual_task_status(task_id)

    async def test_trigger_manual_completes(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        with patch.object(scheduler._registry, "by_topics", return_value=[]):
            task_id = scheduler.trigger_manual()
            assert task_id is not None
            record = await self._wait_done(scheduler, task_id)

        assert record["status"] == "completed"
        assert record["stats"]["total"] == 0
        assert record["finished_at"] is not None
        assert record["stage"] == "idle"

    async def test_trigger_manual_busy_returns_none(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        await scheduler._run_lock.acquire()
        try:
            assert scheduler.trigger_manual() is None
        finally:
            scheduler._run_lock.release()

    async def test_trigger_manual_running_task_blocks_second(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)

        async def _slow_once():
            await asyncio.sleep(0.3)
            from messageinfra.models import ProcessResponse, ProcessStats
            return ProcessResponse(status="completed", stats=ProcessStats(total=0))

        with patch.object(scheduler, "run_once", side_effect=_slow_once):
            first = scheduler.trigger_manual()
            assert first is not None
            assert scheduler.trigger_manual() is None  # second submit rejected
            await self._wait_done(scheduler, first)

    async def test_trigger_manual_error_captured(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        with patch.object(
            scheduler._registry, "by_topics", side_effect=RuntimeError("boom")
        ):
            task_id = scheduler.trigger_manual()
            record = await self._wait_done(scheduler, task_id)

        assert record["status"] == "error"
        assert "boom" in record["error"]
        assert record["finished_at"] is not None

    async def test_manual_task_status_unknown(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.manual_task_status("nope") is None

    async def test_trigger_manual_error_is_sanitized(self, tmp_db_path: str) -> None:
        """Failure records must not expose API keys embedded in exception text."""
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        with patch.object(
            scheduler,
            "run_once",
            side_effect=RuntimeError(
                "Client error '403 Forbidden' for url "
                "'https://newsapi.org/v2/everything?q=ai&apiKey=SECRET123'"
            ),
        ):
            task_id = scheduler.trigger_manual()
            record = await self._wait_done(scheduler, task_id)

        assert record["status"] == "error"
        assert "SECRET123" not in record["error"]
        assert "<url>" in record["error"]

    async def test_manual_tasks_history_capped(self, tmp_db_path: str) -> None:
        """_manual_tasks must not grow without bound: finished records beyond
        MANUAL_TASK_HISTORY_LIMIT are evicted oldest-first, running ones kept."""
        from messageinfra.scheduler import MANUAL_TASK_HISTORY_LIMIT

        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        for i in range(MANUAL_TASK_HISTORY_LIMIT + 10):
            scheduler._manual_tasks[f"old-{i}"] = {
                "status": "completed",
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "2026-01-01T00:01:00+00:00",
                "stats": None,
                "error": None,
            }
        scheduler._manual_tasks["running-1"] = {
            "status": "running",
            "started_at": "2026-01-02T00:00:00+00:00",
            "finished_at": None,
            "stats": None,
            "error": None,
        }

        scheduler._prune_manual_tasks()

        assert len(scheduler._manual_tasks) == MANUAL_TASK_HISTORY_LIMIT
        # Oldest finished records evicted, newest kept, running never evicted.
        assert "old-0" not in scheduler._manual_tasks
        assert "old-9" not in scheduler._manual_tasks
        assert f"old-{MANUAL_TASK_HISTORY_LIMIT + 9}" in scheduler._manual_tasks
        assert "running-1" in scheduler._manual_tasks

    async def test_in_progress_and_stage_properties(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        assert scheduler.in_progress is False
        assert scheduler.current_stage == "idle"
        await scheduler._run_lock.acquire()
        try:
            assert scheduler.in_progress is True
        finally:
            scheduler._run_lock.release()
        assert scheduler.in_progress is False


class TestPrefilterBeforeTruncation:
    @pytest.mark.asyncio
    async def test_later_topic_items_survive_batch_cap(self, tmp_db_path: str) -> None:
        """Items from later topics (e.g. web3) must not be starved by the
        head-cut when they are relevant to the profile."""
        ai_items = [
            make_item(source="ai", content=f"generic tech {i}", title=f"Tech {i}")
            for i in range(60)
        ]
        web3_items = [
            make_item(source="web3", content="ethereum 公链 主网升级", title="Ethereum 主网升级")
        ]
        source = _make_source(items=ai_items + web3_items)
        scheduler = Scheduler(config=Config(max_batch_size=10), storage_path=tmp_db_path)
        scheduler._pipeline.profile = UserProfile(
            interests=[{"topic": "Web3 公链 钱包 区块链", "weight": 0.7}]
        )

        captured: dict = {}

        async def fake_process(request, feedback_examples=None):
            captured["items"] = request.items
            return _make_response(n_items=0)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, side_effect=fake_process),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
        ):
            await scheduler.run_once()

        assert len(captured["items"]) == 10
        assert any(i.source == "web3" for i in captured["items"])

    @pytest.mark.asyncio
    async def test_no_profile_keeps_fetch_order(self, tmp_db_path: str) -> None:
        """Without a profile, truncation keeps the original fetch order."""
        items = [make_item(source="s", content=f"c {i}", title=f"T{i}") for i in range(20)]
        source = _make_source(items=items)
        scheduler = Scheduler(config=Config(max_batch_size=5), storage_path=tmp_db_path)

        captured: dict = {}

        async def fake_process(request, feedback_examples=None):
            captured["items"] = request.items
            return _make_response(n_items=0)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, side_effect=fake_process),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
        ):
            await scheduler.run_once()

        assert [i.title for i in captured["items"]] == [f"T{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# Config wiring regression tests (finding: several Config fields were inert)
# ---------------------------------------------------------------------------


class TestConfigWiring:
    """Config fields must actually reach the scheduler internals."""

    def test_interval_defaults_to_config(self) -> None:
        scheduler = Scheduler(config=Config(scheduler_interval_minutes=5))
        assert scheduler._interval_minutes == 5

    def test_explicit_interval_overrides_config(self) -> None:
        scheduler = Scheduler(
            config=Config(scheduler_interval_minutes=5), interval_minutes=60
        )
        assert scheduler._interval_minutes == 60

    def test_storage_path_defaults_to_config(self) -> None:
        scheduler = Scheduler(config=Config(storage=StorageConfig(db_path="cfg.db")))
        assert scheduler._storage.db_path == "cfg.db"

    def test_explicit_storage_path_overrides_config(self) -> None:
        scheduler = Scheduler(
            config=Config(storage=StorageConfig(db_path="cfg.db")),
            storage_path="arg.db",
        )
        assert scheduler._storage.db_path == "arg.db"

    @pytest.mark.asyncio
    async def test_filter_threshold_forwarded_to_pipeline(
        self, tmp_db_path: str
    ) -> None:
        """config.filter_threshold must reach ProcessRequest."""
        scheduler = Scheduler(
            config=Config(filter_threshold=0.9), storage_path=tmp_db_path
        )
        source = _make_source(items=[make_item()])
        captured: dict = {}

        async def fake_process(request, feedback_examples=None):
            captured["threshold"] = request.filter_threshold
            return _make_response(n_items=0)

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[source]),
            patch.object(scheduler._pipeline, "process", new_callable=AsyncMock, side_effect=fake_process),
            patch.object(scheduler._storage, "save_batch", new_callable=AsyncMock, return_value=0),
            patch.object(scheduler._storage, "existing_hashes", new_callable=AsyncMock, return_value=set()),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
        ):
            await scheduler.run_once()

        assert captured["threshold"] == 0.9

    def test_apply_http_timeout_sets_source_timeout(self) -> None:
        """config.http_timeout must reach BaseHTTPSource instances."""
        from messageinfra.sources.rss import RssSource

        scheduler = Scheduler(config=Config(http_timeout=42))
        src = RssSource(url="https://example.com/feed", source_name="t")
        assert src._timeout == 15  # source default before wiring
        scheduler._apply_http_timeout([src])
        assert src._timeout == 42

    @pytest.mark.asyncio
    async def test_run_once_applies_config_http_timeout(
        self, tmp_db_path: str
    ) -> None:
        """run_once wires config.http_timeout into registry-built sources."""
        from messageinfra.sources.rss import RssSource

        scheduler = Scheduler(config=Config(http_timeout=42), storage_path=tmp_db_path)
        src = RssSource(url="https://example.com/feed", source_name="t")
        src.fetch = AsyncMock(return_value=[])
        src.close = AsyncMock()

        with (
            patch.object(scheduler._registry, "by_topics", return_value=[src]),
            patch.object(scheduler._storage, "memory_set", new_callable=AsyncMock),
        ):
            await scheduler.run_once()

        assert src._timeout == 42


# ---------------------------------------------------------------------------
# Narrative budget enforcement (finding: direct LLM path ignored BudgetConfig)
# ---------------------------------------------------------------------------


class TestNarrativeBudget:
    """The direct narrative path must honor BudgetConfig as on/off + cap."""

    def _make_scheduler(self, tmp_db_path: str) -> Scheduler:
        scheduler = Scheduler(storage_path=tmp_db_path)
        scheduler._config.provider.name = "minimax"
        scheduler._config.provider.api_key = "test-minimax-key"
        scheduler._config.provider.model = "MiniMax-M3"
        return scheduler

    def _window_items(self) -> list[dict]:
        return [
            {
                "id": "a",
                "title": "Paper A",
                "url": "https://arxiv.org/abs/2401.12345",
                "source": "arxiv",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "A paper about agents.",
                "processed_at": datetime.now(timezone.utc).isoformat(),
            },
        ]

    @pytest.mark.asyncio
    async def test_zero_cost_budget_skips_llm_and_copies_briefing(
        self, tmp_db_path: str
    ) -> None:
        """max_cost_usd=0 -> no paid call; digest falls back to briefing copy."""
        import json

        import respx

        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.budget = BudgetConfig(max_cost_usd=0)

        briefing_json = json.dumps({"executive_summary": "old briefing"})

        async def fake_get(key):
            return briefing_json if key == "latest_briefing" else None

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=self._window_items(),
            ),
            respx.mock,
        ):
            route = respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(_briefing_payload())
            )
            digest = await scheduler._generate_daily_summary()

        assert not route.called  # no LLM call was made
        assert digest is not None
        assert digest["narrative_source"] == "briefing_copy"
        assert digest["executive_summary"] == "old briefing"

    @pytest.mark.asyncio
    async def test_zero_token_budget_skips_llm(self, tmp_db_path: str) -> None:
        """max_tokens=0 -> narrative skipped as well."""
        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.budget = BudgetConfig(max_tokens=0)

        narrative = await scheduler._generate_narrative(self._window_items())
        assert narrative is None

    @pytest.mark.asyncio
    async def test_max_tokens_caps_narrative_call(self, tmp_db_path: str) -> None:
        """A configured max_tokens below the default caps the chat call."""
        import json as _json

        import respx

        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.budget = BudgetConfig(max_tokens=1234)

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=self._window_items(),
            ),
            respx.mock,
        ):
            route = respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(_briefing_payload())
            )
            digest = await scheduler._generate_daily_summary()

        assert route.called
        body = _json.loads(route.calls[0].request.content)
        assert body["max_tokens"] == 1234
        assert digest["narrative_source"] == "fresh"

    @pytest.mark.asyncio
    async def test_default_budget_keeps_default_max_tokens(
        self, tmp_db_path: str
    ) -> None:
        """Default BudgetConfig (max_tokens=500k) leaves the 8000 cap in place."""
        import json as _json

        import respx

        scheduler = self._make_scheduler(tmp_db_path)

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=self._window_items(),
            ),
            respx.mock,
        ):
            route = respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(_briefing_payload())
            )
            digest = await scheduler._generate_daily_summary()

        assert route.called
        body = _json.loads(route.calls[0].request.content)
        assert body["max_tokens"] == 8000
        assert digest["narrative_source"] == "fresh"


# ---------------------------------------------------------------------------
# Anthropic provider via the OpenAI-compatible endpoint
# ---------------------------------------------------------------------------


ANTHROPIC_CHAT_URL = "https://api.anthropic.com/v1/chat/completions"


class TestAnthropicNarrativeProvider:
    """anthropic must be usable for the narrative via the OpenAI-compat API."""

    @pytest.mark.asyncio
    async def test_anthropic_openai_compatible_provider(
        self, tmp_db_path: str
    ) -> None:
        import json as _json

        import respx

        scheduler = Scheduler(storage_path=tmp_db_path)
        scheduler._config.provider.name = "anthropic"
        scheduler._config.provider.api_key = "sk-ant-test"
        scheduler._config.provider.model = ""  # fall back to the default map

        window_items = [
            {
                "id": "a",
                "title": "Paper A",
                "url": "https://example.com/a",
                "source": "rss",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "s",
                "processed_at": datetime.now(timezone.utc).isoformat(),
            },
        ]

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=window_items,
            ),
            respx.mock,
        ):
            route = respx.post(ANTHROPIC_CHAT_URL).mock(
                return_value=_chat_response(_briefing_payload())
            )
            digest = await scheduler._generate_daily_summary()

        assert route.called
        body = _json.loads(route.calls[0].request.content)
        assert body["model"] == "claude-sonnet-4-5"
        assert digest is not None
        assert digest["narrative_source"] == "fresh"
        assert digest["executive_summary"] == "LLM 生成的早报"


# ---------------------------------------------------------------------------
# Daily digest date helper (finding: UTC/Beijing date skew)
# ---------------------------------------------------------------------------


class TestDailyDigestDate:
    """daily_digest_date must pin the digest key to the scheduler timezone."""

    def test_utc_evening_rolls_to_next_beijing_day(self) -> None:
        # 2026-05-27 20:00 UTC == 2026-05-28 04:00 in Beijing (UTC+8).
        now = datetime(2026, 5, 27, 20, 0, tzinfo=timezone.utc)
        assert daily_digest_date(now) == "2026-05-28"

    def test_same_instant_in_beijing_tz(self) -> None:
        now = datetime(2026, 5, 28, 1, 0, tzinfo=BEIJING_TIMEZONE)
        assert daily_digest_date(now) == "2026-05-28"

    def test_explicit_tz_override(self) -> None:
        now = datetime(2026, 5, 27, 20, 0, tzinfo=timezone.utc)
        assert daily_digest_date(now, tz=timezone.utc) == "2026-05-27"

    @pytest.mark.asyncio
    async def test_check_and_payload_share_date_helper(
        self, tmp_db_path: str
    ) -> None:
        """The stored key and the payload date both come from daily_digest_date."""
        import json

        scheduler = Scheduler(storage_path=tmp_db_path)
        memory: dict[str, str] = {}

        async def fake_get(key):
            return memory.get(key)

        async def fake_set(key, value):
            memory[key] = value

        # 2026-05-27 17:30 Beijing == 2026-05-27 09:30 UTC; the digest key
        # must be the Beijing date even though UTC is still the 27th too.
        fixed_now = datetime(2026, 5, 27, 17, 30, 0)
        _FakeDT = _make_fake_datetime(fixed_now)

        with (
            patch.object(scheduler._storage, "memory_get", new=fake_get),
            patch.object(scheduler._storage, "memory_set", new=fake_set),
            patch.object(scheduler._storage, "items_in_window", new_callable=AsyncMock, return_value=[]),
            patch("messageinfra.scheduler.datetime", _FakeDT),
        ):
            await scheduler._check_and_run_daily_summary()

        expected = daily_digest_date(
            datetime(2026, 5, 27, 9, 30, tzinfo=timezone.utc),
            tz=scheduler._scheduler_tz,
        )
        assert expected == "2026-05-27"
        assert memory.get("last_daily_summary_date") == expected
        digest = json.loads(memory[f"daily_digest_{expected}"])
        assert digest["date"] == expected


# ---------------------------------------------------------------------------
# stop() cancels manual fetch tasks (finding: orphan tasks outlived storage)
# ---------------------------------------------------------------------------


class TestStopCancelsManualTasks:
    """stop() must cancel in-flight manual tasks before closing storage."""

    @pytest.mark.asyncio
    async def test_stop_cancels_running_manual_task(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        started = asyncio.Event()

        async def _slow_once():
            started.set()
            await asyncio.sleep(60)
            raise AssertionError("should have been cancelled")

        with patch.object(scheduler, "run_once", side_effect=_slow_once):
            task_id = scheduler.trigger_manual()
            assert task_id is not None
            await asyncio.wait_for(started.wait(), timeout=1)
            await scheduler.stop()

        record = scheduler.manual_task_status(task_id)
        assert record["status"] == "cancelled"
        assert record["finished_at"] is not None
        assert not scheduler._manual_async_tasks  # handle removed by callback

    @pytest.mark.asyncio
    async def test_stop_waits_bounded_for_stubborn_task(
        self, tmp_db_path: str
    ) -> None:
        """A task that ignores cancellation cannot block shutdown forever."""
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        started = asyncio.Event()

        async def _stubborn_once():
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(60)  # swallow the cancel, keep running

        with (
            patch.object(scheduler, "run_once", side_effect=_stubborn_once),
            patch("messageinfra.scheduler.MANUAL_TASK_CANCEL_TIMEOUT", 0.2),
        ):
            task_id = scheduler.trigger_manual()
            await asyncio.wait_for(started.wait(), timeout=1)
            t0 = asyncio.get_running_loop().time()
            await scheduler.stop()
            elapsed = asyncio.get_running_loop().time() - t0

        assert elapsed < 5  # bounded by the patched 0.2s timeout, not 60s
        assert scheduler.manual_task_status(task_id) is not None

    @pytest.mark.asyncio
    async def test_stop_without_manual_tasks_is_noop(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(topics=[], storage_path=tmp_db_path)
        await scheduler.stop()  # must not raise


# ---------------------------------------------------------------------------
# Daily summary single-flight (finding 2: server-side refresh coordination)
# ---------------------------------------------------------------------------


class TestDailySummarySingleflight:
    """generate_daily_summary_singleflight must serialize generation."""

    @pytest.mark.asyncio
    async def test_returns_none_when_lock_held(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        await scheduler._daily_summary_lock.acquire()
        try:
            with patch.object(
                scheduler, "_generate_daily_summary", new_callable=AsyncMock
            ) as mock_gen:
                assert await scheduler.generate_daily_summary_singleflight() is None
                mock_gen.assert_not_awaited()
        finally:
            scheduler._daily_summary_lock.release()

    @pytest.mark.asyncio
    async def test_generates_when_lock_free(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        with patch.object(
            scheduler,
            "_generate_daily_summary",
            new_callable=AsyncMock,
            return_value={"date": "2026-05-28"},
        ) as mock_gen:
            result = await scheduler.generate_daily_summary_singleflight()
        assert result == {"date": "2026-05-28"}
        mock_gen.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_concurrent_calls_are_single_flight(self, tmp_db_path: str) -> None:
        scheduler = Scheduler(storage_path=tmp_db_path)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_generate():
            entered.set()
            await release.wait()
            return {"ok": True}

        with patch.object(scheduler, "_generate_daily_summary", side_effect=_slow_generate):
            first = asyncio.create_task(scheduler.generate_daily_summary_singleflight())
            await asyncio.wait_for(entered.wait(), timeout=1)
            # Second concurrent caller gets None instead of a duplicate run.
            assert await scheduler.generate_daily_summary_singleflight() is None
            release.set()
            assert await first == {"ok": True}

    @pytest.mark.asyncio
    async def test_auto_job_skips_when_refresh_in_progress(
        self, tmp_db_path: str
    ) -> None:
        """_check_and_run_daily_summary must not generate while the lock is held."""
        scheduler = Scheduler(storage_path=tmp_db_path)
        memory: dict[str, str] = {}

        async def fake_get(key):
            return memory.get(key)

        async def fake_set(key, value):
            memory[key] = value

        fixed_now = datetime(2026, 5, 28, 9, 30, 0)
        _FakeDT = _make_fake_datetime(fixed_now)

        await scheduler._daily_summary_lock.acquire()
        try:
            with (
                patch.object(scheduler._storage, "memory_get", new=fake_get),
                patch.object(scheduler._storage, "memory_set", new=fake_set),
                patch.object(
                    scheduler, "_generate_daily_summary", new_callable=AsyncMock
                ) as mock_gen,
                patch("messageinfra.scheduler.datetime", _FakeDT),
            ):
                await scheduler._check_and_run_daily_summary()
        finally:
            scheduler._daily_summary_lock.release()

        mock_gen.assert_not_awaited()
        assert "last_daily_summary_date" not in memory


# ---------------------------------------------------------------------------
# Semantic Scholar key resolution (finding: env var ignored config.source_keys)
# ---------------------------------------------------------------------------


class TestRelatedPapersKeyResolution:
    """_attach_related_papers must prefer config.source_keys, env as fallback."""

    def _make_scheduler(self, tmp_db_path: str) -> Scheduler:
        scheduler = Scheduler(storage_path=tmp_db_path)
        scheduler._config.provider.name = "minimax"
        scheduler._config.provider.api_key = "test-minimax-key"
        scheduler._config.provider.model = "MiniMax-M3"
        return scheduler

    def _window_items(self) -> list[dict]:
        return [
            {
                "id": "a",
                "title": "Paper A",
                "url": "https://arxiv.org/abs/2401.12345",
                "source": "arxiv",
                "urgency": "high",
                "topics": ["ai"],
                "summary": "",
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "metadata": {"arxiv_id": "2401.12345"},
            },
        ]

    def _narrative_payload(self) -> dict:
        return _briefing_payload(
            must_read=[
                {
                    "title": "Paper A",
                    "url": "https://arxiv.org/abs/2401.12345",
                    "source": "arxiv",
                    "why": "必读",
                }
            ],
        )

    async def _run_digest(self, scheduler: Scheduler, tmp_db_path: str):
        import httpx
        import respx

        with (
            patch.object(scheduler._storage, "memory_get", new_callable=AsyncMock, return_value=None),
            patch.object(
                scheduler._storage,
                "items_in_window",
                new_callable=AsyncMock,
                return_value=self._window_items(),
            ),
            patch("messageinfra.scheduler.S2_POLITE_DELAY", 0),
            respx.mock,
        ):
            respx.post(MINIMAX_CHAT_URL).mock(
                return_value=_chat_response(self._narrative_payload())
            )
            route = respx.get(
                "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/ARXIV:2401.12345"
            ).mock(return_value=httpx.Response(200, json={"recommendedPapers": []}))
            digest = await scheduler._generate_daily_summary()
        assert digest is not None
        assert route.called
        return route

    @pytest.mark.asyncio
    async def test_config_source_key_wins(self, tmp_db_path: str, monkeypatch) -> None:
        monkeypatch.setenv("SEMANTICSCHOLAR_API_KEY", "s2-env-key")
        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.source_keys = {"semanticscholar": "s2-config-key"}

        route = await self._run_digest(scheduler, tmp_db_path)
        assert route.calls[0].request.headers["x-api-key"] == "s2-config-key"

    @pytest.mark.asyncio
    async def test_env_var_fallback(self, tmp_db_path: str, monkeypatch) -> None:
        monkeypatch.setenv("SEMANTICSCHOLAR_API_KEY", "s2-env-key")
        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.source_keys = {}

        route = await self._run_digest(scheduler, tmp_db_path)
        assert route.calls[0].request.headers["x-api-key"] == "s2-env-key"

    @pytest.mark.asyncio
    async def test_no_key_sends_no_header(self, tmp_db_path: str, monkeypatch) -> None:
        monkeypatch.delenv("SEMANTICSCHOLAR_API_KEY", raising=False)
        scheduler = self._make_scheduler(tmp_db_path)
        scheduler._config.source_keys = {}

        route = await self._run_digest(scheduler, tmp_db_path)
        assert "x-api-key" not in route.calls[0].request.headers
