"""Scheduler — periodic information fetching, processing, and storage.

The scheduler is the "personal info radar" mode of messageinfra.  It
automatically fetches from registered sources on an interval, processes
items through the pipeline, and persists results to storage.

Usage:
    import messageinfra

    scheduler = messageinfra.Scheduler(topics=["ai", "tech"], interval_minutes=720)
    await scheduler.start()      # runs in the background
    digest = await scheduler.get_digest(hours=24)
    await scheduler.stop()

    # One-shot (useful for testing / manual trigger):
    result = await scheduler.run_once()
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from .agents import PERSONALIZER_AGENT_PROMPT
from .config import Config
from .models import (
    BriefingOverview,
    InfoItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
)
from .pipeline import Pipeline, _fix_parse_error
from .prefilter import prefilter_items
from .profile import profile_to_prompt
from .sources.base import BaseHTTPSource
from .sources.registry import SourceRegistry, _safe_error
from .storage import Storage
from .trend import TrendAnalyzer

logger = logging.getLogger(__name__)

PROCESS_REQUEST_ITEM_LIMIT = 200
BEIJING_TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")

# Daily summary narrative: max window items sent to the LLM in one call.
# Reasoning models spend most of their budget thinking, so keep this small.
DAILY_SUMMARY_ITEM_LIMIT = 12

# Default max_tokens for the narrative's single-shot chat call.  Reasoning
# models burn tokens on thinking before answering, so keep this generous.
NARRATIVE_MAX_TOKENS = 8000

# Providers usable for the narrative's direct single-shot calls
# (OpenAI-compatible chat APIs).
_PROVIDER_BASE_URLS = {
    "minimax": "https://api.minimaxi.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    # Anthropic's official OpenAI-compatibility layer (chat completions
    # shape).  Caveat: ``response_format`` is ignored on this endpoint, so
    # JSON output relies on the prompt instruction plus the salvage parsing
    # in _fix_parse_error.
    "anthropic": "https://api.anthropic.com/v1",
}
# Model used when the provider serves as a fallback (the primary provider's
# model comes from config).
_PROVIDER_DEFAULT_MODELS = {
    "minimax": "MiniMax-M3",
    "deepseek": "deepseek-v4-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
}
# Polite delay (seconds) before each Semantic Scholar recommendations call.
S2_POLITE_DELAY = 1.0
# Cap on async manual-fetch task records kept in memory; oldest finished
# records are evicted beyond this so long-running processes don't grow
# _manual_tasks without bound.
MANUAL_TASK_HISTORY_LIMIT = 50
# Max seconds stop() waits for cancelled manual-fetch tasks to exit before
# closing storage anyway.
MANUAL_TASK_CANCEL_TIMEOUT = 5.0
S2_RECOMMENDATIONS_URL = (
    "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/ARXIV:{arxiv_id}"
)


def daily_digest_date(
    now: datetime | None = None, tz: timezone = BEIJING_TIMEZONE
) -> str:
    """Return the daily-digest date key (``YYYY-MM-DD``) for *now* in *tz*.

    Daily digests are keyed by the scheduler's timezone (Beijing), NOT the
    host's local timezone, so the ``daily_digest_{date}`` memory key stays
    stable regardless of where the process runs.  Everything that reads or
    writes a daily digest should derive the date through this function.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    return now.astimezone(tz).strftime("%Y-%m-%d")


def _parse_clock_minutes(value: str) -> int:
    """Parse an HH:MM clock value into minutes after midnight."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid clock value {value!r}; expected HH:MM")
    try:
        hour, minute = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid clock value {value!r}; expected HH:MM") from exc
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError(f"Invalid clock value {value!r}; expected HH:MM")
    return hour * 60 + minute


def _parse_peak_windows(value: str) -> tuple[tuple[int, int], ...]:
    """Parse comma-separated same-day peak windows such as 09:00-12:00."""
    windows: list[tuple[int, int]] = []
    for raw_window in value.split(","):
        raw_window = raw_window.strip()
        if not raw_window:
            continue
        if raw_window.count("-") != 1:
            raise ValueError(
                f"Invalid peak window {raw_window!r}; expected HH:MM-HH:MM"
            )
        start_raw, end_raw = raw_window.split("-", 1)
        start = _parse_clock_minutes(start_raw)
        end = _parse_clock_minutes(end_raw)
        if start >= end:
            raise ValueError(
                f"Invalid peak window {raw_window!r}; end must be after start"
            )
        windows.append((start, end))
    if not windows:
        raise ValueError("At least one DeepSeek peak window is required")
    return tuple(sorted(windows))


class Scheduler:
    """Periodic information fetching and processing."""

    def __init__(
        self,
        config: Config | None = None,
        topics: list[str] | None = None,
        interval_minutes: int | None = None,
        storage_path: str | None = None,
        profile=None,
    ) -> None:
        self._config = config or Config.from_env()
        self._topics = topics or ["ai", "tech", "agent_safety", "china", "web3", "world_model", "agent_identity"]
        # Explicit constructor args win; fall back to the Config fields so
        # Config(scheduler_interval_minutes=...) / storage.db_path take effect.
        self._interval_minutes = (
            interval_minutes
            if interval_minutes is not None
            else self._config.scheduler_interval_minutes
        )
        self._storage_path = (
            storage_path if storage_path is not None else self._config.storage.db_path
        )

        # DeepSeek pricing is defined in Beijing time.  Use a fixed UTC+8
        # offset so this invariant cannot drift with host/container timezone
        # settings and does not depend on an external IANA timezone database.
        self._scheduler_tz = BEIJING_TIMEZONE
        self._deepseek_pricing_tz = BEIJING_TIMEZONE
        self._deepseek_peak_windows = _parse_peak_windows(
            self._config.deepseek_peak_windows
        )

        self._registry = SourceRegistry(
            source_keys=self._config.source_keys,
            max_items_per_source=self._config.source_max_items,
        )
        self._pipeline = Pipeline(self._config, profile=profile)
        self._storage = Storage(self._storage_path)
        self._trend = TrendAnalyzer(self._storage, self._config)

        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._run_count = 0
        self._last_run_at: datetime | None = None
        self._next_run_at: datetime | None = None
        self._deferred_until: datetime | None = None
        self._deferred_reason: str | None = None
        # Serialize run_once so a manual /fetch and the background loop can't
        # interleave on the shared aiosqlite connection.
        self._run_lock = asyncio.Lock()
        # Stage tracking for progress reporting ("idle" when no run active).
        self._stage = "idle"
        # Async manual-fetch task registry: task_id -> status record.
        self._manual_tasks: dict[str, dict[str, Any]] = {}
        # Live handles for the asyncio tasks spawned by trigger_manual, so
        # stop() can cancel them before closing storage.  Entries remove
        # themselves via a done callback.
        self._manual_async_tasks: set[asyncio.Task[None]] = set()
        # Single-flight guard for daily-summary generation: the automatic
        # daily job and a manual HTTP refresh must not generate concurrently.
        self._daily_summary_lock = asyncio.Lock()

    def set_storage(self, storage: Storage) -> None:
        """Rebind the scheduler AND its trend analyzer to a shared storage.

        The server lifespan injects its already-opened storage; without also
        rebinding the trend analyzer it would keep querying a second,
        never-opened Storage and silently fail (empty trend/digest caches).
        """
        self._storage = storage
        self._trend.storage = storage

    def _apply_http_timeout(self, sources: list) -> None:
        """Apply ``config.http_timeout`` to freshly built HTTP sources.

        ``SourceRegistry`` has no timeout parameter (only
        ``max_items_per_source``-style limits), so the scheduler — the
        config-owning caller — sets the timeout on each source before its
        lazy httpx client is created (``BaseHTTPSource._ensure_client``
        reads ``_timeout`` on first use).
        """
        for source in sources:
            if isinstance(source, BaseHTTPSource):
                source._timeout = self._config.http_timeout

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the scheduler loop is currently active."""
        return self._running

    @property
    def in_progress(self) -> bool:
        """Whether a fetch+process cycle (manual or scheduled) is running now."""
        return self._run_lock.locked()

    @property
    def current_stage(self) -> str:
        """Current pipeline stage: fetch / process / store / idle."""
        return self._stage

    # ------------------------------------------------------------------
    # Async manual fetch tasks
    # ------------------------------------------------------------------

    def trigger_manual(self) -> str | None:
        """Submit an async manual fetch+process cycle.

        Returns the new task_id, or None when a cycle (or a not-yet-finished
        manual task) is already in progress — callers should map that to a
        409-style "already running" response.
        """
        if self.in_progress:
            return None
        for record in self._manual_tasks.values():
            if record["status"] == "running":
                return None

        task_id = uuid.uuid4().hex[:12]
        record: dict[str, Any] = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "stats": None,
            "error": None,
        }
        self._manual_tasks[task_id] = record
        self._prune_manual_tasks()

        async def _run() -> None:
            try:
                response = await self.run_once()
                record["status"] = "completed"
                record["stats"] = {
                    "total": response.stats.total,
                    "filtered_in": response.stats.filtered_in,
                    "processing_time_ms": response.stats.processing_time_ms,
                }
            except asyncio.CancelledError:
                # Cancelled by stop() — mark the record so the status
                # endpoint doesn't show a forever-"running" task.
                record["status"] = "cancelled"
                record["error"] = "cancelled on scheduler stop"
                raise
            except Exception as exc:  # noqa: BLE001 — surfaced via status endpoint
                logger.exception("Async manual fetch %s failed", task_id)
                record["status"] = "error"
                # Raw exception text can embed request URLs carrying API
                # keys — scrub before exposing it via the status endpoint.
                record["error"] = _safe_error(exc)
            finally:
                record["finished_at"] = datetime.now(timezone.utc).isoformat()

        task = asyncio.create_task(_run())
        self._manual_async_tasks.add(task)
        task.add_done_callback(self._manual_async_tasks.discard)
        return task_id

    def _prune_manual_tasks(self) -> None:
        """Evict oldest finished records beyond MANUAL_TASK_HISTORY_LIMIT.

        Running records are never evicted (they are still queryable);
        dict insertion order doubles as oldest-first ordering.
        """
        excess = len(self._manual_tasks) - MANUAL_TASK_HISTORY_LIMIT
        if excess <= 0:
            return
        for tid, rec in list(self._manual_tasks.items()):
            if excess <= 0:
                break
            if rec["status"] != "running":
                del self._manual_tasks[tid]
                excess -= 1

    def manual_task_status(self, task_id: str) -> dict[str, Any] | None:
        """Return the status record for a manual fetch task, or None."""
        record = self._manual_tasks.get(task_id)
        if record is None:
            return None
        return {
            "task_id": task_id,
            "stage": self._stage if record["status"] == "running" else "idle",
            **record,
        }

    @property
    def last_run_at(self) -> datetime | None:
        """Timestamp of the most recent completed run."""
        return self._last_run_at

    @property
    def run_count(self) -> int:
        """Total number of completed run_once cycles."""
        return self._run_count

    @property
    def next_run_at(self) -> datetime | None:
        """Best-known timestamp for the next automatic scheduler run."""
        return self._next_run_at

    @property
    def deferred_until(self) -> datetime | None:
        """When a peak-pricing-deferred automatic run may resume."""
        return self._deferred_until

    @property
    def deferred_reason(self) -> str | None:
        """Machine-readable reason for an automatic-run deferral."""
        return self._deferred_reason

    @property
    def deepseek_offpeak_policy_enabled(self) -> bool:
        """Whether automatic runs currently use DeepSeek off-peak protection."""
        return self._config.deepseek_offpeak_only and self.deepseek_may_be_used

    @property
    def deepseek_may_be_used(self) -> bool:
        """Whether DeepSeek is the primary provider or a registered fallback."""
        primary = self._config.provider.name.strip().lower()
        fallbacks = {name.strip().lower() for name in self._config.extra_providers}
        return primary == "deepseek" or "deepseek" in fallbacks

    def is_deepseek_peak_pricing(self, now: datetime | None = None) -> bool:
        """Return whether *now* is inside an announced DeepSeek peak window."""
        if now is None:
            now = datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("Peak-pricing checks require a timezone-aware datetime")
        local = now.astimezone(self._deepseek_pricing_tz)
        minute_of_day = local.hour * 60 + local.minute
        return any(
            start <= minute_of_day < end
            for start, end in self._deepseek_peak_windows
        )

    def next_automatic_run_allowed_at(
        self, now: datetime | None = None
    ) -> datetime:
        """Return the earliest automatic-run time allowed by pricing policy.

        The configured guard starts before each peak window so a multi-stage
        pipeline is less likely to cross into double pricing.  A small resume
        buffer avoids boundary/clock-skew surprises after the window ends.
        """
        if now is None:
            now = datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("Peak-pricing checks require a timezone-aware datetime")

        now_utc = now.astimezone(timezone.utc)
        if not self.deepseek_offpeak_policy_enabled:
            return now_utc

        local = now.astimezone(self._deepseek_pricing_tz)
        local_midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        guard = self._config.deepseek_peak_guard_minutes
        resume_buffer = self._config.deepseek_peak_resume_buffer_minutes
        blocked_intervals: list[tuple[datetime, datetime]] = []

        # Include adjacent dates so a large guard around midnight still works.
        for day_offset in (-1, 0, 1):
            day_start = local_midnight + timedelta(days=day_offset)
            for start, end in self._deepseek_peak_windows:
                blocked_start = day_start + timedelta(minutes=start - guard)
                blocked_end = day_start + timedelta(minutes=end + resume_buffer)
                blocked_intervals.append((blocked_start, blocked_end))

        # Merge overlapping guard/buffer windows so custom large guards still
        # return the true earliest allowed time in one calculation.
        merged: list[tuple[datetime, datetime]] = []
        for start, end in sorted(blocked_intervals):
            if merged and start <= merged[-1][1]:
                previous_start, previous_end = merged[-1]
                merged[-1] = (previous_start, max(previous_end, end))
            else:
                merged.append((start, end))

        for start, end in merged:
            if start <= local < end:
                return end.astimezone(timezone.utc)
        return now_utc

    # ------------------------------------------------------------------
    # Core lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the scheduler loop.

        Creates a background asyncio task that executes :meth:`run_once`
        every *interval_minutes*.  Calling :meth:`start` when already
        running is a no-op.
        """
        if self._running:
            logger.warning("Scheduler already running — ignoring start()")
            return

        await self._storage.open()
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "Scheduler started — topics=%s, interval=%dm, deepseek_offpeak_only=%s",
            self._topics,
            self._interval_minutes,
            self.deepseek_offpeak_policy_enabled,
        )

    async def stop(self) -> None:
        """Stop the scheduler and clean up resources."""
        # Cancel outstanding manual fetch tasks FIRST so they cannot keep
        # running (and touching storage) after storage is closed below.
        await self._cancel_manual_tasks()

        if not self._running:
            return

        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        self._next_run_at = None
        self._deferred_until = None
        self._deferred_reason = None

        await self._storage.close()
        logger.info("Scheduler stopped after %d runs", self._run_count)

    async def _cancel_manual_tasks(self) -> None:
        """Cancel unfinished manual-fetch tasks and wait for them to exit.

        Bounded by :data:`MANUAL_TASK_CANCEL_TIMEOUT` so a task stuck in an
        uninterruptible call cannot block shutdown indefinitely.
        """
        pending = [t for t in self._manual_async_tasks if not t.done()]
        if not pending:
            return
        for task in pending:
            task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=MANUAL_TASK_CANCEL_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "%d manual fetch task(s) did not exit within %.1fs of cancel",
                len(pending),
                MANUAL_TASK_CANCEL_TIMEOUT,
            )

    # ------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------

    async def run_once(self) -> ProcessResponse:
        """Run a single fetch + process + store cycle.

        Useful for testing or manual one-shot triggers. Serialized via a lock
        so a manual POST /api/v1/fetch and the background loop (or concurrent
        MCP triggers) can't interleave on the shared aiosqlite connection.
        """
        async with self._run_lock:
            try:
                return await self._run_once_impl()
            finally:
                self._stage = "idle"

    async def _run_once_impl(self) -> ProcessResponse:
        logger.info("Scheduler run_once starting (run #%d)", self._run_count + 1)
        self._stage = "fetch"

        # 1. Fetch from all sources concurrently (RSS + native)
        sources = self._registry.by_topics(self._topics)
        self._apply_http_timeout(sources)
        all_items, health_list = await SourceRegistry.fetch_with_health(sources)

        # 1b. Persist per-source health BEFORE dedup mutates items, so the
        # dashboard can surface which sources succeeded/failed and how many
        # items each returned this cycle.
        try:
            import json
            await self._storage.memory_set(
                "source_health", json.dumps(health_list, ensure_ascii=False)
            )
        except Exception as exc:
            logger.warning("Failed to persist source health: %s", exc)

        # 2. Cross-run dedup: skip items already in storage
        if all_items:
            hashes = [item.content_hash for item in all_items]
            try:
                existing = await self._storage.existing_hashes(hashes)
                if existing:
                    before = len(all_items)
                    all_items = [it for it in all_items if it.content_hash not in existing]
                    logger.info("Cross-run dedup: %d → %d items (skipped %d already stored)",
                                before, len(all_items), before - len(all_items))
            except Exception:
                logger.warning("Cross-run dedup check failed, proceeding without dedup")

        # 3. Process through pipeline (empty list yields empty response)
        self._stage = "process"
        if not all_items:
            response = ProcessResponse(
                status="completed",
                stats=ProcessStats(total=0),
            )
        else:
            # Best-effort feedback few-shot — never block the cycle on a read error.
            try:
                fb = await self._storage.recent_feedback(limit=12)
            except Exception:
                fb = []
            # Relevance-sort BEFORE truncating: items are concatenated in
            # topic order, so a plain head-cut would silently starve the
            # last topics (e.g. web3) whenever the batch cap binds.
            if self._pipeline.profile is not None:
                try:
                    all_items, _ = prefilter_items(
                        all_items, self._pipeline.profile, max_items=len(all_items)
                    )
                except Exception:
                    logger.warning("Scheduler pre-filter failed, keeping fetch order")
            max_items = min(self._config.max_batch_size, PROCESS_REQUEST_ITEM_LIMIT)
            process_items = all_items[:max_items]
            if len(process_items) < len(all_items):
                logger.info(
                    "Scheduler truncating fetched items before processing: %d → %d",
                    len(all_items),
                    len(process_items),
                )
            request = ProcessRequest(
                items=process_items,
                filter_threshold=self._config.filter_threshold,
            )
            response = await self._pipeline.process(request, feedback_examples=fb)

        # 4. Store results
        self._stage = "store"
        passed_items = [r for r in response.results if r.filter_result.passed]
        if passed_items:
            try:
                saved = await self._storage.save_batch(passed_items)
                logger.info("Stored %d items", saved)
            except (OSError, sqlite3.Error) as exc:
                logger.error("Failed to store items: %s", exc)

        # 5. Save briefing if available
        if response.briefing:
            try:
                import json
                briefing_data = {
                    "executive_summary": response.briefing.executive_summary,
                    "must_read": [mr.model_dump() for mr in response.briefing.must_read],
                    "topic_insights": [ti.model_dump() for ti in response.briefing.topic_insights],
                    "key_trends": response.briefing.key_trends,
                    "action_items": response.briefing.action_items,
                    "skip_summary": response.briefing.skip_summary,
                    "security_alerts": [a.model_dump() for a in response.briefing.security_alerts],
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "items_count": response.stats.filtered_in,
                }
                await self._storage.memory_set("latest_briefing", json.dumps(briefing_data, ensure_ascii=False))
                logger.info("Saved briefing to storage")
            except Exception as exc:
                logger.warning("Failed to save briefing: %s", exc)

        # 5b. Maintain today's daily digest from the just-refreshed briefing.
        # Idempotent via the date marker, so a manual POST /api/v1/fetch also
        # keeps daily_digest current. Non-fatal.
        try:
            await self._check_and_run_daily_summary()
        except Exception as exc:
            logger.warning("Daily summary maintenance failed: %s", exc)

        # 6. Purge old items to enforce retention limit
        try:
            purged = await self._storage.purge_old_items(self._config.storage.max_items)
            if purged:
                logger.info("Purged %d old items (max_items=%d)", purged, self._config.storage.max_items)
        except Exception as exc:
            logger.warning("Failed to purge old items: %s", exc)

        # 7. Auto-archive old items (once per day)
        try:
            last_archive = await self._storage.memory_get("last_archive_date")
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if last_archive != today:
                stats = await self._storage.archive(
                    retention_days=self._config.archive_retention_days,
                    archive_dir=self._config.archive_dir,
                )
                if stats["archived"] > 0:
                    await self._storage.memory_set("last_archive_date", today)
                    logger.info("Archived %d items to %s", stats["archived"], stats["file"])
        except Exception as exc:
            logger.warning("Auto-archive failed: %s", exc)

        # 8. Update run metadata
        self._run_count += 1
        self._last_run_at = datetime.now(timezone.utc)

        logger.info(
            "Scheduler run #%d complete — fetched=%d, processed=%d, passed=%d",
            self._run_count,
            len(all_items),
            response.stats.total,
            response.stats.filtered_in,
        )

        # 9. Precompute digest + trends caches so dashboard endpoints are
        # cheap memory_get lookups instead of full SQL + trend recomputes.
        await self._precompute_caches()

        return response

    # ------------------------------------------------------------------
    # Cache precompute
    # ------------------------------------------------------------------

    async def _precompute_caches(self) -> None:
        """Precompute digest and trends caches for fast dashboard access.

        Writes JSON blobs to the memory table under keys:

        - ``cache:digest:24h`` and ``cache:digest:48h`` — payload identical
          to what ``/api/v1/digest`` returns (items + trends summary).
        - ``cache:trends:168h`` — payload for ``/api/v1/trends`` (top
          topics, source/urgency breakdowns, emerging topics).

        Failures here are non-fatal — the scheduler run is already
        complete, and the live endpoints will fall through to recomputing
        on demand if a cache miss occurs.
        """
        import json

        try:
            # Digest cache — two common windows (24h and 48h)
            for hours in (24, 48):
                try:
                    recent = await self._storage.items_in_window(
                        hours, sort_by="relevance", limit=200,
                    )
                except Exception:
                    logger.exception(
                        "items_in_window failed during precompute (hours=%d)",
                        hours,
                    )
                    continue

                try:
                    trend_report = await self._trend.analyze_trends(hours=hours)
                except Exception:
                    logger.exception(
                        "Trend analysis failed during precompute (hours=%d)",
                        hours,
                    )
                    trend_report = None

                try:
                    emerging = await self._trend.detect_emerging_topics(
                        hours=min(hours, 48),
                        baseline_hours=max(hours, 168),
                    )
                except Exception:
                    logger.exception(
                        "Emerging topic detection failed during precompute (hours=%d)",
                        hours,
                    )
                    emerging = []

                cache = {
                    "hours": hours,
                    "total_items": len(recent),
                    "items": recent,
                    "trends": {
                        "top_topics": [
                            t.model_dump()
                            for t in (trend_report.top_topics[:10] if trend_report else [])
                        ],
                        "emerging": [e.model_dump() for e in (emerging or [])[:5]],
                        "high_urgency_count": trend_report.high_urgency_count if trend_report else 0,
                    },
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    await self._storage.memory_set(
                        f"cache:digest:{hours}h",
                        json.dumps(cache, ensure_ascii=False),
                    )
                except Exception:
                    logger.exception(
                        "memory_set failed for cache:digest:%dh", hours,
                    )

            # Trends cache — 168h window for charts
            try:
                trend_report = await self._trend.analyze_trends(hours=168)
                trends_cache: dict[str, Any] = {
                    "hours": 168,
                    "period_hours": 168,
                    "total_items": trend_report.total_items,
                    "top_topics": [t.model_dump() for t in trend_report.top_topics[:20]],
                    "source_breakdown": trend_report.source_breakdown,
                    "urgency_breakdown": getattr(trend_report, "urgency_breakdown", {}),
                    "high_urgency_count": trend_report.high_urgency_count,
                    "low_credibility_count": trend_report.low_credibility_count,
                    "emerging": [],
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    emerging = await self._trend.detect_emerging_topics(
                        hours=48, baseline_hours=168,
                    )
                    trends_cache["emerging"] = [e.model_dump() for e in (emerging or [])[:10]]
                except Exception:
                    logger.exception("Emerging detection failed during trends precompute")

                try:
                    await self._storage.memory_set(
                        "cache:trends:168h",
                        json.dumps(trends_cache, ensure_ascii=False),
                    )
                except Exception:
                    logger.exception("memory_set failed for cache:trends:168h")
            except Exception:
                logger.exception("Trends precompute failed")

            logger.info("Precomputed digest + trends caches")
        except Exception:
            logger.exception("Cache precompute failed (non-fatal)")

    # ------------------------------------------------------------------
    # Digest
    # ------------------------------------------------------------------

    async def get_digest(self, hours: int = 24) -> dict[str, Any]:
        """Get a digest of recent items from storage.

        Returns a summary dict with counts grouped by topic, urgency,
        and source.
        """
        items = await self._storage.items_in_window(hours)

        # Build summary counts
        by_topic: dict[str, int] = {}
        by_urgency: dict[str, int] = {}
        by_source: dict[str, int] = {}

        for item in items:
            for topic in item.get("topics", []):
                by_topic[topic] = by_topic.get(topic, 0) + 1
            urgency = item.get("urgency", "low")
            by_urgency[urgency] = by_urgency.get(urgency, 0) + 1
            source = item.get("source", "unknown")
            by_source[source] = by_source.get(source, 0) + 1

        # Trend analysis — failures are non-fatal; digest is still useful
        # without trend data.
        try:
            trend_report = await self._trend.analyze_trends(hours=hours)
        except Exception:
            logger.exception("Trend analysis failed — returning digest without trends")
            trend_report = None

        try:
            emerging = await self._trend.detect_emerging_topics(
                hours=min(hours, 48),
                baseline_hours=max(hours, 168),
            )
        except Exception:
            logger.exception("Emerging topic detection failed")
            emerging = None

        if trend_report is not None:
            trends = {
                "top_topics": [t.model_dump() for t in trend_report.top_topics[:10]],
                "emerging": [e.model_dump() for e in (emerging or [])[:5]],
                "high_urgency_count": trend_report.high_urgency_count,
            }
        else:
            trends = {
                "top_topics": [],
                "emerging": [e.model_dump() for e in (emerging or [])[:5]],
                "high_urgency_count": 0,
            }

        return {
            "hours": hours,
            "total_items": len(items),
            "by_topic": by_topic,
            "by_urgency": by_urgency,
            "by_source": by_source,
            "items": items,
            "trends": trends,
        }

    # ------------------------------------------------------------------
    # Daily summary
    # ------------------------------------------------------------------

    async def _check_and_run_daily_summary(self) -> None:
        """Generate today's daily digest once per day after the configured hour.

        Checks ``last_daily_summary_date`` in storage memory.  If today's
        date differs and the current local hour is at/after
        ``config.daily_summary_hour``, generate the digest, persist it as
        ``daily_digest_{YYYY-MM-DD}``, and update the marker.
        """
        try:
            now_local = datetime.now(timezone.utc).astimezone(self._scheduler_tz)
            today_str = daily_digest_date(now_local, tz=self._scheduler_tz)
            target_hour = self._config.daily_summary_hour

            if now_local.hour < target_hour:
                return  # Too early in the day

            last_date = await self._storage.memory_get("last_daily_summary_date")
            if last_date == today_str:
                return  # Already generated today

            digest = await self.generate_daily_summary_singleflight()
            if digest is None:
                # Either generation failed or a manual refresh is already
                # generating — retry on the next iteration.
                return

            import json
            payload = json.dumps(digest, ensure_ascii=False)
            await self._storage.memory_set(f"daily_digest_{today_str}", payload)
            await self._storage.memory_set("last_daily_summary_date", today_str)
            logger.info(
                "Daily summary generated for %s (items=%d)",
                today_str,
                digest.get("items_count", 0),
            )
        except Exception:
            logger.exception("Daily summary check failed — will retry next iteration")

    async def generate_daily_summary_singleflight(self) -> dict[str, Any] | None:
        """Generate the daily digest under a single-flight lock.

        Returns the digest payload, or None immediately when another caller
        (automatic daily job or a concurrent manual refresh) is already
        generating — callers should map that to a "generation in progress"
        response instead of starting a second LLM narrative.
        """
        if self._daily_summary_lock.locked():
            return None
        async with self._daily_summary_lock:
            return await self._generate_daily_summary()

    async def _generate_daily_summary(self) -> dict[str, Any] | None:
        """Build the daily digest payload covering the past 24 hours.

        Aggregates storage stats (counts by topic/source/urgency) and, when
        the 24h window has items, generates a fresh narrative with the
        personalizer prompt over the whole window.  Falls back to reusing
        the most recent ``latest_briefing`` from memory when the window is
        empty or the LLM call is unavailable/fails, so the daily summary is
        never blocked by LLM issues.  The payload's ``narrative_source``
        field records which path produced the narrative (``"fresh"`` LLM
        narrative vs ``"briefing_copy"`` fallback) so consumers can tell a
        reused briefing apart from a newly generated one.
        """
        import json

        items = await self._storage.items_in_window(hours=24)

        # Aggregate stats from the 24h window
        by_topic: dict[str, int] = {}
        by_urgency: dict[str, int] = {}
        by_source: dict[str, int] = {}
        for it in items:
            for topic in it.get("topics", []) or []:
                by_topic[topic] = by_topic.get(topic, 0) + 1
            urgency = it.get("urgency", "low") or "low"
            by_urgency[urgency] = by_urgency.get(urgency, 0) + 1
            source = it.get("source", "unknown") or "unknown"
            by_source[source] = by_source.get(source, 0) + 1

        top_topics = sorted(by_topic.items(), key=lambda kv: kv[1], reverse=True)[:10]
        top_sources = sorted(by_source.items(), key=lambda kv: kv[1], reverse=True)[:10]

        narrative = await self._generate_narrative(items) if items else None
        if narrative is not None:
            narrative_source = "fresh"
            executive_summary = narrative.executive_summary or ""
            must_read = [m.model_dump() for m in narrative.must_read]
            topic_insights = [t.model_dump() for t in narrative.topic_insights]
            key_trends = list(narrative.key_trends)
            action_items = list(narrative.action_items)
            skip_summary = narrative.skip_summary or ""
            await self._attach_related_papers(must_read, items)
        else:
            # Fallback: reuse the latest briefing for narrative content
            narrative_source = "briefing_copy"
            executive_summary = ""
            must_read = []
            topic_insights = []
            key_trends = []
            action_items = []
            skip_summary = ""

            raw_briefing = await self._storage.memory_get("latest_briefing")
            if raw_briefing:
                try:
                    briefing = json.loads(raw_briefing)
                    executive_summary = briefing.get("executive_summary", "") or ""
                    must_read = briefing.get("must_read", []) or []
                    topic_insights = briefing.get("topic_insights", []) or []
                    key_trends = briefing.get("key_trends", []) or []
                    action_items = briefing.get("action_items", []) or []
                    skip_summary = briefing.get("skip_summary", "") or ""
                except (json.JSONDecodeError, TypeError, AttributeError):
                    logger.warning("Failed to parse latest_briefing — daily summary will lack narrative")

        now_utc = datetime.now(timezone.utc)
        date_str = daily_digest_date(now_utc, tz=self._scheduler_tz)

        return {
            "date": date_str,
            "generated_at": now_utc.isoformat(),
            "items_count": len(items),
            "narrative_source": narrative_source,
            "executive_summary": executive_summary,
            "must_read": must_read,
            "topic_insights": topic_insights,
            "key_trends": key_trends,
            "action_items": action_items,
            "skip_summary": skip_summary,
            "stats": {
                "by_topic": dict(top_topics),
                "by_source": dict(top_sources),
                "by_urgency": by_urgency,
            },
            "is_daily": True,
        }

    _URGENCY_RANK = {"high": 0, "medium": 1, "low": 2}

    async def _llm_json_call(
        self,
        provider: str,
        system: str,
        user: str,
        *,
        max_tokens: int = NARRATIVE_MAX_TOKENS,
    ) -> BriefingOverview | None:
        """Single-shot OpenAI-compatible chat call for the daily narrative.

        Returns a validated BriefingOverview, or None when the provider is
        not configured, the call fails, or the output is not salvageable.
        """
        if provider == self._config.provider.name:
            api_key = self._config.provider.api_key
            model = self._config.provider.model or _PROVIDER_DEFAULT_MODELS.get(provider, "")
        else:
            api_key = self._config.extra_providers.get(provider, "")
            model = _PROVIDER_DEFAULT_MODELS.get(provider, "")
        base_url = _PROVIDER_BASE_URLS.get(provider)
        if not api_key or not base_url or not model:
            logger.warning("Narrative: provider '%s' not configured — skipped", provider)
            return None

        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=150.0)
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                # Reasoning models burn tokens on thinking before answering.
                max_tokens=max_tokens,
            )
            raw = resp.choices[0].message.content or ""
        finally:
            await client.close()

        data = _fix_parse_error(raw, ValueError("narrative output was not valid JSON"))
        if data is None:
            return None
        try:
            return BriefingOverview.model_validate(data)
        except Exception:
            logger.warning("Narrative: provider '%s' JSON failed schema validation", provider)
            return None

    async def _generate_narrative(
        self, items: list[dict[str, Any]]
    ) -> BriefingOverview | None:
        """Generate a fresh briefing narrative over the 24h window.

        Uses direct single-shot API calls (NOT arcana's ReAct runtime —
        multi-turn tool flow times out with reasoning models on briefing
        prompts), trying the primary provider first, then each registered
        fallback provider.  The window is capped at
        :data:`DAILY_SUMMARY_ITEM_LIMIT` items (high urgency first, then
        most recent).  Returns None when every provider fails so the caller
        can fall back to copying latest_briefing.

        Budget note: this path calls provider SDKs directly, bypassing
        arcana's runtime budget metering — there is no price table here, so
        exact cost accounting is impossible.  BudgetConfig is therefore
        enforced as an on/off + size constraint only: ``max_cost_usd <= 0``
        or ``max_tokens <= 0`` disables the narrative entirely (caller falls
        back to the briefing copy), and a positive ``max_tokens`` caps the
        per-call completion budget at ``min(NARRATIVE_MAX_TOKENS,
        max_tokens)``.
        """
        budget = self._config.budget
        if budget.max_cost_usd <= 0:
            logger.info(
                "Narrative skipped — budget.max_cost_usd=%s disables paid LLM calls",
                budget.max_cost_usd,
            )
            return None
        if budget.max_tokens <= 0:
            logger.info(
                "Narrative skipped — budget.max_tokens=%s leaves no token budget",
                budget.max_tokens,
            )
            return None
        max_tokens = min(NARRATIVE_MAX_TOKENS, budget.max_tokens)
        try:
            # Two-stage stable sort: most recent first, then urgency rank.
            ranked = sorted(
                items, key=lambda it: str(it.get("processed_at") or ""), reverse=True
            )
            ranked = sorted(
                ranked,
                key=lambda it: self._URGENCY_RANK.get(str(it.get("urgency") or "low"), 2),
            )[:DAILY_SUMMARY_ITEM_LIMIT]

            goal_parts = [
                f"Review the following {len(ranked)} information items collected over "
                "the past 24 hours and produce a personalized daily briefing.\n"
            ]
            profile = self._pipeline.profile
            if profile:
                goal_parts.append(profile_to_prompt(profile) + "\n")
            goal_parts.append("## Items\n\n" + self._format_window_items(ranked))
            goal_parts.append(
                "\nRespond with ONLY the JSON object matching the briefing schema."
            )

            providers = [self._config.provider.name] + [
                n for n in self._config.extra_providers if n != self._config.provider.name
            ]
            for provider in providers:
                try:
                    narrative = await self._llm_json_call(
                        provider,
                        PERSONALIZER_AGENT_PROMPT,
                        "\n".join(goal_parts),
                        max_tokens=max_tokens,
                    )
                except Exception:
                    logger.exception("Narrative call failed on provider '%s'", provider)
                    continue
                if narrative is not None:
                    return narrative
            logger.warning(
                "Daily summary narrative generation failed on all providers "
                "— falling back to latest_briefing"
            )
            return None
        except Exception:
            logger.exception(
                "Daily summary narrative generation failed — falling back to latest_briefing"
            )
            return None

    @staticmethod
    def _format_window_items(items: list[dict[str, Any]]) -> str:
        """Format window item dicts for the personalizer prompt."""
        parts = []
        for i, it in enumerate(items):
            lines = [
                f"[Item {i}]",
                f"Title: {it.get('title') or ''}",
                f"Source: {it.get('source') or ''}",
                f"URL: {it.get('url') or ''}",
                f"Topics: {it.get('topics') or []}",
                f"Urgency: {it.get('urgency') or 'low'}",
            ]
            summary = str(it.get("summary") or "").strip()
            if summary:
                lines.append(f"Summary: {summary[:300]}")
            parts.append("\n".join(lines))
        return "\n---\n".join(parts)

    async def _attach_related_papers(
        self, must_read: list[dict[str, Any]], items: list[dict[str, Any]]
    ) -> None:
        """Attach Semantic Scholar related-paper recommendations to must_read.

        For each of the first entries whose URL matches a window item that
        carries an ``arxiv_id`` in its metadata, query the S2 recommendations
        API and attach up to 3 papers under ``related_papers``.  Best effort:
        every failure is logged and skipped so the daily summary is never
        affected.
        """
        by_url = {str(it.get("url")): it for it in items if it.get("url")}
        # Prefer the configured source key (same source as SourceRegistry's
        # optional_key wiring); fall back to the raw env var for deployments
        # that set it outside Config.
        api_key = (
            self._config.source_keys.get("semanticscholar", "").strip()
            or os.environ.get("SEMANTICSCHOLAR_API_KEY", "").strip()
        )
        headers = {"x-api-key": api_key} if api_key else {}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                for entry in must_read[:3]:
                    try:
                        item = by_url.get(str(entry.get("url") or ""))
                        if not item:
                            continue
                        metadata = item.get("metadata")
                        arxiv_id = metadata.get("arxiv_id") if isinstance(metadata, dict) else None
                        if not arxiv_id:
                            continue
                        await asyncio.sleep(S2_POLITE_DELAY)  # polite rate limiting
                        resp = await client.get(
                            S2_RECOMMENDATIONS_URL.format(arxiv_id=arxiv_id),
                            params={"limit": 3, "fields": "title,url,year,citationCount"},
                            headers=headers,
                        )
                        resp.raise_for_status()
                        papers = (resp.json() or {}).get("recommendedPapers") or []
                        related = [
                            {
                                "title": p.get("title") or "",
                                "url": p.get("url") or "",
                                "year": p.get("year"),
                                "citation_count": p.get("citationCount"),
                            }
                            for p in papers[:3]
                            if isinstance(p, dict)
                        ]
                        if related:
                            entry["related_papers"] = related
                    except Exception:
                        logger.warning(
                            "Related-papers lookup failed for %s — skipping",
                            entry.get("url"),
                            exc_info=True,
                        )
        except Exception:
            logger.warning("Related-papers enrichment failed — skipping", exc_info=True)

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    async def _run_scheduled_once(self) -> ProcessResponse | None:
        """Run one automatic cycle after applying DeepSeek pricing policy.

        Manual :meth:`run_once` calls deliberately bypass this gate.  The
        policy is rechecked after acquiring the run lock so an automatic run
        cannot wait behind a manual run and then start inside a peak window.
        """
        while self._running:
            now = datetime.now(timezone.utc)
            allowed_at = self.next_automatic_run_allowed_at(now)
            if allowed_at > now:
                self._next_run_at = allowed_at
                self._deferred_until = allowed_at
                self._deferred_reason = "deepseek_peak_pricing"
                logger.info(
                    "Automatic scheduler run deferred for DeepSeek peak pricing until %s",
                    allowed_at.astimezone(self._deepseek_pricing_tz).isoformat(),
                )
                await asyncio.sleep((allowed_at - now).total_seconds())
                continue

            async with self._run_lock:
                # A manual run may have held the lock until pricing changed.
                now = datetime.now(timezone.utc)
                allowed_at = self.next_automatic_run_allowed_at(now)
                if allowed_at > now:
                    self._next_run_at = allowed_at
                    self._deferred_until = allowed_at
                    self._deferred_reason = "deepseek_peak_pricing"
                    continue

                self._next_run_at = now
                self._deferred_until = None
                self._deferred_reason = None
                return await self._run_once_impl()
        return None

    async def _loop(self) -> None:
        """Background loop that calls run_once() on the configured interval."""
        while self._running:
            try:
                response = await self._run_scheduled_once()
                if response is None:
                    break
            except Exception:
                logger.exception("Scheduler cycle #%d failed — will retry next interval", self._run_count + 1)

            nominal_next_run = datetime.now(timezone.utc) + timedelta(
                minutes=self._interval_minutes,
            )
            self._next_run_at = self.next_automatic_run_allowed_at(nominal_next_run)
            try:
                await asyncio.sleep(self._interval_minutes * 60)
            except asyncio.CancelledError:
                break
