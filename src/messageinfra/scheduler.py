"""Scheduler — periodic information fetching, processing, and storage.

The scheduler is the "personal info radar" mode of messageinfra.  It
automatically fetches from registered sources on an interval, processes
items through the pipeline, and persists results to storage.

Usage:
    import messageinfra

    scheduler = messageinfra.Scheduler(topics=["ai", "tech"], interval_minutes=30)
    await scheduler.start()      # runs in the background
    digest = await scheduler.get_digest(hours=24)
    await scheduler.stop()

    # One-shot (useful for testing / manual trigger):
    result = await scheduler.run_once()
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from .config import Config
from .models import InfoItem, ProcessRequest, ProcessResponse, ProcessStats
from .pipeline import Pipeline
from .sources.registry import SourceRegistry
from .storage import Storage
from .trend import TrendAnalyzer

logger = logging.getLogger(__name__)


class Scheduler:
    """Periodic information fetching and processing."""

    def __init__(
        self,
        config: Config | None = None,
        topics: list[str] | None = None,
        interval_minutes: int = 30,
        storage_path: str = "messageinfra.db",
        profile=None,
    ) -> None:
        self._config = config or Config.from_env()
        self._topics = topics or ["tech", "ai"]
        self._interval_minutes = interval_minutes
        self._storage_path = storage_path

        self._registry = SourceRegistry(source_keys=self._config.source_keys)
        self._pipeline = Pipeline(self._config, profile=profile)
        self._storage = Storage(self._storage_path)
        self._trend = TrendAnalyzer(self._storage, self._config)

        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._run_count = 0
        self._last_run_at: datetime | None = None

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the scheduler loop is currently active."""
        return self._running

    @property
    def last_run_at(self) -> datetime | None:
        """Timestamp of the most recent completed run."""
        return self._last_run_at

    @property
    def run_count(self) -> int:
        """Total number of completed run_once cycles."""
        return self._run_count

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
            "Scheduler started — topics=%s, interval=%dm",
            self._topics,
            self._interval_minutes,
        )

    async def stop(self) -> None:
        """Stop the scheduler and clean up resources."""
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

        await self._storage.close()
        logger.info("Scheduler stopped after %d runs", self._run_count)

    # ------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------

    async def run_once(self) -> ProcessResponse:
        """Run a single fetch + process + store cycle.

        Useful for testing or manual one-shot triggers.
        """
        logger.info("Scheduler run_once starting (run #%d)", self._run_count + 1)

        # 1. Fetch from all sources concurrently (RSS + native)
        sources = self._registry.by_topics(self._topics)
        all_items = await SourceRegistry.fetch_concurrent(sources)

        # 2. Process through pipeline (empty list yields empty response)
        if not all_items:
            response = ProcessResponse(
                status="completed",
                stats=ProcessStats(total=0),
            )
        else:
            request = ProcessRequest(items=all_items)
            response = await self._pipeline.process(request)

        # 3. Store results
        passed_items = [r for r in response.results if r.filter_result.passed]
        if passed_items:
            try:
                saved = await self._storage.save_batch(passed_items)
                logger.info("Stored %d items", saved)
            except Exception:
                logger.exception("Failed to store items")

        # 4. Update run metadata
        self._run_count += 1
        self._last_run_at = datetime.now(timezone.utc)

        logger.info(
            "Scheduler run #%d complete — fetched=%d, processed=%d, passed=%d",
            self._run_count,
            len(all_items),
            response.stats.total,
            response.stats.filtered_in,
        )

        return response

    # ------------------------------------------------------------------
    # Digest
    # ------------------------------------------------------------------

    async def get_digest(self, hours: int = 24) -> dict[str, Any]:
        """Get a digest of recent items from storage.

        Returns a summary dict with counts grouped by topic, urgency,
        and source.
        """
        items = await self._storage.recent_items(limit=1000)

        # Filter to the requested time window
        # We rely on ISO string comparison — safe because format is fixed
        from datetime import timedelta

        cutoff_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
        cutoff_str = cutoff_dt.isoformat()

        recent = [
            item for item in items if item.get("processed_at", "") >= cutoff_str
        ]

        # Build summary counts
        by_topic: dict[str, int] = {}
        by_urgency: dict[str, int] = {}
        by_source: dict[str, int] = {}

        for item in recent:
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
            "total_items": len(recent),
            "by_topic": by_topic,
            "by_urgency": by_urgency,
            "by_source": by_source,
            "items": recent,
            "trends": trends,
        }

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    async def _loop(self) -> None:
        """Background loop that calls run_once() on the configured interval."""
        while self._running:
            try:
                await self.run_once()
            except Exception:
                logger.exception("Scheduler cycle failed")

            # Sleep in small increments so cancellation is responsive
            try:
                await asyncio.sleep(self._interval_minutes * 60)
            except asyncio.CancelledError:
                break
