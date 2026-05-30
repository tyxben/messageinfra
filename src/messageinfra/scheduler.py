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
import sqlite3
from datetime import datetime, timezone
from typing import Any

from .config import Config
from .models import InfoItem, ProcessRequest, ProcessResponse, ProcessStats
from .pipeline import Pipeline
from .sources.registry import SourceRegistry
from .storage import Storage
from .trend import TrendAnalyzer

logger = logging.getLogger(__name__)

PROCESS_REQUEST_ITEM_LIMIT = 200


class Scheduler:
    """Periodic information fetching and processing."""

    def __init__(
        self,
        config: Config | None = None,
        topics: list[str] | None = None,
        interval_minutes: int = 720,
        storage_path: str = "messageinfra.db",
        profile=None,
    ) -> None:
        self._config = config or Config.from_env()
        self._topics = topics or ["tech", "ai"]
        self._interval_minutes = interval_minutes
        self._storage_path = storage_path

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
        # Serialize run_once so a manual /fetch and the background loop can't
        # interleave on the shared aiosqlite connection.
        self._run_lock = asyncio.Lock()

    def set_storage(self, storage: Storage) -> None:
        """Rebind the scheduler AND its trend analyzer to a shared storage.

        The server lifespan injects its already-opened storage; without also
        rebinding the trend analyzer it would keep querying a second,
        never-opened Storage and silently fail (empty trend/digest caches).
        """
        self._storage = storage
        self._trend.storage = storage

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

        Useful for testing or manual one-shot triggers. Serialized via a lock
        so a manual POST /api/v1/fetch and the background loop (or concurrent
        MCP triggers) can't interleave on the shared aiosqlite connection.
        """
        async with self._run_lock:
            return await self._run_once_impl()

    async def _run_once_impl(self) -> ProcessResponse:
        logger.info("Scheduler run_once starting (run #%d)", self._run_count + 1)

        # 1. Fetch from all sources concurrently (RSS + native)
        sources = self._registry.by_topics(self._topics)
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
            max_items = min(self._config.max_batch_size, PROCESS_REQUEST_ITEM_LIMIT)
            process_items = all_items[:max_items]
            if len(process_items) < len(all_items):
                logger.info(
                    "Scheduler truncating fetched items before processing: %d → %d",
                    len(all_items),
                    len(process_items),
                )
            request = ProcessRequest(items=process_items)
            response = await self._pipeline.process(request, feedback_examples=fb)

        # 4. Store results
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
            now_local = datetime.now()
            today_str = now_local.strftime("%Y-%m-%d")
            target_hour = self._config.daily_summary_hour

            if now_local.hour < target_hour:
                return  # Too early in the day

            last_date = await self._storage.memory_get("last_daily_summary_date")
            if last_date == today_str:
                return  # Already generated today

            digest = await self._generate_daily_summary()
            if digest is None:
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

    async def _generate_daily_summary(self) -> dict[str, Any] | None:
        """Build the daily digest payload covering the past 24 hours.

        Aggregates storage stats (counts by topic/source/urgency) and reuses
        the most recent ``latest_briefing`` from memory for the narrative
        sections.  No fresh LLM call is performed — this keeps the daily
        summary cheap and deterministic.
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

        # Reuse the latest briefing for narrative content
        executive_summary = ""
        must_read: list[dict[str, Any]] = []
        topic_insights: list[dict[str, Any]] = []
        key_trends: list[str] = []
        action_items: list[str] = []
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
        date_str = datetime.now().strftime("%Y-%m-%d")

        return {
            "date": date_str,
            "generated_at": now_utc.isoformat(),
            "items_count": len(items),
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

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    async def _loop(self) -> None:
        """Background loop that calls run_once() on the configured interval."""
        while self._running:
            # Check daily summary first so it fires near 9am even if the
            # main fetch interval is long.
            await self._check_and_run_daily_summary()

            try:
                await self.run_once()
            except Exception:
                logger.exception("Scheduler cycle #%d failed — will retry next interval", self._run_count + 1)

            # Sleep in small increments so cancellation is responsive
            try:
                await asyncio.sleep(self._interval_minutes * 60)
            except asyncio.CancelledError:
                break
