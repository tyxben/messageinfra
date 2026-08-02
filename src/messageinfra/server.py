"""FastAPI server for messageinfra."""

from __future__ import annotations

import logging
import secrets
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import os

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse as StarletteJSONResponse

from .scheduler import BEIJING_TIMEZONE, Scheduler, daily_digest_date

from .config import Config
from .models import FeedbackRequest, ProcessRequest, ProcessResponse, TrendReport
from .pipeline import AsyncTaskManager, Pipeline
from .storage import Storage
from .trend import TrendAnalyzer
from .web3 import build_web3_overview

logger = logging.getLogger(__name__)

MAX_REQUEST_ITEMS = 200
MAX_BODY_SIZE = 10 * 1024 * 1024  # 10MB


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject request bodies larger than MAX_BODY_SIZE."""

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        transfer_encoding = request.headers.get("transfer-encoding", "").lower()
        if "chunked" in transfer_encoding:
            return StarletteJSONResponse(
                {"detail": "Chunked request bodies are not supported"}, status_code=411,
            )
        if content_length:
            try:
                body_size = int(content_length)
            except ValueError:
                return StarletteJSONResponse(
                    {"detail": "Invalid Content-Length"}, status_code=400,
                )
        else:
            body_size = 0
        if body_size > MAX_BODY_SIZE:
            return StarletteJSONResponse(
                {"detail": "Request body too large"}, status_code=413,
            )
        return await call_next(request)


class RateLimiter:
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window = window_seconds
        self._calls: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        calls = self._calls[key]
        # Remove expired entries
        self._calls[key] = [t for t in calls if now - t < self.window]
        if len(self._calls[key]) >= self.max_calls:
            return False
        self._calls[key].append(now)
        return True


_rate_limiter = RateLimiter(max_calls=10, window_seconds=60)


async def _check_auth(request: Request) -> None:
    """Optional API key auth — enabled when MESSAGEINFRA_SERVER_KEY is set."""
    server_key = os.environ.get("MESSAGEINFRA_SERVER_KEY", "")
    if not server_key:
        return  # Auth disabled
    auth = request.headers.get("Authorization", "")
    if not secrets.compare_digest(auth, f"Bearer {server_key}"):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


async def _prime_caches_on_startup(scheduler: Scheduler) -> None:
    """Trigger one cache precompute shortly after startup.

    Lets the first dashboard load hit warm caches even if no scheduler
    cycle has fired yet (e.g. fresh server start, long interval).
    """
    import asyncio
    try:
        await asyncio.sleep(5)
        await scheduler._precompute_caches()
        logger.info("Cache priming complete")
    except Exception:
        logger.exception("Cache priming failed (non-fatal)")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Open storage and start scheduler on startup; stop on shutdown."""
    # Warn loudly if no auth key is configured
    server_key = os.environ.get("MESSAGEINFRA_SERVER_KEY", "")
    auth_optional = os.environ.get("MESSAGEINFRA_AUTH_OPTIONAL", "").lower() in ("1", "true")
    if not server_key and not auth_optional:
        logger.warning(
            "MESSAGEINFRA_SERVER_KEY not set — API is unprotected. "
            "Set MESSAGEINFRA_AUTH_OPTIONAL=1 to suppress this warning."
        )
    await get_storage().open()
    scheduler = get_scheduler()
    # Share the same storage instance (and rebind the trend analyzer to it)
    scheduler.set_storage(get_storage())
    await scheduler.start()
    logger.info("Scheduler started in server lifespan")
    # Fire-and-forget cache priming so the first dashboard load is fast
    import asyncio
    asyncio.create_task(_prime_caches_on_startup(scheduler))
    yield
    await scheduler.stop()
    await get_storage().close()


app = FastAPI(
    title="messageinfra",
    description="Information filtering, analysis, and integration service",
    version="0.1.0",
    lifespan=lifespan,
)

_cors_origins = [
    origin.strip()
    for origin in os.environ.get(
        "MESSAGEINFRA_CORS_ORIGINS", "http://localhost:9990,http://127.0.0.1:9990"
    ).split(",")
    if origin.strip()
]

# A wildcard origin combined with credentials is the textbook-unsafe CORS
# setup, so if someone sets MESSAGEINFRA_CORS_ORIGINS=* we drop credentials
# rather than reflect arbitrary origins with cookies/Authorization.
_cors_allow_credentials = "*" not in _cors_origins
if not _cors_allow_credentials:
    logger.warning(
        "MESSAGEINFRA_CORS_ORIGINS contains '*' — disabling allow_credentials "
        "to avoid an unsafe CORS configuration."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
)
# Body size limit runs before CORS (Starlette middleware stack is LIFO)
app.add_middleware(BodySizeLimitMiddleware)
# Compress responses larger than 1KB — dramatically reduces digest/trends payloads
app.add_middleware(GZipMiddleware, minimum_size=1024)

_pipeline: Pipeline | None = None
_task_manager: AsyncTaskManager | None = None
_storage: Storage | None = None
_trend: TrendAnalyzer | None = None
_scheduler: Scheduler | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(Config.from_env())
    return _pipeline


def get_task_manager() -> AsyncTaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = AsyncTaskManager(get_pipeline())
    return _task_manager


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        cfg = Config.from_env()
        _storage = Storage(cfg.storage.db_path)
    return _storage


def get_trend() -> TrendAnalyzer:
    global _trend
    if _trend is None:
        _trend = TrendAnalyzer(get_storage(), Config.from_env())
    return _trend


def get_scheduler() -> Scheduler:
    global _scheduler
    if _scheduler is None:
        cfg = Config.from_env()
        topics = os.environ.get("MESSAGEINFRA_TOPICS", "ai,tech,agent_safety,china,web3,world_model,agent_identity").split(",")
        interval = int(os.environ.get("MESSAGEINFRA_INTERVAL_MINUTES", "720"))
        _scheduler = Scheduler(
            config=cfg,
            topics=[t.strip() for t in topics],
            interval_minutes=interval,
            storage_path=cfg.storage.db_path,
        )
    return _scheduler


_STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
async def root():
    """Redirect root to dashboard."""
    return RedirectResponse(url="/dashboard")


@app.get("/dashboard")
async def dashboard():
    """Serve the dashboard HTML."""
    html_path = _STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard not found")
    return FileResponse(html_path, media_type="text/html")


@app.get("/web3")
async def web3_page():
    """Serve the Web3 learning page HTML."""
    html_path = _STATIC_DIR / "web3.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Web3 page not found")
    return FileResponse(html_path, media_type="text/html")


@app.get("/static/{filename:path}")
async def static_file(filename: str):
    """Serve static assets (echarts.min.js, etc.) with caching."""
    safe = filename.replace("..", "").lstrip("/")
    file_path = _STATIC_DIR / safe
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(file_path, headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/v1/process", response_model=ProcessResponse, dependencies=[Depends(_check_auth)])
async def process_sync(body: ProcessRequest, request: Request) -> ProcessResponse:
    """Process items synchronously."""
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    if len(body.items) > MAX_REQUEST_ITEMS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many items ({len(body.items)}), max is {MAX_REQUEST_ITEMS}",
        )
    pipeline = get_pipeline()
    # Best-effort feedback few-shot — never block processing on a fetch error.
    try:
        feedback_examples = await get_storage().recent_feedback(limit=12)
    except Exception:
        logger.warning("Failed to load feedback examples (non-fatal)")
        feedback_examples = []
    try:
        return await pipeline.process(body, feedback_examples=feedback_examples)
    except Exception as e:
        logger.exception("Processing failed")
        raise HTTPException(status_code=500, detail="Internal processing error") from e


@app.post("/api/v1/process/async", dependencies=[Depends(_check_auth)])
async def process_async(body: ProcessRequest, request: Request) -> dict:
    """Submit items for async processing, returns task ID."""
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    if len(body.items) > MAX_REQUEST_ITEMS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many items ({len(body.items)}), max is {MAX_REQUEST_ITEMS}",
        )
    tm = get_task_manager()
    task_id = tm.submit(body)
    return {"task_id": task_id, "status": "processing"}


@app.get("/api/v1/tasks/{task_id}", dependencies=[Depends(_check_auth)])
async def poll_task(task_id: str) -> ProcessResponse | dict:
    """Poll for async task result."""
    tm = get_task_manager()
    result = tm.poll(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Task not found or expired")
    # Don't leak internal error details to clients
    if result.status and result.status.startswith("error:"):
        logger.warning("Task %s failed: %s", task_id, result.status)
        result.status = "error: processing failed"
    return result


@app.get("/api/v1/health")
async def health() -> dict:
    storage = get_storage()
    try:
        counts = await storage.count_items()
        return {
            "status": "ok",
            "version": "0.1.0",
            "storage": "connected",
            "item_count": counts["total"],
        }
    except Exception:
        return {"status": "degraded", "version": "0.1.0", "storage": "unavailable"}


@app.get("/api/v1/scheduler", dependencies=[Depends(_check_auth)])
async def scheduler_status() -> dict:
    """Get scheduler status."""
    scheduler = get_scheduler()
    now = datetime.now(timezone.utc)
    peak_pricing_active = (
        scheduler.deepseek_may_be_used
        and scheduler.is_deepseek_peak_pricing(now)
    )
    protected_window_active = (
        scheduler.deepseek_offpeak_policy_enabled
        and scheduler.next_automatic_run_allowed_at(now) > now
    )
    return {
        "is_running": scheduler.is_running,
        "in_progress": scheduler.in_progress,
        "stage": scheduler.current_stage,
        "run_count": scheduler.run_count,
        "last_run_at": scheduler.last_run_at.isoformat() if scheduler.last_run_at else None,
        "next_run_at": scheduler.next_run_at.isoformat() if scheduler.next_run_at else None,
        "deferred_until": (
            scheduler.deferred_until.isoformat() if scheduler.deferred_until else None
        ),
        "deferred_reason": scheduler.deferred_reason,
        "topics": scheduler._topics,
        "interval_minutes": scheduler._interval_minutes,
        "deepseek_offpeak_only": scheduler._config.deepseek_offpeak_only,
        "deepseek_offpeak_policy_active": scheduler.deepseek_offpeak_policy_enabled,
        "deepseek_may_be_used": scheduler.deepseek_may_be_used,
        "deepseek_peak_pricing_active": peak_pricing_active,
        "deepseek_protected_window_active": protected_window_active,
        "pricing_timezone": "Asia/Shanghai",
        "peak_windows": scheduler._config.deepseek_peak_windows,
        "peak_guard_minutes": scheduler._config.deepseek_peak_guard_minutes,
        "peak_resume_buffer_minutes": (
            scheduler._config.deepseek_peak_resume_buffer_minutes
        ),
        "manual_runs_bypass_peak_policy": True,
    }


_CACHE_TTL_SECONDS = 50400  # 14 hours — covers 12h scheduler interval + slack


async def _load_cache(storage: Storage, key: str) -> dict | None:
    """Load and validate a cached JSON payload from the memory table.

    Returns ``None`` when the cache is missing, malformed, or stale
    (older than ``_CACHE_TTL_SECONDS``).  On hit, augments the returned
    dict with ``cache_hit=True`` and ``cache_age_seconds``.
    """
    import json
    raw = await storage.memory_get(key)
    if not raw:
        return None
    try:
        cached = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    cached_at = cached.get("cached_at") if isinstance(cached, dict) else None
    if not cached_at:
        return None
    try:
        ts = datetime.fromisoformat(cached_at)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
    except (ValueError, TypeError):
        return None
    if age >= _CACHE_TTL_SECONDS:
        return None
    cached["cache_hit"] = True
    cached["cache_age_seconds"] = int(age)
    return cached


@app.get("/api/v1/digest", dependencies=[Depends(_check_auth)])
async def get_digest(
    hours: int = Query(default=24, ge=1, le=8760),
    sort: str = "relevance",
    limit: int = Query(default=100, ge=1, le=1000),
    fresh: bool = False,
) -> dict:
    """Get a digest of recent processed items with trend analysis.

    *sort* controls item ordering:
      - ``relevance`` (default) — high urgency first, then filter_score DESC
      - ``time`` — most recent first (legacy behaviour)

    *limit* caps the number of items returned (default 100, max 1000).

    *fresh=true* bypasses the precomputed cache and forces live
    computation (useful for debugging).  By default, common queries
    (``hours in {24, 48}`` with ``sort=relevance``) are served from the
    cache populated by the scheduler.
    """
    storage = get_storage()
    trend = get_trend()

    # Normalise sort parameter
    sort_by = "relevance" if sort == "relevance" else "time"

    # Try cache for common queries (hours=24 or 48, sort=relevance)
    if not fresh and sort_by == "relevance" and hours in (24, 48):
        cached = await _load_cache(storage, f"cache:digest:{hours}h")
        if cached is not None:
            cached["items"] = cached.get("items", [])[:limit]
            return cached

    # Use items_in_window for consistent time-windowed + sorted query
    recent = await storage.items_in_window(hours, sort_by=sort_by, limit=limit)

    # Trend analysis — each call fails independently
    try:
        trend_report = await trend.analyze_trends(hours=hours)
    except Exception:
        logger.exception("Trend analysis failed")
        trend_report = TrendReport(period_hours=hours, total_items=0)

    try:
        emerging = await trend.detect_emerging_topics(
            hours=min(hours, 48), baseline_hours=max(hours, 168),
        )
    except Exception:
        logger.exception("Emerging topic detection failed")
        emerging = []

    return {
        "hours": hours,
        "total_items": len(recent),
        "items": recent,
        "trends": {
            "top_topics": [t.model_dump() for t in trend_report.top_topics[:10]],
            "emerging": [e.model_dump() for e in emerging[:5]],
            "high_urgency_count": trend_report.high_urgency_count,
        },
    }


@app.get("/api/v1/briefing", dependencies=[Depends(_check_auth)])
async def get_briefing() -> dict:
    """Get the latest generated briefing."""
    storage = get_storage()
    raw = await storage.memory_get("latest_briefing")
    if not raw:
        return {"available": False, "message": "暂无简报，等待首次生成..."}
    import json
    try:
        data = json.loads(raw)
        data["available"] = True
        return data
    except (json.JSONDecodeError, TypeError):
        return {"available": False, "message": "简报数据异常"}


@app.get("/api/v1/web3", dependencies=[Depends(_check_auth)])
async def get_web3_overview(
    hours: int = Query(168, ge=1, le=8760),
    limit: int = Query(500, ge=1, le=1000),
) -> dict:
    """Web3 learning overview: items grouped by category.

    Categories: ``vuln`` (安全漏洞), ``chain`` (公链), ``wallet`` (钱包),
    ``tech`` (新技术与学习).  Chain/wallet items carry ``detail: true`` —
    the web3 page renders those with prominent source and full summary.
    """
    storage = get_storage()
    recent = await storage.items_in_window(hours, limit=limit)
    overview = build_web3_overview(recent)
    return {"hours": hours, **overview}


WEB3_SUMMARY_TIMEOUT_SECONDS = 120


@app.get("/api/v1/web3/summary", dependencies=[Depends(_check_auth)])
async def get_web3_summary(
    request: Request,
    hours: int = Query(168, ge=1, le=8760),
    fresh: bool = Query(default=False),
) -> dict:
    """LLM-generated summary of recent web3 items (cached, ``fresh=true`` to regenerate)."""
    import asyncio
    import json

    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    storage = get_storage()
    cache_key = "web3_summary"
    if not fresh:
        cached_raw = await storage.memory_get(cache_key)
        if cached_raw:
            try:
                cached = json.loads(cached_raw)
                cached["cached"] = True
                return cached
            except (json.JSONDecodeError, TypeError):
                pass

    recent = await storage.items_in_window(hours, limit=500)
    overview = build_web3_overview(recent)
    if overview["total"] == 0:
        return {
            "available": False,
            "message": "时间窗内暂无 web3 条目，等调度器抓取后再生成",
            "cached": False,
        }

    pipeline = get_pipeline()
    try:
        summary = await asyncio.wait_for(
            pipeline.web3_summarize(overview["categories"]),
            timeout=WEB3_SUMMARY_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as e:
        raise HTTPException(status_code=504, detail="Web3 summary timed out") from e
    except Exception as e:
        logger.exception("Web3 summary failed")
        raise HTTPException(status_code=502, detail="Web3 summary failed") from e

    payload = {
        "available": True,
        "summary": summary,
        "hours": hours,
        "items_total": overview["total"],
        "counts": overview["counts"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
    }
    try:
        await storage.memory_set(cache_key, json.dumps(
            {k: v for k, v in payload.items() if k != "cached"},
            ensure_ascii=False,
        ))
    except Exception:
        logger.warning("Failed to cache web3 summary")
    return payload


@app.get("/api/v1/sources", dependencies=[Depends(_check_auth)])
async def get_sources() -> dict:
    """Get the latest per-source health metadata from the scheduler.

    Mirrors the briefing memory-read pattern: reads the ``source_health``
    JSON blob written by the scheduler each fetch cycle.  Returns an empty
    list when no data has been recorded yet.
    """
    storage = get_storage()
    raw = await storage.memory_get("source_health")
    if not raw:
        return {"sources": [], "generated_at": None}
    import json
    try:
        sources = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"sources": [], "generated_at": None}
    if not isinstance(sources, list):
        return {"sources": [], "generated_at": None}
    # Use the most recent per-source fetch timestamp as the report time.
    generated_at = None
    for s in sources:
        if isinstance(s, dict):
            ts = s.get("fetched_at")
            if ts and (generated_at is None or ts > generated_at):
                generated_at = ts
    return {"sources": sources, "generated_at": generated_at}


@app.get("/api/v1/daily-digest", dependencies=[Depends(_check_auth)])
async def get_daily_digest(date: str | None = None) -> dict:
    """Get the daily digest for a specific date (default: today, Beijing time)."""
    storage = get_storage()
    if not date:
        date = daily_digest_date()
    raw = await storage.memory_get(f"daily_digest_{date}")
    if not raw:
        return {"available": False, "date": date, "message": "今日简报尚未生成"}
    import json
    try:
        data = json.loads(raw)
        data["available"] = True
        return data
    except (json.JSONDecodeError, TypeError):
        return {"available": False, "date": date, "message": "简报数据异常"}


@app.post("/api/v1/daily-digest/refresh", dependencies=[Depends(_check_auth)])
async def refresh_daily_digest(request: Request):
    """Regenerate today's daily digest on demand and return the new payload.

    Runs the scheduler's single-flight daily-summary generation (fresh LLM
    narrative over the 24h window, falling back to the latest briefing),
    persists it under ``daily_digest_{today}`` (Beijing time), and returns
    it.  Only one generation runs at a time: concurrent calls receive
    HTTP 202 with ``{"available": false, "status": "generating"}`` instead
    of triggering another paid LLM call.  Returns 503 when the scheduler
    is not running.
    """
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    scheduler = get_scheduler()
    if not scheduler.is_running:
        raise HTTPException(status_code=503, detail="Scheduler is not running")
    try:
        import json

        digest = await scheduler.generate_daily_summary_singleflight()
        if digest is None:
            # Another generation already holds the single-flight lock.
            return StarletteJSONResponse(
                {
                    "available": False,
                    "status": "generating",
                    "date": daily_digest_date(),
                },
                status_code=202,
            )
        storage = get_storage()
        date = daily_digest_date()
        await storage.memory_set(
            f"daily_digest_{date}", json.dumps(digest, ensure_ascii=False)
        )
        digest["available"] = True
        return digest
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Daily digest refresh failed")
        raise HTTPException(status_code=500, detail="Daily digest refresh failed") from e


@app.get("/api/v1/search", dependencies=[Depends(_check_auth)])
async def search_items(
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=20, ge=1, le=100),
    source: str | None = Query(default=None, max_length=100),
) -> dict:
    """Search stored items by text query."""
    if not q or len(q.strip()) < 2:
        raise HTTPException(status_code=400, detail="Query must be at least 2 characters")
    storage = get_storage()
    items = await storage.search_items(q.strip(), limit=limit, source=source)
    return {"query": q, "total": len(items), "items": items}


@app.get("/api/v1/item/{item_id}", dependencies=[Depends(_check_auth)])
async def get_item(item_id: str) -> dict:
    """Get the full detail record for a single stored item.

    Powers the dashboard detail modal.  Returns 404 if the item does not
    exist.  Field names are snake_case and stable; only keys backed by real
    data are populated (the schema persists a flat projection of the
    processed item, so rich nested fields like entities/intent are included
    only when present in the stored payload).
    """
    storage = get_storage()
    record = await storage.get_item(item_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Item not found")

    original = record.get("original") or {}
    analysis = record.get("analysis") or {}

    # Prefer the persisted Analysis payload (summary_long lives there); fall
    # back to the original payload for legacy rows, then to summary_short.
    summary = (
        analysis.get("summary_long")
        or original.get("summary_long")
        or original.get("summary")
        or record.get("summary_short")
        or ""
    )

    detail: dict = {
        "id": record.get("id"),
        "title": record.get("title") or original.get("title") or "",
        "url": record.get("url") or original.get("url") or "",
        "source": record.get("source"),
        "processed_at": record.get("processed_at"),
        "urgency": record.get("urgency"),
        "topics": record.get("topics", []),
        "summary": summary,
        "filter_score": record.get("filter_score"),
        "credibility_score": record.get("credibility_score"),
        "info_type": record.get("info_type"),
        "sentiment": record.get("sentiment"),
        "priority": record.get("priority"),
        "action": record.get("action"),
        "opinion": record.get("opinion"),
        "connection": record.get("connection"),
        "cluster_id": record.get("cluster_id"),
        "relevance_score": record.get("relevance_score"),
    }

    # Optional richer fields — surfaced from the persisted Analysis payload
    # (fall back to the original payload for legacy rows).
    entities = analysis.get("entities") or original.get("entities")
    if isinstance(entities, list):
        detail["entities"] = entities
    intent = analysis.get("intent") or original.get("intent")
    if intent:
        detail["intent"] = intent
    reason = original.get("reason") or original.get("recommendation")
    if reason:
        detail["reason"] = reason

    # Cluster siblings (cheap single query). Exclude the item itself.
    cluster_id = record.get("cluster_id")
    if cluster_id:
        try:
            siblings = await storage.find_by_cluster(cluster_id)
            related = [s for s in siblings if s.get("id") != record.get("id")]
            if related:
                detail["related"] = related
        except Exception:
            logger.warning("Failed to load cluster siblings for %s", item_id)

    return detail


DEEP_ANALYSIS_TIMEOUT_SECONDS = 120


@app.post("/api/v1/item/{item_id}/analyze", dependencies=[Depends(_check_auth)])
async def deep_analyze_item(
    item_id: str,
    request: Request,
    fresh: bool = Query(default=False),
) -> dict:
    """Generate (or return cached) in-depth LLM analysis for a single item.

    One LLM call per item; the result is cached under
    ``deep_analysis:{item_id}`` so repeat views are free.  ``fresh=true``
    forces regeneration.
    """
    import asyncio
    import json

    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    storage = get_storage()
    record = await storage.get_item(item_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Item not found")

    cache_key = f"deep_analysis:{item_id}"
    if not fresh:
        cached_raw = await storage.memory_get(cache_key)
        if cached_raw:
            try:
                cached = json.loads(cached_raw)
                cached["cached"] = True
                return cached
            except (json.JSONDecodeError, TypeError):
                pass  # Corrupt cache — regenerate

    original = record.get("original") or {}
    pipeline = get_pipeline()
    try:
        analysis = await asyncio.wait_for(
            pipeline.deep_analyze(
                title=record.get("title") or original.get("title") or "",
                source=record.get("source") or "",
                url=record.get("url") or original.get("url") or "",
                content=original.get("content") or "",
                topics=record.get("topics") or [],
            ),
            timeout=DEEP_ANALYSIS_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as e:
        raise HTTPException(status_code=504, detail="Deep analysis timed out") from e
    except Exception as e:
        logger.exception("Deep analysis failed for %s", item_id)
        raise HTTPException(status_code=502, detail="Deep analysis failed") from e

    payload = {
        "item_id": item_id,
        "analysis": analysis,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
    }
    try:
        await storage.memory_set(cache_key, json.dumps(
            {k: v for k, v in payload.items() if k != "cached"},
            ensure_ascii=False,
        ))
    except Exception:
        logger.warning("Failed to cache deep analysis for %s", item_id)
    return payload


@app.post("/api/v1/feedback", dependencies=[Depends(_check_auth)])
async def submit_feedback(body: FeedbackRequest) -> dict:
    """Record user feedback (useful / not useful) on a stored item.

    Rejects unknown item_ids: feedback's primary key is item_id, so accepting
    arbitrary/forged ids would let the table grow without bound. Real ids are
    capped by the items retention limit.
    """
    item_id = body.item_id.strip()
    if not item_id:
        raise HTTPException(status_code=400, detail="item_id must be non-empty")
    storage = get_storage()
    if not await storage.item_exists(item_id):
        raise HTTPException(status_code=404, detail="Unknown item_id")
    await storage.mark_feedback(item_id, body.useful, body.comment)
    return {"status": "ok", "item_id": item_id}


@app.post("/api/v1/fetch", dependencies=[Depends(_check_auth)])
async def trigger_fetch(request: Request) -> dict:
    """Trigger a manual fetch + process cycle."""
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    scheduler = get_scheduler()
    if not scheduler.is_running:
        raise HTTPException(status_code=503, detail="Scheduler is not running")
    try:
        now = datetime.now(timezone.utc)
        manual_pricing_warning = None
        if scheduler.deepseek_may_be_used:
            if scheduler.is_deepseek_peak_pricing(now):
                manual_pricing_warning = "manual_run_during_deepseek_peak_pricing"
            elif (
                scheduler.deepseek_offpeak_policy_enabled
                and scheduler.next_automatic_run_allowed_at(now) > now
            ):
                manual_pricing_warning = (
                    "manual_run_may_cross_into_deepseek_peak_pricing"
                )
        response = await scheduler.run_once()
        return {
            "status": "completed",
            "total": response.stats.total,
            "filtered_in": response.stats.filtered_in,
            "processing_time_ms": response.stats.processing_time_ms,
            "pricing_warning": manual_pricing_warning,
        }
    except Exception as e:
        logger.exception("Manual fetch failed")
        raise HTTPException(status_code=500, detail="Fetch failed") from e


@app.post("/api/v1/fetch/async", dependencies=[Depends(_check_auth)])
async def trigger_fetch_async(request: Request) -> dict:
    """Submit a manual fetch + process cycle in the background.

    Returns immediately with a ``task_id``; poll
    ``GET /api/v1/fetch/status/{task_id}`` for progress.  Returns 409 when a
    cycle is already in progress.
    """
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    scheduler = get_scheduler()
    if not scheduler.is_running:
        raise HTTPException(status_code=503, detail="Scheduler is not running")

    now = datetime.now(timezone.utc)
    manual_pricing_warning = None
    if scheduler.deepseek_may_be_used:
        if scheduler.is_deepseek_peak_pricing(now):
            manual_pricing_warning = "manual_run_during_deepseek_peak_pricing"
        elif (
            scheduler.deepseek_offpeak_policy_enabled
            and scheduler.next_automatic_run_allowed_at(now) > now
        ):
            manual_pricing_warning = "manual_run_may_cross_into_deepseek_peak_pricing"

    task_id = scheduler.trigger_manual()
    if task_id is None:
        raise HTTPException(status_code=409, detail="A fetch cycle is already in progress")
    return {
        "task_id": task_id,
        "status": "running",
        "pricing_warning": manual_pricing_warning,
    }


@app.get("/api/v1/fetch/status/{task_id}", dependencies=[Depends(_check_auth)])
async def fetch_task_status(task_id: str) -> dict:
    """Poll the status of an async manual fetch task."""
    scheduler = get_scheduler()
    record = scheduler.manual_task_status(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown task_id")
    return record


@app.get("/api/v1/archives", dependencies=[Depends(_check_auth)])
async def list_archives() -> dict:
    """List available archive files."""
    storage = get_storage()
    cfg = Config.from_env()
    archives = await storage.list_archives(archive_dir=cfg.archive_dir)
    return {"archives": archives, "total": len(archives)}


@app.post("/api/v1/archive", dependencies=[Depends(_check_auth)])
async def trigger_archive(
    request: Request,
    retention_days: int = Query(default=30, ge=1, le=3650),
) -> dict:
    """Manually trigger archiving of old items."""
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    storage = get_storage()
    cfg = Config.from_env()
    try:
        stats = await storage.archive(
            retention_days=retention_days,
            archive_dir=cfg.archive_dir,
        )
        return {
            "status": "completed",
            "archived": stats["archived"],
            "file": stats["file"],
            "size_bytes": stats["size_bytes"],
        }
    except Exception as e:
        logger.exception("Archive failed")
        raise HTTPException(status_code=500, detail="Archive failed") from e


@app.get("/api/v1/profile", dependencies=[Depends(_check_auth)])
async def get_profile() -> dict:
    """Get the current user profile."""
    from .profile import load_profile
    profile = load_profile()
    if profile is None:
        return {"available": False, "message": "No profile configured"}
    return {"available": True, **profile.model_dump()}


@app.put("/api/v1/profile/interests", dependencies=[Depends(_check_auth)])
async def update_interests(body: dict) -> dict:
    """Update the interests list in the profile.

    body: {"interests": [Interest, ...]}

    Each interest supports:
      - topic (required, str)
      - weight (optional, 0.0-1.0, default 0.5)
      - preferred_types (optional, list[str])
      - depth (optional, "overview"|"balanced"|"deep")
      - time_decay (optional, "fast"|"normal"|"slow")
      - preferred_sources (optional, list[str])
      - note (optional, str)
    """
    import yaml
    from pathlib import Path

    from pydantic import ValidationError

    from .models import Interest
    from .profile import load_profile

    interests = body.get("interests")
    if not isinstance(interests, list):
        raise HTTPException(status_code=400, detail="interests must be a list")

    # Validate each interest via the Interest model. Surface field-specific
    # error messages so callers know which dimension was rejected.
    validated_interests: list[dict] = []
    for idx, item in enumerate(interests):
        if not isinstance(item, dict):
            raise HTTPException(
                status_code=400, detail="each interest must be an object"
            )
        # Quick pre-checks for friendlier error messages on the most common
        # mistakes (missing topic / out-of-range weight).
        if "topic" not in item or not isinstance(item["topic"], str):
            raise HTTPException(
                status_code=400, detail="each interest needs a topic string"
            )
        weight = item.get("weight", 0.5)
        if not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
            raise HTTPException(
                status_code=400, detail="weight must be between 0 and 1"
            )

        try:
            parsed = Interest.model_validate(item)
        except ValidationError as exc:
            # Find the first error and surface its field name.
            errors = exc.errors()
            field = ".".join(str(p) for p in errors[0]["loc"]) if errors else "unknown"
            msg = errors[0]["msg"] if errors else "invalid interest"
            raise HTTPException(
                status_code=400,
                detail=f"interest #{idx} field '{field}': {msg}",
            ) from exc
        validated_interests.append(parsed.model_dump())

    # Use the validated/normalized form when persisting so defaults are
    # filled in consistently for new dimensions.
    interests = validated_interests

    # Find profile file — prefer the env override, then project-level,
    # then user-level (mirrors profile.py search order).
    profile_path = os.environ.get("MESSAGEINFRA_PROFILE", "")
    candidate_paths: list[Path] = []
    if profile_path:
        candidate_paths.append(Path(profile_path))
    candidate_paths.extend([
        Path("profile.yaml"),
        Path.home() / ".messageinfra" / "profile.yaml",
    ])

    p: Path | None = None
    for candidate in candidate_paths:
        if candidate.exists():
            p = candidate
            break
    if p is None:
        raise HTTPException(
            status_code=404,
            detail=f"Profile not found at {candidate_paths[0]}",
        )

    # Read, update, write
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    raw["interests"] = interests
    p.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    # Force reload in pipeline by reloading the scheduler's profile
    new_profile = load_profile(p)
    scheduler = get_scheduler()
    if scheduler._pipeline is not None and new_profile is not None:
        scheduler._pipeline.profile = new_profile
    # Also refresh the server-level pipeline (used by /process endpoints)
    if _pipeline is not None and new_profile is not None:
        _pipeline.profile = new_profile

    return {"status": "updated", "interests_count": len(interests)}


@app.get("/api/v1/trends", dependencies=[Depends(_check_auth)])
async def get_trends(
    hours: int = Query(default=168, ge=1, le=8760),
    fresh: bool = False,
) -> dict:
    """Get trend analysis for the specified time window.

    Common queries (``hours=168``) are served from the precomputed cache
    populated by the scheduler.  Use ``fresh=true`` to force live
    computation.
    """
    storage = get_storage()
    trend = get_trend()

    # Try cache for the standard 168h window
    if not fresh and hours == 168:
        cached = await _load_cache(storage, "cache:trends:168h")
        if cached is not None:
            return cached

    try:
        report = await trend.analyze_trends(hours=hours)
        emerging = await trend.detect_emerging_topics(
            hours=min(hours, 48), baseline_hours=hours,
        )
        return {
            "period_hours": hours,
            "total_items": report.total_items,
            "top_topics": [t.model_dump() for t in report.top_topics],
            "emerging": [e.model_dump() for e in emerging],
            "high_urgency_count": report.high_urgency_count,
            "low_credibility_count": report.low_credibility_count,
            "source_breakdown": report.source_breakdown,
            "urgency_breakdown": report.urgency_breakdown,
        }
    except Exception:
        logger.exception("Trend analysis failed")
        raise HTTPException(status_code=500, detail="Trend analysis failed")
