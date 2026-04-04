"""FastAPI server for messageinfra."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import Config
from .models import ProcessRequest, ProcessResponse, TrendReport
from .pipeline import AsyncTaskManager, Pipeline
from .storage import Storage
from .trend import TrendAnalyzer

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Open storage on startup; close on shutdown."""
    await get_storage().open()
    yield
    await get_storage().close()


app = FastAPI(
    title="messageinfra",
    description="Information filtering, analysis, and integration service",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: Pipeline | None = None
_task_manager: AsyncTaskManager | None = None
_storage: Storage | None = None
_trend: TrendAnalyzer | None = None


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


@app.post("/api/v1/process", response_model=ProcessResponse)
async def process_sync(request: ProcessRequest) -> ProcessResponse:
    """Process items synchronously."""
    pipeline = get_pipeline()
    try:
        return await pipeline.process(request)
    except Exception as e:
        logger.exception("Processing failed")
        raise HTTPException(status_code=500, detail="Internal processing error") from e


@app.post("/api/v1/process/async")
async def process_async(request: ProcessRequest) -> dict:
    """Submit items for async processing, returns task ID."""
    tm = get_task_manager()
    task_id = tm.submit(request)
    return {"task_id": task_id, "status": "processing"}


@app.get("/api/v1/tasks/{task_id}")
async def poll_task(task_id: str) -> ProcessResponse | dict:
    """Poll for async task result."""
    tm = get_task_manager()
    result = tm.poll(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return result


@app.get("/api/v1/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}


@app.get("/api/v1/digest")
async def get_digest(hours: int = 24) -> dict:
    """Get a digest of recent processed items with trend analysis."""
    storage = get_storage()
    trend = get_trend()

    # Get recent items
    items = await storage.recent_items(limit=1000)

    # Filter by time window
    cutoff_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
    cutoff_str = cutoff_dt.isoformat()
    recent = [item for item in items if item.get("processed_at", "") >= cutoff_str]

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


@app.get("/api/v1/trends")
async def get_trends(hours: int = 168) -> dict:
    """Get trend analysis for the specified time window."""
    trend = get_trend()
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
        }
    except Exception:
        logger.exception("Trend analysis failed")
        raise HTTPException(status_code=500, detail="Trend analysis failed")
