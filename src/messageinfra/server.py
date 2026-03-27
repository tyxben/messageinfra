"""FastAPI server for messageinfra."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from .config import Config
from .models import ProcessRequest, ProcessResponse
from .pipeline import AsyncTaskManager, Pipeline

logger = logging.getLogger(__name__)

app = FastAPI(
    title="messageinfra",
    description="Information filtering, analysis, and integration service",
    version="0.1.0",
)

_pipeline: Pipeline | None = None
_task_manager: AsyncTaskManager | None = None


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
