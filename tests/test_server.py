"""Tests for messageinfra.server — FastAPI endpoints via httpx AsyncClient."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from messageinfra.models import (
    FilterOutput,
    ClassifyOutput,
    AnalyzeOutput,
    IntegrateOutput,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
)
from messageinfra.pipeline import Pipeline
from messageinfra.config import Config

from .conftest import (
    FakeRunResult,
    build_mock_runtime,
    make_filter_output,
    make_classify_output,
    make_analyze_output,
    make_integrate_output,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_pipeline() -> Pipeline:
    """Create a Pipeline with mock runtime that processes successfully."""
    runtime = build_mock_runtime(
        filter_output=make_filter_output(5, passed=True, score=0.8),
        classify_output=make_classify_output(5),
        analyze_output=make_analyze_output(5),
        integrate_output=make_integrate_output(5),
    )
    cfg = Config()
    p = Pipeline(cfg)
    p._runtime = runtime
    return p


@pytest.fixture(autouse=True)
def _reset_server_globals():
    """Reset the global state in server module between tests."""
    import messageinfra.server as srv
    srv._pipeline = None
    srv._task_manager = None
    yield
    srv._pipeline = None
    srv._task_manager = None


@pytest.fixture()
def mock_pipeline():
    """Inject a mock pipeline into the server module."""
    import messageinfra.server as srv
    p = _make_mock_pipeline()
    srv._pipeline = p
    return p


@pytest.fixture()
async def client():
    """Create an httpx AsyncClient for the FastAPI app."""
    from messageinfra.server import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    async def test_health_ok(self, client):
        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data


# ---------------------------------------------------------------------------
# Sync process endpoint
# ---------------------------------------------------------------------------


class TestProcessSyncEndpoint:
    async def test_process_empty_items(self, client, mock_pipeline):
        resp = await client.post("/api/v1/process", json={"items": []})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["stats"]["total"] == 0

    async def test_process_single_item(self, client, mock_pipeline):
        payload = {
            "items": [
                {"source": "test", "content": "Hello world", "title": "Test"}
            ]
        }
        resp = await client.post("/api/v1/process", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["stats"]["total"] == 1

    async def test_process_multiple_items(self, client, mock_pipeline):
        payload = {
            "items": [
                {"source": "test", "content": f"Item {i}"} for i in range(3)
            ]
        }
        resp = await client.post("/api/v1/process", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["stats"]["total"] == 3

    async def test_process_with_skip_flags(self, client, mock_pipeline):
        payload = {
            "items": [{"source": "test", "content": "Hello"}],
            "skip_analysis": True,
            "skip_integration": True,
        }
        resp = await client.post("/api/v1/process", json=payload)
        assert resp.status_code == 200

    async def test_process_invalid_threshold(self, client, mock_pipeline):
        payload = {
            "items": [{"source": "test", "content": "Hello"}],
            "filter_threshold": 5.0,
        }
        resp = await client.post("/api/v1/process", json=payload)
        assert resp.status_code == 422  # Pydantic validation error

    async def test_process_missing_required_fields(self, client, mock_pipeline):
        resp = await client.post("/api/v1/process", json={})
        assert resp.status_code == 422

    async def test_process_invalid_json_body(self, client, mock_pipeline):
        resp = await client.post(
            "/api/v1/process",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422

    async def test_process_pipeline_error_returns_500(self, client):
        """When the pipeline raises an unhandled error, the endpoint returns 500."""
        import messageinfra.server as srv

        p = Pipeline(Config())

        async def _failing_process(req):
            raise RuntimeError("catastrophic failure")

        p.process = _failing_process
        srv._pipeline = p

        payload = {"items": [{"source": "test", "content": "boom"}]}
        resp = await client.post("/api/v1/process", json=payload)
        assert resp.status_code == 500
        data = resp.json()
        assert data["detail"] == "Internal processing error"


# ---------------------------------------------------------------------------
# Async process endpoint
# ---------------------------------------------------------------------------


class TestProcessAsyncEndpoint:
    async def test_submit_async(self, client, mock_pipeline):
        payload = {
            "items": [{"source": "test", "content": "Async item"}]
        }
        resp = await client.post("/api/v1/process/async", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "task_id" in data
        assert data["status"] == "processing"

    async def test_submit_invalid_payload(self, client, mock_pipeline):
        resp = await client.post("/api/v1/process/async", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Task polling endpoint
# ---------------------------------------------------------------------------


class TestPollTaskEndpoint:
    async def test_poll_nonexistent_task(self, client, mock_pipeline):
        resp = await client.get("/api/v1/tasks/nonexistent123")
        assert resp.status_code == 404
        data = resp.json()
        assert "not found" in data["detail"].lower()

    async def test_poll_completed_task(self, client, mock_pipeline):
        # Submit a task
        payload = {"items": [{"source": "test", "content": "poll me"}]}
        submit_resp = await client.post("/api/v1/process/async", json=payload)
        task_id = submit_resp.json()["task_id"]

        # Wait for completion
        await asyncio.sleep(0.2)

        resp = await client.get(f"/api/v1/tasks/{task_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == task_id

    async def test_poll_consumed_result_returns_404(self, client, mock_pipeline):
        """After a completed task is polled, re-polling returns 404."""
        payload = {"items": [{"source": "test", "content": "consume me"}]}
        submit_resp = await client.post("/api/v1/process/async", json=payload)
        task_id = submit_resp.json()["task_id"]

        await asyncio.sleep(0.2)

        # First poll consumes
        first = await client.get(f"/api/v1/tasks/{task_id}")
        assert first.status_code == 200

        # Second poll: result gone
        second = await client.get(f"/api/v1/tasks/{task_id}")
        assert second.status_code == 404


# ---------------------------------------------------------------------------
# Nonexistent routes
# ---------------------------------------------------------------------------


class TestNotFoundRoutes:
    async def test_unknown_get_endpoint(self, client):
        resp = await client.get("/api/v1/nonexistent")
        assert resp.status_code in (404, 405)

    async def test_unknown_post_endpoint(self, client):
        resp = await client.post("/api/v1/nonexistent", json={})
        assert resp.status_code in (404, 405)

    async def test_root_path(self, client):
        resp = await client.get("/")
        assert resp.status_code == 404
