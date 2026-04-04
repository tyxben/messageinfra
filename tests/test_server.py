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
    srv._storage = None
    srv._trend = None
    yield
    srv._pipeline = None
    srv._task_manager = None
    srv._storage = None
    srv._trend = None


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


# ---------------------------------------------------------------------------
# Digest endpoint
# ---------------------------------------------------------------------------


class TestDigestEndpoint:
    async def test_digest_endpoint(self, client):
        """GET /api/v1/digest returns expected structure with mocked deps."""
        import messageinfra.server as srv
        from messageinfra.models import TopicTrend, EmergingTopic, TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_items = AsyncMock(return_value=[
            {
                "id": "abc123",
                "title": "Test Item",
                "source": "rss",
                "processed_at": "2099-01-01T00:00:00+00:00",
            }
        ])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=24,
            total_items=1,
            top_topics=[
                TopicTrend(
                    topic="AI",
                    count=5,
                    avg_urgency=0.7,
                    avg_credibility=0.9,
                    direction="rising",
                    sample_titles=["AI news"],
                ),
            ],
            high_urgency_count=2,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[
            EmergingTopic(
                topic="quantum",
                current_count=3,
                baseline_count=1,
                growth_rate=200.0,
            ),
        ])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24})
        assert resp.status_code == 200
        data = resp.json()

        assert data["hours"] == 24
        assert data["total_items"] == 1
        assert len(data["items"]) == 1
        assert data["items"][0]["title"] == "Test Item"
        assert "trends" in data
        assert len(data["trends"]["top_topics"]) == 1
        assert data["trends"]["top_topics"][0]["topic"] == "AI"
        assert len(data["trends"]["emerging"]) == 1
        assert data["trends"]["emerging"][0]["topic"] == "quantum"
        assert data["trends"]["high_urgency_count"] == 2

    async def test_digest_trend_failure_graceful(self, client):
        """When trend analysis raises, digest still returns items."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_items = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(side_effect=RuntimeError("boom"))
        mock_trend.detect_emerging_topics = AsyncMock(side_effect=RuntimeError("boom"))

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_items"] == 0
        assert data["trends"]["top_topics"] == []
        assert data["trends"]["emerging"] == []

    async def test_digest_default_hours(self, client):
        """GET /api/v1/digest without hours param uses default 24."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_items = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=24, total_items=0,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["hours"] == 24

    async def test_digest_invalid_hours_type(self, client):
        """GET /api/v1/digest?hours=abc returns 422 validation error."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        resp = await client.get("/api/v1/digest", params={"hours": "abc"})
        assert resp.status_code == 422

    async def test_digest_storage_failure(self, client):
        """When storage.recent_items raises, the error propagates (unhandled)."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_items = AsyncMock(
            side_effect=RuntimeError("database corrupted"),
        )

        mock_trend = AsyncMock()
        srv._storage = mock_storage
        srv._trend = mock_trend

        with pytest.raises(RuntimeError, match="database corrupted"):
            await client.get("/api/v1/digest")


# ---------------------------------------------------------------------------
# Process empty items (edge case)
# ---------------------------------------------------------------------------


class TestProcessEdgeCases:
    async def test_process_empty_items_no_pipeline(self, client, mock_pipeline):
        """POST /api/v1/process with empty items returns total=0 gracefully."""
        resp = await client.post("/api/v1/process", json={"items": []})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["stats"]["total"] == 0


# ---------------------------------------------------------------------------
# Trends endpoint
# ---------------------------------------------------------------------------


class TestTrendsEndpoint:
    async def test_trends_endpoint(self, client):
        """GET /api/v1/trends returns expected structure."""
        import messageinfra.server as srv
        from messageinfra.models import TopicTrend, EmergingTopic, TrendReport

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=168,
            total_items=42,
            top_topics=[
                TopicTrend(
                    topic="crypto",
                    count=10,
                    avg_urgency=0.5,
                    avg_credibility=0.8,
                    direction="stable",
                ),
            ],
            high_urgency_count=5,
            low_credibility_count=3,
            source_breakdown={"rss": 30, "twitter": 12},
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[
            EmergingTopic(
                topic="web5",
                current_count=8,
                baseline_count=2,
                growth_rate=300.0,
            ),
        ])

        # Also need storage mock since startup event calls get_storage().open()
        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends", params={"hours": 168})
        assert resp.status_code == 200
        data = resp.json()

        assert data["period_hours"] == 168
        assert data["total_items"] == 42
        assert len(data["top_topics"]) == 1
        assert data["top_topics"][0]["topic"] == "crypto"
        assert len(data["emerging"]) == 1
        assert data["emerging"][0]["topic"] == "web5"
        assert data["high_urgency_count"] == 5
        assert data["low_credibility_count"] == 3
        assert data["source_breakdown"] == {"rss": 30, "twitter": 12}

    async def test_trends_failure_returns_500(self, client):
        """When trend analysis raises, endpoint returns 500."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(side_effect=RuntimeError("fail"))
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends")
        assert resp.status_code == 500
        data = resp.json()
        assert data["detail"] == "Trend analysis failed"

    async def test_trends_default_hours(self, client):
        """GET /api/v1/trends without hours param uses default 168."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=168, total_items=0,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends")
        assert resp.status_code == 200
        data = resp.json()
        assert data["period_hours"] == 168

    async def test_trends_invalid_hours_type(self, client):
        """GET /api/v1/trends?hours=abc returns 422 validation error."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        resp = await client.get("/api/v1/trends", params={"hours": "abc"})
        assert resp.status_code == 422

    async def test_trends_partial_failure(self, client):
        """When detect_emerging_topics raises, endpoint returns 500."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=168, total_items=5,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(
            side_effect=RuntimeError("emerging detection failed"),
        )
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends")
        assert resp.status_code == 500
        data = resp.json()
        assert data["detail"] == "Trend analysis failed"
