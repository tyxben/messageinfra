"""Tests for messageinfra.server — FastAPI endpoints via httpx AsyncClient."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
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
    srv._scheduler = None
    # Reset rate limiter state so tests don't interfere with each other
    srv._rate_limiter._calls.clear()
    yield
    srv._pipeline = None
    srv._task_manager = None
    srv._storage = None
    srv._trend = None
    srv._scheduler = None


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
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.count_items = AsyncMock(return_value={"total": 42, "passed": 30, "filtered_out": 12})
        srv._storage = mock_storage

        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert data["storage"] == "connected"
        assert data["item_count"] == 42

    async def test_health_degraded_when_storage_unavailable(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.count_items = AsyncMock(side_effect=RuntimeError("db error"))
        srv._storage = mock_storage

        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["storage"] == "unavailable"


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

    async def test_process_rejects_malformed_content_length(self, client, mock_pipeline):
        resp = await client.post(
            "/api/v1/process",
            content=b"{}",
            headers={
                "Content-Type": "application/json",
                "Content-Length": "not-a-number",
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Invalid Content-Length"

    async def test_process_rejects_oversized_content_length(self, client, mock_pipeline):
        resp = await client.post(
            "/api/v1/process",
            content=b"{}",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(10 * 1024 * 1024 + 1),
            },
        )
        assert resp.status_code == 413
        assert resp.json()["detail"] == "Request body too large"

    async def test_process_rejects_chunked_body(self, client, mock_pipeline):
        resp = await client.post(
            "/api/v1/process",
            content=b"{}",
            headers={
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
            },
        )
        assert resp.status_code == 411
        assert resp.json()["detail"] == "Chunked request bodies are not supported"

    async def test_process_threads_feedback_examples(self, client):
        """The sync process endpoint loads recent feedback and forwards it."""
        import messageinfra.server as srv

        feedback = [{"useful": True, "title": "T", "comment": ""}]

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_feedback = AsyncMock(return_value=feedback)
        srv._storage = mock_storage

        captured: dict = {}
        p = Pipeline(Config())

        async def _capture_process(req, feedback_examples=None):
            captured["feedback_examples"] = feedback_examples
            return ProcessResponse(status="completed", results=[], stats=ProcessStats(total=0))

        p.process = _capture_process
        srv._pipeline = p

        resp = await client.post(
            "/api/v1/process",
            json={"items": [{"source": "test", "content": "hi"}]},
        )
        assert resp.status_code == 200
        mock_storage.recent_feedback.assert_awaited_once_with(limit=12)
        assert captured["feedback_examples"] == feedback

    async def test_process_feedback_load_failure_is_non_fatal(self, client):
        """If recent_feedback raises, processing proceeds with empty feedback."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.recent_feedback = AsyncMock(side_effect=RuntimeError("db down"))
        srv._storage = mock_storage

        captured: dict = {}
        p = Pipeline(Config())

        async def _capture_process(req, feedback_examples=None):
            captured["feedback_examples"] = feedback_examples
            return ProcessResponse(status="completed", results=[], stats=ProcessStats(total=0))

        p.process = _capture_process
        srv._pipeline = p

        resp = await client.post(
            "/api/v1/process",
            json={"items": [{"source": "test", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert captured["feedback_examples"] == []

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
# Search endpoint
# ---------------------------------------------------------------------------


class TestSearchEndpoint:
    async def test_search_requires_query(self, client):
        response = await client.get("/api/v1/search")
        assert response.status_code == 400

    async def test_search_short_query(self, client):
        response = await client.get("/api/v1/search?q=a")
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Fetch endpoint
# ---------------------------------------------------------------------------


class TestFetchEndpoint:
    async def test_fetch_scheduler_not_running(self, client):
        """POST /api/v1/fetch returns 503 when scheduler is not running."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = False
        srv._scheduler = mock_scheduler

        resp = await client.post("/api/v1/fetch")
        assert resp.status_code == 503
        data = resp.json()
        assert "not running" in data["detail"].lower()

    async def test_fetch_success(self, client):
        """POST /api/v1/fetch returns completed response when scheduler runs."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_response = MagicMock()
        mock_response.stats.total = 5
        mock_response.stats.filtered_in = 3
        mock_response.stats.processing_time_ms = 120

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.run_once = AsyncMock(return_value=mock_response)
        mock_scheduler._config = Config()
        mock_scheduler.deepseek_may_be_used = True
        mock_scheduler.deepseek_offpeak_policy_enabled = False
        mock_scheduler.is_deepseek_peak_pricing = MagicMock(return_value=False)
        srv._scheduler = mock_scheduler

        resp = await client.post("/api/v1/fetch")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["total"] == 5
        assert data["filtered_in"] == 3
        assert data["processing_time_ms"] == 120
        assert data["pricing_warning"] is None

    async def test_fetch_warns_during_deepseek_peak_pricing(self, client):
        """Manual fetch remains available but reports potential peak pricing."""
        import messageinfra.server as srv

        mock_response = MagicMock()
        mock_response.stats.total = 2
        mock_response.stats.filtered_in = 1
        mock_response.stats.processing_time_ms = 50

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.run_once = AsyncMock(return_value=mock_response)
        mock_scheduler._config = Config()
        mock_scheduler.deepseek_may_be_used = True
        mock_scheduler.is_deepseek_peak_pricing = MagicMock(return_value=True)
        srv._scheduler = mock_scheduler

        resp = await client.post("/api/v1/fetch")

        assert resp.status_code == 200
        assert resp.json()["pricing_warning"] == (
            "manual_run_during_deepseek_peak_pricing"
        )
        mock_scheduler.run_once.assert_awaited_once()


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
        resp = await client.get("/", follow_redirects=False)
        assert resp.status_code == 307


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
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=[
            {
                "id": "abc123",
                "title": "Test Item",
                "source": "rss",
                "filter_score": 0.9,
                "urgency": "high",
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
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=[])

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
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=[])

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

    async def test_digest_sort_time(self, client):
        """GET /api/v1/digest?sort=time passes sort_by='time' to storage."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.items_in_window = AsyncMock(return_value=[])
        mock_storage.memory_get = AsyncMock(return_value=None)

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=24, total_items=0,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24, "sort": "time"})
        assert resp.status_code == 200
        # sort=time bypasses cache and queries storage with sort_by="time"
        mock_storage.items_in_window.assert_awaited_once_with(
            24, sort_by="time", limit=100,
        )

    async def test_digest_sort_relevance_default(self, client):
        """GET /api/v1/digest without sort param defaults to relevance sorting."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.items_in_window = AsyncMock(return_value=[])
        # No cache present → falls through to live computation
        mock_storage.memory_get = AsyncMock(return_value=None)

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=24, total_items=0,
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest")
        assert resp.status_code == 200
        mock_storage.items_in_window.assert_awaited_once_with(
            24, sort_by="relevance", limit=100,
        )

    async def test_digest_invalid_hours_type(self, client):
        """GET /api/v1/digest?hours=abc returns 422 validation error."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        resp = await client.get("/api/v1/digest", params={"hours": "abc"})
        assert resp.status_code == 422

    async def test_digest_rejects_out_of_range_hours(self, client):
        resp = await client.get("/api/v1/digest", params={"hours": 0})
        assert resp.status_code == 422

    async def test_digest_storage_failure(self, client):
        """When storage.items_in_window raises, the error propagates (unhandled)."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(
            side_effect=RuntimeError("database corrupted"),
        )

        mock_trend = AsyncMock()
        srv._storage = mock_storage
        srv._trend = mock_trend

        with pytest.raises(RuntimeError, match="database corrupted"):
            await client.get("/api/v1/digest")


# ---------------------------------------------------------------------------
# Cache-backed digest + trends endpoints
# ---------------------------------------------------------------------------


class TestDigestCache:
    """Tests for the cache layer that speeds up /api/v1/digest."""

    @staticmethod
    def _fresh_cache_payload(hours: int = 24, age_seconds: int = 60) -> str:
        """Build a JSON cache blob with ``cached_at`` set to *now - age_seconds*."""
        import json
        from datetime import datetime, timedelta, timezone

        cached_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
        payload = {
            "hours": hours,
            "total_items": 3,
            "items": [
                {"id": f"item-{i}", "title": f"Cached {i}", "source": "rss"}
                for i in range(3)
            ],
            "trends": {
                "top_topics": [{"topic": "AI", "count": 5}],
                "emerging": [],
                "high_urgency_count": 1,
            },
            "cached_at": cached_at.isoformat(),
        }
        return json.dumps(payload, ensure_ascii=False)

    async def test_digest_returns_cached_when_fresh(self, client):
        """A fresh cache entry skips items_in_window and trend computation."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_cache_payload(hours=24, age_seconds=30),
        )
        mock_storage.items_in_window = AsyncMock()  # should NOT be called

        mock_trend = AsyncMock()
        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24})
        assert resp.status_code == 200
        data = resp.json()
        assert data["cache_hit"] is True
        assert data["cache_age_seconds"] >= 0
        assert data["total_items"] == 3
        assert len(data["items"]) == 3
        # The live path was never invoked
        mock_storage.items_in_window.assert_not_awaited()
        mock_trend.analyze_trends.assert_not_awaited()

    async def test_digest_fresh_param_bypasses_cache(self, client):
        """fresh=true forces live recomputation even when cache exists."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_cache_payload(hours=24, age_seconds=30),
        )
        mock_storage.items_in_window = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=24, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24, "fresh": "true"})
        assert resp.status_code == 200
        data = resp.json()
        assert "cache_hit" not in data  # live path
        mock_storage.items_in_window.assert_awaited_once()
        mock_trend.analyze_trends.assert_awaited_once()

    async def test_digest_stale_cache_falls_through(self, client):
        """Cache older than TTL is ignored and live path runs."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        # Use a value safely beyond the configured TTL
        stale_age = srv._CACHE_TTL_SECONDS + 3600
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_cache_payload(hours=24, age_seconds=stale_age),
        )
        mock_storage.items_in_window = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=24, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24})
        assert resp.status_code == 200
        data = resp.json()
        assert "cache_hit" not in data
        mock_storage.items_in_window.assert_awaited_once()

    async def test_digest_missing_cache_falls_through(self, client):
        """When memory_get returns None, live computation runs."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=24, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24})
        assert resp.status_code == 200
        mock_storage.items_in_window.assert_awaited_once()

    async def test_digest_corrupt_cache_falls_through(self, client):
        """Malformed JSON in the cache slot is ignored, live path runs."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value="not-json{{{")
        mock_storage.items_in_window = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=24, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 24})
        assert resp.status_code == 200
        mock_storage.items_in_window.assert_awaited_once()

    async def test_digest_uncommon_hours_skips_cache(self, client):
        """hours=72 is not a cached window — cache is not consulted."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_cache_payload(hours=24, age_seconds=30),
        )
        mock_storage.items_in_window = AsyncMock(return_value=[])

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=72, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/digest", params={"hours": 72})
        assert resp.status_code == 200
        # memory_get must not even be called for uncommon windows
        mock_storage.memory_get.assert_not_awaited()
        mock_storage.items_in_window.assert_awaited_once()

    async def test_digest_cache_honours_limit(self, client):
        """limit query param truncates the cached items list."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_cache_payload(hours=24, age_seconds=10),
        )

        srv._storage = mock_storage

        resp = await client.get("/api/v1/digest", params={"hours": 24, "limit": 1})
        assert resp.status_code == 200
        data = resp.json()
        assert data["cache_hit"] is True
        assert len(data["items"]) == 1


class TestTrendsCache:
    """Tests for the cache layer behind /api/v1/trends."""

    @staticmethod
    def _fresh_trends_cache(age_seconds: int = 60) -> str:
        import json
        from datetime import datetime, timedelta, timezone

        cached_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
        payload = {
            "hours": 168,
            "period_hours": 168,
            "total_items": 42,
            "top_topics": [{"topic": "crypto", "count": 10}],
            "source_breakdown": {"rss": 30},
            "urgency_breakdown": {},
            "high_urgency_count": 5,
            "low_credibility_count": 3,
            "emerging": [{"topic": "web5", "current_count": 8}],
            "cached_at": cached_at.isoformat(),
        }
        return json.dumps(payload, ensure_ascii=False)

    async def test_trends_returns_cached(self, client):
        """Fresh trends cache short-circuits the trend engine."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_trends_cache(age_seconds=30),
        )

        mock_trend = AsyncMock()
        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends", params={"hours": 168})
        assert resp.status_code == 200
        data = resp.json()
        assert data["cache_hit"] is True
        assert data["total_items"] == 42
        mock_trend.analyze_trends.assert_not_awaited()

    async def test_trends_fresh_param_bypasses_cache(self, client):
        """fresh=true skips the cache for /trends as well."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value=self._fresh_trends_cache(age_seconds=30),
        )

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=168, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends", params={"hours": 168, "fresh": "true"})
        assert resp.status_code == 200
        data = resp.json()
        assert "cache_hit" not in data
        mock_trend.analyze_trends.assert_awaited_once()

    async def test_trends_uncommon_hours_skips_cache(self, client):
        """Non-168h windows always go live."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=self._fresh_trends_cache())

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(
            return_value=TrendReport(period_hours=24, total_items=0),
        )
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])

        srv._storage = mock_storage
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends", params={"hours": 24})
        assert resp.status_code == 200
        mock_storage.memory_get.assert_not_awaited()
        mock_trend.analyze_trends.assert_awaited_once()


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

    async def test_trends_includes_urgency_breakdown(self, client):
        """The live /trends response surfaces report.urgency_breakdown."""
        import messageinfra.server as srv
        from messageinfra.models import TrendReport

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        # Use a non-cached window so the live path runs.
        mock_storage.memory_get = AsyncMock(return_value=None)
        srv._storage = mock_storage

        mock_trend = AsyncMock()
        mock_trend.analyze_trends = AsyncMock(return_value=TrendReport(
            period_hours=24,
            total_items=9,
            urgency_breakdown={"high": 4, "medium": 3, "low": 2},
        ))
        mock_trend.detect_emerging_topics = AsyncMock(return_value=[])
        srv._trend = mock_trend

        resp = await client.get("/api/v1/trends", params={"hours": 24})
        assert resp.status_code == 200
        data = resp.json()
        assert data["urgency_breakdown"] == {"high": 4, "medium": 3, "low": 2}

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

    async def test_trends_rejects_out_of_range_hours(self, client):
        resp = await client.get("/api/v1/trends", params={"hours": 0})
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


# ---------------------------------------------------------------------------
# Dashboard routes
# ---------------------------------------------------------------------------


class TestDashboardRoutes:
    async def test_root_redirects_to_dashboard(self, client):
        """GET / returns 307 redirect to /dashboard."""
        resp = await client.get("/", follow_redirects=False)
        assert resp.status_code == 307
        assert resp.headers["location"] == "/dashboard"

    async def test_dashboard_returns_html(self, client, tmp_path, monkeypatch):
        """GET /dashboard returns 200 with HTML when index.html exists."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        # Serve from an isolated static dir so the test never overwrites repo assets.
        static_dir = tmp_path / "static"
        monkeypatch.setattr(srv, "_STATIC_DIR", static_dir)
        static_dir.mkdir(parents=True, exist_ok=True)
        html_file = static_dir / "index.html"
        html_file.write_text("<html><body>Dashboard</body></html>")

        resp = await client.get("/dashboard")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Dashboard" in resp.text

    async def test_dashboard_missing_returns_404(self, client, tmp_path, monkeypatch):
        """GET /dashboard returns 404 when index.html does not exist."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        static_dir = tmp_path / "missing-static"
        monkeypatch.setattr(srv, "_STATIC_DIR", static_dir)

        resp = await client.get("/dashboard")
        assert resp.status_code == 404
        data = resp.json()
        assert data["detail"] == "Dashboard not found"


# ---------------------------------------------------------------------------
# Scheduler status endpoint
# ---------------------------------------------------------------------------


class TestBriefingEndpoint:
    async def test_briefing_endpoint_empty(self, client):
        """GET /api/v1/briefing returns available=False when no briefing stored."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/briefing")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert "暂无简报" in data["message"]


class TestDailyDigestEndpoint:
    async def test_daily_digest_returns_stored(self, client):
        """GET /api/v1/daily-digest returns the stored payload when available."""
        import json
        import messageinfra.server as srv
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        payload = {
            "date": today,
            "generated_at": "2026-05-28T09:00:00+00:00",
            "items_count": 42,
            "executive_summary": "今天的重点",
            "must_read": [],
            "topic_insights": [],
            "key_trends": [],
            "action_items": [],
            "skip_summary": "",
            "is_daily": True,
        }

        async def fake_get(key):
            if key == f"daily_digest_{today}":
                return json.dumps(payload)
            return None

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(side_effect=fake_get)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/daily-digest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["date"] == today
        assert data["items_count"] == 42
        assert data["executive_summary"] == "今天的重点"

    async def test_daily_digest_returns_unavailable_when_missing(self, client):
        """GET /api/v1/daily-digest returns available=False when not yet generated."""
        import messageinfra.server as srv
        from datetime import datetime

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/daily-digest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["date"] == datetime.now().strftime("%Y-%m-%d")
        assert "今日简报" in data["message"]

    async def test_daily_digest_specific_date(self, client):
        """GET /api/v1/daily-digest?date=YYYY-MM-DD looks up that date's key."""
        import json
        import messageinfra.server as srv

        target_date = "2026-05-20"
        payload = {
            "date": target_date,
            "items_count": 3,
            "executive_summary": "older summary",
        }

        async def fake_get(key):
            if key == f"daily_digest_{target_date}":
                return json.dumps(payload)
            return None

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(side_effect=fake_get)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/daily-digest", params={"date": target_date})
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["date"] == target_date
        assert data["items_count"] == 3

    async def test_daily_digest_corrupt_payload(self, client):
        """Corrupt JSON in memory returns available=False with a friendly message."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value="not-json{{{")
        srv._storage = mock_storage

        resp = await client.get("/api/v1/daily-digest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert "异常" in data["message"]


class TestDailyDigestRefreshEndpoint:
    async def test_refresh_returns_new_payload(self, client):
        """POST /api/v1/daily-digest/refresh regenerates, persists, returns payload."""
        import messageinfra.server as srv
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        payload = {
            "date": today,
            "generated_at": "2026-05-28T09:00:00+00:00",
            "items_count": 5,
            "executive_summary": "重新生成的早报",
            "must_read": [],
            "is_daily": True,
        }

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.generate_daily_summary_singleflight = AsyncMock(return_value=dict(payload))
        srv._scheduler = mock_scheduler

        mock_storage = AsyncMock()
        srv._storage = mock_storage

        resp = await client.post("/api/v1/daily-digest/refresh")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["executive_summary"] == "重新生成的早报"
        assert data["items_count"] == 5

        mock_scheduler.generate_daily_summary_singleflight.assert_awaited_once()
        mock_storage.memory_set.assert_awaited_once()
        key, value = mock_storage.memory_set.await_args.args
        assert key == f"daily_digest_{today}"
        import json
        assert json.loads(value)["executive_summary"] == "重新生成的早报"

    async def test_refresh_503_when_scheduler_not_running(self, client):
        """Scheduler not running -> 503, mirroring /api/v1/fetch."""
        import messageinfra.server as srv

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = False
        srv._scheduler = mock_scheduler

        resp = await client.post("/api/v1/daily-digest/refresh")
        assert resp.status_code == 503
        mock_scheduler.generate_daily_summary_singleflight.assert_not_called()

    async def test_refresh_auth_respected(self, client, monkeypatch):
        """When a server key is configured, refresh requires the bearer token."""
        import messageinfra.server as srv

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.generate_daily_summary_singleflight = AsyncMock(return_value={})
        srv._scheduler = mock_scheduler
        srv._storage = AsyncMock()

        monkeypatch.setenv("MESSAGEINFRA_SERVER_KEY", "secret-key")

        unauth = await client.post("/api/v1/daily-digest/refresh")
        assert unauth.status_code == 401
        mock_scheduler.generate_daily_summary_singleflight.assert_not_called()

        authed = await client.post(
            "/api/v1/daily-digest/refresh",
            headers={"Authorization": "Bearer secret-key"},
        )
        assert authed.status_code == 200
        mock_scheduler.generate_daily_summary_singleflight.assert_awaited_once()

    async def test_refresh_singleflight_concurrent_requests(self, client):
        """Two concurrent refreshes: one generates (200), the other gets 202.

        Emulates the scheduler's single-flight lock: the first call blocks
        until released, the second observes the held lock and returns None,
        which the endpoint maps to HTTP 202 + a "generating" payload — so a
        second paid LLM call is never triggered.
        """
        import messageinfra.server as srv

        payload = {
            "date": "2026-05-29",
            "generated_at": "2026-05-29T01:00:00+00:00",
            "items_count": 5,
            "executive_summary": "并发生成的早报",
            "must_read": [],
            "is_daily": True,
        }
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fake_singleflight():
            if entered.is_set():
                return None  # lock already held -> generation in progress
            entered.set()
            await release.wait()
            return dict(payload)

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.generate_daily_summary_singleflight = AsyncMock(
            side_effect=fake_singleflight
        )
        srv._scheduler = mock_scheduler
        srv._storage = AsyncMock()

        task1 = asyncio.create_task(client.post("/api/v1/daily-digest/refresh"))
        await entered.wait()
        task2 = asyncio.create_task(client.post("/api/v1/daily-digest/refresh"))
        await asyncio.sleep(0)
        release.set()
        resp1, resp2 = await asyncio.gather(task1, task2)

        assert sorted([resp1.status_code, resp2.status_code]) == [200, 202]
        resp202 = resp1 if resp1.status_code == 202 else resp2
        body = resp202.json()
        assert body["available"] is False
        assert body["status"] == "generating"
        # Only one generation was actually performed.
        assert mock_scheduler.generate_daily_summary_singleflight.await_count == 2
        srv._storage.memory_set.assert_awaited_once()

    async def test_refresh_202_payload_when_already_generating(self, client):
        """Single-flight returning None maps to 202, not a 500 error."""
        import messageinfra.server as srv

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.generate_daily_summary_singleflight = AsyncMock(return_value=None)
        srv._scheduler = mock_scheduler
        srv._storage = AsyncMock()

        resp = await client.post("/api/v1/daily-digest/refresh")
        assert resp.status_code == 202
        body = resp.json()
        assert body["available"] is False
        assert body["status"] == "generating"
        srv._storage.memory_set.assert_not_called()

    async def test_daily_digest_endpoints_use_beijing_date_key(self, client, monkeypatch):
        """GET and refresh resolve the same Beijing-time digest key.

        Freezes the date helper to the case that broke before: host-local
        (UTC) date and Beijing date differ, so the read/write key must come
        from the shared Beijing-time helper on both endpoints.
        """
        import messageinfra.server as srv

        monkeypatch.setattr(srv, "daily_digest_date", lambda *a, **k: "2026-05-29")

        mock_storage = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/daily-digest")
        assert resp.status_code == 200
        assert resp.json()["date"] == "2026-05-29"
        mock_storage.memory_get.assert_awaited_with("daily_digest_2026-05-29")

        payload = {"date": "2026-05-29", "items_count": 1, "is_daily": True}
        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.generate_daily_summary_singleflight = AsyncMock(
            return_value=dict(payload)
        )
        srv._scheduler = mock_scheduler

        resp = await client.post("/api/v1/daily-digest/refresh")
        assert resp.status_code == 200
        key, _value = mock_storage.memory_set.await_args.args
        assert key == "daily_digest_2026-05-29"


def test_daily_digest_date_uses_beijing_timezone():
    """The digest date key follows Beijing time, not host-local (UTC) time."""
    import messageinfra.server as srv

    # 2026-05-28 16:30 UTC == 2026-05-29 00:30 Beijing -> next day's key
    assert srv.daily_digest_date(datetime(2026, 5, 28, 16, 30, tzinfo=timezone.utc)) == "2026-05-29"
    # 2026-05-28 15:30 UTC == 2026-05-28 23:30 Beijing -> same day's key
    assert srv.daily_digest_date(datetime(2026, 5, 28, 15, 30, tzinfo=timezone.utc)) == "2026-05-28"


class TestStaticHtmlUrlSanitization:
    """Served pages must route every dynamic href through sanitizeUrl."""

    async def test_dashboard_html_sanitizes_dynamic_hrefs(self, client):
        import re

        resp = await client.get("/dashboard")
        assert resp.status_code == 200
        html = resp.text
        assert "function sanitizeUrl" in html
        # No raw item field should be interpolated straight into an href;
        # only http(s)-allowlisted output of sanitizeUrl may be.
        assert not re.search(r"href=\"'\+\s*esc\(\s*\w+\.url", html)
        assert 'href="javascript:' not in html

    async def test_web3_html_sanitizes_dynamic_hrefs(self, client):
        import re

        resp = await client.get("/web3")
        assert resp.status_code == 200
        html = resp.text
        assert "function sanitizeUrl" in html
        assert not re.search(r"href=\"'\+\s*esc\(\s*\w+\.url", html)
        assert 'href="javascript:' not in html

    async def test_dashboard_mirrors_are_in_sync(self):
        """dashboard/ mirrors must stay byte-identical to src static files."""
        import filecmp

        root = Path(__file__).resolve().parent.parent
        assert filecmp.cmp(
            root / "src/messageinfra/static/index.html",
            root / "dashboard/index.html",
            shallow=False,
        )
        assert filecmp.cmp(
            root / "src/messageinfra/static/web3.html",
            root / "dashboard/web3.html",
            shallow=False,
        )


class TestSearchEndpoint:
    async def test_search_passes_bounded_limit(self, client):
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.search_items = AsyncMock(return_value=[])
        srv._storage = mock_storage

        resp = await client.get("/api/v1/search", params={"q": "ai", "limit": 50})
        assert resp.status_code == 200
        mock_storage.search_items.assert_awaited_once_with(
            "ai", limit=50, source=None
        )

    async def test_search_rejects_negative_limit(self, client):
        resp = await client.get("/api/v1/search", params={"q": "ai", "limit": -1})
        assert resp.status_code == 422

    async def test_search_rejects_unbounded_limit(self, client):
        resp = await client.get("/api/v1/search", params={"q": "ai", "limit": 1000})
        assert resp.status_code == 422


class TestArchiveEndpoint:
    async def test_archive_rejects_invalid_retention_days(self, client):
        resp = await client.post("/api/v1/archive", params={"retention_days": -1})
        assert resp.status_code == 422

    async def test_archive_is_rate_limited(self, client):
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.archive = AsyncMock(
            return_value={"archived": 0, "file": None, "size_bytes": 0}
        )
        srv._storage = mock_storage

        for _ in range(10):
            resp = await client.post("/api/v1/archive")
            assert resp.status_code == 200

        resp = await client.post("/api/v1/archive")
        assert resp.status_code == 429
        assert resp.json()["detail"] == "Rate limit exceeded"


class TestFeedbackEndpoint:
    """Tests for POST /api/v1/feedback."""

    async def test_feedback_success_calls_mark_feedback(self, client):
        """A valid feedback body calls storage.mark_feedback and returns ok."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.mark_feedback = AsyncMock()
        srv._storage = mock_storage

        resp = await client.post(
            "/api/v1/feedback",
            json={"item_id": "item-123", "useful": True, "comment": "great"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["item_id"] == "item-123"
        mock_storage.mark_feedback.assert_awaited_once_with("item-123", True, "great")

    async def test_feedback_comment_optional(self, client):
        """comment defaults to empty string when omitted."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.mark_feedback = AsyncMock()
        srv._storage = mock_storage

        resp = await client.post(
            "/api/v1/feedback",
            json={"item_id": "item-9", "useful": False},
        )
        assert resp.status_code == 200
        mock_storage.mark_feedback.assert_awaited_once_with("item-9", False, "")

    async def test_feedback_persists_and_round_trips(self, client, tmp_path):
        """Feedback written via the endpoint is visible through recent_feedback."""
        import messageinfra.server as srv
        from messageinfra.storage import Storage

        store = Storage(str(tmp_path / "fb.db"))
        await store.open()
        srv._storage = store
        try:
            # Seed the referenced item so the existence check passes.
            await store.db.execute(
                "INSERT INTO items (id, source, content_hash, original_json, "
                "filter_passed, processed_at) VALUES (?,?,?,?,?,?)",
                ("abc", "test", "h1", "{}", 1, "2026-01-01T00:00:00+00:00"),
            )
            await store.db.commit()
            resp = await client.post(
                "/api/v1/feedback",
                json={"item_id": "abc", "useful": True, "comment": "useful note"},
            )
            assert resp.status_code == 200

            fb = await store.recent_feedback(limit=12)
            assert len(fb) == 1
            assert fb[0]["item_id"] == "abc"
            assert fb[0]["useful"] is True
            assert fb[0]["comment"] == "useful note"
        finally:
            await store.close()

    async def test_feedback_empty_item_id_returns_400(self, client):
        """An empty (whitespace-only) item_id is rejected with 400."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.mark_feedback = AsyncMock()
        srv._storage = mock_storage

        resp = await client.post(
            "/api/v1/feedback",
            json={"item_id": "   ", "useful": True},
        )
        assert resp.status_code == 400
        assert "item_id" in resp.json()["detail"]
        mock_storage.mark_feedback.assert_not_awaited()

    async def test_feedback_missing_fields_returns_422(self, client):
        """Missing required fields are rejected by Pydantic validation."""
        resp = await client.post("/api/v1/feedback", json={"useful": True})
        assert resp.status_code == 422

    async def test_feedback_auth_respected(self, client, monkeypatch):
        """When a server key is configured, feedback requires the bearer token."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.mark_feedback = AsyncMock()
        srv._storage = mock_storage

        monkeypatch.setenv("MESSAGEINFRA_SERVER_KEY", "secret-key")

        # No / wrong auth header -> 401
        unauth = await client.post(
            "/api/v1/feedback",
            json={"item_id": "x", "useful": True},
        )
        assert unauth.status_code == 401
        mock_storage.mark_feedback.assert_not_awaited()

        # Correct bearer token -> 200
        authed = await client.post(
            "/api/v1/feedback",
            json={"item_id": "x", "useful": True},
            headers={"Authorization": "Bearer secret-key"},
        )
        assert authed.status_code == 200
        mock_storage.mark_feedback.assert_awaited_once()


class TestSourcesEndpoint:
    """Tests for GET /api/v1/sources (per-source health)."""

    async def test_sources_returns_persisted_health(self, client):
        """The endpoint returns the source_health blob written by the scheduler."""
        import json
        import messageinfra.server as srv

        health = [
            {"source": "OpenAI Blog", "ok": True, "count": 5, "error": "",
             "fetched_at": "2026-05-29T08:00:00+00:00"},
            {"source": "Bad Feed", "ok": False, "count": 0, "error": "timeout",
             "fetched_at": "2026-05-29T08:01:00+00:00"},
        ]

        async def fake_get(key):
            if key == "source_health":
                return json.dumps(health)
            return None

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(side_effect=fake_get)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["sources"]) == 2
        by_name = {s["source"]: s for s in data["sources"]}
        assert by_name["OpenAI Blog"]["ok"] is True
        assert by_name["OpenAI Blog"]["count"] == 5
        assert by_name["Bad Feed"]["ok"] is False
        assert by_name["Bad Feed"]["error"] == "timeout"
        # generated_at is the most recent fetched_at across sources.
        assert data["generated_at"] == "2026-05-29T08:01:00+00:00"

    async def test_sources_empty_when_none_stored(self, client):
        """No source_health key -> empty list and null generated_at."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sources"] == []
        assert data["generated_at"] is None

    async def test_sources_malformed_json_returns_empty(self, client):
        """Corrupt JSON in the source_health slot degrades to an empty list."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value="not-json{{{")
        srv._storage = mock_storage

        resp = await client.get("/api/v1/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sources"] == []
        assert data["generated_at"] is None

    async def test_sources_non_list_payload_returns_empty(self, client):
        """A JSON object (not a list) is treated as no data."""
        import json
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=json.dumps({"oops": 1}))
        srv._storage = mock_storage

        resp = await client.get("/api/v1/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sources"] == []
        assert data["generated_at"] is None


class TestItemDetailEndpoint:
    """Tests for GET /api/v1/item/{item_id}."""

    async def test_item_detail_returns_404_when_missing(self, client):
        """A missing item id yields 404."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.get_item = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/item/does-not-exist")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Item not found"

    async def test_item_detail_returns_expected_keys(self, client, tmp_path):
        """A found item returns 200 with the agreed snake_case contract.

        Goes through the real ingestion path (``Storage.save_batch``) so the
        test exercises what the pipeline actually persists — the previous
        version hand-constructed a record with ``summary_long``/``entities``/
        ``intent`` inside ``original``, which a real ``Storage`` never
        produces (those fields live in the Analysis payload, not the
        InfoItem), masking the data-loss bug.
        """
        import messageinfra.server as srv
        from messageinfra.models import (
            Analysis,
            Classification,
            Credibility,
            Entity,
            InfoType,
            IntegrationResult,
            PersonalizationResult,
            Sentiment,
            Urgency,
        )
        from messageinfra.storage import Storage

        from .conftest import make_processed_item

        store = Storage(str(tmp_path / "detail.db"))
        await store.open()
        srv._storage = store
        try:
            item = make_processed_item(content="full body text", score=0.91)
            item.id = "item-1"
            item.original.title = "Detail Title"
            item.original.url = "https://example.com/a"
            item.original.source = "机器之心"
            item.processed_at = datetime(2026, 6, 1, tzinfo=timezone.utc)
            item.classification = Classification(
                topics=["ai", "china"], urgency=Urgency.HIGH,
                info_type=InfoType.NEWS,
            )
            item.analysis = Analysis(
                entities=[Entity(text="Acme", entity_type="org")],
                sentiment=Sentiment.POSITIVE,
                intent="inform",
                summary_short="short summary",
                summary_long="a much longer summary",
                credibility=Credibility(score=0.77),
            )
            item.integration = IntegrationResult(cluster_id="c7")
            item.personalization = PersonalizationResult(
                relevance_score=0.8, priority=1, action="must_read",
                opinion="worth it", connection="ties to your work",
            )
            sibling = make_processed_item(content="sibling body")
            sibling.id = "item-2"
            sibling.original.title = "Sibling"
            sibling.original.source = "量子位"
            sibling.integration = IntegrationResult(cluster_id="c7")
            await store.save_batch([item, sibling])

            resp = await client.get("/api/v1/item/item-1")
            assert resp.status_code == 200
            data = resp.json()

            # Core contract keys.
            for key in (
                "id", "title", "url", "source", "processed_at", "urgency",
                "topics", "summary", "filter_score", "credibility_score",
                "info_type", "sentiment", "priority", "action", "opinion",
                "connection", "cluster_id",
            ):
                assert key in data, f"missing key: {key}"

            assert data["id"] == "item-1"
            assert data["topics"] == ["ai", "china"]
            # Long summary preferred over summary_short.
            assert data["summary"] == "a much longer summary"
            assert data["credibility_score"] == 0.77
            # Optional richer fields surfaced from the persisted Analysis.
            assert data["entities"] == [{"text": "Acme", "entity_type": "org"}]
            assert data["intent"] == "inform"
            # Cluster siblings, excluding the item itself.
            assert "related" in data
            related_ids = {r["id"] for r in data["related"]}
            assert related_ids == {"item-2"}
        finally:
            await store.close()

    async def test_item_detail_falls_back_to_short_summary(self, client):
        """When no long summary exists, summary_short is used."""
        import messageinfra.server as srv

        record = {
            "id": "item-9",
            "title": "T",
            "url": "",
            "source": "rss",
            "processed_at": "2026-06-01T00:00:00+00:00",
            "urgency": "low",
            "topics": [],
            "summary_short": "fallback summary",
            "filter_score": 0.5,
            "credibility_score": 0.5,
            "info_type": "other",
            "sentiment": "neutral",
            "priority": 3,
            "action": "skim",
            "opinion": "",
            "connection": "",
            "cluster_id": "",
            "relevance_score": 0.0,
            "original": {"content": "body"},
        }

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.get_item = AsyncMock(return_value=record)
        srv._storage = mock_storage

        resp = await client.get("/api/v1/item/item-9")
        assert resp.status_code == 200
        data = resp.json()
        assert data["summary"] == "fallback summary"
        # No cluster_id → no related query, no related key.
        assert "related" not in data
        mock_storage.find_by_cluster.assert_not_awaited()

    async def test_item_detail_requires_auth_when_key_set(self, client, monkeypatch):
        """With a server key configured, the endpoint requires the bearer token."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        mock_storage.get_item = AsyncMock(return_value=None)
        srv._storage = mock_storage

        monkeypatch.setenv("MESSAGEINFRA_SERVER_KEY", "secret-key")

        unauth = await client.get("/api/v1/item/whatever")
        assert unauth.status_code == 401
        mock_storage.get_item.assert_not_awaited()


class TestSchedulerStatusEndpoint:
    async def test_scheduler_status(self, client):
        """GET /api/v1/scheduler returns correct structure."""
        import messageinfra.server as srv

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        mock_scheduler = MagicMock()
        mock_scheduler.is_running = False
        mock_scheduler.run_count = 3
        mock_scheduler.last_run_at = None
        mock_scheduler.next_run_at = None
        mock_scheduler.deferred_until = None
        mock_scheduler.deferred_reason = None
        mock_scheduler._topics = ["ai", "tech"]
        mock_scheduler._interval_minutes = 120
        mock_scheduler.deepseek_offpeak_policy_enabled = True
        mock_scheduler.deepseek_may_be_used = True
        mock_scheduler.is_deepseek_peak_pricing = MagicMock(return_value=False)
        mock_scheduler.next_automatic_run_allowed_at = MagicMock(
            return_value=datetime(2000, 1, 1, tzinfo=timezone.utc)
        )
        mock_scheduler._config = Config(deepseek_offpeak_only=True)
        srv._scheduler = mock_scheduler

        resp = await client.get("/api/v1/scheduler")
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_running"] is False
        assert data["run_count"] == 3
        assert data["last_run_at"] is None
        assert data["topics"] == ["ai", "tech"]
        assert data["interval_minutes"] == 120
        assert data["deepseek_offpeak_only"] is True
        assert data["deepseek_offpeak_policy_active"] is True
        assert data["deepseek_may_be_used"] is True
        assert data["deepseek_peak_pricing_active"] is False
        assert data["deepseek_protected_window_active"] is False
        assert data["next_run_at"] is None
        assert data["manual_runs_bypass_peak_policy"] is True

    async def test_scheduler_status_with_last_run(self, client):
        """GET /api/v1/scheduler includes ISO timestamp when last_run_at is set."""
        import messageinfra.server as srv
        from datetime import datetime, timezone

        mock_storage = AsyncMock()
        mock_storage.open = AsyncMock()
        mock_storage.close = AsyncMock()
        srv._storage = mock_storage

        ts = datetime(2026, 5, 25, 12, 0, 0, tzinfo=timezone.utc)
        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True
        mock_scheduler.run_count = 7
        mock_scheduler.last_run_at = ts
        mock_scheduler.next_run_at = ts
        mock_scheduler.deferred_until = ts
        mock_scheduler.deferred_reason = "deepseek_peak_pricing"
        mock_scheduler._topics = ["crypto"]
        mock_scheduler._interval_minutes = 60
        mock_scheduler.deepseek_offpeak_policy_enabled = True
        mock_scheduler.deepseek_may_be_used = True
        mock_scheduler.is_deepseek_peak_pricing = MagicMock(return_value=True)
        mock_scheduler.next_automatic_run_allowed_at = MagicMock(
            return_value=datetime(2099, 1, 1, tzinfo=timezone.utc)
        )
        mock_scheduler._config = Config(deepseek_offpeak_only=True)
        srv._scheduler = mock_scheduler

        resp = await client.get("/api/v1/scheduler")
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_running"] is True
        assert data["last_run_at"] == ts.isoformat()
        assert data["next_run_at"] == ts.isoformat()
        assert data["deferred_until"] == ts.isoformat()
        assert data["deferred_reason"] == "deepseek_peak_pricing"
        assert data["deepseek_protected_window_active"] is True


# ---------------------------------------------------------------------------
# Profile endpoints
# ---------------------------------------------------------------------------


class TestProfileEndpoints:
    """Tests for GET /api/v1/profile and PUT /api/v1/profile/interests."""

    @pytest.fixture()
    def temp_profile(self, tmp_path, monkeypatch):
        """Write a temporary profile.yaml and point MESSAGEINFRA_PROFILE at it."""
        import yaml

        profile_data = {
            "name": "TestUser",
            "role": "tester",
            "interests": [
                {"topic": "AI agents", "weight": 1.0, "note": "core"},
                {"topic": "AI safety", "weight": 0.5, "note": "secondary"},
            ],
            "current_focus": ["testing"],
            "preferred_sources": ["arXiv"],
            "min_credibility": 0.3,
            "custom_instructions": "be concise",
        }
        path = tmp_path / "profile.yaml"
        path.write_text(yaml.safe_dump(profile_data, allow_unicode=True))
        monkeypatch.setenv("MESSAGEINFRA_PROFILE", str(path))
        return path

    async def test_get_profile_returns_data(self, client, temp_profile):
        """GET /api/v1/profile returns profile fields when file exists."""
        resp = await client.get("/api/v1/profile")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["name"] == "TestUser"
        assert data["role"] == "tester"
        assert len(data["interests"]) == 2
        assert data["interests"][0]["topic"] == "AI agents"

    async def test_get_profile_unavailable_when_missing(
        self, client, tmp_path, monkeypatch
    ):
        """GET /api/v1/profile returns available=False when no profile file exists."""
        # Point env to a nonexistent file, and chdir away from the repo
        # so the default ./profile.yaml lookup also misses.
        missing = tmp_path / "missing.yaml"
        monkeypatch.setenv("MESSAGEINFRA_PROFILE", str(missing))
        monkeypatch.chdir(tmp_path)
        # Avoid hitting the user's real ~/.messageinfra/profile.yaml.
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "fake-home")

        resp = await client.get("/api/v1/profile")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert "No profile" in data["message"]

    async def test_put_interests_updates_file(self, client, temp_profile):
        """PUT /api/v1/profile/interests writes new interests to the YAML file."""
        import yaml

        new_interests = [
            {"topic": "AI agents", "weight": 1.0, "note": "core"},
            {"topic": "AI safety", "weight": 0.9, "note": "elevated"},
            {"topic": "MCP 生态", "weight": 0.9, "note": "tooling"},
        ]
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": new_interests},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "updated"
        assert data["interests_count"] == 3

        # The file was written
        on_disk = yaml.safe_load(temp_profile.read_text(encoding="utf-8"))
        assert len(on_disk["interests"]) == 3
        topics = {i["topic"]: i["weight"] for i in on_disk["interests"]}
        assert topics["AI safety"] == 0.9
        assert "MCP 生态" in topics

    async def test_put_interests_then_get_returns_updated(
        self, client, temp_profile
    ):
        """After PUT, GET /api/v1/profile returns the updated interests."""
        new_interests = [
            {"topic": "only one", "weight": 0.75, "note": "after update"},
        ]
        put_resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": new_interests},
        )
        assert put_resp.status_code == 200

        get_resp = await client.get("/api/v1/profile")
        assert get_resp.status_code == 200
        data = get_resp.json()
        assert data["available"] is True
        assert len(data["interests"]) == 1
        assert data["interests"][0]["topic"] == "only one"
        assert data["interests"][0]["weight"] == 0.75

    async def test_put_interests_rejects_non_list(self, client, temp_profile):
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": "not a list"},
        )
        assert resp.status_code == 400
        assert "list" in resp.json()["detail"].lower()

    async def test_put_interests_rejects_missing_topic(
        self, client, temp_profile
    ):
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": [{"weight": 0.5}]},
        )
        assert resp.status_code == 400
        assert "topic" in resp.json()["detail"].lower()

    async def test_put_interests_rejects_weight_out_of_range(
        self, client, temp_profile
    ):
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": [{"topic": "ai", "weight": 1.5}]},
        )
        assert resp.status_code == 400
        assert "weight" in resp.json()["detail"].lower()

    async def test_put_interests_rejects_non_dict_entry(
        self, client, temp_profile
    ):
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": ["just a string"]},
        )
        assert resp.status_code == 400

    async def test_put_interests_returns_404_when_no_profile_file(
        self, client, tmp_path, monkeypatch
    ):
        """PUT returns 404 when no profile file can be found."""
        missing = tmp_path / "nope.yaml"
        monkeypatch.setenv("MESSAGEINFRA_PROFILE", str(missing))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "fake-home")

        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": [{"topic": "ai", "weight": 0.5}]},
        )
        assert resp.status_code == 404

    async def test_put_interests_full_multidim_roundtrip(
        self, client, temp_profile
    ):
        """PUT accepts the full multi-dimensional interest structure and
        round-trips it through the YAML file and GET endpoint."""
        import yaml

        new_interests = [
            {
                "topic": "AI agents",
                "weight": 1.0,
                "preferred_types": ["paper", "blog", "code"],
                "depth": "deep",
                "time_decay": "normal",
                "preferred_sources": ["arXiv", "GitHub"],
                "note": "core focus",
            },
            {
                "topic": "AI policy",
                "weight": 0.6,
                "preferred_types": ["news"],
                "depth": "overview",
                "time_decay": "fast",
                "preferred_sources": ["Reuters"],
                "note": "monitor only",
            },
        ]
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": new_interests},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["interests_count"] == 2

        # File contains the full structure
        on_disk = yaml.safe_load(temp_profile.read_text(encoding="utf-8"))
        first = on_disk["interests"][0]
        assert first["topic"] == "AI agents"
        assert first["preferred_types"] == ["paper", "blog", "code"]
        assert first["depth"] == "deep"
        assert first["time_decay"] == "normal"
        assert first["preferred_sources"] == ["arXiv", "GitHub"]

        # GET round-trips the new dimensions
        get_resp = await client.get("/api/v1/profile")
        assert get_resp.status_code == 200
        got = get_resp.json()["interests"]
        assert got[0]["depth"] == "deep"
        assert got[1]["depth"] == "overview"
        assert got[1]["time_decay"] == "fast"

    async def test_put_interests_rejects_invalid_depth(
        self, client, temp_profile
    ):
        """PUT rejects depth values outside the allowed Literal."""
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": [
                {"topic": "ai", "weight": 0.5, "depth": "extremely-deep"},
            ]},
        )
        assert resp.status_code == 400
        assert "depth" in resp.json()["detail"].lower()

    async def test_put_interests_rejects_invalid_time_decay(
        self, client, temp_profile
    ):
        """PUT rejects time_decay values outside the allowed Literal."""
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": [
                {"topic": "ai", "weight": 0.5, "time_decay": "glacial"},
            ]},
        )
        assert resp.status_code == 400
        assert "time_decay" in resp.json()["detail"].lower()

    async def test_put_interests_hot_reloads_pipeline(
        self, client, temp_profile
    ):
        """PUT updates the running scheduler's pipeline.profile in-place."""
        import messageinfra.server as srv
        from messageinfra.models import UserProfile

        # Build a scheduler with a pipeline that already has an (old) profile.
        old_profile = UserProfile(
            name="Old",
            interests=[{"topic": "old", "weight": 0.1, "note": ""}],
        )
        mock_pipeline = MagicMock()
        mock_pipeline.profile = old_profile

        mock_scheduler = MagicMock()
        mock_scheduler._pipeline = mock_pipeline
        srv._scheduler = mock_scheduler

        new_interests = [
            {"topic": "hot-reload", "weight": 0.95, "note": "after PUT"},
        ]
        resp = await client.put(
            "/api/v1/profile/interests",
            json={"interests": new_interests},
        )
        assert resp.status_code == 200

        # The pipeline's profile attribute was reassigned to a freshly
        # loaded UserProfile that contains the new interests. Defaults for
        # the new multi-dimensional fields are filled in by the Interest
        # validator before persistence.
        assert isinstance(mock_pipeline.profile, UserProfile)
        assert len(mock_pipeline.profile.interests) == 1
        reloaded = mock_pipeline.profile.interests[0]
        assert reloaded["topic"] == "hot-reload"
        assert reloaded["weight"] == 0.95
        assert reloaded["note"] == "after PUT"
        # New dimensions get their defaults filled in.
        assert reloaded["depth"] == "balanced"
        assert reloaded["time_decay"] == "normal"


# ---------------------------------------------------------------------------
# Web3 overview endpoint + page
# ---------------------------------------------------------------------------


class TestWeb3Endpoints:
    async def test_web3_overview_groups_items(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.items_in_window = AsyncMock(return_value=[
            {
                "id": "1", "title": "Ethereum mainnet upgrade activates",
                "url": "https://blog.ethereum.org/1", "source": "Ethereum Blog",
                "urgency": "high", "topics": ["ethereum"], "summary": "主网升级",
                "filter_score": 0.9, "credibility_score": 0.9,
                "processed_at": "2026-07-29T00:00:00+00:00",
            },
            {
                "id": "2", "title": "DeFi protocol exploited for $2M",
                "url": "https://decrypt.co/2", "source": "Decrypt",
                "urgency": "high", "topics": ["defi"], "summary": "协议被攻击",
                "filter_score": 0.9, "credibility_score": 0.3,
                "processed_at": "2026-07-29T00:00:00+00:00",
            },
            {
                "id": "3", "title": "Quarterly earnings report",
                "url": "https://reuters.com/3", "source": "Reuters",
                "urgency": "low", "topics": ["finance"], "summary": "财报",
                "filter_score": 0.5, "credibility_score": 0.8,
                "processed_at": "2026-07-29T00:00:00+00:00",
            },
        ])
        srv._storage = mock_storage

        resp = await client.get("/api/v1/web3")
        assert resp.status_code == 200
        data = resp.json()

        assert data["total"] == 2
        assert data["counts"]["chain"] == 1
        assert data["counts"]["vuln"] == 1
        assert data["counts"]["wallet"] == 0

        chain_item = data["categories"]["chain"][0]
        assert chain_item["detail"] is True
        assert chain_item["source"] == "Ethereum Blog"
        assert chain_item["url"] == "https://blog.ethereum.org/1"

        vuln_item = data["categories"]["vuln"][0]
        assert vuln_item["credibility_score"] == 0.3

    async def test_web3_overview_empty(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.items_in_window = AsyncMock(return_value=[])
        srv._storage = mock_storage

        resp = await client.get("/api/v1/web3?hours=24")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["hours"] == 24
        assert data["categories"] == {"vuln": [], "chain": [], "wallet": [], "tech": []}

    async def test_web3_page_served(self, client):
        resp = await client.get("/web3")
        assert resp.status_code == 200
        assert "Web3" in resp.text


# ---------------------------------------------------------------------------
# Async fetch endpoints
# ---------------------------------------------------------------------------


class TestFetchAsyncEndpoint:
    @staticmethod
    def _mock_scheduler(**kw):
        mock = MagicMock()
        mock.is_running = True
        mock.deepseek_may_be_used = False
        mock._config = Config()
        for k, v in kw.items():
            setattr(mock, k, v)
        return mock

    async def test_fetch_async_submits_task(self, client):
        import messageinfra.server as srv
        srv._scheduler = self._mock_scheduler(
            trigger_manual=MagicMock(return_value="tid123")
        )
        resp = await client.post("/api/v1/fetch/async")
        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == "tid123"
        assert data["status"] == "running"
        assert data["pricing_warning"] is None

    async def test_fetch_async_conflict_when_busy(self, client):
        import messageinfra.server as srv
        srv._scheduler = self._mock_scheduler(
            trigger_manual=MagicMock(return_value=None)
        )
        resp = await client.post("/api/v1/fetch/async")
        assert resp.status_code == 409

    async def test_fetch_async_scheduler_not_running(self, client):
        import messageinfra.server as srv
        srv._scheduler = self._mock_scheduler(is_running=False)
        resp = await client.post("/api/v1/fetch/async")
        assert resp.status_code == 503

    async def test_fetch_status_running(self, client):
        import messageinfra.server as srv
        record = {
            "task_id": "tid123", "status": "running", "stage": "process",
            "started_at": "2026-07-29T10:00:00+00:00", "finished_at": None,
            "stats": None, "error": None,
        }
        srv._scheduler = self._mock_scheduler(
            manual_task_status=MagicMock(return_value=record)
        )
        resp = await client.get("/api/v1/fetch/status/tid123")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "running"
        assert data["stage"] == "process"

    async def test_fetch_status_unknown_task(self, client):
        import messageinfra.server as srv
        srv._scheduler = self._mock_scheduler(
            manual_task_status=MagicMock(return_value=None)
        )
        resp = await client.get("/api/v1/fetch/status/nope")
        assert resp.status_code == 404

    async def test_scheduler_status_includes_progress_fields(self, client):
        import messageinfra.server as srv
        mock_scheduler = self._mock_scheduler(
            in_progress=True,
            current_stage="process",
            run_count=3,
            last_run_at=None,
            next_run_at=None,
            deferred_until=None,
            deferred_reason=None,
            deepseek_offpeak_policy_enabled=False,
        )
        mock_scheduler._topics = ["ai"]
        mock_scheduler._interval_minutes = 720
        srv._scheduler = mock_scheduler
        resp = await client.get("/api/v1/scheduler")
        assert resp.status_code == 200
        data = resp.json()
        assert data["in_progress"] is True
        assert data["stage"] == "process"


# ---------------------------------------------------------------------------
# Deep analysis endpoint
# ---------------------------------------------------------------------------


class TestDeepAnalyzeEndpoint:
    @staticmethod
    def _storage_with_item():
        mock_storage = AsyncMock()
        mock_storage.get_item = AsyncMock(return_value={
            "id": "it1",
            "title": "Ethereum upgrade",
            "url": "https://e.com/1",
            "source": "Ethereum Blog",
            "topics": ["ethereum"],
            "original": {"title": "Ethereum upgrade", "url": "https://e.com/1",
                         "content": "完整正文"},
        })
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.memory_set = AsyncMock()
        return mock_storage

    async def test_unknown_item_404(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.get_item = AsyncMock(return_value=None)
        srv._storage = mock_storage

        resp = await client.post("/api/v1/item/nope/analyze")
        assert resp.status_code == 404

    async def test_cache_hit_skips_pipeline(self, client):
        import messageinfra.server as srv
        mock_storage = self._storage_with_item()
        mock_storage.memory_get = AsyncMock(
            return_value='{"item_id": "it1", "analysis": "缓存的分析", "generated_at": "2026-07-29T00:00:00+00:00"}'
        )
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.deep_analyze = AsyncMock()
        srv._pipeline = mock_pipeline

        resp = await client.post("/api/v1/item/it1/analyze")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cached"] is True
        assert data["analysis"] == "缓存的分析"
        mock_pipeline.deep_analyze.assert_not_called()

    async def test_miss_calls_pipeline_and_caches(self, client):
        import messageinfra.server as srv
        mock_storage = self._storage_with_item()
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.deep_analyze = AsyncMock(return_value="## 核心详解\n新生成的分析")
        srv._pipeline = mock_pipeline

        resp = await client.post("/api/v1/item/it1/analyze")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cached"] is False
        assert "新生成的分析" in data["analysis"]
        mock_pipeline.deep_analyze.assert_called_once()
        kwargs = mock_pipeline.deep_analyze.call_args.kwargs
        assert kwargs["content"] == "完整正文"
        assert kwargs["title"] == "Ethereum upgrade"
        # Cached under deep_analysis:{item_id}
        cache_calls = [c for c in mock_storage.memory_set.call_args_list
                       if c.args[0] == "deep_analysis:it1"]
        assert len(cache_calls) == 1

    async def test_fresh_bypasses_cache(self, client):
        import messageinfra.server as srv
        mock_storage = self._storage_with_item()
        mock_storage.memory_get = AsyncMock(
            return_value='{"item_id": "it1", "analysis": "旧分析", "generated_at": "x"}'
        )
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.deep_analyze = AsyncMock(return_value="新分析")
        srv._pipeline = mock_pipeline

        resp = await client.post("/api/v1/item/it1/analyze?fresh=true")
        assert resp.status_code == 200
        assert resp.json()["analysis"] == "新分析"
        mock_pipeline.deep_analyze.assert_called_once()

    async def test_pipeline_failure_502(self, client):
        import messageinfra.server as srv
        mock_storage = self._storage_with_item()
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.deep_analyze = AsyncMock(side_effect=RuntimeError("llm down"))
        srv._pipeline = mock_pipeline

        resp = await client.post("/api/v1/item/it1/analyze")
        assert resp.status_code == 502


# ---------------------------------------------------------------------------
# Web3 summary endpoint
# ---------------------------------------------------------------------------


class TestWeb3SummaryEndpoint:
    _WEB3_ITEMS = [
        {"id": "1", "title": "DeFi protocol exploited", "url": "https://x.co/1",
         "source": "SlowMist", "urgency": "high", "topics": ["defi"],
         "summary": "协议被攻击", "filter_score": 0.9, "credibility_score": 0.3,
         "processed_at": "2026-07-30T00:00:00+00:00"},
    ]

    async def test_cache_hit(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.memory_get = AsyncMock(
            return_value='{"available": true, "summary": "缓存总结", "generated_at": "x", "items_total": 5, "counts": {}}'
        )
        srv._storage = mock_storage

        resp = await client.get("/api/v1/web3/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cached"] is True
        assert data["summary"] == "缓存总结"

    async def test_generates_and_caches(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=self._WEB3_ITEMS)
        mock_storage.memory_set = AsyncMock()
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.web3_summarize = AsyncMock(return_value="## 概览\n新总结")
        srv._pipeline = mock_pipeline

        resp = await client.get("/api/v1/web3/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert "新总结" in data["summary"]
        assert data["cached"] is False
        cache_calls = [c for c in mock_storage.memory_set.call_args_list
                       if c.args[0] == "web3_summary"]
        assert len(cache_calls) == 1

    async def test_empty_items_returns_unavailable(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value=None)
        mock_storage.items_in_window = AsyncMock(return_value=[])
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.web3_summarize = AsyncMock()
        srv._pipeline = mock_pipeline

        resp = await client.get("/api/v1/web3/summary")
        assert resp.status_code == 200
        assert resp.json()["available"] is False
        mock_pipeline.web3_summarize.assert_not_called()

    async def test_fresh_regenerates(self, client):
        import messageinfra.server as srv
        mock_storage = AsyncMock()
        mock_storage.memory_get = AsyncMock(return_value='{"available": true, "summary": "旧"}')
        mock_storage.items_in_window = AsyncMock(return_value=self._WEB3_ITEMS)
        mock_storage.memory_set = AsyncMock()
        srv._storage = mock_storage
        mock_pipeline = MagicMock()
        mock_pipeline.web3_summarize = AsyncMock(return_value="新")
        srv._pipeline = mock_pipeline

        resp = await client.get("/api/v1/web3/summary?fresh=true")
        assert resp.json()["summary"] == "新"
