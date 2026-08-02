"""Tests for messageinfra.pipeline — Pipeline and AsyncTaskManager."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from messageinfra.config import BudgetConfig, Config, ProviderConfig
from messageinfra.models import (
    AnalyzeOutput,
    ClassifyOutput,
    CredibilityAssessOutput,
    FilterItemOutput,
    FilterOutput,
    InfoItem,
    IntegrateOutput,
    PersonalizeOutput,
    ProcessRequest,
    ProcessResponse,
    SummarizeOutput,
    UserProfile,
)
from messageinfra.pipeline import AsyncTaskManager, Pipeline

from .conftest import (
    FakeRunResult,
    add_batch_mock,
    build_mock_runtime,
    make_analyze_output,
    make_classify_output,
    make_filter_output,
    make_integrate_output,
    make_item,
    make_personalize_output,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pipeline_with_mock(runtime_mock) -> Pipeline:
    """Create a Pipeline with a pre-injected mock runtime."""
    cfg = Config()
    p = Pipeline(cfg)
    p._runtime = runtime_mock
    return p


def test_runtime_uses_configured_default_provider() -> None:
    cfg = Config(provider=ProviderConfig(name="openai", model="gpt-test"))
    pipeline = Pipeline(cfg)

    with patch("messageinfra.pipeline.arcana.Runtime") as runtime_ctor:
        assert pipeline.runtime is runtime_ctor.return_value

    runtime_config = runtime_ctor.call_args.kwargs["config"]
    assert runtime_config.default_provider == "openai"
    assert runtime_config.default_model == "gpt-test"


def test_runtime_built_without_bound_budget() -> None:
    """No Budget may be bound to the long-lived Runtime: arcana 1.0 enforces
    it per run() while draining runtime.budget_remaining_usd against lifetime
    spend — once the lifetime total hit the cap, later stages were skipped
    permanently.  Budgets are per-request now (see TestRequestBudget)."""
    pipeline = Pipeline(Config())

    with patch("messageinfra.pipeline.arcana.Runtime") as runtime_ctor:
        pipeline.runtime

    assert "budget" not in runtime_ctor.call_args.kwargs


# ---------------------------------------------------------------------------
# Pipeline — per-request LLM budget
# ---------------------------------------------------------------------------


def _expensive_runtime(cost_per_batch: float) -> AsyncMock:
    """Happy-path mock runtime whose every batch bills *cost_per_batch* USD."""
    runtime = build_mock_runtime(
        filter_output=make_filter_output(1, passed=True, score=0.8),
        classify_output=make_classify_output(1),
        analyze_output=make_analyze_output(1),
        integrate_output=make_integrate_output(1),
        personalize_output=make_personalize_output(1),
    )
    inner = runtime.run_batch.side_effect

    async def _billing_batch(tasks, *, concurrency=5):
        batch = await inner(tasks, concurrency=concurrency)
        batch.total_cost_usd = cost_per_batch
        return batch

    runtime.run_batch = AsyncMock(side_effect=_billing_batch)
    return runtime


class TestRequestBudget:
    async def test_process_passes_budget_to_every_run(self):
        """Every run/run_batch task receives a fresh arcana Budget derived
        from the config, created per process() call."""
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.8),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        created = []

        def _budget_factory(**kw):
            created.append(SimpleNamespace(**kw))
            return created[-1]

        with patch("messageinfra.pipeline.arcana.Budget", side_effect=_budget_factory):
            resp = await p.process(ProcessRequest(items=[make_item()]))

        assert resp.status == "completed"
        assert created, "no per-run Budget was created"
        cap = p.config.budget.max_cost_usd
        assert all(b.max_cost_usd <= cap for b in created)
        # Every batch task dict carried a budget through to run_batch…
        assert runtime.run_batch.call_args_list
        for call in runtime.run_batch.call_args_list:
            tasks = call.args[0]
            assert tasks and all("budget" in t for t in tasks)
        # …and every direct run() call (integrator) got one as a kwarg.
        assert runtime.run.call_args_list
        for call in runtime.run.call_args_list:
            assert call.kwargs.get("budget") is not None

    async def test_stage_gate_uses_per_request_spend(self):
        """Once this request's spend hits the cap, later stages are skipped
        (the mid-pipeline budget check path still works)."""
        # Default cap is $1.00; the filter batch alone bills $5.
        runtime = _expensive_runtime(cost_per_batch=5.0)
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=[make_item()]))

        assert resp.results[0].filter_result.passed is True  # filter itself ran
        assert resp.results[0].classification is None  # parallel stage gated off

    async def test_budget_resets_between_requests(self):
        """Spending the cap in one request must not gate the next request —
        the old Runtime-bound budget drained against lifetime spend and never
        recovered."""
        runtime = _expensive_runtime(cost_per_batch=0.6)
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(name="Ty", role="dev")
        req = ProcessRequest(items=[make_item()])

        r1 = await p.process(req)
        r2 = await p.process(req)

        # Each request: filter ($0.6) passes the gate, the parallel stage runs
        # (spend hits $2.4 > $1 cap), so personalization is gated off.
        assert r1.results[0].classification is not None
        assert r1.results[0].personalization is None
        # The second request starts with a fresh budget — not permanently
        # exhausted — so its parallel stage runs again.
        assert r2.results[0].classification is not None
        assert r2.results[0].personalization is None


# ---------------------------------------------------------------------------
# Pipeline.process — happy path
# ---------------------------------------------------------------------------


class TestPipelineProcess:
    async def test_empty_request(self):
        p = Pipeline(Config())
        req = ProcessRequest(items=[])
        resp = await p.process(req)
        assert resp.status == "completed"
        assert resp.stats.total == 0
        assert resp.results == []

    async def test_single_item_full_pipeline(self):
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.8),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        req = ProcessRequest(items=items)
        resp = await p.process(req)

        assert resp.status == "completed"
        assert resp.stats.total == 1
        assert resp.stats.filtered_in == 1
        assert len(resp.results) == 1
        assert resp.results[0].filter_result.passed is True
        assert resp.results[0].classification is not None

    async def test_multiple_items(self):
        items = [make_item(content=f"item {i}") for i in range(3)]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(3, passed=True, score=0.7),
            classify_output=make_classify_output(3),
            analyze_output=make_analyze_output(3),
            integrate_output=make_integrate_output(3),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.total == 3
        assert resp.stats.filtered_in == 3
        assert all(r.classification is not None for r in resp.results)

    async def test_all_items_filtered_out(self):
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=False, score=0.1),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.filtered_out == 1
        assert resp.stats.filtered_in == 0
        # Classification/analysis/integration should be None since item was filtered out
        assert resp.results[0].classification is None
        assert resp.results[0].analysis is None

    async def test_batch_size_enforcement(self):
        cfg = Config(max_batch_size=2)
        items = [make_item(content=f"item {i}") for i in range(5)]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(2, passed=True, score=0.8),
            classify_output=make_classify_output(2),
            analyze_output=make_analyze_output(2),
            integrate_output=make_integrate_output(2),
        )
        p = _pipeline_with_mock(runtime)
        p.config = cfg
        resp = await p.process(ProcessRequest(items=items))

        # Only first 2 items should be processed
        assert resp.stats.total == 2

    async def test_skip_analysis_flag(self):
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.9),
            classify_output=make_classify_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        req = ProcessRequest(items=items, skip_analysis=True)
        resp = await p.process(req)

        assert resp.results[0].analysis is None

    async def test_skip_integration_flag(self):
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.9),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
        )
        p = _pipeline_with_mock(runtime)
        req = ProcessRequest(items=items, skip_integration=True)
        resp = await p.process(req)

        assert resp.results[0].integration is None


# ---------------------------------------------------------------------------
# Pipeline — fallback / error paths
# ---------------------------------------------------------------------------


class TestPipelineFallbacks:
    async def test_filter_agent_failure_falls_back(self):
        """When the filter agent throws, all items pass through with score 0.5."""
        items = [make_item(), make_item(content="second")]

        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        # First call (filter) raises, subsequent calls succeed
        call_count = 0

        async def _side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                raise RuntimeError("LLM provider down")
            if fmt is ClassifyOutput:
                return FakeRunResult(parsed=make_classify_output(2))
            if fmt is SummarizeOutput:
                return FakeRunResult(parsed=make_analyze_output(2))
            if fmt is CredibilityAssessOutput:
                return FakeRunResult(parsed=make_analyze_output(2))
            if fmt is IntegrateOutput:
                return FakeRunResult(parsed=make_integrate_output(2))
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_side_effect)
        add_batch_mock(runtime, _side_effect)
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        # Fallback: all items pass with score 0.5
        assert resp.stats.filtered_in == 2
        for r in resp.results:
            assert r.filter_result.passed is True
            assert r.filter_result.score == 0.5
            assert "fallback" in r.filter_result.reason

    async def test_classify_agent_failure_returns_defaults(self):
        """When classify agent fails, the except block inside _classify returns
        default Classification objects (not None)."""
        items = [make_item()]
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        async def _side_effect(*args, **kwargs):
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                return FakeRunResult(parsed=make_filter_output(1, passed=True))
            if fmt is ClassifyOutput:
                raise RuntimeError("classify failed")
            if fmt is SummarizeOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is CredibilityAssessOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is IntegrateOutput:
                return FakeRunResult(parsed=make_integrate_output(1))
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_side_effect)
        add_batch_mock(runtime, _side_effect)
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        # _classify catches the exception internally and returns default Classification()
        c = resp.results[0].classification
        assert c is not None
        assert c.topics == []
        assert c.confidence == 0.0

    async def test_analyze_agent_failure_returns_defaults(self):
        """When analyze agent fails, the except block inside _analyze returns
        default Analysis objects (not None)."""
        items = [make_item()]
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        async def _side_effect(*args, **kwargs):
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                return FakeRunResult(parsed=make_filter_output(1, passed=True))
            if fmt is ClassifyOutput:
                return FakeRunResult(parsed=make_classify_output(1))
            if fmt is SummarizeOutput:
                raise RuntimeError("analyze failed")
            if fmt is CredibilityAssessOutput:
                raise RuntimeError("analyze failed")
            if fmt is IntegrateOutput:
                return FakeRunResult(parsed=make_integrate_output(1))
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_side_effect)
        add_batch_mock(runtime, _side_effect)
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        # Classification succeeds
        assert resp.results[0].classification is not None
        # _analyze catches the exception internally and returns default Analysis()
        a = resp.results[0].analysis
        assert a is not None
        assert a.entities == []
        assert a.summary_short == ""

    async def test_integrate_agent_failure_returns_defaults(self):
        """When integrate agent fails, the except block inside _integrate returns
        default IntegrationResult objects (not None)."""
        items = [make_item()]
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        async def _side_effect(*args, **kwargs):
            fmt = kwargs.get("response_format")
            if fmt is FilterOutput:
                return FakeRunResult(parsed=make_filter_output(1, passed=True))
            if fmt is ClassifyOutput:
                return FakeRunResult(parsed=make_classify_output(1))
            if fmt is SummarizeOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is CredibilityAssessOutput:
                return FakeRunResult(parsed=make_analyze_output(1))
            if fmt is IntegrateOutput:
                raise RuntimeError("integrate failed")
            raise ValueError(f"unexpected: {fmt}")

        runtime.run = AsyncMock(side_effect=_side_effect)
        add_batch_mock(runtime, _side_effect)
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        assert resp.results[0].classification is not None
        assert resp.results[0].analysis is not None
        # _integrate catches the exception and returns [IntegrationResult() for _ in items]
        ir = resp.results[0].integration
        assert ir is not None
        assert ir.cluster_id == ""
        assert ir.related_item_ids == []

    async def test_all_agents_fail(self):
        """If every agent fails, pipeline still returns a response."""
        items = [make_item()]
        runtime = build_mock_runtime(side_effect=RuntimeError("all down"))
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        # Filter fallback passes everything through
        assert resp.stats.filtered_in == 1
        assert resp.status == "completed"


# ---------------------------------------------------------------------------
# Pipeline.process — related_item_ids must be real item IDs
# ---------------------------------------------------------------------------


class TestIntegrationRelatedIds:
    async def test_related_item_ids_are_processed_item_ids(self):
        """Cluster related_item_ids must be ProcessedItem.id values that API
        callers can look up — not positional indices like "0"/"1"."""
        items = [make_item(content=f"cluster item {i}") for i in range(3)]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(3, passed=True),
            classify_output=make_classify_output(3),
            analyze_output=make_analyze_output(3),
            integrate_output=make_integrate_output(3),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        all_ids = {r.id for r in resp.results}
        for r in resp.results:
            assert r.integration is not None
            assert r.integration.cluster_id == "cluster-0"
            assert set(r.integration.related_item_ids) == all_ids - {r.id}
            assert all(len(rid) == 12 for rid in r.integration.related_item_ids)


# ---------------------------------------------------------------------------
# Pipeline.process — timeout_seconds covers the whole process() call
# ---------------------------------------------------------------------------


class TestProcessGlobalTimeout:
    async def test_timeout_covers_filter_stage(self):
        """A stuck filter stage is bounded by timeout_seconds instead of
        hanging the whole process() call."""
        cfg = Config(timeout_seconds=1)
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        async def _stuck(*args, **kwargs):
            await asyncio.sleep(30)

        runtime.run_batch = AsyncMock(side_effect=_stuck)
        runtime.run = AsyncMock(side_effect=_stuck)
        p = _pipeline_with_mock(runtime)
        p.config = cfg

        start = time.monotonic()
        resp = await p.process(ProcessRequest(items=[make_item()]))
        elapsed = time.monotonic() - start

        assert elapsed < 10  # bounded by timeout_seconds, not the 30s sleep
        assert resp.status == "completed"
        # Filter times out → same pass-through fallback as a failed chunk;
        # later LLM stages are skipped because the time budget is exhausted.
        assert resp.results[0].filter_result.passed is True
        assert resp.results[0].filter_result.score == 0.5
        assert "timed out" in resp.results[0].filter_result.reason
        assert resp.results[0].classification is None

    async def test_timeout_covers_personalize_stage(self):
        """A stuck personalizer is also bounded by the process-wide budget;
        earlier stage results are kept."""
        cfg = Config(timeout_seconds=1)
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        original_batch = runtime.run_batch.side_effect

        async def _slow_personalize(tasks, *, concurrency=5):
            if any(t.get("response_format") is PersonalizeOutput for t in tasks):
                await asyncio.sleep(30)
            return await original_batch(tasks, concurrency=concurrency)

        runtime.run_batch = AsyncMock(side_effect=_slow_personalize)
        p = _pipeline_with_mock(runtime)
        p.config = cfg
        p._profile = UserProfile(
            name="Reader", interests=[{"topic": "agents", "weight": 0.9}],
        )

        start = time.monotonic()
        resp = await p.process(ProcessRequest(items=[make_item()], skip_prefilter=True))
        elapsed = time.monotonic() - start

        assert elapsed < 10
        assert resp.status == "completed"
        # Earlier stages completed; only personalization was cut off.
        assert resp.results[0].classification is not None
        assert resp.results[0].personalization is None
        assert resp.briefing is None


# ---------------------------------------------------------------------------
# Pipeline.runtime property
# ---------------------------------------------------------------------------


class TestPipelineRuntimeProperty:
    def test_runtime_created_on_first_access(self):
        """Smoke test: ensure the property tries to create arcana.Runtime."""
        cfg = Config()
        p = Pipeline(cfg)
        # Inject mock before property is accessed
        p._runtime = MagicMock()
        assert p.runtime is p._runtime


# ---------------------------------------------------------------------------
# AsyncTaskManager
# ---------------------------------------------------------------------------


class TestAsyncTaskManager:
    async def test_submit_and_poll_completed(self):
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        tm = AsyncTaskManager(p)

        task_id = tm.submit(ProcessRequest(items=items))
        assert isinstance(task_id, str)
        assert len(task_id) == 12

        # Let the task run
        await asyncio.sleep(0.1)

        result = tm.poll(task_id)
        assert result is not None
        assert result.task_id == task_id
        assert result.status == "completed"

    async def test_poll_while_processing(self):
        """Poll returns status='processing' while task is running."""
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None

        async def _slow(*args, **kwargs):
            await asyncio.sleep(5)
            return FakeRunResult(parsed=make_filter_output(1))

        runtime.run = AsyncMock(side_effect=_slow)
        add_batch_mock(runtime, _slow)
        p = _pipeline_with_mock(runtime)
        tm = AsyncTaskManager(p)

        task_id = tm.submit(ProcessRequest(items=[make_item()]))
        # Poll immediately
        result = tm.poll(task_id)
        assert result is not None
        assert result.status == "processing"

        # Cancel to avoid leak
        if task_id in tm._tasks:
            tm._tasks[task_id].cancel()

    async def test_poll_unknown_task(self):
        p = _pipeline_with_mock(MagicMock())
        tm = AsyncTaskManager(p)
        result = tm.poll("nonexistent")
        assert result is None

    async def test_submit_with_error(self):
        """When pipeline raises, task manager captures error."""
        runtime = build_mock_runtime(side_effect=RuntimeError("boom"))
        p = _pipeline_with_mock(runtime)
        # Override process to raise directly
        original_process = p.process

        async def _failing_process(req):
            raise RuntimeError("boom")

        p.process = _failing_process
        tm = AsyncTaskManager(p)

        task_id = tm.submit(ProcessRequest(items=[make_item()]))
        await asyncio.sleep(0.1)

        result = tm.poll(task_id)
        assert result is not None
        assert "error" in result.status
        assert "boom" in result.status

    async def test_result_consumed_on_poll(self):
        """After successful poll, result is consumed (second poll returns None)."""
        items = [make_item()]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        tm = AsyncTaskManager(p)

        task_id = tm.submit(ProcessRequest(items=items))
        await asyncio.sleep(0.1)

        first = tm.poll(task_id)
        assert first is not None
        assert first.status == "completed"

        second = tm.poll(task_id)
        # Result was popped from _results, task no longer in _tasks
        assert second is None


# ---------------------------------------------------------------------------
# Pipeline.process — prefilter integration (dedup + keyword)
# ---------------------------------------------------------------------------


class TestPrefilterIntegration:
    async def test_skip_prefilter_flag(self):
        """When skip_prefilter=True, duplicate items are preserved."""
        items = [
            make_item(content="identical content"),
            make_item(content="identical content"),
            make_item(content="identical content"),
        ]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(3, passed=True, score=0.6),
            classify_output=make_classify_output(3),
            analyze_output=make_analyze_output(3),
            integrate_output=make_integrate_output(3),
        )
        p = _pipeline_with_mock(runtime)
        req = ProcessRequest(items=items, skip_prefilter=True)
        resp = await p.process(req)

        assert resp.stats.total == 3

    async def test_dedup_removes_duplicates(self):
        """Dedup removes one duplicate, keeping 2 unique items."""
        items = [
            make_item(content="same"),
            make_item(content="same"),
            make_item(content="different"),
        ]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(2, passed=True, score=0.7),
            classify_output=make_classify_output(2),
            analyze_output=make_analyze_output(2),
            integrate_output=make_integrate_output(2),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.total == 2

    async def test_dedup_removes_all_but_one(self):
        """Three identical items collapse to one after dedup."""
        items = [
            make_item(content="all the same"),
            make_item(content="all the same"),
            make_item(content="all the same"),
        ]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.7),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.total == 1

    async def test_prefilter_with_profile_drops_irrelevant(self):
        """Keyword prefilter with a specific profile drops unrelated items."""
        items = [
            make_item(content=f"weather report about rain today {i}") for i in range(4)
        ]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(4, passed=True, score=0.7),
            classify_output=make_classify_output(4),
            analyze_output=make_analyze_output(4),
            integrate_output=make_integrate_output(4),
        )
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(
            name="Researcher",
            interests=[{"topic": "quantum computing", "weight": 0.9}],
            current_focus=["superconducting qubits"],
        )
        resp = await p.process(ProcessRequest(items=items))

        # Items don't match any quantum computing keywords, so some get dropped.
        # Backfill may keep max_items//2 items, but total should be less than 4.
        assert resp.stats.total < len(items)

    async def test_prefilter_without_profile_keeps_all(self):
        """With _profile=None (default), prefilter only does dedup — unique items are all kept."""
        items = [make_item(content=f"unique content {i}") for i in range(5)]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(5, passed=True, score=0.7),
            classify_output=make_classify_output(5),
            analyze_output=make_analyze_output(5),
            integrate_output=make_integrate_output(5),
        )
        p = _pipeline_with_mock(runtime)
        # _profile is None by default (monkeypatch blocks load_profile)
        assert p._profile is None
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.total == 5

    async def test_prefilter_drops_all_items_gracefully(self):
        """When prefilter removes every item, pipeline returns gracefully with no crash."""
        # Use a single item so max_items=1, max_items//2=0, no backfill occurs
        items = [make_item(content="boring weather forecast")]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(0, passed=True, score=0.7),
        )
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(
            name="Specialist",
            interests=[{"topic": "quantum computing", "weight": 0.9}],
            current_focus=["superconducting qubits"],
        )
        resp = await p.process(ProcessRequest(items=items))

        assert resp.stats.total == 0
        assert resp.results == []
        assert resp.status == "completed"


# ---------------------------------------------------------------------------
# Pipeline.process — feedback few-shot threading into the personalizer
# ---------------------------------------------------------------------------


def _goal_capturing_runtime(captured: dict) -> AsyncMock:
    """Build a runtime that succeeds for every stage and records the goal text
    passed to the personalizer (response_format=PersonalizeOutput).

    *captured* is populated with ``captured["personalize_goals"]`` — a list of
    every goal string the personalizer stage received.
    """
    captured.setdefault("personalize_goals", [])

    runtime = AsyncMock()
    runtime.budget_remaining_usd = None
    runtime.budget_used_usd = 0.0
    runtime.tokens_remaining = None
    runtime.tokens_used = 0

    def _n_from_goal(goal: str) -> int:
        import re
        m = re.search(r"following (\d+) (?:processed )?information items", goal)
        if m:
            return int(m.group(1))
        m = re.search(r"(\d+) processed information items", goal)
        return int(m.group(1)) if m else 1

    async def _dispatch(*args, **kwargs):
        from messageinfra.models import (
            SummarizeOutput as _SO,
            SummarizeItemOutput,
            CredibilityAssessOutput as _CAO,
            CredibilityItemOutput,
            CredibilityOutput,
            ClassifyItemOutput,
            BriefingOverview,
        )
        fmt = kwargs.get("response_format")
        goal = args[0] if args else kwargs.get("goal", "")
        n = _n_from_goal(str(goal))

        if fmt is FilterOutput:
            return FakeRunResult(parsed=make_filter_output(n, passed=True, score=0.8))
        if fmt is ClassifyOutput:
            return FakeRunResult(parsed=ClassifyOutput(items=[
                ClassifyItemOutput(index=i, topics=["ai"], urgency="medium",
                                   info_type="news", confidence=0.9)
                for i in range(n)
            ]))
        if fmt is SummarizeOutput:
            return FakeRunResult(parsed=_SO(items=[
                SummarizeItemOutput(index=i, entities=[], sentiment="neutral",
                                    intent="inform", summary_short="s", summary_long="l")
                for i in range(n)
            ]))
        if fmt is CredibilityAssessOutput:
            return FakeRunResult(parsed=_CAO(items=[
                CredibilityItemOutput(index=i, credibility=CredibilityOutput())
                for i in range(n)
            ]))
        if fmt is IntegrateOutput:
            return FakeRunResult(parsed=make_integrate_output(n))
        if fmt is PersonalizeOutput:
            captured["personalize_goals"].append(str(goal))
            return FakeRunResult(parsed=make_personalize_output(n))
        if fmt is BriefingOverview:
            return FakeRunResult(parsed=BriefingOverview(executive_summary="merged"))
        raise ValueError(f"unexpected: {fmt}")

    runtime.run = AsyncMock(side_effect=_dispatch)
    add_batch_mock(runtime, _dispatch)
    return runtime


class TestFeedbackThreading:
    async def test_feedback_block_reaches_personalizer_goal(self):
        """feedback_examples flow into _personalize and appear in the goal text."""
        captured: dict = {}
        runtime = _goal_capturing_runtime(captured)
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(name="Ty", role="dev")

        feedback = [
            {"useful": True, "title": "Great agent paper", "comment": "loved it"},
            {"useful": False, "title": "Spammy crypto post", "comment": ""},
        ]
        items = [make_item(content="some AI agent breakthrough")]
        resp = await p.process(
            ProcessRequest(items=items, skip_prefilter=True),
            feedback_examples=feedback,
        )

        assert resp.status == "completed"
        assert captured["personalize_goals"], "personalizer was not invoked"
        goal = captured["personalize_goals"][0]
        # The 历史反馈 calibration block is present.
        assert "## 历史反馈" in goal
        assert "[有用] Great agent paper" in goal
        assert "loved it" in goal
        assert "[无用] Spammy crypto post" in goal

    async def test_no_feedback_omits_block(self):
        """With no feedback, the personalizer goal has no 历史反馈 block."""
        captured: dict = {}
        runtime = _goal_capturing_runtime(captured)
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(name="Ty", role="dev")

        items = [make_item(content="some AI agent breakthrough")]
        resp = await p.process(
            ProcessRequest(items=items, skip_prefilter=True),
            feedback_examples=None,
        )

        assert resp.status == "completed"
        assert captured["personalize_goals"], "personalizer was not invoked"
        assert "## 历史反馈" not in captured["personalize_goals"][0]

    async def test_build_feedback_block_caps_at_twelve(self):
        """_build_feedback_block includes at most 12 entries and escapes titles as data."""
        feedback = [
            {"useful": i % 2 == 0, "title": f"Item {i}", "comment": ""}
            for i in range(20)
        ]
        block = Pipeline._build_feedback_block(feedback)
        assert block.startswith("## 历史反馈")
        # 12 entries max (one bullet line each).
        assert block.count("\n- ") == 12

    async def test_build_feedback_block_empty(self):
        assert Pipeline._build_feedback_block(None) == ""
        assert Pipeline._build_feedback_block([]) == ""

    async def test_feedback_default_none_still_works(self):
        """process() without the feedback_examples kwarg works (back-compat)."""
        captured: dict = {}
        runtime = _goal_capturing_runtime(captured)
        p = _pipeline_with_mock(runtime)
        p._profile = UserProfile(name="Ty", role="dev")

        items = [make_item(content="AI agent news")]
        resp = await p.process(ProcessRequest(items=items, skip_prefilter=True))
        assert resp.status == "completed"
        assert "## 历史反馈" not in captured["personalize_goals"][0]


class TestDeepAnalyze:
    async def test_returns_analysis_text(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(
            return_value=FakeRunResult(parsed=None, success=True, output="## 核心详解\n这是一段深度分析。")
        )
        p = _pipeline_with_mock(runtime)
        text = await p.deep_analyze(
            title="T", source="S", url="https://e.com", content="正文内容", topics=["ai"],
        )
        assert "深度分析" in text
        # profile not loaded (autouse fixture returns None) — goal still built
        goal = runtime.run.call_args.args[0]
        assert "正文内容" in goal
        assert "Title: T" in goal

    async def test_content_truncated(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(
            return_value=FakeRunResult(parsed=None, success=True, output="ok")
        )
        p = _pipeline_with_mock(runtime)
        await p.deep_analyze(
            title="T", source="S", url="", content="x" * 50000,
        )
        goal = runtime.run.call_args.args[0]
        assert len(goal) < 50000

    async def test_run_failure_raises(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(return_value=FakeRunResult(parsed=None, success=False))
        p = _pipeline_with_mock(runtime)
        with pytest.raises(RuntimeError, match="Deep analysis"):
            await p.deep_analyze(title="T", source="S", url="", content="c")

    async def test_budget_exhausted_raises(self):
        # Budgets are per-request now: "exhausted" for a standalone call
        # means the configured cap leaves nothing to spend.
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        p = _pipeline_with_mock(runtime)
        p.config = Config(budget=BudgetConfig(max_cost_usd=0.0))
        with pytest.raises(RuntimeError, match="budget"):
            await p.deep_analyze(title="T", source="S", url="", content="c")

    async def test_think_tags_stripped(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(
            return_value=FakeRunResult(
                parsed=None, success=True,
                output="<think>推理过程</think>\n## 核心详解\n干净内容。",
            )
        )
        p = _pipeline_with_mock(runtime)
        text = await p.deep_analyze(title="T", source="S", url="", content="c")
        assert "<think>" not in text
        assert "干净内容" in text


class TestWeb3Summarize:
    _CATEGORIES = {
        "vuln": [{"title": "DeFi exploited", "source": "SlowMist", "summary": "协议被攻击", "credibility_score": 0.3}],
        "chain": [{"title": "Eth upgrade", "source": "Ethereum Blog", "summary": "主网升级", "credibility_score": 0.9}],
        "wallet": [],
        "tech": [],
    }

    async def test_returns_summary_text(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(
            return_value=FakeRunResult(parsed=None, success=True, output="## 概览\n本期总结内容。")
        )
        p = _pipeline_with_mock(runtime)
        text = await p.web3_summarize(self._CATEGORIES)
        assert "本期总结" in text
        goal = runtime.run.call_args.args[0]
        assert "DeFi exploited" in goal
        assert "（本期无条目）" in goal  # wallet/tech empty sections noted

    async def test_think_tags_stripped(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(
            return_value=FakeRunResult(parsed=None, success=True, output="<think>x</think>干净总结")
        )
        p = _pipeline_with_mock(runtime)
        text = await p.web3_summarize(self._CATEGORIES)
        assert "<think>" not in text

    async def test_failure_raises(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        runtime.run = AsyncMock(return_value=FakeRunResult(parsed=None, success=False))
        p = _pipeline_with_mock(runtime)
        with pytest.raises(RuntimeError, match="Web3 summary"):
            await p.web3_summarize(self._CATEGORIES)

    async def test_budget_exhausted_raises(self):
        runtime = AsyncMock()
        runtime.budget_remaining_usd = None
        p = _pipeline_with_mock(runtime)
        p.config = Config(budget=BudgetConfig(max_cost_usd=0.0))
        with pytest.raises(RuntimeError, match="budget"):
            await p.web3_summarize(self._CATEGORIES)


# ---------------------------------------------------------------------------
# _fix_parse_error — enum normalization must not mangle free text
# ---------------------------------------------------------------------------


class TestFixParseError:
    def test_enum_keys_are_normalized(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        raw = '{"urgency": "High", "sentiment": "Very Negative", "info_type": "News"}'
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data["urgency"] == "high"
        assert data["sentiment"] == "very_negative"
        assert data["info_type"] == "news"

    def test_free_text_is_left_untouched(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        raw = (
            '{"title": "Stateless MCP Has Recaptured My Interest", '
            '"url": "https://Example.com/SomePath?q=A B", '
            '"summary": "MCP 生态进入 stateless 时代 - 重大改动", '
            '"must_read": [{"title": "Keep My Spaces", "urgency": "Medium"}]}'
        )
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data["title"] == "Stateless MCP Has Recaptured My Interest"
        assert data["url"] == "https://Example.com/SomePath?q=A B"
        assert data["summary"] == "MCP 生态进入 stateless 时代 - 重大改动"
        assert data["must_read"][0]["title"] == "Keep My Spaces"
        assert data["must_read"][0]["urgency"] == "medium"

    def test_invalid_json_returns_none(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        assert _fix_parse_error("not json at all", ValueError("boom")) is None

    def test_think_blocks_stripped_before_extraction(self) -> None:
        """Reasoning-model <think> output must not confuse JSON extraction."""
        from messageinfra.pipeline import _fix_parse_error

        raw = (
            "<think>Let me analyze. The schema looks like {\"foo\": 1} but "
            "nested {{ braces }} here should be ignored entirely...</think>"
            '{"executive_summary": "真正的答案", "must_read": []}'
        )
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data is not None
        assert data["executive_summary"] == "真正的答案"

    def test_unclosed_think_block_returns_none_or_prior_json(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        assert _fix_parse_error("<think>truncated reasoning...", ValueError("boom")) is None

    def test_braces_inside_strings_do_not_truncate(self) -> None:
        """A '}' inside a string value must not end JSON extraction early —
        the old brace counter returned None for this stable, valid payload."""
        from messageinfra.pipeline import _fix_parse_error

        raw = '{"executive_summary":"Use } token","must_read":[]}'
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data is not None
        assert data["executive_summary"] == "Use } token"
        assert data["must_read"] == []

    def test_nested_template_braces_in_strings(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        raw = '{"a": "use {name} and }x{", "b": 1}'
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data == {"a": "use {name} and }x{", "b": 1}

    def test_escaped_quotes_and_braces_in_strings(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        raw = '{"summary": "she said \\"hi } there\\" loudly", "urgency": "High"}'
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data["summary"] == 'she said "hi } there" loudly'
        assert data["urgency"] == "high"  # enum normalization still applies

    def test_trailing_comma_with_brace_in_string(self) -> None:
        """Trailing-comma fallback still applies when raw_decode fails."""
        from messageinfra.pipeline import _fix_parse_error

        raw = '{"a": "x } y", "b": [1, 2,],}'
        data = _fix_parse_error(raw, ValueError("boom"))
        assert data == {"a": "x } y", "b": [1, 2]}

    def test_trailing_text_after_json_ignored(self) -> None:
        from messageinfra.pipeline import _fix_parse_error

        data = _fix_parse_error('{"a": 1} and some trailing prose', ValueError("boom"))
        assert data == {"a": 1}
