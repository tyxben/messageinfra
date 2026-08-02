"""Shared fixtures for messageinfra tests."""

from __future__ import annotations

import sys
import types
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Provide a lightweight arcana stub so the rest of the package can import
# without the real arcana-agent SDK needing to be installed / configured.
# ---------------------------------------------------------------------------

_arcana_stub = types.ModuleType("arcana")


def _tool_decorator(**kwargs):
    """No-op decorator that mimics @arcana.tool(...)."""
    def wrapper(fn):
        return fn
    return wrapper


class _FakeToolClass:
    """Mimics arcana.Tool(fn=..., when_to_use=..., ...)."""
    def __init__(self, fn=None, **kwargs):
        self.fn = fn
        self.__dict__.update(kwargs)


class _FakeRuntimeConfig:
    """Minimal stand-in for arcana.RuntimeConfig."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


_arcana_stub.tool = _tool_decorator
_arcana_stub.Tool = _FakeToolClass
_arcana_stub.Runtime = MagicMock  # will be overridden per-test when needed
_arcana_stub.Budget = MagicMock
_arcana_stub.RuntimeConfig = _FakeRuntimeConfig

# Only inject the stub if arcana is not already importable
if "arcana" not in sys.modules:
    sys.modules["arcana"] = _arcana_stub


from messageinfra.models import (  # noqa: E402
    Analysis,
    AnalyzeItemOutput,
    AnalyzeOutput,
    BriefingOverview,
    Classification,
    ClassifyItemOutput,
    ClassifyOutput,
    ClusterOutput,
    Credibility,
    CredibilityOutput,
    EmergingTopic,
    Entity,
    FilterItemOutput,
    FilterOutput,
    FilterResult,
    InfoItem,
    IntegrateOutput,
    IntegrationResult,
    PersonalizationItemOutput,
    PersonalizationResult,
    PersonalizeOutput,
    Prediction,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    Sentiment,
    TopicTrend,
    TrendReport,
    Urgency,
    UserProfile,
)


# ---------------------------------------------------------------------------
# Sample data factories
# ---------------------------------------------------------------------------


# Provider key env vars scrubbed in every test. Config.from_env() auto-loads
# the repo-root .env (real keys) into os.environ — without this guard any
# code path calling an LLM directly (e.g. the daily-summary narrative) would
# make real paid API calls during tests.
_PROVIDER_KEY_VARS = (
    "MESSAGEINFRA_API_KEY",
    "MESSAGEINFRA_PROVIDER_DEEPSEEK",
    "MESSAGEINFRA_PROVIDER_OPENAI",
    "MESSAGEINFRA_PROVIDER_ANTHROPIC",
    "MESSAGEINFRA_PROVIDER_MINIMAX",
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MINIMAX_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_real_llm_calls(monkeypatch):
    """Scrub provider keys and block repo .env loading so tests never call real LLM APIs."""
    for var in _PROVIDER_KEY_VARS:
        monkeypatch.delenv(var, raising=False)

    from pathlib import Path

    from messageinfra import config as _config_mod

    real_load = _config_mod._load_dotenv
    repo_env = (Path(_config_mod.__file__).resolve().parents[2] / ".env").resolve()

    def _guarded_load(path):
        # Block only the auto-detected repo .env (real keys); explicit
        # env_file= paths in config tests still load normally.
        if Path(path).resolve() == repo_env:
            return None
        return real_load(path)

    monkeypatch.setattr("messageinfra.config._load_dotenv", _guarded_load)


def make_item(
    source: str = "test",
    content: str = "Test content for processing.",
    title: str = "Test Title",
    url: str = "https://example.com/1",
    **kwargs,
) -> InfoItem:
    """Create a sample InfoItem with sensible defaults."""
    return InfoItem(source=source, content=content, title=title, url=url, **kwargs)


def make_processed_item(
    passed: bool = True,
    score: float = 0.8,
    content: str = "Test content",
    **kwargs,
) -> ProcessedItem:
    """Create a sample ProcessedItem."""
    item = make_item(content=content)
    return ProcessedItem(
        original=item,
        filter_result=FilterResult(passed=passed, score=score, reason="test"),
        **kwargs,
    )


def make_filter_output(n: int, passed: bool = True, score: float = 0.7) -> FilterOutput:
    """Build a FilterOutput for n items."""
    return FilterOutput(
        items=[
            FilterItemOutput(index=i, passed=passed, score=score, reason="ok")
            for i in range(n)
        ]
    )


def make_classify_output(n: int) -> ClassifyOutput:
    return ClassifyOutput(
        items=[
            ClassifyItemOutput(
                index=i,
                topics=["tech"],
                urgency="medium",
                info_type="news",
                confidence=0.9,
            )
            for i in range(n)
        ]
    )


def make_analyze_output(n: int) -> AnalyzeOutput:
    return AnalyzeOutput(
        items=[
            AnalyzeItemOutput(
                index=i,
                entities=[{"text": "Acme", "entity_type": "org"}],
                sentiment="positive",
                intent="inform",
                summary_short="Short summary",
                summary_long="Longer summary paragraph.",
                credibility=CredibilityOutput(
                    score=0.8,
                    level="likely_true",
                    source_reputation="reputable source",
                    evidence_quality="consistent with known facts",
                    red_flags=[],
                    reasoning="From a known reliable source",
                ),
            )
            for i in range(n)
        ]
    )


def make_integrate_output(n: int) -> IntegrateOutput:
    if n < 2:
        return IntegrateOutput(standalone_indices=list(range(n)))
    return IntegrateOutput(
        clusters=[
            ClusterOutput(
                cluster_id="cluster-0",
                item_indices=list(range(n)),
                unified_summary="Unified summary.",
            )
        ],
        standalone_indices=[],
    )


def make_personalize_output(n: int) -> PersonalizeOutput:
    return PersonalizeOutput(
        items=[
            PersonalizationItemOutput(
                index=i,
                relevance_score=0.8,
                priority=2,
                action="must_read",
                opinion="Relevant to your work.",
                connection="Relates to arcana development.",
            )
            for i in range(n)
        ],
        briefing=BriefingOverview(
            executive_summary="Key developments in AI this period.",
            key_trends=["Agent frameworks gaining traction"],
            action_items=["Review TurboQuant paper"],
        ),
    )


# ---------------------------------------------------------------------------
# Mock arcana runtime helper
# ---------------------------------------------------------------------------


class FakeRunResult:
    """Mimics arcana RunResult (v0.1.0b10+).

    - output: raw output (always present)
    - parsed: validated Pydantic model when response_format is used
    - success: whether the run succeeded
    """

    def __init__(self, parsed=None, success: bool = True, output=None):
        self.parsed = parsed
        self.output = output or (parsed.model_dump_json() if parsed and hasattr(parsed, "model_dump_json") else str(parsed))
        self.success = success


class FakeBatchResult:
    """Mimics arcana BatchResult for run_batch() calls."""

    def __init__(self, results):
        self.results = results
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.succeeded = sum(1 for r in results if r.success)
        self.failed = len(results) - self.succeeded


def add_batch_mock(runtime, side_effect_fn):
    """Add a run_batch mock to *runtime* that routes each task through *side_effect_fn*.

    *side_effect_fn* should have the same signature as runtime.run — i.e.
    ``async def _side_effect(*args, **kwargs)`` dispatching on
    ``kwargs["response_format"]``.
    """

    async def _batch_side_effect(tasks, *, concurrency=5):
        results = []
        for task in tasks:
            task_copy = dict(task)
            goal = task_copy.pop("goal", "")
            try:
                r = await side_effect_fn(goal, **task_copy)
                results.append(r)
            except Exception:
                results.append(FakeRunResult(parsed=None, success=False))
        return FakeBatchResult(results)

    runtime.run_batch = AsyncMock(side_effect=_batch_side_effect)


def build_mock_runtime(
    filter_output=None,
    classify_output=None,
    analyze_output=None,
    integrate_output=None,
    personalize_output=None,
    side_effect=None,
):
    """Return an AsyncMock that mimics arcana.Runtime (v0.1.0b10+).

    If *side_effect* is given it overrides everything (e.g. Exception).
    Otherwise calls are dispatched based on the *response_format* kwarg
    passed by the pipeline.
    """
    runtime = AsyncMock()

    # Budget query properties
    runtime.budget_remaining_usd = None  # No limit by default
    runtime.budget_used_usd = 0.0
    runtime.tokens_remaining = None
    runtime.tokens_used = 0

    if side_effect is not None:
        runtime.run = AsyncMock(side_effect=side_effect)

        async def _failing_batch(tasks, *, concurrency=5):
            results = []
            for _ in tasks:
                results.append(FakeRunResult(parsed=None, success=False))
            return FakeBatchResult(results)

        runtime.run_batch = AsyncMock(side_effect=_failing_batch)
        return runtime

    def _count_items_in_goal(goal: str) -> int:
        """Extract item count from goal text like 'Filter the following 3 information items'."""
        import re
        m = re.search(r"following (\d+) information items", goal)
        return int(m.group(1)) if m else 3

    async def _dispatch(*args, **kwargs):
        from messageinfra.models import SummarizeOutput, SummarizeItemOutput
        from messageinfra.models import CredibilityAssessOutput, CredibilityItemOutput, CredibilityOutput as CredOutModel

        fmt = kwargs.get("response_format")
        # Detect item count from goal text (for batch chunks)
        goal = args[0] if args else kwargs.get("goal", "")
        n = _count_items_in_goal(str(goal))

        if fmt is FilterOutput:
            if filter_output:
                # If filter_output has exactly the items to return (partial test), use as-is
                if len(filter_output.items) < n:
                    return FakeRunResult(parsed=filter_output)
                # Re-index for chunk size
                return FakeRunResult(parsed=FilterOutput(items=[
                    FilterItemOutput(index=i, passed=filter_output.items[0].passed,
                                     score=filter_output.items[0].score, reason=filter_output.items[0].reason)
                    for i in range(n)
                ]))
            return FakeRunResult(parsed=None, success=False)
        if fmt is ClassifyOutput:
            if classify_output:
                return FakeRunResult(parsed=ClassifyOutput(items=[
                    ClassifyItemOutput(index=i, topics=classify_output.items[0].topics,
                                       urgency=classify_output.items[0].urgency,
                                       info_type=classify_output.items[0].info_type,
                                       confidence=classify_output.items[0].confidence)
                    for i in range(n)
                ]))
            return FakeRunResult(parsed=None, success=False)
        if fmt is AnalyzeOutput:
            return FakeRunResult(parsed=analyze_output)
        if fmt is SummarizeOutput:
            template = analyze_output.items[0] if analyze_output and analyze_output.items else None
            return FakeRunResult(parsed=SummarizeOutput(items=[
                SummarizeItemOutput(
                    index=i,
                    entities=template.entities if template else [],
                    sentiment=template.sentiment if template else "neutral",
                    intent=template.intent if template else "",
                    summary_short=template.summary_short if template else "",
                    summary_long=template.summary_long if template else "",
                ) for i in range(n)
            ]))
        if fmt is CredibilityAssessOutput:
            template = analyze_output.items[0] if analyze_output and analyze_output.items else None
            return FakeRunResult(parsed=CredibilityAssessOutput(items=[
                CredibilityItemOutput(
                    index=i,
                    credibility=template.credibility if template else CredOutModel(),
                ) for i in range(n)
            ]))
        if fmt is IntegrateOutput:
            return FakeRunResult(parsed=integrate_output)
        if fmt is PersonalizeOutput:
            if personalize_output:
                return FakeRunResult(parsed=personalize_output)
            return FakeRunResult(parsed=None, success=False)
        if fmt is BriefingOverview:
            # Briefing merge call — return the first briefing from the goal JSON
            return FakeRunResult(parsed=BriefingOverview(executive_summary="merged"), success=True)
        raise ValueError(f"Unexpected response_format: {fmt}")

    runtime.run = AsyncMock(side_effect=_dispatch)

    # Mock run_batch: processes each task dict through _dispatch
    async def _batch_dispatch(tasks, *, concurrency=5):
        results = []
        for task in tasks:
            task_copy = dict(task)
            goal = task_copy.pop("goal", "")
            try:
                r = await _dispatch(goal, **task_copy)
                results.append(r)
            except Exception:
                results.append(FakeRunResult(parsed=None, success=False))
        return FakeBatchResult(results)

    runtime.run_batch = AsyncMock(side_effect=_batch_dispatch)
    return runtime


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_profile_autoload(monkeypatch):
    """Prevent Pipeline from auto-loading profile.yaml from CWD during tests."""
    monkeypatch.setattr("messageinfra.pipeline.load_profile", lambda path=None: None)


@pytest.fixture()
def sample_items():
    """Return a list of 3 diverse InfoItems."""
    return [
        make_item(source="rss", content="Breaking news about AI advances.", title="AI News"),
        make_item(source="rest", content="Quarterly earnings report for Acme Corp.", title="Earnings"),
        make_item(source="rss", content="New open source tool released.", title="OSS Release"),
    ]


@pytest.fixture()
def single_item():
    return make_item()


@pytest.fixture()
def tmp_db_path(tmp_path):
    """Return a temporary database path."""
    return str(tmp_path / "test.db")
