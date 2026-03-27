"""Tests for Credibility and CredibilityOutput models, and credibility in the pipeline."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from messageinfra.config import Config
from messageinfra.models import (
    Analysis,
    AnalyzeItemOutput,
    AnalyzeOutput,
    ClassifyOutput,
    Credibility,
    CredibilityAssessOutput,
    CredibilityOutput,
    Entity,
    FilterOutput,
    FilterResult,
    InfoItem,
    IntegrateOutput,
    ProcessedItem,
    ProcessRequest,
    Sentiment,
    SummarizeOutput,
)
from messageinfra.pipeline import Pipeline

from .conftest import (
    FakeRunResult,
    add_batch_mock,
    build_mock_runtime,
    make_analyze_output,
    make_classify_output,
    make_filter_output,
    make_integrate_output,
    make_item,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pipeline_with_mock(runtime_mock) -> Pipeline:
    cfg = Config()
    p = Pipeline(cfg)
    p._runtime = runtime_mock
    return p


# ---------------------------------------------------------------------------
# Credibility model
# ---------------------------------------------------------------------------


class TestCredibilityModel:
    def test_default_values(self):
        c = Credibility()
        assert c.score == 0.5
        assert c.level == "unknown"
        assert c.source_reputation == ""
        assert c.evidence_quality == ""
        assert c.red_flags == []
        assert c.reasoning == ""

    def test_with_all_fields(self):
        c = Credibility(
            score=0.9,
            level="verified",
            source_reputation="highly reputable",
            evidence_quality="strong corroboration",
            red_flags=["minor inconsistency"],
            reasoning="Source is a well-known authority",
        )
        assert c.score == 0.9
        assert c.level == "verified"
        assert c.source_reputation == "highly reputable"
        assert c.evidence_quality == "strong corroboration"
        assert c.red_flags == ["minor inconsistency"]
        assert c.reasoning == "Source is a well-known authority"

    def test_score_at_zero(self):
        c = Credibility(score=0.0)
        assert c.score == 0.0

    def test_score_at_one(self):
        c = Credibility(score=1.0)
        assert c.score == 1.0

    def test_score_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            Credibility(score=-0.1)

    def test_score_above_one_rejected(self):
        with pytest.raises(ValidationError):
            Credibility(score=1.1)

    def test_red_flags_as_list(self):
        c = Credibility(red_flags=["flag1", "flag2", "flag3"])
        assert len(c.red_flags) == 3
        assert "flag1" in c.red_flags

    def test_level_values(self):
        """Credibility level accepts any string, but we check typical values."""
        for level in ["verified", "likely_true", "uncertain", "suspicious", "likely_false", "unknown"]:
            c = Credibility(level=level)
            assert c.level == level

    def test_serialization_round_trip(self):
        c = Credibility(
            score=0.75,
            level="likely_true",
            red_flags=["outdated source"],
            reasoning="Mostly reliable",
        )
        dumped = c.model_dump_json()
        restored = Credibility.model_validate_json(dumped)
        assert restored.score == c.score
        assert restored.level == c.level
        assert restored.red_flags == c.red_flags


# ---------------------------------------------------------------------------
# CredibilityOutput model
# ---------------------------------------------------------------------------


class TestCredibilityOutputModel:
    def test_default_values(self):
        co = CredibilityOutput()
        assert co.score == 0.5
        assert co.level == "unknown"
        assert co.source_reputation == ""
        assert co.evidence_quality == ""
        assert co.red_flags == []
        assert co.reasoning == ""

    def test_with_all_fields(self):
        co = CredibilityOutput(
            score=0.2,
            level="suspicious",
            source_reputation="unknown source",
            evidence_quality="no corroboration",
            red_flags=["sensational headline", "no citations"],
            reasoning="Multiple red flags present",
        )
        assert co.score == 0.2
        assert co.level == "suspicious"
        assert len(co.red_flags) == 2

    def test_score_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            CredibilityOutput(score=-0.01)

    def test_score_above_one_rejected(self):
        with pytest.raises(ValidationError):
            CredibilityOutput(score=1.01)


# ---------------------------------------------------------------------------
# Analysis now includes credibility
# ---------------------------------------------------------------------------


class TestAnalysisCredibility:
    def test_analysis_default_credibility(self):
        a = Analysis()
        assert isinstance(a.credibility, Credibility)
        assert a.credibility.score == 0.5
        assert a.credibility.level == "unknown"

    def test_analysis_with_credibility(self):
        cred = Credibility(score=0.95, level="verified", reasoning="Trusted source")
        a = Analysis(credibility=cred)
        assert a.credibility.score == 0.95
        assert a.credibility.level == "verified"

    def test_analysis_serialization_includes_credibility(self):
        cred = Credibility(score=0.7, level="likely_true", red_flags=["minor concern"])
        a = Analysis(credibility=cred)
        dumped = a.model_dump()
        assert "credibility" in dumped
        assert dumped["credibility"]["score"] == 0.7
        assert dumped["credibility"]["red_flags"] == ["minor concern"]


# ---------------------------------------------------------------------------
# Pipeline _analyze returns credibility (mock runtime)
# ---------------------------------------------------------------------------


class TestPipelineCredibility:
    async def test_analyze_returns_credibility(self):
        """When analyzer agent succeeds, credibility is populated on Analysis."""
        items = [make_item()]
        analyze_output = AnalyzeOutput(
            items=[
                AnalyzeItemOutput(
                    index=0,
                    entities=[{"text": "OpenAI", "entity_type": "org"}],
                    sentiment="positive",
                    intent="inform",
                    summary_short="AI breakthrough",
                    summary_long="A detailed summary about AI.",
                    credibility=CredibilityOutput(
                        score=0.85,
                        level="likely_true",
                        source_reputation="well-known tech company",
                        evidence_quality="consistent with public data",
                        red_flags=[],
                        reasoning="From a reputable source with verifiable claims",
                    ),
                )
            ]
        )
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.9),
            classify_output=make_classify_output(1),
            analyze_output=analyze_output,
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        analysis = resp.results[0].analysis
        assert analysis is not None
        assert analysis.credibility.score == 0.85
        assert analysis.credibility.level == "likely_true"
        assert analysis.credibility.source_reputation == "well-known tech company"
        assert analysis.credibility.red_flags == []

    async def test_analyze_fallback_has_default_credibility(self):
        """When analyze agent fails, the fallback Analysis has default Credibility."""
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

        analysis = resp.results[0].analysis
        assert analysis is not None
        # Default credibility from Analysis() fallback
        assert analysis.credibility.score == 0.5
        assert analysis.credibility.level == "unknown"
        assert analysis.credibility.red_flags == []

    async def test_full_pipeline_credibility_chain(self):
        """End-to-end: credibility flows from analyzer output through to ProcessedItem."""
        items = [make_item(content="Important news about AI safety.")]
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.9),
            classify_output=make_classify_output(1),
            analyze_output=make_analyze_output(1),
            integrate_output=make_integrate_output(1),
        )
        p = _pipeline_with_mock(runtime)
        resp = await p.process(ProcessRequest(items=items))

        result = resp.results[0]
        assert isinstance(result, ProcessedItem)
        assert result.analysis is not None
        assert result.analysis.credibility is not None
        # make_analyze_output sets credibility score=0.8, level="likely_true"
        assert result.analysis.credibility.score == 0.8
        assert result.analysis.credibility.level == "likely_true"


# ---------------------------------------------------------------------------
# ProcessedItem with full credibility chain
# ---------------------------------------------------------------------------


class TestProcessedItemCredibility:
    def test_processed_item_with_credibility(self):
        """A ProcessedItem can hold full credibility data through Analysis."""
        cred = Credibility(
            score=0.3,
            level="suspicious",
            source_reputation="unknown blog",
            evidence_quality="no citations",
            red_flags=["sensational language", "anonymous source", "no date"],
            reasoning="Multiple indicators of low credibility",
        )
        analysis = Analysis(
            summary_short="A dubious claim",
            credibility=cred,
        )
        pi = ProcessedItem(
            original=make_item(content="Dubious claim content"),
            filter_result=FilterResult(passed=True, score=0.6),
            analysis=analysis,
        )
        assert pi.analysis.credibility.score == 0.3
        assert pi.analysis.credibility.level == "suspicious"
        assert len(pi.analysis.credibility.red_flags) == 3

    def test_processed_item_serialization_with_credibility(self):
        cred = Credibility(score=0.8, level="likely_true")
        analysis = Analysis(credibility=cred)
        pi = ProcessedItem(
            original=make_item(),
            filter_result=FilterResult(passed=True, score=0.7),
            analysis=analysis,
        )
        dumped = pi.model_dump()
        assert dumped["analysis"]["credibility"]["score"] == 0.8
        assert dumped["analysis"]["credibility"]["level"] == "likely_true"
