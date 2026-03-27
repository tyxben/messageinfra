"""Tests for messageinfra.models — validation, serialization, edge cases."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from messageinfra.models import (
    Analysis,
    Classification,
    ClusterOutput,
    Entity,
    FilterItemOutput,
    FilterOutput,
    FilterResult,
    InfoItem,
    InfoType,
    IntegrateOutput,
    IntegrationResult,
    ProcessedItem,
    ProcessRequest,
    ProcessResponse,
    ProcessStats,
    Sentiment,
    Urgency,
)


# ---------------------------------------------------------------------------
# InfoItem
# ---------------------------------------------------------------------------


class TestInfoItem:
    def test_basic_creation(self):
        item = InfoItem(source="rss", content="Hello world")
        assert item.source == "rss"
        assert item.content == "Hello world"
        assert item.title == ""
        assert item.url == ""
        assert isinstance(item.timestamp, datetime)

    def test_content_hash_deterministic(self):
        item = InfoItem(source="x", content="same content")
        assert item.content_hash == item.content_hash
        assert len(item.content_hash) == 32

    def test_content_hash_differs_for_different_content(self):
        a = InfoItem(source="x", content="alpha")
        b = InfoItem(source="x", content="beta")
        assert a.content_hash != b.content_hash

    def test_content_hash_same_for_identical_content(self):
        a = InfoItem(source="a", content="same")
        b = InfoItem(source="b", content="same")
        assert a.content_hash == b.content_hash

    def test_unicode_content(self):
        item = InfoItem(source="u", content="Emoji: \U0001f600 CJK: \u4f60\u597d")
        assert "\U0001f600" in item.content
        assert len(item.content_hash) == 32

    def test_empty_content(self):
        item = InfoItem(source="e", content="")
        assert item.content_hash  # still produces a hash

    def test_metadata_defaults_to_empty_dict(self):
        item = InfoItem(source="s", content="c")
        assert item.metadata == {}

    def test_metadata_round_trip(self):
        item = InfoItem(source="s", content="c", metadata={"key": [1, 2, 3]})
        dumped = item.model_dump_json()
        restored = InfoItem.model_validate_json(dumped)
        assert restored.metadata == {"key": [1, 2, 3]}

    def test_serialization_round_trip(self):
        item = InfoItem(
            source="rss",
            content="test",
            title="T",
            url="http://x.com",
            metadata={"a": 1},
        )
        data = json.loads(item.model_dump_json())
        restored = InfoItem(**data)
        assert restored.source == item.source
        assert restored.content == item.content


# ---------------------------------------------------------------------------
# FilterResult — score boundaries
# ---------------------------------------------------------------------------


class TestFilterResult:
    def test_valid_score_at_zero(self):
        fr = FilterResult(passed=False, score=0.0)
        assert fr.score == 0.0

    def test_valid_score_at_one(self):
        fr = FilterResult(passed=True, score=1.0)
        assert fr.score == 1.0

    def test_valid_score_at_threshold(self):
        fr = FilterResult(passed=True, score=0.3)
        assert fr.score == 0.3

    def test_score_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            FilterResult(passed=False, score=-0.01)

    def test_score_above_one_rejected(self):
        with pytest.raises(ValidationError):
            FilterResult(passed=True, score=1.01)

    def test_missing_passed_rejected(self):
        with pytest.raises(ValidationError):
            FilterResult(score=0.5)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Classification — enum validation
# ---------------------------------------------------------------------------


class TestClassification:
    def test_default_values(self):
        c = Classification()
        assert c.urgency == Urgency.LOW
        assert c.info_type == InfoType.OTHER
        assert c.confidence == 0.0
        assert c.topics == []

    def test_invalid_urgency_rejected(self):
        with pytest.raises(ValidationError):
            Classification(urgency="critical")  # not a valid Urgency

    def test_invalid_info_type_rejected(self):
        with pytest.raises(ValidationError):
            Classification(info_type="spam")  # not a valid InfoType

    def test_confidence_out_of_range(self):
        with pytest.raises(ValidationError):
            Classification(confidence=1.5)

    def test_string_enum_accepted(self):
        c = Classification(urgency="high", info_type="news")
        assert c.urgency == Urgency.HIGH
        assert c.info_type == InfoType.NEWS


# ---------------------------------------------------------------------------
# Analysis / Entity
# ---------------------------------------------------------------------------


class TestAnalysis:
    def test_default_sentiment(self):
        a = Analysis()
        assert a.sentiment == Sentiment.NEUTRAL
        assert a.entities == []

    def test_invalid_sentiment(self):
        with pytest.raises(ValidationError):
            Analysis(sentiment="angry")

    def test_with_entities(self):
        a = Analysis(entities=[Entity(text="Bob", entity_type="person")])
        assert len(a.entities) == 1
        assert a.entities[0].text == "Bob"


# ---------------------------------------------------------------------------
# ProcessRequest — threshold boundaries
# ---------------------------------------------------------------------------


class TestProcessRequest:
    def test_default_threshold(self):
        req = ProcessRequest(items=[])
        assert req.filter_threshold == 0.3

    def test_threshold_at_zero(self):
        req = ProcessRequest(items=[], filter_threshold=0.0)
        assert req.filter_threshold == 0.0

    def test_threshold_at_one(self):
        req = ProcessRequest(items=[], filter_threshold=1.0)
        assert req.filter_threshold == 1.0

    def test_threshold_negative_rejected(self):
        with pytest.raises(ValidationError):
            ProcessRequest(items=[], filter_threshold=-0.1)

    def test_threshold_above_one_rejected(self):
        with pytest.raises(ValidationError):
            ProcessRequest(items=[], filter_threshold=1.1)

    def test_skip_flags_default_false(self):
        req = ProcessRequest(items=[])
        assert req.skip_analysis is False
        assert req.skip_integration is False


# ---------------------------------------------------------------------------
# ProcessedItem / ProcessResponse / ProcessStats
# ---------------------------------------------------------------------------


class TestProcessedItem:
    def test_auto_id(self):
        item = ProcessedItem(
            original=InfoItem(source="s", content="c"),
            filter_result=FilterResult(passed=True, score=0.5),
        )
        assert len(item.id) == 12

    def test_optional_fields_none(self):
        item = ProcessedItem(
            original=InfoItem(source="s", content="c"),
            filter_result=FilterResult(passed=True, score=0.5),
        )
        assert item.classification is None
        assert item.analysis is None
        assert item.integration is None


class TestProcessResponse:
    def test_defaults(self):
        resp = ProcessResponse()
        assert resp.status == "completed"
        assert resp.results == []
        assert resp.stats.total == 0


class TestProcessStats:
    def test_defaults(self):
        s = ProcessStats()
        assert s.total == 0
        assert s.filtered_in == 0
        assert s.filtered_out == 0
        assert s.processing_time_ms == 0


# ---------------------------------------------------------------------------
# IntegrationResult / IntegrateOutput
# ---------------------------------------------------------------------------


class TestIntegrationModels:
    def test_integration_result_defaults(self):
        ir = IntegrationResult()
        assert ir.cluster_id == ""
        assert ir.related_item_ids == []

    def test_integrate_output_empty_clusters(self):
        io = IntegrateOutput()
        assert io.clusters == []
        assert io.standalone_indices == []

    def test_cluster_output(self):
        co = ClusterOutput(cluster_id="c1", item_indices=[0, 1], unified_summary="s")
        assert co.cluster_id == "c1"
        assert co.item_indices == [0, 1]


# ---------------------------------------------------------------------------
# FilterOutput / FilterItemOutput
# ---------------------------------------------------------------------------


class TestFilterOutput:
    def test_filter_item_score_boundary(self):
        fi = FilterItemOutput(index=0, passed=True, score=0.0)
        assert fi.score == 0.0
        fi2 = FilterItemOutput(index=0, passed=True, score=1.0)
        assert fi2.score == 1.0

    def test_filter_item_score_out_of_range(self):
        with pytest.raises(ValidationError):
            FilterItemOutput(index=0, passed=True, score=1.5)

    def test_filter_output_with_items(self):
        fo = FilterOutput(
            items=[FilterItemOutput(index=i, passed=True, score=0.5) for i in range(3)]
        )
        assert len(fo.items) == 3
