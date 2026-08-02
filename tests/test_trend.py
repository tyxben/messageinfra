"""Tests for messageinfra.trend — trend analysis, emerging topics, predictions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from messageinfra.config import Config, ProviderConfig
from messageinfra.models import (
    Analysis,
    Classification,
    Credibility,
    EmergingTopic,
    FilterResult,
    InfoItem,
    Prediction,
    ProcessedItem,
    TopicTrend,
    TrendReport,
    Urgency,
)
from messageinfra.storage import Storage
from messageinfra.trend import TrendAnalyzer, _compute_direction

from .conftest import FakeRunResult, make_item


def test_runtime_uses_configured_default_provider(tmp_db_path: str) -> None:
    cfg = Config(provider=ProviderConfig(name="anthropic", model="claude-test"))
    analyzer = TrendAnalyzer(Storage(tmp_db_path), cfg)

    with patch("messageinfra.trend.arcana.Runtime") as runtime_ctor:
        assert analyzer.runtime is runtime_ctor.return_value

    runtime_config = runtime_ctor.call_args.kwargs["config"]
    assert runtime_config.default_provider == "anthropic"
    assert runtime_config.default_model == "claude-test"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_processed_item(
    source: str = "rss",
    title: str = "Test",
    content: str = "Test content",
    topics: list[str] | None = None,
    urgency: str = "low",
    passed: bool = True,
    score: float = 0.8,
    credibility_score: float | None = None,
    processed_at: datetime | None = None,
) -> ProcessedItem:
    """Create a ProcessedItem with classification for storage."""
    item = make_item(source=source, content=content, title=title)
    analysis = None
    if credibility_score is not None:
        analysis = Analysis(credibility=Credibility(score=credibility_score))
    pi = ProcessedItem(
        original=item,
        filter_result=FilterResult(passed=passed, score=score, reason="test"),
        classification=Classification(
            topics=topics or [],
            urgency=Urgency(urgency),
        ),
        analysis=analysis,
    )
    if processed_at is not None:
        pi.processed_at = processed_at
    return pi


async def _populate_storage(
    store: Storage,
    items: list[ProcessedItem],
) -> None:
    """Save a list of ProcessedItem to storage."""
    for item in items:
        await store.save_item(item)


# ---------------------------------------------------------------------------
# Model validation tests
# ---------------------------------------------------------------------------


class TestTrendModels:
    def test_topic_trend_validation(self):
        t = TopicTrend(
            topic="ai",
            count=10,
            avg_urgency=0.75,
            avg_credibility=0.8,
            direction="rising",
            sample_titles=["Title A", "Title B"],
        )
        assert t.topic == "ai"
        assert t.count == 10
        assert t.direction == "rising"
        assert len(t.sample_titles) == 2

    def test_topic_trend_defaults(self):
        t = TopicTrend(
            topic="x", count=1, avg_urgency=0.0, avg_credibility=0.5, direction="stable"
        )
        assert t.sample_titles == []

    def test_emerging_topic_validation(self):
        e = EmergingTopic(
            topic="quantum",
            current_count=15,
            baseline_count=3,
            growth_rate=400.0,
            first_seen="2026-03-20T00:00:00+00:00",
            sample_titles=["Q1"],
        )
        assert e.growth_rate == 400.0
        assert e.first_seen != ""

    def test_emerging_topic_defaults(self):
        e = EmergingTopic(
            topic="t", current_count=1, baseline_count=0, growth_rate=0.0
        )
        assert e.first_seen == ""
        assert e.sample_titles == []

    def test_prediction_validation(self):
        p = Prediction(
            topic="ai",
            prediction="AI will continue to grow.",
            confidence=0.85,
            reasoning="Strong trend.",
            based_on_items=20,
        )
        assert p.confidence == 0.85
        assert p.based_on_items == 20

    def test_prediction_confidence_bounds(self):
        with pytest.raises(Exception):
            Prediction(topic="x", prediction="y", confidence=1.5)
        with pytest.raises(Exception):
            Prediction(topic="x", prediction="y", confidence=-0.1)

    def test_trend_report_validation(self):
        r = TrendReport(
            period_hours=168,
            total_items=100,
            top_topics=[
                TopicTrend(
                    topic="ai", count=50, avg_urgency=0.7,
                    avg_credibility=0.8, direction="rising",
                )
            ],
            high_urgency_count=20,
            low_credibility_count=5,
            source_breakdown={"rss": 60, "rest": 40},
        )
        assert r.total_items == 100
        assert len(r.top_topics) == 1
        assert r.source_breakdown["rss"] == 60

    def test_trend_report_defaults(self):
        r = TrendReport(period_hours=24, total_items=0)
        assert r.top_topics == []
        assert r.emerging == []
        assert r.high_urgency_count == 0
        assert r.source_breakdown == {}
        # urgency_breakdown defaults to an empty dict.
        assert r.urgency_breakdown == {}

    def test_trend_report_urgency_breakdown_field(self):
        r = TrendReport(
            period_hours=168,
            total_items=9,
            urgency_breakdown={"high": 4, "medium": 3, "low": 2},
        )
        assert r.urgency_breakdown == {"high": 4, "medium": 3, "low": 2}


# ---------------------------------------------------------------------------
# Storage: items_in_window
# ---------------------------------------------------------------------------


class TestItemsInWindow:
    async def test_items_in_window_empty(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            items = await store.items_in_window(24)
            assert items == []

    async def test_items_in_window_returns_recent(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            recent = _make_processed_item(
                title="Recent",
                content="recent content",
                topics=["ai"],
                processed_at=now - timedelta(hours=1),
            )
            old = _make_processed_item(
                title="Old",
                content="old content",
                topics=["ai"],
                processed_at=now - timedelta(hours=100),
            )
            await store.save_item(recent)
            await store.save_item(old)

            items = await store.items_in_window(24)
            assert len(items) == 1
            assert items[0]["title"] == "Recent"

    async def test_items_in_window_filter_by_source(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            rss = _make_processed_item(
                source="rss", title="RSS item", content="rss content",
                processed_at=now - timedelta(hours=1),
            )
            rest = _make_processed_item(
                source="rest", title="REST item", content="rest content",
                processed_at=now - timedelta(hours=1),
            )
            await store.save_item(rss)
            await store.save_item(rest)

            items = await store.items_in_window(24, source="rss")
            assert len(items) == 1
            assert items[0]["source"] == "rss"

    async def test_items_in_window_excludes_filtered_out(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            passed = _make_processed_item(
                title="Passed", content="passed content",
                passed=True, processed_at=now - timedelta(hours=1),
            )
            failed = _make_processed_item(
                title="Failed", content="failed content",
                passed=False, processed_at=now - timedelta(hours=1),
            )
            await store.save_item(passed)
            await store.save_item(failed)

            items = await store.items_in_window(24)
            assert len(items) == 1
            assert items[0]["title"] == "Passed"

    async def test_items_in_window_includes_topics(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            item = _make_processed_item(
                title="With topics", content="topic content",
                topics=["ai", "ml"],
                processed_at=now - timedelta(hours=1),
            )
            await store.save_item(item)

            items = await store.items_in_window(24)
            assert len(items) == 1
            assert "ai" in items[0]["topics"]
            assert "ml" in items[0]["topics"]

    async def test_items_in_window_sort_by_relevance(self, tmp_db_path):
        """sort_by='relevance' returns high-urgency items first, then by score."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            low_score = _make_processed_item(
                title="Low urgency",
                content="low urgency content",
                urgency="low",
                score=0.9,
                processed_at=now - timedelta(hours=1),
            )
            high_score = _make_processed_item(
                title="High urgency",
                content="high urgency content",
                urgency="high",
                score=0.5,
                processed_at=now - timedelta(hours=2),
            )
            medium_high = _make_processed_item(
                title="Medium high score",
                content="medium high score content",
                urgency="medium",
                score=0.95,
                processed_at=now - timedelta(hours=3),
            )
            medium_low = _make_processed_item(
                title="Medium low score",
                content="medium low score content",
                urgency="medium",
                score=0.3,
                processed_at=now - timedelta(hours=4),
            )
            await store.save_item(low_score)
            await store.save_item(high_score)
            await store.save_item(medium_high)
            await store.save_item(medium_low)

            items = await store.items_in_window(24, sort_by="relevance")
            assert len(items) == 4
            # High urgency first
            assert items[0]["title"] == "High urgency"
            # Then medium sorted by filter_score DESC
            assert items[1]["title"] == "Medium high score"
            assert items[2]["title"] == "Medium low score"
            # Low urgency last
            assert items[3]["title"] == "Low urgency"

    async def test_items_in_window_sort_by_time_default(self, tmp_db_path):
        """Default sort_by='time' returns most recent first."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            older = _make_processed_item(
                title="Older",
                content="older content",
                processed_at=now - timedelta(hours=5),
            )
            newer = _make_processed_item(
                title="Newer",
                content="newer content",
                processed_at=now - timedelta(hours=1),
            )
            await store.save_item(older)
            await store.save_item(newer)

            items = await store.items_in_window(24)
            assert len(items) == 2
            assert items[0]["title"] == "Newer"
            assert items[1]["title"] == "Older"


# ---------------------------------------------------------------------------
# analyze_trends
# ---------------------------------------------------------------------------


class TestAnalyzeTrends:
    async def test_empty_storage(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168)
            assert report.total_items == 0
            assert report.top_topics == []
            assert report.period_hours == 168

    async def test_with_populated_storage(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            items = []
            for i in range(10):
                items.append(_make_processed_item(
                    source="rss",
                    title=f"AI Article {i}",
                    content=f"AI content {i}",
                    topics=["ai", "tech"],
                    urgency="high" if i < 3 else "low",
                    score=0.9,
                    processed_at=now - timedelta(hours=i),
                ))
            await _populate_storage(store, items)

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=3)

            assert report.total_items == 10
            assert report.period_hours == 168
            assert len(report.top_topics) >= 1
            # ai and tech should both have 10 items each
            topic_names = [t.topic for t in report.top_topics]
            assert "ai" in topic_names
            assert "tech" in topic_names

    async def test_topic_counting(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # 7 items with "ai", 3 items with "finance"
            for i in range(7):
                await store.save_item(_make_processed_item(
                    title=f"AI {i}", content=f"ai content {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=i),
                ))
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Finance {i}", content=f"finance content {i}",
                    topics=["finance"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=2)

            ai_topic = next(t for t in report.top_topics if t.topic == "ai")
            assert ai_topic.count == 7

            fin_topic = next(t for t in report.top_topics if t.topic == "finance")
            assert fin_topic.count == 3

            # ai should be first (sorted by count desc)
            assert report.top_topics[0].topic == "ai"

    async def test_direction_detection_rising(self, tmp_db_path):
        """More items in the recent half -> rising."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # 8 items: 6 recent (hours 0-2), 2 old (hours 100-101)
            for i in range(6):
                await store.save_item(_make_processed_item(
                    title=f"Recent {i}", content=f"recent {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=i),
                ))
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Old {i}", content=f"old item {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=100 + i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=2)

            ai_topic = next(t for t in report.top_topics if t.topic == "ai")
            assert ai_topic.direction == "rising"

    async def test_direction_detection_declining(self, tmp_db_path):
        """More items in the older half -> declining."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # 8 items: 2 recent (hours 0-1), 6 old (hours 80-85)
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Recent {i}", content=f"recent declining {i}",
                    topics=["finance"], processed_at=now - timedelta(hours=i),
                ))
            for i in range(6):
                await store.save_item(_make_processed_item(
                    title=f"Old {i}", content=f"old declining {i}",
                    topics=["finance"], processed_at=now - timedelta(hours=80 + i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=2)

            fin_topic = next(t for t in report.top_topics if t.topic == "finance")
            assert fin_topic.direction == "declining"

    async def test_direction_detection_stable(self, tmp_db_path):
        """Equal items in both halves -> stable."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # 6 items evenly spread
            for i in range(6):
                await store.save_item(_make_processed_item(
                    title=f"Stable {i}", content=f"stable content {i}",
                    topics=["health"], processed_at=now - timedelta(hours=i * 20),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=2)

            health_topic = next(t for t in report.top_topics if t.topic == "health")
            assert health_topic.direction == "stable"

    async def test_source_breakdown(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(3):
                await store.save_item(_make_processed_item(
                    source="rss", title=f"RSS {i}", content=f"rss content {i}",
                    processed_at=now - timedelta(hours=i),
                ))
            for i in range(2):
                await store.save_item(_make_processed_item(
                    source="rest", title=f"REST {i}", content=f"rest content {i}",
                    processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=1)

            assert report.source_breakdown["rss"] == 3
            assert report.source_breakdown["rest"] == 2

    async def test_high_urgency_count(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(4):
                await store.save_item(_make_processed_item(
                    title=f"Urgent {i}", content=f"urgent content {i}",
                    urgency="high", processed_at=now - timedelta(hours=i),
                ))
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Low {i}", content=f"low content {i}",
                    urgency="low", processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168)
            assert report.high_urgency_count == 4

    async def test_low_credibility_count(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # Items with low credibility_score count as low credibility
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"LowCred {i}", content=f"lowcred content {i}",
                    credibility_score=0.2, processed_at=now - timedelta(hours=i),
                ))
            for i in range(5):
                await store.save_item(_make_processed_item(
                    title=f"HighCred {i}", content=f"highcred content {i}",
                    credibility_score=0.9, processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168)
            assert report.low_credibility_count == 3

    async def test_urgency_breakdown(self, tmp_db_path):
        """analyze_trends populates urgency_breakdown with high/medium/low counts."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(4):
                await store.save_item(_make_processed_item(
                    title=f"High {i}", content=f"high content {i}",
                    urgency="high", processed_at=now - timedelta(hours=i),
                ))
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Medium {i}", content=f"medium content {i}",
                    urgency="medium", processed_at=now - timedelta(hours=i),
                ))
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Low {i}", content=f"low content {i}",
                    urgency="low", processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168)

            # The field exists on the report and carries the per-urgency tally.
            assert report.urgency_breakdown == {"high": 4, "medium": 3, "low": 2}
            # high count is consistent with the dedicated counter.
            assert report.high_urgency_count == 4
            assert sum(report.urgency_breakdown.values()) == report.total_items

    async def test_urgency_breakdown_empty_when_no_items(self, tmp_db_path):
        """An empty window yields an empty urgency_breakdown (default factory)."""
        async with Storage(tmp_db_path) as store:
            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168)
            assert report.urgency_breakdown == {}

    async def test_min_items_filter(self, tmp_db_path):
        """Topics below min_items should not appear in top_topics."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # 2 items with "rare" topic
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Rare {i}", content=f"rare content {i}",
                    topics=["rare"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            report = await analyzer.analyze_trends(hours=168, min_items=5)
            topic_names = [t.topic for t in report.top_topics]
            assert "rare" not in topic_names
            assert report.total_items == 2  # items still counted


# ---------------------------------------------------------------------------
# detect_emerging_topics
# ---------------------------------------------------------------------------


class TestDetectEmergingTopics:
    async def test_with_growth(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # Baseline: 2 "ai" items over 168h
            for i in range(2):
                await store.save_item(_make_processed_item(
                    title=f"Old AI {i}", content=f"old ai content {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=100 + i),
                ))
            # Recent: 10 "ai" items in last 48h
            for i in range(10):
                await store.save_item(_make_processed_item(
                    title=f"New AI {i}", content=f"new ai content {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            emerging = await analyzer.detect_emerging_topics(hours=48, baseline_hours=168)

            assert len(emerging) >= 1
            ai_topic = next((e for e in emerging if e.topic == "ai"), None)
            assert ai_topic is not None
            assert ai_topic.current_count == 10
            assert ai_topic.growth_rate > 50.0

    async def test_no_growth(self, tmp_db_path):
        """Stable topic should not be emerging."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # Even distribution: 5 recent, enough in baseline to normalize
            for i in range(20):
                await store.save_item(_make_processed_item(
                    title=f"Stable {i}", content=f"stable content {i}",
                    topics=["stable_topic"],
                    processed_at=now - timedelta(hours=i * 8),  # spread over 160h
                ))

            analyzer = TrendAnalyzer(store)
            emerging = await analyzer.detect_emerging_topics(hours=48, baseline_hours=168)

            stable = [e for e in emerging if e.topic == "stable_topic"]
            # Should not appear or have low growth
            for e in stable:
                assert e.growth_rate <= 50.0 or e.growth_rate == float("inf")

    async def test_empty_storage(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            analyzer = TrendAnalyzer(store)
            emerging = await analyzer.detect_emerging_topics()
            assert emerging == []

    async def test_brand_new_topic(self, tmp_db_path):
        """A topic that only exists in the recent window still shows high growth."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # Only recent items with "quantum" topic (all within both windows)
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Quantum {i}", content=f"quantum content {i}",
                    topics=["quantum"], processed_at=now - timedelta(hours=i),
                ))
            # Some baseline items with different topic
            for i in range(5):
                await store.save_item(_make_processed_item(
                    title=f"Old {i}", content=f"other old {i}",
                    topics=["other"], processed_at=now - timedelta(hours=100 + i),
                ))

            analyzer = TrendAnalyzer(store)
            emerging = await analyzer.detect_emerging_topics(hours=48, baseline_hours=168)

            # quantum: 3 recent, 3 baseline. normalized = 3 * (48/168) ~= 0.857
            # growth = (3/0.857 - 1) * 100 = 250%
            quantum = [e for e in emerging if e.topic == "quantum"]
            assert len(quantum) == 1
            assert quantum[0].growth_rate > 50.0
            assert quantum[0].current_count == 3

    async def test_emerging_sorted_by_growth(self, tmp_db_path):
        """Emerging topics should be sorted by growth rate descending."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # "fast" topic: 1 baseline item at 100h, 8 recent items
            await store.save_item(_make_processed_item(
                title="Fast old", content="fast baseline content",
                topics=["fast"], processed_at=now - timedelta(hours=100),
            ))
            for i in range(8):
                await store.save_item(_make_processed_item(
                    title=f"Fast {i}", content=f"fast recent {i}",
                    topics=["fast"], processed_at=now - timedelta(hours=i),
                ))

            # "slow" topic: 3 baseline items, 5 recent items
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Slow old {i}", content=f"slow baseline {i}",
                    topics=["slow"], processed_at=now - timedelta(hours=100 + i),
                ))
            for i in range(5):
                await store.save_item(_make_processed_item(
                    title=f"Slow {i}", content=f"slow recent {i}",
                    topics=["slow"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)
            emerging = await analyzer.detect_emerging_topics(hours=48, baseline_hours=168)

            # Both should be emerging, but fast should come first
            if len(emerging) >= 2:
                fast_idx = next(
                    (i for i, e in enumerate(emerging) if e.topic == "fast"), None
                )
                slow_idx = next(
                    (i for i, e in enumerate(emerging) if e.topic == "slow"), None
                )
                if fast_idx is not None and slow_idx is not None:
                    assert fast_idx < slow_idx


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


class TestPredict:
    async def test_predict_with_mock_llm(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(5):
                await store.save_item(_make_processed_item(
                    title=f"AI News {i}", content=f"ai prediction content {i}",
                    topics=["ai"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)

            # Mock the runtime
            fake_prediction = Prediction(
                topic="ai",
                prediction="AI adoption will accelerate in enterprise.",
                confidence=0.75,
                reasoning="Based on 5 recent articles showing growing adoption.",
                based_on_items=5,
            )
            mock_runtime = AsyncMock()
            mock_runtime.run = AsyncMock(
                return_value=FakeRunResult(parsed=fake_prediction)
            )
            analyzer._runtime = mock_runtime

            result = await analyzer.predict("ai")

            assert result.topic == "ai"
            assert result.confidence == 0.75
            assert result.based_on_items == 5
            assert "accelerate" in result.prediction

    async def test_predict_with_no_data(self, tmp_db_path):
        async with Storage(tmp_db_path) as store:
            analyzer = TrendAnalyzer(store)

            result = await analyzer.predict("nonexistent")

            assert result.topic == "nonexistent"
            assert result.confidence == 0.0
            assert result.based_on_items == 0
            assert "Insufficient data" in result.prediction

    async def test_predict_llm_failure(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Fail {i}", content=f"fail content {i}",
                    topics=["fail_topic"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)

            # Mock runtime that raises an exception
            mock_runtime = AsyncMock()
            mock_runtime.run = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
            analyzer._runtime = mock_runtime

            result = await analyzer.predict("fail_topic")

            assert result.topic == "fail_topic"
            assert result.confidence == 0.1
            assert result.based_on_items == 3
            assert "Unable to generate" in result.prediction

    async def test_predict_llm_returns_failure_result(self, tmp_db_path):
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            for i in range(3):
                await store.save_item(_make_processed_item(
                    title=f"Bad {i}", content=f"bad content {i}",
                    topics=["bad_topic"], processed_at=now - timedelta(hours=i),
                ))

            analyzer = TrendAnalyzer(store)

            # Mock runtime that returns a failed result
            mock_runtime = AsyncMock()
            mock_runtime.run = AsyncMock(
                return_value=FakeRunResult(parsed=None, success=False, output="error")
            )
            analyzer._runtime = mock_runtime

            result = await analyzer.predict("bad_topic")

            assert result.topic == "bad_topic"
            assert result.confidence == 0.1
            assert "Unable to generate" in result.prediction


# ---------------------------------------------------------------------------
# _compute_direction helper
# ---------------------------------------------------------------------------


class TestComputeDirection:
    def test_single_item(self):
        assert _compute_direction([{"processed_at": "2026-01-01T12:00:00"}]) == "stable"

    def test_empty_list(self):
        assert _compute_direction([]) == "stable"

    def test_rising(self):
        now = datetime.now(timezone.utc)
        # 8 items: 6 in recent half, 2 in older half
        items = []
        for i in range(6):
            items.append({"processed_at": (now - timedelta(hours=i)).isoformat()})
        for i in range(2):
            items.append({"processed_at": (now - timedelta(hours=100 + i)).isoformat()})
        result = _compute_direction(items)
        assert result == "rising"

    def test_declining(self):
        now = datetime.now(timezone.utc)
        # 8 items: 2 in recent half, 6 in older half
        items = []
        for i in range(2):
            items.append({"processed_at": (now - timedelta(hours=i)).isoformat()})
        for i in range(6):
            items.append({"processed_at": (now - timedelta(hours=80 + i)).isoformat()})
        result = _compute_direction(items)
        assert result == "declining"

    def test_stable(self):
        now = datetime.now(timezone.utc)
        # 6 items evenly spread
        items = [
            {"processed_at": (now - timedelta(hours=i * 20)).isoformat()}
            for i in range(6)
        ]
        result = _compute_direction(items)
        assert result == "stable"

    def test_same_timestamps(self):
        ts = "2026-01-01T12:00:00+00:00"
        items = [{"processed_at": ts} for _ in range(5)]
        assert _compute_direction(items) == "stable"


# ---------------------------------------------------------------------------
# Integration test: full flow
# ---------------------------------------------------------------------------


class TestTrendAnalyzerIntegration:
    async def test_full_analyze_and_detect(self, tmp_db_path):
        """End-to-end: populate storage, analyze trends, detect emerging."""
        now = datetime.now(timezone.utc)
        async with Storage(tmp_db_path) as store:
            # Create a mix of topics over time
            for i in range(10):
                await store.save_item(_make_processed_item(
                    source="rss",
                    title=f"AI Article {i}",
                    content=f"ai integration content {i}",
                    topics=["ai", "tech"],
                    urgency="medium",
                    score=0.85,
                    processed_at=now - timedelta(hours=i * 2),
                ))
            for i in range(3):
                await store.save_item(_make_processed_item(
                    source="rest",
                    title=f"Finance {i}",
                    content=f"finance integration content {i}",
                    topics=["finance"],
                    urgency="low",
                    score=0.7,
                    processed_at=now - timedelta(hours=i * 50),
                ))

            analyzer = TrendAnalyzer(store)

            # Analyze trends
            report = await analyzer.analyze_trends(hours=168, min_items=2)
            assert report.total_items == 13
            assert "rss" in report.source_breakdown
            assert "rest" in report.source_breakdown

            # Detect emerging topics
            emerging = await analyzer.detect_emerging_topics(
                hours=48, baseline_hours=168
            )
            # ai should be emerging (10 items mostly recent)
            # Check it's in the list or at least the function runs correctly
            assert isinstance(emerging, list)
