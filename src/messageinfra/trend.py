"""Trend analysis module for messageinfra.

Queries historical data in Storage to detect trends, emerging topics,
and generate LLM-powered predictions.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

import arcana

from .agents import TREND_PREDICTOR_PROMPT
from .config import Config
from .models import EmergingTopic, Prediction, TopicTrend, TrendReport
from .storage import Storage
from .tools import build_tools

logger = logging.getLogger(__name__)

# Urgency string -> numeric mapping for averaging
_URGENCY_MAP: dict[str, float] = {
    "high": 1.0,
    "medium": 0.5,
    "low": 0.0,
}

# Credibility threshold for "low credibility" count
_LOW_CREDIBILITY_THRESHOLD = 0.4

# Minimum growth rate (percentage) to qualify as "emerging"
_EMERGING_GROWTH_THRESHOLD = 50.0

# Maximum sample titles to include per topic
_MAX_SAMPLE_TITLES = 5


class TrendAnalyzer:
    """Analyze historical data for trends and predictions."""

    def __init__(self, storage: Storage, config: Config | None = None) -> None:
        self.storage = storage
        self.config = config or Config()
        self._runtime: arcana.Runtime | None = None

    @property
    def runtime(self) -> arcana.Runtime:
        if self._runtime is None:
            self._runtime = arcana.Runtime(
                providers=self.config.build_providers(),
                tools=build_tools(),
                config=arcana.RuntimeConfig(
                    default_provider=self.config.provider.name,
                    default_model=self.config.provider.model or None,
                ),
            )
        return self._runtime

    async def analyze_trends(
        self,
        hours: int = 168,  # 7 days
        min_items: int = 5,
    ) -> TrendReport:
        """Analyze trends over the given time window.

        Args:
            hours: Time window in hours (default 168 = 7 days).
            min_items: Minimum items a topic needs to appear in top_topics.

        Returns:
            TrendReport with topic trends, urgency/credibility stats,
            and source breakdown.
        """
        items = await self.storage.items_in_window(hours)

        if not items:
            return TrendReport(period_hours=hours, total_items=0)

        # Collect per-topic data
        topic_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
        source_counts: Counter[str] = Counter()
        urgency_counts: Counter[str] = Counter()
        high_urgency = 0
        low_credibility = 0

        for item in items:
            source_counts[item["source"]] += 1
            urgency_counts[item["urgency"]] += 1

            if item["urgency"] == "high":
                high_urgency += 1

            score = item.get("credibility_score", 0.5)
            if score < _LOW_CREDIBILITY_THRESHOLD:
                low_credibility += 1

            topics: list[str] = item.get("topics", [])
            for topic in topics:
                topic_items[topic].append(item)

        # Build topic trends
        top_topics: list[TopicTrend] = []
        for topic, t_items in topic_items.items():
            if len(t_items) < min_items:
                continue

            # Average urgency
            urgency_vals = [
                _URGENCY_MAP.get(it["urgency"], 0.0) for it in t_items
            ]
            avg_urgency = sum(urgency_vals) / len(urgency_vals) if urgency_vals else 0.0

            # Average credibility
            cred_vals = [it.get("credibility_score", 0.5) for it in t_items]
            avg_credibility = sum(cred_vals) / len(cred_vals) if cred_vals else 0.5

            # Direction: compare first half vs second half
            direction = _compute_direction(t_items)

            # Sample titles
            sample_titles = [
                it["title"] for it in t_items if it.get("title")
            ][:_MAX_SAMPLE_TITLES]

            top_topics.append(
                TopicTrend(
                    topic=topic,
                    count=len(t_items),
                    avg_urgency=round(avg_urgency, 3),
                    avg_credibility=round(avg_credibility, 3),
                    direction=direction,
                    sample_titles=sample_titles,
                )
            )

        # Sort by count descending
        top_topics.sort(key=lambda t: t.count, reverse=True)

        return TrendReport(
            period_hours=hours,
            total_items=len(items),
            top_topics=top_topics,
            high_urgency_count=high_urgency,
            low_credibility_count=low_credibility,
            source_breakdown=dict(source_counts),
            urgency_breakdown=dict(urgency_counts),
        )

    async def detect_emerging_topics(
        self,
        hours: int = 48,
        baseline_hours: int = 168,
    ) -> list[EmergingTopic]:
        """Find topics that are gaining traction compared to baseline.

        Args:
            hours: Recent window to measure current activity.
            baseline_hours: Longer baseline window for comparison.

        Returns:
            List of EmergingTopic with growth rates > 50%.
        """
        recent_items = await self.storage.items_in_window(hours)
        baseline_items = await self.storage.items_in_window(baseline_hours)

        if not recent_items or not baseline_items:
            return []

        # Count topics in each window
        recent_counts: Counter[str] = Counter()
        recent_titles: dict[str, list[str]] = defaultdict(list)
        for item in recent_items:
            for topic in item.get("topics", []):
                recent_counts[topic] += 1
                if item.get("title"):
                    recent_titles[topic].append(item["title"])

        baseline_counts: Counter[str] = Counter()
        baseline_first_seen: dict[str, str] = {}
        for item in baseline_items:
            for topic in item.get("topics", []):
                baseline_counts[topic] += 1
                # Track first seen (items are ordered DESC, so last is earliest)
                ts = item.get("processed_at", "")
                if topic not in baseline_first_seen or ts < baseline_first_seen[topic]:
                    baseline_first_seen[topic] = ts

        # Normalize baseline counts to the recent window size
        # baseline_normalized = baseline_count * (hours / baseline_hours)
        ratio = hours / baseline_hours if baseline_hours > 0 else 1.0

        emerging: list[EmergingTopic] = []
        for topic, current_count in recent_counts.items():
            baseline_count = baseline_counts.get(topic, 0)
            baseline_normalized = baseline_count * ratio

            if baseline_normalized <= 0:
                # Topic is brand new in recent window
                if current_count >= 2:
                    emerging.append(
                        EmergingTopic(
                            topic=topic,
                            current_count=current_count,
                            baseline_count=baseline_count,
                            growth_rate=float("inf"),
                            first_seen=baseline_first_seen.get(topic, ""),
                            sample_titles=recent_titles[topic][:_MAX_SAMPLE_TITLES],
                        )
                    )
                continue

            growth_rate = (current_count / baseline_normalized - 1) * 100

            if growth_rate > _EMERGING_GROWTH_THRESHOLD:
                emerging.append(
                    EmergingTopic(
                        topic=topic,
                        current_count=current_count,
                        baseline_count=baseline_count,
                        growth_rate=round(growth_rate, 1),
                        first_seen=baseline_first_seen.get(topic, ""),
                        sample_titles=recent_titles[topic][:_MAX_SAMPLE_TITLES],
                    )
                )

        # Sort by growth rate descending
        emerging.sort(key=lambda e: e.growth_rate, reverse=True)
        return emerging

    async def predict(
        self,
        topic: str,
    ) -> Prediction:
        """Generate prediction for a topic based on historical patterns.

        Uses the LLM (arcana runtime) to analyze recent items and predict
        what might happen next.

        Args:
            topic: The topic to predict about.

        Returns:
            Prediction with natural language prediction, confidence, and reasoning.
        """
        # Query storage for recent items mentioning this topic
        items = await self.storage.items_in_window(hours=168)

        # Filter to items that have this topic
        topic_lower = topic.lower()
        relevant = [
            it for it in items
            if topic_lower in [t.lower() for t in it.get("topics", [])]
        ]

        if not relevant:
            return Prediction(
                topic=topic,
                prediction=f"Insufficient data to predict trends for '{topic}'.",
                confidence=0.0,
                reasoning="No recent items found for this topic.",
                based_on_items=0,
            )

        # Build context from items
        items_text = _format_items_for_prediction(relevant)

        goal = (
            f"Based on these {len(relevant)} recent items about '{topic}', "
            f"predict what might happen next in the next 1-2 weeks.\n\n"
            f"{items_text}"
        )

        try:
            # Fresh budget per call — a budget bound to the long-lived
            # runtime accumulates across calls and never recovers, which
            # would permanently disable predictions after the cap is hit.
            result = await self.runtime.run(
                goal=goal,
                system=TREND_PREDICTOR_PROMPT,
                response_format=Prediction,
                budget=arcana.Budget(
                    max_cost_usd=self.config.budget.max_cost_usd,
                    max_tokens=self.config.budget.max_tokens,
                ),
            )

            if result.success and result.parsed is not None:
                pred: Prediction = result.parsed
                # Ensure topic and based_on_items are set correctly
                pred.topic = topic
                pred.based_on_items = len(relevant)
                return pred

            logger.warning("Trend predictor run failed: %s", result.output)
        except Exception:
            logger.exception("Trend predictor failed for topic '%s'", topic)

        # Fallback on failure
        return Prediction(
            topic=topic,
            prediction=f"Unable to generate prediction for '{topic}' due to an error.",
            confidence=0.1,
            reasoning="LLM prediction failed; returning default.",
            based_on_items=len(relevant),
        )


def _compute_direction(items: list[dict[str, Any]]) -> str:
    """Determine trend direction by comparing recent half vs older half.

    Items are assumed to be ordered by processed_at DESC (newest first).
    We split the time window at its midpoint and count items in each half.
    More items in the recent half means "rising"; more in the older half
    means "declining".
    """
    if len(items) < 2:
        return "stable"

    # Try to parse timestamps to find the time midpoint
    timestamps: list[str] = []
    for it in items:
        ts = it.get("processed_at", "")
        if ts:
            timestamps.append(ts)

    if len(timestamps) < 2:
        return "stable"

    # Sort timestamps to find earliest and latest
    timestamps.sort()
    earliest = timestamps[0]
    latest = timestamps[-1]

    if earliest == latest:
        return "stable"

    # Find midpoint between earliest and latest as simple string comparison
    # This works because ISO timestamps sort lexicographically
    # Count items newer vs older than midpoint
    try:
        earliest_dt = datetime.fromisoformat(earliest)
        latest_dt = datetime.fromisoformat(latest)
        mid_dt = earliest_dt + (latest_dt - earliest_dt) / 2
        mid_str = mid_dt.isoformat()
    except (ValueError, TypeError):
        return "stable"

    recent_count = sum(
        1 for it in items if it.get("processed_at", "") >= mid_str
    )
    older_count = len(items) - recent_count

    if older_count == 0:
        return "stable"

    ratio = recent_count / older_count

    if ratio > 1.3:
        return "rising"
    elif ratio < 0.7:
        return "declining"
    return "stable"


def _format_items_for_prediction(items: list[dict[str, Any]]) -> str:
    """Format items into text for the prediction prompt."""
    parts = []
    for i, item in enumerate(items[:20]):  # Limit to 20 items for prompt size
        parts.append(
            f"[Item {i}]\n"
            f"Title: {item.get('title', 'N/A')}\n"
            f"Source: {item.get('source', 'unknown')}\n"
            f"Urgency: {item.get('urgency', 'low')}\n"
            f"Summary: {item.get('summary', 'N/A')}\n"
            f"Processed: {item.get('processed_at', 'N/A')}\n"
        )
    return "\n---\n".join(parts)
