"""Core data models for messageinfra."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Urgency(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class InfoType(str, Enum):
    NEWS = "news"
    NOTIFICATION = "notification"
    REQUEST = "request"
    UPDATE = "update"
    DISCUSSION = "discussion"
    OTHER = "other"


class InfoItem(BaseModel):
    """A single piece of information from any source."""

    source: str
    content: str
    title: str = ""
    url: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def truncate_content(cls, v: str) -> str:
        if len(v) > 50_000:
            return v[:50_000]
        return v

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:32]


class FilterResult(BaseModel):
    """Result of the filtering stage."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class Classification(BaseModel):
    """Result of the classification stage."""

    topics: list[str] = Field(default_factory=list)
    urgency: Urgency = Urgency.LOW
    info_type: InfoType = InfoType.OTHER
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class Entity(BaseModel):
    """An extracted entity."""

    text: str
    entity_type: str  # person, org, location, date, amount


class Credibility(BaseModel):
    """Credibility assessment of information."""

    score: float = Field(ge=0.0, le=1.0, default=0.5)
    level: str = "unknown"  # verified, likely_true, uncertain, suspicious, likely_false
    source_reputation: str = ""  # assessment of the source
    evidence_quality: str = ""  # what evidence supports/contradicts
    red_flags: list[str] = Field(default_factory=list)  # specific warning signs
    reasoning: str = ""  # why this credibility score


class Analysis(BaseModel):
    """Result of the analysis stage."""

    entities: list[Entity] = Field(default_factory=list)
    sentiment: Sentiment = Sentiment.NEUTRAL
    intent: str = ""
    summary_short: str = ""
    summary_long: str = ""
    credibility: Credibility = Field(default_factory=Credibility)


class IntegrationResult(BaseModel):
    """Result of the integration stage."""

    cluster_id: str = ""
    related_item_ids: list[str] = Field(default_factory=list)
    unified_summary: str = ""


class ProcessedItem(BaseModel):
    """A fully processed information item."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    original: InfoItem
    filter_result: FilterResult
    classification: Classification | None = None
    analysis: Analysis | None = None
    integration: IntegrationResult | None = None
    personalization: PersonalizationResult | None = None
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProcessStats(BaseModel):
    """Statistics about a processing run."""

    total: int = 0
    filtered_in: int = 0
    filtered_out: int = 0
    processing_time_ms: int = 0
    total_input: int = 0
    deduped: int = 0
    prefiltered: int = 0
    truncated: int = 0


class ProcessRequest(BaseModel):
    """Request to process information items."""

    items: list[InfoItem] = Field(max_length=200)
    filter_threshold: float = Field(ge=0.0, le=1.0, default=0.3)
    skip_prefilter: bool = False
    skip_analysis: bool = False
    skip_integration: bool = False
    skip_personalization: bool = False


class FeedbackRequest(BaseModel):
    """User feedback on a stored item (useful / not useful + optional comment)."""

    item_id: str
    useful: bool
    comment: str = Field(default="", max_length=1000)


class ProcessResponse(BaseModel):
    """Response from processing information items."""

    task_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "completed"
    results: list[ProcessedItem] = Field(default_factory=list)
    stats: ProcessStats = Field(default_factory=ProcessStats)
    briefing: BriefingOverview | None = None


# --- Structured output models for arcana agents ---
# Item-level models defined before their container models.


class FilterItemOutput(BaseModel):
    """Filter decision for a single item."""

    index: int
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class FilterOutput(BaseModel):
    """Structured output from the filter agent."""

    items: list[FilterItemOutput]


class ClassifyItemOutput(BaseModel):
    """Classification for a single item."""

    index: int
    topics: list[str] = Field(default_factory=list)
    urgency: Urgency = Urgency.LOW
    info_type: InfoType = InfoType.OTHER
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class ClassifyOutput(BaseModel):
    """Structured output from the classifier agent."""

    items: list[ClassifyItemOutput]


class CredibilityOutput(BaseModel):
    """Credibility assessment output for a single item."""

    score: float = Field(ge=0.0, le=1.0, default=0.5)
    level: str = "unknown"
    source_reputation: str = ""
    evidence_quality: str = ""
    red_flags: list[str] = Field(default_factory=list)
    reasoning: str = ""


class SummarizeItemOutput(BaseModel):
    """Summary and entity extraction for a single item."""

    index: int
    entities: list[Entity] = Field(default_factory=list)
    sentiment: Sentiment = Sentiment.NEUTRAL
    intent: str = ""
    summary_short: str = ""
    summary_long: str = ""


class SummarizeOutput(BaseModel):
    """Structured output from the summarizer agent."""

    items: list[SummarizeItemOutput]


class CredibilityItemOutput(BaseModel):
    """Credibility assessment for a single item."""

    index: int
    credibility: CredibilityOutput = Field(default_factory=CredibilityOutput)


class CredibilityAssessOutput(BaseModel):
    """Structured output from the credibility agent."""

    items: list[CredibilityItemOutput]


# Keep AnalyzeItemOutput and AnalyzeOutput for backward compatibility
class AnalyzeItemOutput(BaseModel):
    """Analysis for a single item (combined summary + credibility)."""

    index: int
    entities: list[Entity] = Field(default_factory=list)
    sentiment: Sentiment = Sentiment.NEUTRAL
    intent: str = ""
    summary_short: str = ""
    summary_long: str = ""
    credibility: CredibilityOutput = Field(default_factory=CredibilityOutput)


class AnalyzeOutput(BaseModel):
    """Structured output from the analyzer agent."""

    items: list[AnalyzeItemOutput]


class ClusterOutput(BaseModel):
    """A cluster of related items."""

    cluster_id: str
    item_indices: list[int]
    unified_summary: str = ""


class IntegrateOutput(BaseModel):
    """Structured output from the integrator agent."""

    clusters: list[ClusterOutput] = Field(default_factory=list)
    standalone_indices: list[int] = Field(default_factory=list)


# --- Personalization models ---


class Interest(BaseModel):
    """A single interest dimension with multi-dimensional preferences."""

    topic: str
    weight: float = Field(ge=0.0, le=1.0, default=0.5)
    # Content types — e.g. paper, blog, news, discussion, code, release
    preferred_types: list[str] = Field(default_factory=list)
    depth: Literal["overview", "balanced", "deep"] = "balanced"
    time_decay: Literal["fast", "normal", "slow"] = "normal"
    preferred_sources: list[str] = Field(default_factory=list)
    note: str = ""


class UserProfile(BaseModel):
    """User profile for personalized recommendations."""

    name: str = ""
    role: str = ""
    # Validated loosely as dicts for backward compat; use Interest to validate
    # individual entries at the API layer.
    interests: list[dict[str, Any]] = Field(default_factory=list)
    current_focus: list[str] = Field(default_factory=list)
    action_preferences: list[str] = Field(
        default_factory=lambda: ["must_read", "skim", "save", "share", "skip"]
    )
    min_credibility: float = Field(ge=0.0, le=1.0, default=0.3)
    preferred_sources: list[str] = Field(default_factory=list)
    custom_instructions: str = ""


class PersonalizationResult(BaseModel):
    """Per-item personalization result."""

    relevance_score: float = Field(ge=0.0, le=1.0, default=0.0)
    priority: int = Field(ge=1, le=5, default=3)
    action: str = "skim"
    opinion: str = ""
    connection: str = ""


class MustReadItem(BaseModel):
    """A high-priority item the user should read."""

    title: str = ""
    url: str = ""
    source: str = ""
    why: str = ""  # Why this matters to the user specifically
    urgency: str = "medium"


class SecurityAlert(BaseModel):
    """A high-urgency but low-credibility security item surfaced for quick judgment."""

    title: str = ""
    url: str = ""
    source: str = ""
    summary: str = ""  # One-line summary of the claim
    urgency: str = "high"
    credibility_score: float = Field(ge=0.0, le=1.0, default=0.0)
    credibility_level: str = ""
    red_flags: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class RelatedItem(BaseModel):
    """A source message referenced by a topic insight."""

    title: str = ""
    url: str = ""
    source: str = ""


class TopicInsight(BaseModel):
    """Deep analysis of a topic area."""

    topic: str = ""
    summary: str = ""  # 2-3 sentence analysis of what's happening
    implications: str = ""  # What this means for the user's work
    items_count: int = 0
    related: list[RelatedItem] = Field(default_factory=list)  # Source messages with clickable URLs


class BriefingOverview(BaseModel):
    """Rich daily briefing with actionable intelligence."""

    executive_summary: str = ""
    must_read: list[MustReadItem] = Field(default_factory=list)
    topic_insights: list[TopicInsight] = Field(default_factory=list)
    key_trends: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    skip_summary: str = ""  # Brief note on what was skipped and why
    # Deterministically extracted: high-urgency + low-credibility security items
    security_alerts: list[SecurityAlert] = Field(default_factory=list)


class PersonalizationItemOutput(BaseModel):
    """Structured output for a single item from the personalizer agent."""

    index: int
    relevance_score: float = Field(ge=0.0, le=1.0, default=0.5)
    priority: int = Field(ge=1, le=5, default=3)
    action: str = "skim"
    opinion: str = ""
    connection: str = ""


class PersonalizeOutput(BaseModel):
    """Structured output from the personalizer agent."""

    items: list[PersonalizationItemOutput] = Field(default_factory=list)
    briefing: BriefingOverview = Field(default_factory=BriefingOverview)


# --- Trend analysis models ---


class TopicTrend(BaseModel):
    """A single topic's trend data over a time window."""

    topic: str
    count: int
    avg_urgency: float  # 0-1 normalized
    avg_credibility: float
    direction: str  # "rising", "stable", "declining"
    sample_titles: list[str] = Field(default_factory=list)


class EmergingTopic(BaseModel):
    """A topic that is gaining traction compared to its baseline."""

    topic: str
    current_count: int
    baseline_count: int
    growth_rate: float  # percentage increase
    first_seen: str = ""  # when this topic first appeared
    sample_titles: list[str] = Field(default_factory=list)


class Prediction(BaseModel):
    """LLM-generated prediction for a topic."""

    topic: str
    prediction: str  # natural language prediction
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    based_on_items: int = 0


class TrendReport(BaseModel):
    """Full trend analysis report for a time window."""

    period_hours: int
    total_items: int
    top_topics: list[TopicTrend] = Field(default_factory=list)
    emerging: list[EmergingTopic] = Field(default_factory=list)
    high_urgency_count: int = 0
    low_credibility_count: int = 0
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    urgency_breakdown: dict[str, int] = Field(default_factory=dict)
