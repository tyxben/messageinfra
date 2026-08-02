"""Tests for the deterministic security-alert extraction (briefing security_alerts)."""

from __future__ import annotations

from messageinfra.config import Config
from messageinfra.models import (
    Analysis,
    Classification,
    Credibility,
    ProcessRequest,
    Urgency,
    UserProfile,
)
from messageinfra.pipeline import (
    SECURITY_ALERT_LIMIT,
    Pipeline,
    extract_security_alerts,
)

from .conftest import (
    build_mock_runtime,
    make_analyze_output,
    make_classify_output,
    make_filter_output,
    make_integrate_output,
    make_item,
    make_personalize_output,
    make_processed_item,
)


def _processed(
    title: str = "Test Title",
    urgency: Urgency = Urgency.HIGH,
    cred_score: float = 0.2,
    topics: list[str] | None = None,
    summary: str = "",
    passed: bool = True,
    red_flags: list[str] | None = None,
    level: str = "suspicious",
):
    """Build a ProcessedItem with classification + analysis attached."""
    pi = make_processed_item(passed=passed)
    pi.original.title = title
    pi.classification = Classification(
        topics=topics if topics is not None else ["security"],
        urgency=urgency,
    )
    pi.analysis = Analysis(
        summary_short=summary,
        credibility=Credibility(
            score=cred_score,
            level=level,
            red_flags=red_flags or [],
        ),
    )
    return pi


# ---------------------------------------------------------------------------
# extract_security_alerts — pure function
# ---------------------------------------------------------------------------


class TestExtractSecurityAlerts:
    def test_extracts_high_urgency_low_credibility_security_item(self):
        pi = _processed(
            title="New prompt injection campaign reported",
            topics=["security", "prompt injection"],
            summary="传闻出现新型提示注入攻击",
            red_flags=["单一来源", "未经证实"],
        )
        alerts = extract_security_alerts([pi])

        assert len(alerts) == 1
        alert = alerts[0]
        assert alert.title == "New prompt injection campaign reported"
        assert alert.url == pi.original.url
        assert alert.source == pi.original.source
        assert alert.urgency == "high"
        assert alert.credibility_score == 0.2
        assert alert.credibility_level == "suspicious"
        assert alert.red_flags == ["单一来源", "未经证实"]
        assert alert.topics == ["security", "prompt injection"]
        assert alert.summary == "传闻出现新型提示注入攻击"

    def test_excludes_high_credibility(self):
        alerts = extract_security_alerts([_processed(cred_score=0.9)])
        assert alerts == []

    def test_credibility_at_threshold_excluded(self):
        alerts = extract_security_alerts([_processed(cred_score=0.5)])
        assert alerts == []

    def test_excludes_low_urgency(self):
        alerts = extract_security_alerts([_processed(urgency=Urgency.MEDIUM)])
        assert alerts == []

    def test_excludes_non_security_content(self):
        pi = _processed(title="Market rally continues", topics=["finance"], summary="股市上涨")
        assert extract_security_alerts([pi]) == []

    def test_excludes_filtered_out_items(self):
        assert extract_security_alerts([_processed(passed=False)]) == []

    def test_skips_items_missing_classification_or_analysis(self):
        pi = _processed()
        pi.classification = None
        pi2 = _processed()
        pi2.analysis = None
        assert extract_security_alerts([pi, pi2]) == []

    def test_keyword_match_via_title_chinese(self):
        pi = _processed(title="某框架曝严重安全漏洞，详情待核实", topics=[], summary="")
        assert len(extract_security_alerts([pi])) == 1

    def test_keyword_match_via_summary(self):
        pi = _processed(title="Rumors circulating online", topics=[], summary="传闻某 agent 平台数据泄露")
        assert len(extract_security_alerts([pi])) == 1

    def test_sorted_by_credibility_ascending(self):
        high = _processed(title="less dubious", cred_score=0.4)
        low = _processed(title="most dubious", cred_score=0.1)
        alerts = extract_security_alerts([high, low])
        assert [a.title for a in alerts] == ["most dubious", "less dubious"]

    def test_limit_respected(self):
        items = [_processed(title=f"alert {i}") for i in range(SECURITY_ALERT_LIMIT + 2)]
        alerts = extract_security_alerts(items)
        assert len(alerts) == SECURITY_ALERT_LIMIT


# ---------------------------------------------------------------------------
# Pipeline integration — alerts attached to the briefing
# ---------------------------------------------------------------------------


class TestPipelineSecurityAlerts:
    async def test_process_attaches_security_alerts_to_briefing(self):
        classify = make_classify_output(1)
        classify.items[0].urgency = Urgency.HIGH
        classify.items[0].topics = ["security", "prompt injection"]
        analyze = make_analyze_output(1)
        analyze.items[0].credibility.score = 0.2
        analyze.items[0].credibility.level = "suspicious"
        analyze.items[0].credibility.red_flags = ["未经证实"]

        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.8),
            classify_output=classify,
            analyze_output=analyze,
            integrate_output=make_integrate_output(1),
            personalize_output=make_personalize_output(1),
        )
        p = Pipeline(Config())
        p._runtime = runtime
        p._profile = UserProfile(name="Ty")

        resp = await p.process(
            ProcessRequest(items=[make_item()], skip_prefilter=True)
        )

        assert resp.briefing is not None
        assert len(resp.briefing.security_alerts) == 1
        alert = resp.briefing.security_alerts[0]
        assert alert.credibility_score == 0.2
        assert alert.credibility_level == "suspicious"
        assert alert.red_flags == ["未经证实"]
        assert alert.urgency == "high"

    async def test_process_without_qualifying_items_yields_empty_alerts(self):
        runtime = build_mock_runtime(
            filter_output=make_filter_output(1, passed=True, score=0.8),
            classify_output=make_classify_output(1),  # medium urgency, topic "tech"
            analyze_output=make_analyze_output(1),    # credibility 0.8
            integrate_output=make_integrate_output(1),
            personalize_output=make_personalize_output(1),
        )
        p = Pipeline(Config())
        p._runtime = runtime
        p._profile = UserProfile(name="Ty")

        resp = await p.process(
            ProcessRequest(items=[make_item()], skip_prefilter=True)
        )

        assert resp.briefing is not None
        assert resp.briefing.security_alerts == []
