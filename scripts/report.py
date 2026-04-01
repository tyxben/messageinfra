"""
AI 信息简报生成器
==================
拉取 → Pipeline 处理 → 生成报告

Usage:
    python scripts/report.py                    # 默认 AI 话题
    python scripts/report.py --topics ai tech   # 指定话题
    python scripts/report.py --out report.md    # 输出到文件
"""

import argparse
import asyncio
import html
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from messageinfra.config import Config
from messageinfra.models import ProcessRequest, ProcessResponse, ProcessedItem
from messageinfra.pipeline import Pipeline
from messageinfra.profile import load_profile
from messageinfra.prefilter import prefilter_items, dedup_items
from messageinfra.sources.registry import SourceRegistry

# UI text i18n
_I18N = {
    "zh": {
        "title": "AI 信息简报",
        "generated": "生成时间",
        "topics_label": "话题",
        "total": "总计",
        "passed": "通过",
        "filtered": "过滤",
        "overview": "概览",
        "urgency": "紧急度",
        "source_dist": "来源分布",
        "hot_tags": "热门标签",
        "avg_cred": "平均可信度",
        "summary": "今日概要",
        "trends": "关键趋势",
        "actions": "行动清单",
        "must_read": "必读",
        "skim": "浏览",
        "save": "收藏",
        "share": "分享",
        "skip": "跳过",
        "low_cred": "低可信度警告",
        "opinion": "意见",
        "connection": "关联",
        "credibility": "可信度",
        "high_urgency": "高紧急度",
        "clusters": "主题聚类",
        "other": "其他重要信息",
        "red_flags": "红旗",
        "more": "还有",
        "items": "条",
        "low_priority": "条低优先级信息",
    },
    "en": {
        "title": "AI Briefing",
        "generated": "Generated",
        "topics_label": "Topics",
        "total": "Total",
        "passed": "Passed",
        "filtered": "Filtered",
        "overview": "Overview",
        "urgency": "Urgency",
        "source_dist": "Source Distribution",
        "hot_tags": "Top Tags",
        "avg_cred": "Avg Credibility",
        "summary": "Executive Summary",
        "trends": "Key Trends",
        "actions": "Action Items",
        "must_read": "Must Read",
        "skim": "Skim",
        "save": "Save",
        "share": "Share",
        "skip": "Skip",
        "low_cred": "Low Credibility Warnings",
        "opinion": "Opinion",
        "connection": "Connection",
        "credibility": "Credibility",
        "high_urgency": "High Urgency",
        "clusters": "Topic Clusters",
        "other": "Other Notable",
        "red_flags": "Red Flags",
        "more": "more",
        "items": "items",
        "low_priority": "lower priority items",
    },
}


async def fetch_items(cfg: Config, topics: list[str]) -> list:
    """Concurrently fetch from all sources for given topics."""
    reg = SourceRegistry(source_keys=cfg.source_keys)
    sources = reg.by_topics(topics)
    sources.append(reg.hackernews(story_type="top", max_items=15))

    print(f"  Fetching from {len(sources)} sources...", flush=True)
    items = await SourceRegistry.fetch_concurrent(sources)
    print(f"  Fetched {len(items)} items")
    # Dedup by content hash
    before = len(items)
    items = dedup_items(items)
    deduped = before - len(items)
    if deduped:
        print(f"  Deduped {deduped} items ({before} → {len(items)})")
    # Shuffle so no single source dominates the batch
    random.shuffle(items)
    return items


async def process_items(cfg: Config, items: list, profile=None) -> ProcessResponse:
    """Run items through the pipeline."""
    pipeline = Pipeline(cfg, profile=profile)
    # Pre-filter by keywords (free, fast) before expensive LLM processing
    if profile and hasattr(profile, 'interests') and profile.interests:
        items, skipped = prefilter_items(items, profile, max_items=60)
        if skipped:
            print(f"  Pre-filtered: {len(items)} relevant, {len(skipped)} skipped by keywords")
    request = ProcessRequest(items=items, filter_threshold=0.25, skip_integration=True)

    print(f"  Processing {len(items)} items through pipeline...", flush=True)
    response = await pipeline.process(request)
    print(
        f"  Done: {response.stats.filtered_in} passed / "
        f"{response.stats.filtered_out} filtered out / "
        f"{response.stats.processing_time_ms}ms"
    )
    return response


def build_report(results: list[ProcessedItem], topics: list[str], briefing=None, lang="zh") -> str:
    """Build a markdown report from processed items."""
    t = _I18N.get(lang, _I18N["en"])
    now = datetime.now(timezone.utc)
    passed = [r for r in results if r.filter_result.passed]
    filtered_out = [r for r in results if not r.filter_result.passed]

    lines = []
    lines.append(f"# {t['title']}")
    lines.append(f"**{t['generated']}**: {now.strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**{t['topics_label']}**: {', '.join(topics)}")
    lines.append(f"**{t['total']}**: {len(results)} items, {len(passed)} {t['passed']}, {len(filtered_out)} {t['filtered']}")
    lines.append("")

    if not passed:
        lines.append("*No items passed the filter.*")
        return "\n".join(lines)

    # --- Stats ---
    lines.append(f"## {t['overview']}")
    lines.append("")

    # By urgency
    urgency_counts = Counter()
    for r in passed:
        if r.classification:
            urgency_counts[r.classification.urgency.value] += 1
    if urgency_counts:
        lines.append(f"- **{t['urgency']}**: {', '.join(f'{k}: {v}' for k, v in urgency_counts.most_common())}")

    # By source
    source_counts = Counter(r.original.source.split(":")[0] for r in passed)
    lines.append(f"- **{t['source_dist']}**: {', '.join(f'{k}: {v}' for k, v in source_counts.most_common(8))}")

    # Top topics
    topic_counts = Counter()
    for r in passed:
        if r.classification:
            for tp in r.classification.topics:
                topic_counts[tp] += 1
    if topic_counts:
        lines.append(f"- **{t['hot_tags']}**: {', '.join(f'{k}({v})' for k, v in topic_counts.most_common(10))}")

    # Credibility overview
    cred_scores = []
    for r in passed:
        if r.analysis and r.analysis.credibility:
            cred_scores.append(r.analysis.credibility.score)
    if cred_scores:
        avg_cred = sum(cred_scores) / len(cred_scores)
        lines.append(f"- **{t['avg_cred']}**: {avg_cred:.2f}")

    lines.append("")

    # --- Briefing sections (from personalization) ---
    if briefing:
        if briefing.executive_summary:
            lines.append(f"## {t['summary']}")
            lines.append("")
            lines.append(briefing.executive_summary)
            lines.append("")

        if briefing.key_trends:
            lines.append(f"## {t['trends']}")
            lines.append("")
            for trend in briefing.key_trends:
                lines.append(f"- {trend}")
            lines.append("")

        if briefing.action_items:
            lines.append(f"## {t['actions']}")
            lines.append("")
            for action in briefing.action_items:
                lines.append(f"- [ ] {action}")
            lines.append("")

    # --- Items: action-based grouping or classic clustering ---
    has_personalization = any(r.personalization for r in passed)

    if has_personalization:
        # Group by action
        action_groups = {"must_read": [], "skim": [], "save": [], "share": [], "skip": []}
        for r in passed:
            action = r.personalization.action if r.personalization else "skim"
            action_groups.setdefault(action, []).append(r)

        action_labels = {
            "must_read": t["must_read"],
            "skim": t["skim"],
            "save": t["save"],
            "share": t["share"],
            "skip": t["skip"],
        }

        for action in ["must_read", "skim", "save", "share"]:
            group = action_groups.get(action, [])
            if not group:
                continue
            group.sort(key=lambda r: r.personalization.priority if r.personalization else 3)
            lines.append(f"## {action_labels.get(action, action)} ({len(group)})")
            lines.append("")
            for r in group:
                _append_item(lines, r, lang=lang)
            lines.append("")

        # Skip section — compact, just titles
        skip_group = action_groups.get("skip", [])
        if skip_group:
            lines.append(f"## {t['skip']} ({len(skip_group)})")
            lines.append("")
            for r in skip_group:
                title = r.original.title or r.original.content[:50]
                lines.append(f"- ~~{title}~~")
            lines.append("")
    else:
        # --- High urgency items ---
        high = [r for r in passed if r.classification and r.classification.urgency.value == "high"]
        if high:
            lines.append(f"## {t['high_urgency']}")
            lines.append("")
            for r in high[:10]:
                _append_item(lines, r, lang=lang)
            lines.append("")

        # --- Group by cluster ---
        clustered = {}
        standalone = []
        for r in passed:
            cid = r.integration.cluster_id if r.integration else ""
            if cid:
                clustered.setdefault(cid, []).append(r)
            else:
                standalone.append(r)

        if clustered:
            lines.append(f"## {t['clusters']}")
            lines.append("")
            for cid, cluster_items in clustered.items():
                summary = cluster_items[0].integration.unified_summary if cluster_items[0].integration else ""
                lines.append(f"### {summary or cid}")
                lines.append("")
                for r in cluster_items[:5]:
                    _append_item(lines, r, lang=lang)
                if len(cluster_items) > 5:
                    lines.append(f"  *...{t['more']} {len(cluster_items) - 5} {t['items']}*")
                lines.append("")

        # --- Standalone (non-high, non-clustered) ---
        remaining = [r for r in standalone if r not in high]
        if remaining:
            # Sort by filter score descending
            remaining.sort(key=lambda r: r.filter_result.score, reverse=True)
            lines.append(f"## {t['other']}")
            lines.append("")
            for r in remaining[:20]:
                _append_item(lines, r, lang=lang)
            if len(remaining) > 20:
                lines.append(f"\n*...{t['more']} {len(remaining) - 20} {t['low_priority']}*")
            lines.append("")

    # --- Low credibility warnings ---
    low_cred = [
        r for r in passed
        if r.analysis and r.analysis.credibility and r.analysis.credibility.score < 0.3
    ]
    if low_cred:
        lines.append(f"## {t['low_cred']}")
        lines.append("")
        for r in low_cred[:5]:
            cred = r.analysis.credibility
            title = r.original.title or r.original.content[:60]
            lines.append(f"- **{title}** — {t['credibility']} {cred.score:.2f} ({cred.level})")
            if cred.red_flags:
                lines.append(f"  - {t['red_flags']}: {', '.join(cred.red_flags)}")
        lines.append("")

    return "\n".join(lines)


def _append_item(lines: list[str], r: ProcessedItem, lang: str = "zh"):
    """Append a single processed item to the report."""
    t = _I18N.get(lang, _I18N["en"])
    title = r.original.title or r.original.content[:60]
    src = r.original.source
    ts = r.original.timestamp.strftime("%m-%d %H:%M") if r.original.timestamp else ""
    score = r.filter_result.score
    url = r.original.url or ""

    # Title line
    if url:
        lines.append(f"- **[{title}]({url})**")
    else:
        lines.append(f"- **{title}**")

    # Meta line
    meta_parts = [f"`{src}`", f"{ts}"]
    if r.classification:
        c = r.classification
        meta_parts.append(f"urgency={c.urgency.value}")
        if c.topics:
            meta_parts.append(f"topics={c.topics[:3]}")
    if r.analysis and r.analysis.credibility:
        meta_parts.append(f"credibility={r.analysis.credibility.score:.1f}")
    lines.append(f"  {' | '.join(meta_parts)}")

    # Summary
    if r.analysis and r.analysis.summary_short:
        lines.append(f"  > {r.analysis.summary_short}")

    # Personalization
    if r.personalization:
        p = r.personalization
        if p.opinion:
            lines.append(f"  **{t['opinion']}**: {p.opinion}")
        if p.connection and "no direct connection" not in p.connection.lower():
            lines.append(f"  **{t['connection']}**: {p.connection}")


def build_html_report(
    results: list[ProcessedItem], topics: list[str], briefing=None, lang="zh"
) -> str:
    """Build a self-contained HTML report from processed items."""
    t = _I18N.get(lang, _I18N["en"])
    now = datetime.now(timezone.utc)
    passed = [r for r in results if r.filter_result.passed]
    filtered_out = [r for r in results if not r.filter_result.passed]
    h = html.escape

    # --- Collect stats ---
    urgency_counts: Counter = Counter()
    source_counts: Counter = Counter()
    topic_counts: Counter = Counter()
    cred_scores: list[float] = []
    for r in passed:
        source_counts[r.original.source.split(":")[0]] += 1
        if r.classification:
            urgency_counts[r.classification.urgency.value] += 1
            for tp in r.classification.topics:
                topic_counts[tp] += 1
        if r.analysis and r.analysis.credibility:
            cred_scores.append(r.analysis.credibility.score)
    avg_cred = sum(cred_scores) / len(cred_scores) if cred_scores else 0

    # --- CSS ---
    css = """\
:root {
  --bg: #f8f9fa;
  --card-bg: #fff;
  --header-from: #1a1a2e;
  --header-to: #16213e;
  --accent: #0a9396;
  --text: #212529;
  --text-muted: #6c757d;
  --must-read: #dc3545;
  --skim: #0d6efd;
  --save: #198754;
  --share: #6f42c1;
  --skip: #adb5bd;
  --urgency-high: #dc3545;
  --urgency-medium: #fd7e14;
  --urgency-low: #28a745;
  --opinion-bg: #fff3cd;
  --opinion-border: #ffc107;
  --summary-from: #e3f6f5;
  --summary-to: #bde0fe;
  --bar-track: #e9ecef;
}
*, *::before, *::after { box-sizing: border-box; }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  max-width: 900px;
  margin: 0 auto;
  padding: 0;
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }

/* Header */
.header {
  background: linear-gradient(135deg, var(--header-from), var(--header-to));
  color: #fff;
  padding: 2rem 2rem 1.5rem;
  border-radius: 0 0 16px 16px;
}
.header h1 { margin: 0 0 0.5rem; font-size: 1.6em; }
.header .meta { font-size: 0.9em; opacity: 0.85; margin-bottom: 1rem; }
.header .badges { display: flex; flex-wrap: wrap; gap: 0.4rem; }

/* Badges */
.badge {
  display: inline-block;
  padding: 0.15em 0.55em;
  border-radius: 999px;
  font-size: 0.78em;
  font-weight: 600;
  color: #fff;
  white-space: nowrap;
}
.badge.source { background: var(--text-muted); }
.badge.topic { background: var(--accent); }
.badge.stat { background: rgba(255,255,255,0.2); }
.badge.urgency-high { background: var(--urgency-high); }
.badge.urgency-medium { background: var(--urgency-medium); }
.badge.urgency-low { background: var(--urgency-low); }

/* Main */
main { padding: 1rem 1.2rem 3rem; }

/* Summary card */
.summary-card {
  background: linear-gradient(135deg, var(--summary-from), var(--summary-to));
  border-radius: 12px;
  padding: 1.5rem;
  margin-bottom: 1.5rem;
  font-size: 1.02em;
  line-height: 1.7;
}
.summary-card h2 { margin: 0 0 0.5rem; font-size: 1.15em; }

/* Sections */
section { margin-bottom: 1.5rem; }
section h2 { font-size: 1.2em; margin: 0 0 0.6rem; }

/* Trends */
.trends ul { list-style: none; padding: 0; margin: 0; }
.trends li { padding: 0.3rem 0; }
.trends li::before { content: "\\25B6"; color: var(--accent); margin-right: 0.5rem; font-size: 0.7em; vertical-align: middle; }

/* Actions */
.action-list { list-style: none; padding: 0; margin: 0; }
.action-list li { padding: 0.35rem 0; }
.action-list li::before { content: "\\2610"; margin-right: 0.5rem; font-size: 1.1em; }

/* Details / collapsible groups */
details { margin-bottom: 1rem; }
details summary {
  cursor: pointer;
  font-weight: bold;
  font-size: 1.1em;
  padding: 0.5rem 0;
  user-select: none;
}
details summary::-webkit-details-marker { margin-right: 0.3rem; }

/* Cards */
.card {
  background: var(--card-bg);
  border-left: 4px solid var(--text-muted);
  border-radius: 8px;
  padding: 1rem 1.2rem;
  margin: 0.5rem 0;
  box-shadow: 0 1px 3px rgba(0,0,0,0.08);
  transition: box-shadow 0.15s;
}
.card:hover { box-shadow: 0 2px 8px rgba(0,0,0,0.13); }
.card.must-read { border-left-color: var(--must-read); }
.card.skim { border-left-color: var(--skim); }
.card.save { border-left-color: var(--save); }
.card.share { border-left-color: var(--share); }
.card.skip { border-left-color: var(--skip); }

.card-header { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; margin-bottom: 0.4rem; }
.card-header a { font-weight: 600; font-size: 1.02em; color: var(--text); }
.card-header a:hover { color: var(--accent); }
.card-header .time { font-size: 0.82em; color: var(--text-muted); margin-left: auto; }

.topics { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-bottom: 0.3rem; }
.topics .badge { font-size: 0.72em; }

.credibility-bar {
  height: 4px;
  background: var(--bar-track);
  border-radius: 2px;
  margin: 0.4rem 0;
  overflow: hidden;
}
.credibility-bar > div { height: 100%; border-radius: 2px; }

.summary-text { font-size: 0.95em; color: #495057; margin-top: 0.3rem; }
.opinion {
  background: var(--opinion-bg);
  border-left: 3px solid var(--opinion-border);
  padding: 0.5rem 0.75rem;
  margin-top: 0.5rem;
  font-style: italic;
  font-size: 0.93em;
  border-radius: 0 4px 4px 0;
}
.connection { color: var(--text-muted); font-size: 0.9em; margin-top: 0.3rem; }

/* Source distribution bar */
.source-bar-container { margin-top: 0.8rem; }
.source-bar {
  display: flex;
  height: 22px;
  border-radius: 6px;
  overflow: hidden;
  background: var(--bar-track);
}
.source-bar > div {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.7em;
  font-weight: 600;
  color: #fff;
  white-space: nowrap;
  overflow: hidden;
  padding: 0 4px;
}
.source-bar-legend { font-size: 0.78em; color: var(--text-muted); margin-top: 0.3rem; }

/* Skip section */
.skip-list { list-style: none; padding: 0; margin: 0; }
.skip-list li { padding: 0.2rem 0; color: var(--text-muted); font-size: 0.9em; }
.skip-list li::before { content: "\\2013"; margin-right: 0.4rem; }

/* Responsive */
@media (max-width: 640px) {
  .header { padding: 1.2rem 1rem 1rem; border-radius: 0; }
  main { padding: 0.8rem; }
  .card { padding: 0.8rem; }
  .summary-card { padding: 1rem; }
  .card-header { flex-direction: column; align-items: flex-start; }
  .card-header .time { margin-left: 0; }
}
"""

    # --- Helper: render a single item card ---
    def _render_card(r: ProcessedItem, action: str) -> str:
        title = h(r.original.title or r.original.content[:60])
        src = h(r.original.source)
        ts = r.original.timestamp.strftime("%m-%d %H:%M") if r.original.timestamp else ""
        url = r.original.url or ""
        urgency = r.classification.urgency.value if r.classification else "low"
        card_cls = h(action.replace("_", "-"))

        parts: list[str] = []
        parts.append(f'<div class="card {card_cls}">')

        # Header row
        parts.append('  <div class="card-header">')
        if url:
            parts.append(f'    <a href="{h(url)}" target="_blank">{title}</a>')
        else:
            parts.append(f"    <span style=\"font-weight:600\">{title}</span>")
        parts.append(f'    <span class="badge source">{src}</span>')
        parts.append(f'    <span class="badge urgency-{h(urgency)}">{h(urgency)}</span>')
        if ts:
            parts.append(f'    <span class="time">{h(ts)}</span>')
        parts.append("  </div>")

        # Topics
        if r.classification and r.classification.topics:
            parts.append('  <div class="topics">')
            for tp in r.classification.topics[:5]:
                parts.append(f'    <span class="badge topic">{h(tp)}</span>')
            parts.append("  </div>")

        # Credibility bar
        if r.analysis and r.analysis.credibility:
            score = r.analysis.credibility.score
            pct = f"{score * 100:.0f}%"
            if score > 0.7:
                color = "#28a745"
            elif score > 0.4:
                color = "#ffc107"
            else:
                color = "#dc3545"
            parts.append(f'  <div class="credibility-bar" title="credibility {pct}">')
            parts.append(f'    <div style="width:{pct};background:{color}"></div>')
            parts.append("  </div>")

        # Summary
        if r.analysis and r.analysis.summary_short:
            parts.append(f'  <div class="summary-text">{h(r.analysis.summary_short)}</div>')

        # Personalization
        if r.personalization:
            if r.personalization.opinion:
                parts.append(
                    f'  <div class="opinion">\U0001f4a1 {h(r.personalization.opinion)}</div>'
                )
            if (
                r.personalization.connection
                and "no direct connection" not in r.personalization.connection.lower()
            ):
                parts.append(
                    f'  <div class="connection">\U0001f517 {h(r.personalization.connection)}</div>'
                )

        parts.append("</div>")
        return "\n".join(parts)

    # --- Source bar colors (deterministic) ---
    _bar_palette = [
        "#0d6efd", "#198754", "#dc3545", "#fd7e14", "#6f42c1",
        "#20c997", "#d63384", "#0dcaf0", "#ffc107", "#6c757d",
    ]

    def _source_bar_html() -> str:
        if not source_counts:
            return ""
        total = sum(source_counts.values())
        parts: list[str] = ['<div class="source-bar-container">']
        parts.append('<div class="source-bar">')
        legend_items: list[str] = []
        for i, (src, cnt) in enumerate(source_counts.most_common(10)):
            pct = cnt / total * 100
            color = _bar_palette[i % len(_bar_palette)]
            label = h(src) if pct > 10 else ""
            parts.append(
                f'  <div style="width:{pct:.1f}%;background:{color}" title="{h(src)}: {cnt}">{label}</div>'
            )
            legend_items.append(
                f'<span style="color:{color}">\u25CF</span> {h(src)} ({cnt})'
            )
        parts.append("</div>")
        parts.append(f'<div class="source-bar-legend">{" &nbsp; ".join(legend_items)}</div>')
        parts.append("</div>")
        return "\n".join(parts)

    # --- Build HTML ---
    date_str = now.strftime("%Y-%m-%d %H:%M UTC")
    parts: list[str] = []

    # Document start
    parts.append('<!DOCTYPE html>')
    parts.append(f'<html lang="{lang}">')
    parts.append("<head>")
    parts.append('  <meta charset="UTF-8">')
    parts.append('  <meta name="viewport" content="width=device-width, initial-scale=1.0">')
    parts.append(f"  <title>{t['title']} - {h(now.strftime('%Y-%m-%d'))}</title>")
    parts.append(f"  <style>\n{css}\n  </style>")
    parts.append("</head>")
    parts.append("<body>")

    # Header
    parts.append('<div class="header">')
    parts.append(f"  <h1>{t['title']}</h1>")
    parts.append(f'  <div class="meta">{t["generated"]}: {h(date_str)} &nbsp;|&nbsp; {t["topics_label"]}: {h(", ".join(topics))}</div>')
    parts.append('  <div class="badges">')
    parts.append(f'    <span class="badge stat">{t["total"]} {len(results)}</span>')
    parts.append(f'    <span class="badge stat">{t["passed"]} {len(passed)}</span>')
    parts.append(f'    <span class="badge stat">{t["filtered"]} {len(filtered_out)}</span>')
    if urgency_counts.get("high"):
        parts.append(f'    <span class="badge urgency-high">high {urgency_counts["high"]}</span>')
    if urgency_counts.get("medium"):
        parts.append(f'    <span class="badge urgency-medium">medium {urgency_counts["medium"]}</span>')
    if urgency_counts.get("low"):
        parts.append(f'    <span class="badge urgency-low">low {urgency_counts["low"]}</span>')
    if cred_scores:
        parts.append(f'    <span class="badge stat">{t["credibility"]} {avg_cred:.2f}</span>')
    parts.append("  </div>")
    parts.append("</div>")

    # Main content
    parts.append("<main>")

    if not passed:
        parts.append('<p style="text-align:center;color:var(--text-muted);padding:3rem 0;">No items passed the filter.</p>')
        parts.append("</main></body></html>")
        return "\n".join(parts)

    # Executive summary
    if briefing and briefing.executive_summary:
        parts.append('<section class="summary">')
        parts.append('  <div class="summary-card">')
        parts.append(f"    <h2>{t['summary']}</h2>")
        parts.append(f"    <p>{h(briefing.executive_summary)}</p>")
        parts.append("  </div>")
        parts.append("</section>")

    # Key trends
    if briefing and briefing.key_trends:
        parts.append('<section class="trends">')
        parts.append(f"  <h2>{t['trends']}</h2>")
        parts.append("  <ul>")
        for trend in briefing.key_trends:
            parts.append(f"    <li>{h(trend)}</li>")
        parts.append("  </ul>")
        parts.append("</section>")

    # Action items
    if briefing and briefing.action_items:
        parts.append('<section class="actions">')
        parts.append(f"  <h2>{t['actions']}</h2>")
        parts.append('  <ul class="action-list">')
        for item in briefing.action_items:
            parts.append(f"    <li>{h(item)}</li>")
        parts.append("  </ul>")
        parts.append("</section>")

    # Source distribution bar
    bar_html = _source_bar_html()
    if bar_html:
        parts.append("<section>")
        parts.append(f"  <h2>{t['source_dist']}</h2>")
        parts.append(bar_html)
        parts.append("</section>")

    # --- Items ---
    has_personalization = any(r.personalization for r in passed)

    if has_personalization:
        action_groups: dict[str, list[ProcessedItem]] = {
            "must_read": [], "skim": [], "save": [], "share": [], "skip": [],
        }
        for r in passed:
            action = r.personalization.action if r.personalization else "skim"
            action_groups.setdefault(action, []).append(r)

        action_labels = {
            "must_read": t["must_read"],
            "skim": t["skim"],
            "save": t["save"],
            "share": t["share"],
            "skip": t["skip"],
        }
        action_emoji = {
            "must_read": "\U0001f525",
            "skim": "\U0001f440",
            "save": "\U0001f4be",
            "share": "\U0001f4e4",
            "skip": "\u23ed\ufe0f",
        }

        for action_key in ["must_read", "skim", "save", "share"]:
            group = action_groups.get(action_key, [])
            if not group:
                continue
            group.sort(key=lambda r: r.personalization.priority if r.personalization else 3)
            label = action_labels.get(action_key, action_key)
            emoji = action_emoji.get(action_key, "")
            open_attr = " open" if action_key == "must_read" else ""
            css_cls = action_key.replace("_", "-")

            parts.append(f'<section class="items {css_cls}">')
            parts.append(f"  <details{open_attr}>")
            parts.append(f"    <summary>{emoji} {h(label)} ({len(group)})</summary>")
            for r in group:
                parts.append(_render_card(r, action_key))
            parts.append("  </details>")
            parts.append("</section>")

        # Skip section
        skip_group = action_groups.get("skip", [])
        if skip_group:
            parts.append('<section class="items skip">')
            parts.append("  <details>")
            parts.append(f"    <summary>\u23ed\ufe0f {t['skip']} ({len(skip_group)})</summary>")
            parts.append('    <ul class="skip-list">')
            for r in skip_group:
                title = h(r.original.title or r.original.content[:50])
                parts.append(f"      <li>{title}</li>")
            parts.append("    </ul>")
            parts.append("  </details>")
            parts.append("</section>")
    else:
        # Non-personalized: group by urgency / cluster
        high = [r for r in passed if r.classification and r.classification.urgency.value == "high"]
        if high:
            parts.append('<section class="items must-read">')
            parts.append("  <details open>")
            parts.append(f"    <summary>\U0001f525 {t['high_urgency']} ({len(high)})</summary>")
            for r in high[:10]:
                parts.append(_render_card(r, "must_read"))
            parts.append("  </details>")
            parts.append("</section>")

        # Clusters
        clustered: dict[str, list[ProcessedItem]] = {}
        standalone: list[ProcessedItem] = []
        for r in passed:
            cid = r.integration.cluster_id if r.integration else ""
            if cid:
                clustered.setdefault(cid, []).append(r)
            else:
                standalone.append(r)

        if clustered:
            parts.append('<section class="items skim">')
            parts.append("  <details open>")
            parts.append(f"    <summary>\U0001f4c1 {t['clusters']} ({len(clustered)})</summary>")
            for cid, cluster_items in clustered.items():
                summary_text = cluster_items[0].integration.unified_summary if cluster_items[0].integration else ""
                parts.append(f'    <h3 style="margin:0.8rem 0 0.3rem;font-size:1em">{h(summary_text or cid)}</h3>')
                for r in cluster_items[:5]:
                    parts.append(_render_card(r, "skim"))
                if len(cluster_items) > 5:
                    parts.append(f'    <p style="color:var(--text-muted);font-size:0.9em">\u2026{t["more"]} {len(cluster_items) - 5} {t["items"]}</p>')
            parts.append("  </details>")
            parts.append("</section>")

        remaining = [r for r in standalone if r not in high]
        if remaining:
            remaining.sort(key=lambda r: r.filter_result.score, reverse=True)
            parts.append('<section class="items skim">')
            parts.append("  <details>")
            parts.append(f"    <summary>\U0001f4cb {t['other']} ({len(remaining)})</summary>")
            for r in remaining[:20]:
                parts.append(_render_card(r, "skim"))
            if len(remaining) > 20:
                parts.append(f'    <p style="color:var(--text-muted);font-size:0.9em">\u2026{t["more"]} {len(remaining) - 20} {t["low_priority"]}</p>')
            parts.append("  </details>")
            parts.append("</section>")

    # Low credibility warnings
    low_cred = [
        r for r in passed
        if r.analysis and r.analysis.credibility and r.analysis.credibility.score < 0.3
    ]
    if low_cred:
        parts.append('<section>')
        parts.append("  <details>")
        parts.append(f'    <summary style="color:var(--must-read)">\u26a0\ufe0f {t["low_cred"]} ({len(low_cred)})</summary>')
        for r in low_cred[:5]:
            cred = r.analysis.credibility
            title = h(r.original.title or r.original.content[:60])
            flags = h(", ".join(cred.red_flags)) if cred.red_flags else ""
            parts.append(f'    <div class="card must-read">')
            parts.append(f"      <strong>{title}</strong> \u2014 {t['credibility']} {cred.score:.2f} ({h(cred.level)})")
            if flags:
                parts.append(f'      <div style="color:var(--must-read);font-size:0.9em">{t["red_flags"]}: {flags}</div>')
            parts.append("    </div>")
        parts.append("  </details>")
        parts.append("</section>")

    parts.append("</main>")
    parts.append("</body>")
    parts.append("</html>")
    return "\n".join(parts)


async def translate_report(cfg: Config, report: str) -> str:
    """Translate the full report to Chinese using the LLM."""
    import arcana

    runtime = arcana.Runtime(
        providers=cfg.build_providers(),
        budget=arcana.Budget(max_cost_usd=0.5, max_tokens=200_000),
    )

    prompt = (
        "将以下 Markdown 格式的 AI 信息简报完整翻译成中文。\n\n"
        "规则：\n"
        "- 保持 Markdown 格式不变（标题、链接、列表、引用块等）\n"
        "- URL 链接保持原样不翻译\n"
        "- 技术术语保留英文原文并在后面括号注明中文，如 prompt injection（提示注入）\n"
        "- 公司名、产品名、人名保留英文：OpenAI, ChatGPT, Gemini, Codex 等\n"
        "- source 标签（如 `OpenAI Blog`）保留原样\n"
        "- urgency=, topics=, credibility= 等元数据行翻译标签但保留值\n"
        "- 聚类摘要（### 后面的长段落）要翻译成流畅的中文概述\n"
        "- summary 引用块（> 开头）翻译成中文\n\n"
        f"---\n\n{report}"
    )

    print("  Translating to Chinese...", flush=True)
    result = await runtime.run(prompt, system="你是专业的科技新闻翻译，擅长将英文 AI/科技资讯翻译成自然流畅的中文。")

    if result.success and result.output:
        output = result.output.strip()
        # Strip markdown code block wrapper
        if output.startswith("```"):
            lines = output.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            output = "\n".join(lines).strip()
        # Strip LLM preamble — find the first heading
        idx = output.find("# ")
        if idx > 0:
            output = output[idx:]
        # Strip trailing LLM commentary after the report
        for marker in ("\n翻译完成", "\n---\n\n以上"):
            end = output.find(marker)
            if end > 0:
                output = output[:end].rstrip()
        return output

    print("  Translation failed, returning English report")
    return report


async def main():
    parser = argparse.ArgumentParser(description="AI 信息简报生成器")
    parser.add_argument("--topics", nargs="+", default=["ai"], help="话题列表")
    parser.add_argument("--out", type=str, default="", help="输出文件路径 (默认 stdout)")
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en"], help="报告语言 (zh/en)")
    args = parser.parse_args()

    print(f"{'='*50}")
    print(f"  AI 信息简报生成器")
    print(f"  话题: {args.topics} | 语言: {args.lang}")
    print(f"{'='*50}")

    cfg = Config.from_env()
    profile = load_profile()

    # 1. Fetch
    items = await fetch_items(cfg, args.topics)
    if not items:
        print("  No items fetched. Exiting.")
        return

    # 2. Process through pipeline
    response = await process_items(cfg, items, profile=profile)

    # 3. Build report
    report = build_report(
        response.results,
        args.topics,
        briefing=response.briefing if hasattr(response, 'briefing') else None,
        lang=args.lang,
    )

    # 4. Translate if needed (skip for personalized reports and HTML output)
    is_html_output = args.out and args.out.endswith(".html")
    has_personalization = any(
        r.personalization and r.personalization.opinion
        for r in response.results
    )
    if args.lang == "zh" and not has_personalization and not is_html_output:
        report = await translate_report(cfg, report)

    # 5. Output — auto-detect format from extension
    if args.out:
        if args.out.endswith(".html"):
            report = build_html_report(
                response.results,
                args.topics,
                briefing=response.briefing if hasattr(response, "briefing") else None,
                lang=args.lang,
            )
        with open(args.out, "w") as f:
            f.write(report)
        print(f"\n  Report saved to {args.out}")
    else:
        print(f"\n{'='*50}")
        print(report)


if __name__ == "__main__":
    asyncio.run(main())
