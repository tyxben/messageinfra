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
from messageinfra.sources.registry import SourceRegistry


async def fetch_items(cfg: Config, topics: list[str]) -> list:
    """Concurrently fetch from all sources for given topics."""
    reg = SourceRegistry(source_keys=cfg.source_keys)
    sources = reg.by_topics(topics)
    sources.append(reg.hackernews(story_type="top", max_items=15))

    print(f"  Fetching from {len(sources)} sources...", flush=True)
    items = await SourceRegistry.fetch_concurrent(sources)
    print(f"  Fetched {len(items)} items")
    # Shuffle so no single source dominates the batch
    random.shuffle(items)
    return items


async def process_items(cfg: Config, items: list, profile=None) -> ProcessResponse:
    """Run items through the pipeline."""
    pipeline = Pipeline(cfg, profile=profile)
    request = ProcessRequest(items=items, filter_threshold=0.25)

    print(f"  Processing {len(items)} items through pipeline...", flush=True)
    response = await pipeline.process(request)
    print(
        f"  Done: {response.stats.filtered_in} passed / "
        f"{response.stats.filtered_out} filtered out / "
        f"{response.stats.processing_time_ms}ms"
    )
    return response


def build_report(results: list[ProcessedItem], topics: list[str], briefing=None) -> str:
    """Build a markdown report from processed items."""
    now = datetime.now(timezone.utc)
    passed = [r for r in results if r.filter_result.passed]
    filtered_out = [r for r in results if not r.filter_result.passed]

    lines = []
    lines.append(f"# AI 信息简报")
    lines.append(f"**生成时间**: {now.strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**话题**: {', '.join(topics)}")
    lines.append(f"**总计**: {len(results)} items, {len(passed)} 通过过滤, {len(filtered_out)} 被过滤")
    lines.append("")

    if not passed:
        lines.append("*No items passed the filter.*")
        return "\n".join(lines)

    # --- Stats ---
    lines.append("## 概览")
    lines.append("")

    # By urgency
    urgency_counts = Counter()
    for r in passed:
        if r.classification:
            urgency_counts[r.classification.urgency.value] += 1
    if urgency_counts:
        lines.append(f"- **紧急度**: {', '.join(f'{k}: {v}' for k, v in urgency_counts.most_common())}")

    # By source
    source_counts = Counter(r.original.source.split(":")[0] for r in passed)
    lines.append(f"- **来源分布**: {', '.join(f'{k}: {v}' for k, v in source_counts.most_common(8))}")

    # Top topics
    topic_counts = Counter()
    for r in passed:
        if r.classification:
            for t in r.classification.topics:
                topic_counts[t] += 1
    if topic_counts:
        lines.append(f"- **热门标签**: {', '.join(f'{k}({v})' for k, v in topic_counts.most_common(10))}")

    # Credibility overview
    cred_scores = []
    for r in passed:
        if r.analysis and r.analysis.credibility:
            cred_scores.append(r.analysis.credibility.score)
    if cred_scores:
        avg_cred = sum(cred_scores) / len(cred_scores)
        lines.append(f"- **平均可信度**: {avg_cred:.2f}")

    lines.append("")

    # --- Briefing sections (from personalization) ---
    if briefing:
        if briefing.executive_summary:
            lines.append("## 今日概要")
            lines.append("")
            lines.append(briefing.executive_summary)
            lines.append("")

        if briefing.key_trends:
            lines.append("## 关键趋势")
            lines.append("")
            for trend in briefing.key_trends:
                lines.append(f"- {trend}")
            lines.append("")

        if briefing.action_items:
            lines.append("## 行动清单")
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
            "must_read": "必读",
            "skim": "浏览",
            "save": "收藏",
            "share": "分享",
            "skip": "跳过",
        }

        for action in ["must_read", "skim", "save", "share"]:
            group = action_groups.get(action, [])
            if not group:
                continue
            group.sort(key=lambda r: r.personalization.priority if r.personalization else 3)
            lines.append(f"## {action_labels.get(action, action)} ({len(group)})")
            lines.append("")
            for r in group:
                _append_item(lines, r)
            lines.append("")

        # Skip section — compact, just titles
        skip_group = action_groups.get("skip", [])
        if skip_group:
            lines.append(f"## 跳过 ({len(skip_group)})")
            lines.append("")
            for r in skip_group:
                title = r.original.title or r.original.content[:50]
                lines.append(f"- ~~{title}~~")
            lines.append("")
    else:
        # --- High urgency items ---
        high = [r for r in passed if r.classification and r.classification.urgency.value == "high"]
        if high:
            lines.append("## 高紧急度")
            lines.append("")
            for r in high[:10]:
                _append_item(lines, r)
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
            lines.append("## 主题聚类")
            lines.append("")
            for cid, cluster_items in clustered.items():
                summary = cluster_items[0].integration.unified_summary if cluster_items[0].integration else ""
                lines.append(f"### {summary or cid}")
                lines.append("")
                for r in cluster_items[:5]:
                    _append_item(lines, r)
                if len(cluster_items) > 5:
                    lines.append(f"  *...还有 {len(cluster_items) - 5} 条*")
                lines.append("")

        # --- Standalone (non-high, non-clustered) ---
        remaining = [r for r in standalone if r not in high]
        if remaining:
            # Sort by filter score descending
            remaining.sort(key=lambda r: r.filter_result.score, reverse=True)
            lines.append("## 其他重要信息")
            lines.append("")
            for r in remaining[:20]:
                _append_item(lines, r)
            if len(remaining) > 20:
                lines.append(f"\n*...还有 {len(remaining) - 20} 条低优先级信息*")
            lines.append("")

    # --- Low credibility warnings ---
    low_cred = [
        r for r in passed
        if r.analysis and r.analysis.credibility and r.analysis.credibility.score < 0.3
    ]
    if low_cred:
        lines.append("## 低可信度警告")
        lines.append("")
        for r in low_cred[:5]:
            cred = r.analysis.credibility
            title = r.original.title or r.original.content[:60]
            lines.append(f"- **{title}** — 可信度 {cred.score:.2f} ({cred.level})")
            if cred.red_flags:
                lines.append(f"  - 红旗: {', '.join(cred.red_flags)}")
        lines.append("")

    return "\n".join(lines)


def _append_item(lines: list[str], r: ProcessedItem):
    """Append a single processed item to the report."""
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
            lines.append(f"  **意见**: {p.opinion}")
        if p.connection and "no direct connection" not in p.connection.lower():
            lines.append(f"  **关联**: {p.connection}")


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
    )

    # 4. Translate if needed (skip for personalized reports — already has Chinese content)
    has_personalization = any(
        r.personalization and r.personalization.opinion
        for r in response.results
    )
    if args.lang == "zh" and not has_personalization:
        report = await translate_report(cfg, report)

    # 5. Output
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
        print(f"\n  Report saved to {args.out}")
    else:
        print(f"\n{'='*50}")
        print(report)


if __name__ == "__main__":
    asyncio.run(main())
