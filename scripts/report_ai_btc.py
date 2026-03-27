"""生成 AI 风向 + BTC 价格分析报告"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


async def main():
    from messageinfra import (
        Config, Pipeline, ProcessRequest, Storage,
        InfoItem, TrendAnalyzer,
    )
    from messageinfra.sources import SourceRegistry, DuckDuckGoSource, RssSource

    registry = SourceRegistry(max_items_per_source=8)

    print("=" * 70)
    print("  📊 AI 风向 + BTC 分析报告")
    print("  生成时间: " + __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"))
    print("=" * 70)

    # ── 拉取信息 ──────────────────────────────────────────────────
    print("\n⏳ 正在拉取信息源...\n")

    all_items: list[InfoItem] = []

    sources = [
        # AI 风向
        DuckDuckGoSource("AI artificial intelligence latest news March 2026", max_results=8),
        DuckDuckGoSource("large language model GPT Claude Gemini update 2026", max_results=6),
        DuckDuckGoSource("AI agent framework trend 2026", max_results=5),
        registry.hackernews(max_items=15),
        RssSource("https://huggingface.co/blog/feed.xml", source_name="HuggingFace", max_items=5),
        # BTC 分析
        DuckDuckGoSource("Bitcoin BTC price analysis today March 2026", max_results=8),
        DuckDuckGoSource("Bitcoin market outlook prediction 2026", max_results=5),
        DuckDuckGoSource("BTC ETH crypto market trend", max_results=5),
        RssSource("https://cointelegraph.com/rss", source_name="CoinTelegraph", max_items=8),
    ]

    for src in sources:
        try:
            items = await src.fetch()
            all_items.extend(items)
            print(f"  ✓ {src.name}: {len(items)} 条")
        except Exception as e:
            print(f"  ✗ {src.name}: {e}")
        finally:
            await src.close()

    print(f"\n  共收集 {len(all_items)} 条信息")

    if not all_items:
        print("  没有获取到信息，退出。")
        return

    # ── 分两批处理：AI + BTC ──────────────────────────────────────
    ai_items = [i for i in all_items if any(kw in (i.title + i.content).lower() for kw in
        ["ai", "llm", "gpt", "claude", "gemini", "model", "agent", "language model",
         "artificial intelligence", "machine learning", "neural", "transformer"])]
    btc_items = [i for i in all_items if any(kw in (i.title + i.content).lower() for kw in
        ["bitcoin", "btc", "crypto", "ethereum", "eth", "blockchain", "defi",
         "token", "mining", "halving", "market cap"])]

    # Items that didn't match either go to AI bucket (broader)
    other = [i for i in all_items if i not in ai_items and i not in btc_items]
    ai_items.extend(other[:5])  # Add some general items

    print(f"\n  AI 相关: {len(ai_items)} 条 | BTC 相关: {len(btc_items)} 条")

    config = Config.from_env()
    pipeline = Pipeline(config)

    # ── 处理 AI 信息 ──────────────────────────────────────────────
    print("\n⏳ 正在分析 AI 信息...")
    ai_results = None
    if ai_items:
        ai_req = ProcessRequest(items=ai_items[:10], filter_threshold=0.2)
        ai_results = await pipeline.process(ai_req)
        print(f"  ✓ {ai_results.stats.filtered_in}/{ai_results.stats.total} 条通过过滤")

    # ── 处理 BTC 信息 ──────────────────────────────────────────────
    print("⏳ 正在分析 BTC 信息...")
    btc_results = None
    if btc_items:
        btc_req = ProcessRequest(items=btc_items[:10], filter_threshold=0.2)
        btc_results = await pipeline.process(btc_req)
        print(f"  ✓ {btc_results.stats.filtered_in}/{btc_results.stats.total} 条通过过滤")

    # ── 输出报告 ──────────────────────────────────────────────────
    print("\n")
    print("=" * 70)
    print("  🤖 一、AI 风向报告")
    print("=" * 70)

    if ai_results:
        passed = [r for r in ai_results.results if r.filter_result.passed]

        # 按 urgency 分组
        high = [r for r in passed if r.classification and r.classification.urgency == "high"]
        medium = [r for r in passed if r.classification and r.classification.urgency == "medium"]
        low = [r for r in passed if r.classification and r.classification.urgency in ("low", None)]

        if high:
            print(f"\n  🔴 重要动态 ({len(high)} 条)")
            for r in high:
                _print_item(r)

        if medium:
            print(f"\n  🟡 值得关注 ({len(medium)} 条)")
            for r in medium:
                _print_item(r)

        if low:
            print(f"\n  🟢 一般信息 ({len(low)} 条)")
            for r in low[:5]:  # Only show top 5 low
                _print_item(r)

        # 聚类
        clusters = {}
        for r in passed:
            if r.integration and r.integration.cluster_id:
                cid = r.integration.cluster_id
                if cid not in clusters:
                    clusters[cid] = {"items": [], "summary": r.integration.unified_summary}
                clusters[cid]["items"].append(r.original.title)
        if clusters:
            print(f"\n  📎 话题聚合 ({len(clusters)} 个)")
            for cid, info in clusters.items():
                print(f"    [{cid}] ({len(info['items'])} 条)")
                if info["summary"]:
                    print(f"      {info['summary'][:100]}")
                for t in info["items"][:3]:
                    print(f"      - {t[:60]}")

        # 主题词云
        all_topics = []
        for r in passed:
            if r.classification:
                all_topics.extend(r.classification.topics)
        if all_topics:
            from collections import Counter
            top_topics = Counter(all_topics).most_common(10)
            print(f"\n  🏷️  热门话题: {', '.join(f'{t}({c})' for t, c in top_topics)}")

    print("\n")
    print("=" * 70)
    print("  💰 二、BTC 价格分析报告")
    print("=" * 70)

    if btc_results:
        passed = [r for r in btc_results.results if r.filter_result.passed]

        high = [r for r in passed if r.classification and r.classification.urgency == "high"]
        medium = [r for r in passed if r.classification and r.classification.urgency == "medium"]
        low = [r for r in passed if r.classification and r.classification.urgency in ("low", None)]

        if high:
            print(f"\n  🔴 重要动态 ({len(high)} 条)")
            for r in high:
                _print_item(r)

        if medium:
            print(f"\n  🟡 市场分析 ({len(medium)} 条)")
            for r in medium:
                _print_item(r)

        if low:
            print(f"\n  🟢 一般信息 ({len(low)} 条)")
            for r in low[:5]:
                _print_item(r)

        # 可信度警告
        suspicious = [r for r in passed if r.analysis and r.analysis.credibility.score < 0.5]
        if suspicious:
            print(f"\n  ⚠️  低可信度信息 ({len(suspicious)} 条)")
            for r in suspicious:
                cred = r.analysis.credibility
                print(f"    - {r.original.title[:50]}")
                print(f"      可信度: {cred.level} ({cred.score:.2f})")
                if cred.red_flags:
                    print(f"      Red flags: {', '.join(cred.red_flags[:3])}")

        # 主题
        all_topics = []
        for r in passed:
            if r.classification:
                all_topics.extend(r.classification.topics)
        if all_topics:
            from collections import Counter
            top_topics = Counter(all_topics).most_common(10)
            print(f"\n  🏷️  热门话题: {', '.join(f'{t}({c})' for t, c in top_topics)}")

    # ── 汇总 ──────────────────────────────────────────────────────
    cost = getattr(pipeline.runtime, "budget_used_usd", None)
    ai_time = ai_results.stats.processing_time_ms if ai_results else 0
    btc_time = btc_results.stats.processing_time_ms if btc_results else 0

    print(f"\n{'=' * 70}")
    print(f"  📋 报告汇总")
    print(f"{'=' * 70}")
    print(f"  AI 信息: {ai_results.stats.filtered_in if ai_results else 0} 条有效 / {ai_results.stats.total if ai_results else 0} 条")
    print(f"  BTC 信息: {btc_results.stats.filtered_in if btc_results else 0} 条有效 / {btc_results.stats.total if btc_results else 0} 条")
    print(f"  处理耗时: {(ai_time + btc_time) / 1000:.1f}s")
    print(f"  费用: ~${cost:.4f}" if cost else "  费用: unknown")
    print(f"{'=' * 70}")


def _print_item(r):
    """打印单条处理结果"""
    title = r.original.title[:60] if r.original.title else r.original.content[:60]
    source = r.original.source
    score = r.filter_result.score

    print(f"\n    📌 {title}")
    print(f"       来源: {source} | 相关度: {score:.2f}")

    if r.classification:
        c = r.classification
        topics = ", ".join(c.topics[:4]) if c.topics else "N/A"
        print(f"       分类: {topics} | {c.info_type}")

    if r.analysis:
        a = r.analysis
        if a.summary_short:
            print(f"       摘要: {a.summary_short[:80]}")
        if a.entities:
            ents = ", ".join(e.text for e in a.entities[:5])
            print(f"       实体: {ents}")

        cred = a.credibility
        if cred.level != "unknown":
            icon = {"verified": "🟢", "likely_true": "🟢", "uncertain": "🟡",
                    "suspicious": "🔴", "likely_false": "🔴"}.get(cred.level, "⚪")
            print(f"       可信度: {icon} {cred.level} ({cred.score:.2f})")
            if cred.red_flags:
                print(f"       ⚠️  {', '.join(cred.red_flags[:2])}")


if __name__ == "__main__":
    asyncio.run(main())
