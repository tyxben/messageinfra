"""Test messageinfra with real interests: AI/LLM updates + Crypto market."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# .env is auto-loaded by Config.from_env()


async def main():
    from messageinfra import (
        Config, Pipeline, ProcessRequest, SourceRegistry, Storage,
        InfoItem, TrendAnalyzer,
    )
    from messageinfra.sources import HackerNewsSource, DuckDuckGoSource, RssSource

    registry = SourceRegistry(max_items_per_source=10)

    print("=" * 70)
    print("  MessageInfra — AI + Crypto 信息雷达测试")
    print("=" * 70)

    # ── Phase 1: 拉取信息 ──────────────────────────────────────────
    print("\n📡 Phase 1: 拉取信息源\n")

    all_items: list[InfoItem] = []

    # AI sources
    ai_sources = [
        registry.hackernews(max_items=10),
        DuckDuckGoSource("large language model update 2026", max_results=8),
        DuckDuckGoSource("GPT Claude Gemini new release", max_results=5),
        RssSource("https://openai.com/blog/rss.xml", source_name="OpenAI Blog", max_items=5),
        RssSource("https://huggingface.co/blog/feed.xml", source_name="HuggingFace Blog", max_items=5),
    ]

    # Crypto sources
    crypto_sources = [
        DuckDuckGoSource("BTC Bitcoin price analysis today", max_results=8),
        DuckDuckGoSource("ETH Ethereum BNB market 2026", max_results=5),
        RssSource("https://cointelegraph.com/rss", source_name="CoinTelegraph", max_items=8),
        RssSource("https://www.reddit.com/r/cryptocurrency/.rss", source_name="r/cryptocurrency", max_items=8),
    ]

    for label, sources in [("AI/LLM", ai_sources), ("Crypto", crypto_sources)]:
        print(f"  [{label}]")
        for src in sources:
            try:
                items = await src.fetch()
                all_items.extend(items)
                print(f"    ✓ {src.name}: {len(items)} items")
            except Exception as e:
                print(f"    ✗ {src.name}: {e}")
            finally:
                await src.close()

    print(f"\n  Total: {len(all_items)} items collected")

    if not all_items:
        print("  No items fetched, exiting.")
        return

    # ── Phase 2: Pipeline 处理 ──────────────────────────────────
    print("\n🔬 Phase 2: AI Pipeline 处理 (Filter → Classify ∥ Analyze+Credibility → Integrate)\n")

    config = Config.from_env()
    pipeline = Pipeline(config)

    # Process top 15 items to save cost
    test_items = all_items[:15]
    request = ProcessRequest(items=test_items, filter_threshold=0.25)

    print(f"  Processing {len(test_items)} items with DeepSeek...")
    try:
        result = await pipeline.process(request)
    except Exception as e:
        print(f"  ✗ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return

    print(f"  ✓ Done in {result.stats.processing_time_ms}ms")
    print(f"  ✓ {result.stats.filtered_in} passed / {result.stats.filtered_out} filtered out")

    # ── Phase 3: 展示结果 ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("  📊 处理结果")
    print("=" * 70)

    # Passed items
    passed = [r for r in result.results if r.filter_result.passed]
    filtered = [r for r in result.results if not r.filter_result.passed]

    if passed:
        print(f"\n  ✅ 通过的信息 ({len(passed)} 条):\n")
        for i, r in enumerate(passed, 1):
            print(f"  ── [{i}] {r.original.title[:65]}")
            print(f"     来源: {r.original.source}")
            print(f"     过滤: score={r.filter_result.score:.2f}")

            if r.classification:
                c = r.classification
                urgency_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(c.urgency, "⚪")
                print(f"     分类: {', '.join(c.topics)} | {urgency_icon} {c.urgency} | {c.info_type}")

            if r.analysis:
                a = r.analysis
                print(f"     摘要: {a.summary_short[:80]}")

                # Credibility
                cred = a.credibility
                cred_icon = {
                    "verified": "🟢", "likely_true": "🟢",
                    "uncertain": "🟡",
                    "suspicious": "🔴", "likely_false": "🔴",
                }.get(cred.level, "⚪")
                print(f"     可信度: {cred_icon} {cred.level} ({cred.score:.2f})")
                if cred.red_flags:
                    print(f"     ⚠️  Red flags: {', '.join(cred.red_flags)}")

                if a.entities:
                    ents = ", ".join(f"{e.text}" for e in a.entities[:6])
                    print(f"     实体: {ents}")

            if r.integration and r.integration.cluster_id:
                print(f"     聚类: {r.integration.cluster_id}")

            print()

    if filtered:
        print(f"  ❌ 过滤掉的 ({len(filtered)} 条):\n")
        for r in filtered:
            print(f"     - {r.original.title[:50]} | score={r.filter_result.score:.2f} | {r.filter_result.reason[:40]}")
        print()

    # ── Phase 4: 存储 + 摘要 ─────────────────────────────────
    print("=" * 70)
    print("  💾 存储测试")
    print("=" * 70)

    async with Storage(":memory:") as store:
        saved = await store.save_batch([r for r in result.results if r.filter_result.passed])
        print(f"\n  ✓ 存储了 {saved} 条通过的信息")
        counts = await store.count_items()
        print(f"  ✓ 数据库: {counts}")

        recent = await store.recent_items(limit=5)
        if recent:
            print(f"  ✓ 最近 {len(recent)} 条:")
            for item in recent:
                topics = ", ".join(item["topics"]) if item["topics"] else "N/A"
                print(f"     [{item['urgency']}] {item['title'][:45]} | {topics}")

    cost = getattr(pipeline.runtime, "budget_used_usd", None)
    cost_str = f"~${cost:.4f}" if cost is not None else "unknown (b9)"
    print(f"\n{'=' * 70}")
    print(f"  ✅ 测试完成! Pipeline cost: {cost_str}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    asyncio.run(main())
