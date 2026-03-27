"""Live integration test — test real source fetching and full pipeline."""

import asyncio
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


async def test_sources():
    """Test fetching from real public sources (no API key needed)."""
    from messageinfra.sources import SourceRegistry, HackerNewsSource, DuckDuckGoSource

    registry = SourceRegistry(max_items_per_source=5)

    print("=" * 60)
    print("1. Testing Source Registry")
    print("=" * 60)
    print(f"   Available topics: {registry.topics}")
    print()

    # Test Hacker News
    print("2. Fetching Hacker News (top 5)...")
    try:
        hn = registry.hackernews(max_items=5)
        items = await hn.fetch()
        print(f"   ✓ Got {len(items)} items")
        for item in items[:3]:
            print(f"     - {item.title[:60]}...")
            print(f"       source={item.source}, score={item.metadata.get('score', '?')}")
        await hn.close()
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    print()

    # Test DuckDuckGo
    print("3. Searching DuckDuckGo for 'AI agent framework 2026'...")
    try:
        ddg = registry.search("AI agent framework 2026", max_results=5)
        items = await ddg.fetch()
        print(f"   ✓ Got {len(items)} results")
        for item in items[:3]:
            print(f"     - {item.title[:60]}")
            print(f"       {item.url[:80]}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    print()

    # Test RSS (tech topic)
    print("4. Fetching RSS feeds (tech topic, first 2 feeds)...")
    tech_sources = registry.by_topics(["tech"])[:2]
    for src in tech_sources:
        try:
            items = await src.fetch()
            print(f"   ✓ {src.name}: {len(items)} items")
            if items:
                print(f"     - {items[0].title[:60]}")
        except Exception as e:
            print(f"   ✗ {src.name}: {e}")
        finally:
            await src.close()
    print()

    # Test RSSHub
    print("5. Fetching via RSSHub (GitHub Trending)...")
    try:
        gh = registry.rsshub("github/trending/daily/any", name="GitHub Trending")
        items = await gh.fetch()
        print(f"   ✓ Got {len(items)} items")
        for item in items[:3]:
            print(f"     - {item.title[:60]}")
        await gh.close()
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    print()

    # Collect all items for pipeline test
    print("6. Collecting items from multiple topics...")
    all_items = []
    sources = registry.by_topics(["tech", "ai"])[:3]  # First 3 sources
    for src in sources:
        try:
            fetched = await src.fetch()
            all_items.extend(fetched)
            print(f"   ✓ {src.name}: {len(fetched)} items")
        except Exception as e:
            print(f"   ✗ {src.name}: {e}")
        finally:
            await src.close()
    print(f"   Total collected: {len(all_items)} items")
    return all_items


async def test_storage(items):
    """Test storing and querying items."""
    from messageinfra import Storage, ProcessedItem, FilterResult

    print()
    print("=" * 60)
    print("7. Testing Storage")
    print("=" * 60)

    async with Storage(":memory:") as store:
        # Save some items as processed (fake filter pass)
        saved = 0
        for item in items[:10]:
            pi = ProcessedItem(
                original=item,
                filter_result=FilterResult(passed=True, score=0.7, reason="test"),
            )
            await store.save_item(pi)
            saved += 1
        print(f"   ✓ Saved {saved} items")

        counts = await store.count_items()
        print(f"   ✓ Counts: {counts}")

        recent = await store.recent_items(limit=3)
        print(f"   ✓ Recent {len(recent)} items:")
        for r in recent:
            print(f"     - {r['title'][:50]}")

        # Memory
        await store.memory_set("test_key", "test_value")
        val = await store.memory_get("test_key")
        print(f"   ✓ Memory: set/get works (got '{val}')")


async def test_pipeline(items):
    """Test the full pipeline with real LLM (needs API key)."""
    from messageinfra import Pipeline, Config, ProcessRequest

    api_key = os.environ.get("MESSAGEINFRA_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    provider = os.environ.get("MESSAGEINFRA_PROVIDER", "deepseek")

    if not api_key:
        print()
        print("=" * 60)
        print("8. Pipeline Test — SKIPPED (no API key)")
        print("=" * 60)
        print("   Set MESSAGEINFRA_API_KEY or DEEPSEEK_API_KEY to test pipeline")
        print("   Example: DEEPSEEK_API_KEY=sk-xxx python scripts/test_live.py")
        return

    print()
    print("=" * 60)
    print(f"8. Testing Pipeline (provider={provider}, {len(items[:5])} items)")
    print("=" * 60)

    config = Config.from_env()
    if not config.provider.api_key:
        # Try common env vars
        for env_key in ["DEEPSEEK_API_KEY", "OPENAI_API_KEY"]:
            key = os.environ.get(env_key)
            if key:
                config.provider.api_key = key
                config.provider.name = env_key.split("_")[0].lower()
                break

    pipeline = Pipeline(config)

    # Only process 5 items to save cost
    test_items = items[:5]
    request = ProcessRequest(items=test_items, filter_threshold=0.3)

    print(f"   Processing {len(test_items)} items...")
    try:
        result = await pipeline.process(request)
        print(f"   ✓ Status: {result.status}")
        print(f"   ✓ Stats: {result.stats.total} total, {result.stats.filtered_in} passed, {result.stats.filtered_out} filtered out")
        print(f"   ✓ Time: {result.stats.processing_time_ms}ms")
        print()

        for r in result.results:
            status = "✓ PASS" if r.filter_result.passed else "✗ FAIL"
            print(f"   [{status}] {r.original.title[:50]}")
            print(f"     Filter: score={r.filter_result.score:.2f}, reason={r.filter_result.reason[:40]}")

            if r.classification:
                c = r.classification
                print(f"     Class: topics={c.topics}, urgency={c.urgency}, type={c.info_type}")

            if r.analysis:
                a = r.analysis
                print(f"     Summary: {a.summary_short[:60]}")
                print(f"     Credibility: {a.credibility.level} ({a.credibility.score:.2f})")
                if a.credibility.red_flags:
                    print(f"     Red flags: {a.credibility.red_flags}")
                if a.entities:
                    ents = ", ".join(f"{e.text}({e.entity_type})" for e in a.entities[:5])
                    print(f"     Entities: {ents}")

            if r.integration and r.integration.cluster_id:
                print(f"     Cluster: {r.integration.cluster_id}")

            print()

    except Exception as e:
        print(f"   ✗ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()


async def main():
    print("MessageInfra Live Test")
    print("=" * 60)
    print()

    # 1. Test sources
    items = await test_sources()

    # 2. Test storage
    if items:
        await test_storage(items)

    # 3. Test pipeline (if API key available)
    if items:
        await test_pipeline(items)

    print()
    print("=" * 60)
    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
