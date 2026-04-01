"""
messageinfra source 测试教程
============================

运行方式:
    # 测试所有免费 source（无需 key）
    python scripts/demo_sources.py

    # 测试需要 key 的 source（先设环境变量）
    export NEWSAPI_API_KEY="xxx"
    export TAVILY_API_KEY="tvly-xxx"
    export SERPER_API_KEY="xxx"
    export ALPHAVANTAGE_API_KEY="xxx"
    python scripts/demo_sources.py --all
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Auto-load .env so API keys are available
from messageinfra.config import Config
Config.from_env()

from messageinfra.sources.registry import SourceRegistry


def fmt_item(item, index):
    """格式化单条信息."""
    title = (item.title or item.content[:60])[:75]
    meta_parts = []
    for key in ("stars", "score", "reactions", "sentiment_score", "relevance_score", "position"):
        if key in item.metadata:
            meta_parts.append(f"{key}={item.metadata[key]}")
    if "tags" in item.metadata:
        tags = item.metadata["tags"]
        if isinstance(tags, list):
            meta_parts.append(f"tags={tags[:3]}")
    if "authors" in item.metadata:
        meta_parts.append(f"by={item.metadata['authors'][:40]}")
    if "news_source" in item.metadata:
        meta_parts.append(f"via={item.metadata['news_source']}")

    meta = f"  ({', '.join(meta_parts)})" if meta_parts else ""
    return f"  {index}. {title}{meta}"


async def test_source(src, show_n=5):
    """测试单个 source."""
    try:
        items = await src.fetch()
        print(f"\n{'='*65}")
        print(f"  {src.name} — {len(items)} items fetched")
        print(f"{'='*65}")
        for i, item in enumerate(items[:show_n], 1):
            print(fmt_item(item, i))
        if len(items) > show_n:
            print(f"  ... and {len(items) - show_n} more")
        return True
    except Exception as e:
        print(f"\n  {src.name} — FAILED: {e}")
        return False
    finally:
        await src.close()


async def demo_free_sources():
    """
    教程 1: 免费 source（无需 API key）
    ====================================
    这些 source 直接用，不需要注册。
    """
    print("\n" + "=" * 65)
    print("  教程 1: 免费 Source（无需 API Key）")
    print("=" * 65)

    reg = SourceRegistry()

    # --- 1. GitHub Trending ---
    # 获取本周热门 Python 项目
    print("\n--- GitHub: 本周 trending Python repos ---")
    await test_source(reg.github(language="python", max_items=10))

    # --- 2. ArXiv ---
    # 获取最新 AI/ML 论文
    print("\n--- ArXiv: 最新 AI + ML 论文 ---")
    await test_source(reg.arxiv(query="cat:cs.AI OR cat:cs.LG", max_items=8))

    # --- 3. Lobste.rs ---
    # 高质量技术社区，类似 HN 但更精
    print("\n--- Lobste.rs: AI 标签下的热门帖子 ---")
    await test_source(reg.lobsters(tag="ai", max_items=8))

    # --- 4. Reddit ---
    # 获取 r/MachineLearning 热帖
    print("\n--- Reddit: r/MachineLearning 热帖 ---")
    await test_source(reg.reddit("MachineLearning", sort="hot", max_items=8))

    # --- 5. DEV.to ---
    # 开发者社区文章
    print("\n--- DEV.to: AI 标签文章 ---")
    await test_source(reg.devto(tag="ai", max_items=8))

    # --- 6. Hacker News ---
    # 经典技术社区
    print("\n--- Hacker News: Top Stories ---")
    await test_source(reg.hackernews(story_type="top", max_items=8))

    # --- 7. DuckDuckGo ---
    # 无需 key 的搜索
    print("\n--- DuckDuckGo: 搜索 'AI agents 2026' ---")
    await test_source(reg.search("AI agents 2026", max_results=5))


async def demo_apikey_sources():
    """
    教程 2: 需要 API Key 的 Source
    ================================
    需要先设置环境变量，见文件头部说明。
    """
    print("\n" + "=" * 65)
    print("  教程 2: API Key Source（免费额度）")
    print("=" * 65)

    reg = SourceRegistry()
    tested = 0

    # --- NewsAPI ---
    key = os.environ.get("NEWSAPI_API_KEY")
    if key:
        print("\n--- NewsAPI: 搜索 AI 新闻 ---")
        await test_source(reg.newsapi(api_key=key, query="artificial intelligence", max_items=8))
        tested += 1
    else:
        print("\n  [SKIP] NewsAPI — 未设置 NEWSAPI_API_KEY")

    # --- Tavily ---
    key = os.environ.get("TAVILY_API_KEY")
    if key:
        print("\n--- Tavily: AI 搜索 'latest LLM breakthroughs' ---")
        await test_source(reg.tavily(api_key=key, query="latest LLM breakthroughs 2026", max_results=5))
        tested += 1
    else:
        print("\n  [SKIP] Tavily — 未设置 TAVILY_API_KEY")

    # --- Serper ---
    key = os.environ.get("SERPER_API_KEY")
    if key:
        print("\n--- Serper: Google 新闻搜索 'AI agents' ---")
        await test_source(reg.serper(api_key=key, query="AI agents", search_type="news", num=8))
        tested += 1
    else:
        print("\n  [SKIP] Serper — 未设置 SERPER_API_KEY")

    # --- Alpha Vantage ---
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if key:
        print("\n--- Alpha Vantage: 科技板块情绪分析 ---")
        await test_source(reg.alphavantage(api_key=key, topics="technology", tickers="NVDA,MSFT"))
        tested += 1
    else:
        print("\n  [SKIP] Alpha Vantage — 未设置 ALPHAVANTAGE_API_KEY")

    if tested == 0:
        print("\n  没有设置任何 API Key，跳过全部。")
        print("  设置方法:")
        print("    export NEWSAPI_API_KEY='你的key'")
        print("    export TAVILY_API_KEY='tvly-你的key'")
        print("    export SERPER_API_KEY='你的key'")
        print("    export ALPHAVANTAGE_API_KEY='你的key'")


async def demo_combined_ai_radar():
    """
    教程 3: 组合使用 — AI 信息雷达
    ================================
    并发从多个 source 拉取，合并结果。
    这就是 messageinfra pipeline 的输入方式。
    """
    print("\n" + "=" * 65)
    print("  教程 3: AI 信息雷达 — 并发抓取 + 合并")
    print("=" * 65)

    reg = SourceRegistry()

    sources = [
        reg.arxiv(query="cat:cs.AI OR cat:cs.CL", max_items=5),
        reg.github(language="python", max_items=5),
        reg.lobsters(tag="ai", max_items=5),
        reg.reddit("MachineLearning", max_items=5),
        reg.devto(tag="ai", max_items=5),
    ]

    # 并发抓取
    print("\n  并发抓取中...")
    start = datetime.now(timezone.utc)

    async def fetch_one(src):
        try:
            items = await src.fetch()
            return src.name, items
        except Exception as e:
            return src.name, f"ERROR: {e}"
        finally:
            await src.close()

    results = await asyncio.gather(*[fetch_one(s) for s in sources])
    elapsed = (datetime.now(timezone.utc) - start).total_seconds()

    # 汇总
    all_items = []
    for name, items in results:
        if isinstance(items, str):
            print(f"  {name}: {items}")
        else:
            print(f"  {name}: {len(items)} items")
            all_items.extend(items)

    print(f"\n  总计: {len(all_items)} items, 耗时 {elapsed:.1f}s")
    print(f"  来源分布: {', '.join(f'{n}={len(i) if isinstance(i, list) else 0}' for n, i in results)}")

    # 展示最新的 10 条
    all_items.sort(key=lambda x: x.timestamp or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    print(f"\n  最新 10 条:")
    for i, item in enumerate(all_items[:10], 1):
        ts = item.timestamp.strftime("%m-%d %H:%M") if item.timestamp else "unknown"
        title = (item.title or item.content[:50])[:60]
        print(f"  {i}. [{ts}] [{item.source}] {title}")


async def demo_registry_presets():
    """
    教程 4: 使用 Registry 预设 Topic
    =================================
    SourceRegistry 内置了 ai/tech/crypto 等话题的预设 feed。
    """
    print("\n" + "=" * 65)
    print("  教程 4: Registry 预设话题 feed")
    print("=" * 65)

    reg = SourceRegistry()

    # 查看有哪些预设话题
    from messageinfra.sources.registry import CURATED_FEEDS
    print("\n  内置话题:")
    for topic in sorted(CURATED_FEEDS.keys()):
        feeds = CURATED_FEEDS[topic]
        print(f"    {topic}: {len(feeds)} feeds")

    # 用法示例：获取 AI 话题的所有 RSS feed
    print("\n  用法: reg.by_topics(['ai'])")
    ai_sources = reg.by_topics(["ai"])
    print(f"  返回 {len(ai_sources)} 个 RSS source:")
    for src in ai_sources[:5]:
        print(f"    - {src.name}")

    # 也可以自定义 feed
    print("\n  自定义 feed:")
    print("    reg.add_feed('my-topic', 'https://example.com/rss')")
    print("    sources = reg.get_topic_sources('my-topic')")


async def main():
    parser = argparse.ArgumentParser(description="messageinfra source 测试教程")
    parser.add_argument("--all", action="store_true", help="包含需要 API key 的 source")
    parser.add_argument("--demo", type=int, choices=[1, 2, 3, 4], help="只运行指定教程 (1-4)")
    args = parser.parse_args()

    print("=" * 65)
    print("  messageinfra Source 测试教程")
    print(f"  时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 65)

    if args.demo:
        demos = {1: demo_free_sources, 2: demo_apikey_sources, 3: demo_combined_ai_radar, 4: demo_registry_presets}
        await demos[args.demo]()
    else:
        await demo_free_sources()
        if args.all:
            await demo_apikey_sources()
        await demo_combined_ai_radar()
        await demo_registry_presets()

    print("\n" + "=" * 65)
    print("  Done!")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
