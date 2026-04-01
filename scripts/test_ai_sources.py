"""Live test: fetch AI-related info from all sources."""

import asyncio
from messageinfra.sources.registry import SourceRegistry


async def main():
    reg = SourceRegistry()

    sources = [
        reg.github(language="python"),        # GitHub trending Python repos
        reg.github(mode="events"),            # GitHub public events
        reg.lobsters(tag="ai"),               # Lobsters AI tag
        reg.reddit("MachineLearning", sort="hot"),  # r/MachineLearning
        reg.reddit("artificial", sort="hot"),       # r/artificial
        reg.devto(tag="ai"),                  # DEV.to AI articles
        reg.hackernews(story_type="top", max_items=15),  # HN top stories
    ]

    for src in sources:
        try:
            items = await src.fetch()
            print(f"\n{'='*60}")
            print(f"  {src.name} — {len(items)} items")
            print(f"{'='*60}")
            for item in items[:5]:
                title = item.title[:70] if item.title else item.content[:70]
                meta_parts = []
                if "stars" in item.metadata:
                    meta_parts.append(f"stars:{item.metadata['stars']}")
                if "score" in item.metadata:
                    meta_parts.append(f"score:{item.metadata['score']}")
                if "reactions" in item.metadata:
                    meta_parts.append(f"reactions:{item.metadata['reactions']}")
                if "tags" in item.metadata:
                    meta_parts.append(f"tags:{item.metadata['tags'][:3]}")
                meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
                print(f"  - {title}{meta}")
        except Exception as e:
            print(f"\n  {src.name} — FAILED: {e}")
        finally:
            await src.close()


if __name__ == "__main__":
    asyncio.run(main())
