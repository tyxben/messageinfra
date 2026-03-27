"""DuckDuckGo search source — free, no API key needed."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import httpx

from ..models import InfoItem
from .base import Source, SourceError

DDG_HTML_URL = "https://html.duckduckgo.com/html/"


class DuckDuckGoSource(Source):
    """Search the web via DuckDuckGo (free, no key).

    Uses the HTML endpoint to extract search results.
    """

    def __init__(
        self,
        query: str,
        max_results: int = 10,
    ) -> None:
        self.query = query
        self.max_results = max_results

    @property
    def name(self) -> str:
        return f"search:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            async with httpx.AsyncClient(
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; messageinfra/0.1)"},
            ) as client:
                resp = await client.post(
                    DDG_HTML_URL,
                    data={"q": self.query, "b": ""},
                )
                resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"DuckDuckGo search failed for '{self.query}': {e}") from e

        return self._parse_results(resp.text)

    def _parse_results(self, html_text: str) -> list[InfoItem]:
        """Parse DuckDuckGo HTML search results."""
        items: list[InfoItem] = []

        # Extract result blocks: <a class="result__a" href="...">title</a>
        # and <a class="result__snippet">snippet</a>
        result_pattern = re.compile(
            r'class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
            r'class="result__snippet"[^>]*>(.*?)</a>',
            re.DOTALL,
        )

        for match in result_pattern.finditer(html_text):
            if len(items) >= self.max_results:
                break

            url = match.group(1)
            title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
            snippet = re.sub(r"<[^>]+>", "", match.group(3)).strip()

            if not title and not snippet:
                continue

            # DuckDuckGo redirects through their URL — extract actual URL
            if "uddg=" in url:
                actual = re.search(r"uddg=([^&]+)", url)
                if actual:
                    from urllib.parse import unquote
                    url = unquote(actual.group(1))

            items.append(
                InfoItem(
                    source=self.name,
                    content=snippet or title,
                    title=title,
                    url=url,
                    metadata={"query": self.query},
                )
            )

        return items
