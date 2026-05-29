"""Semantic Scholar paper source — free API, rich metadata."""

from __future__ import annotations

import asyncio

from ..models import InfoItem
from .base import BaseHTTPSource, SourceError
from ._dateutil import parse_date

S2_API = "https://api.semanticscholar.org/graph/v1"


class SemanticScholarSource(BaseHTTPSource):
    """Fetch recent papers from Semantic Scholar (free, no key).

    Searches for papers by keyword, returns title, abstract, citation count,
    TLDR, and venue information.
    """

    def __init__(
        self,
        query: str = "AI agents",
        max_items: int = 15,
        timeout: int = 20,
    ) -> None:
        super().__init__(timeout=timeout)
        self.query = query
        self.max_items = max_items

    @property
    def name(self) -> str:
        return f"s2:{self.query}"

    async def fetch(self) -> list[InfoItem]:
        try:
            resp = await self._request_with_retry(
                "GET",
                f"{S2_API}/paper/search",
                params={
                    "query": self.query,
                    "limit": self.max_items,
                    "fields": "title,abstract,url,year,citationCount,influentialCitationCount,venue,authors,tldr,publicationDate,externalIds",
                    "sort": "publicationDate:desc",
                },
            )
            data = resp.json()
        except Exception as e:
            raise SourceError(f"Semantic Scholar API failed: {e}") from e

        items: list[InfoItem] = []
        for paper in data.get("data", []):
            title = paper.get("title", "")
            abstract = paper.get("abstract", "")
            if not title or not abstract:
                continue

            url = paper.get("url", "")
            arxiv_id = (paper.get("externalIds") or {}).get("ArXiv", "")
            if arxiv_id and not url:
                url = f"https://arxiv.org/abs/{arxiv_id}"

            # Build rich content with TLDR and citation info
            tldr = ""
            if paper.get("tldr"):
                tldr = paper["tldr"].get("text", "")

            citations = paper.get("citationCount", 0)
            influential = paper.get("influentialCitationCount", 0)
            venue = paper.get("venue", "")
            authors = ", ".join(
                a.get("name", "") for a in (paper.get("authors") or [])[:5]
            )
            year = paper.get("year", "")

            content_parts = []
            if tldr:
                content_parts.append(f"TLDR: {tldr}")
            if abstract:
                content_parts.append(abstract)

            ts = parse_date(paper.get("publicationDate"))

            items.append(
                InfoItem(
                    source=self.name,
                    content="\n".join(content_parts),
                    title=title,
                    url=url,
                    timestamp=ts,
                    metadata={
                        "authors": authors,
                        "citations": citations,
                        "influential_citations": influential,
                        "venue": venue,
                        "year": year,
                        "tldr": tldr,
                        "arxiv_id": arxiv_id,
                        "paper": True,
                    },
                )
            )

        return items
