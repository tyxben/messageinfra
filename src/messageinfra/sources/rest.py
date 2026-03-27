"""Generic REST API source adapter."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

import httpx

from ..models import InfoItem
from .base import Source, SourceError


# Default extractor: assumes JSON array of objects with "content" and optional fields
def default_extractor(data: Any, source_name: str) -> list[InfoItem]:
    """Extract InfoItems from a JSON response (list of objects)."""
    if isinstance(data, dict):
        # Try common wrapper patterns
        for key in ("items", "data", "results", "entries"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            data = [data]

    if not isinstance(data, list):
        return []

    items = []
    for obj in data:
        if not isinstance(obj, dict):
            continue
        content = obj.get("content", "") or obj.get("text", "") or obj.get("body", "")
        if not content:
            continue
        items.append(
            InfoItem(
                source=source_name,
                content=str(content),
                title=str(obj.get("title", "")),
                url=str(obj.get("url", "") or obj.get("link", "")),
                metadata={k: v for k, v in obj.items() if k not in ("content", "text", "body", "title", "url", "link")},
            )
        )
    return items


class RestSource(Source):
    """Fetch items from a generic REST API."""

    def __init__(
        self,
        url: str,
        source_name: str | None = None,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        extractor: Callable[[Any, str], list[InfoItem]] | None = None,
        max_items: int = 50,
    ) -> None:
        self.url = url
        self._name = source_name or f"rest:{url}"
        self.method = method.upper()
        self.headers = headers or {}
        self.params = params or {}
        self.body = body
        self.extractor = extractor or default_extractor
        self.max_items = max_items

    @property
    def name(self) -> str:
        return self._name

    async def fetch(self) -> list[InfoItem]:
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                if self.method == "GET":
                    resp = await client.get(
                        self.url, headers=self.headers, params=self.params
                    )
                elif self.method == "POST":
                    resp = await client.post(
                        self.url,
                        headers=self.headers,
                        params=self.params,
                        json=self.body,
                    )
                else:
                    raise SourceError(f"Unsupported method: {self.method}")

                resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"REST request failed for {self.url}: {e}") from e

        try:
            data = resp.json()
        except ValueError as e:
            raise SourceError(f"Invalid JSON from {self.url}: {e}") from e

        return self.extractor(data, self.name)[: self.max_items]
