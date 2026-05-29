"""Base source adapter interface."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

import httpx

from ..models import InfoItem


class SourceError(Exception):
    """Raised when a source fails to fetch."""


class Source(ABC):
    """Abstract base for information sources."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Source identifier."""

    @abstractmethod
    async def fetch(self) -> list[InfoItem]:
        """Fetch information items from this source."""

    async def close(self) -> None:
        """Clean up resources."""


class BaseHTTPSource(Source):
    """Source with shared HTTP client management."""

    def __init__(self, *, timeout: int = 15, **client_kwargs: Any) -> None:
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._client_kwargs: dict[str, Any] = client_kwargs

    def _ensure_client(self) -> httpx.AsyncClient:
        """Lazily create and return the HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout, **self._client_kwargs
            )
        return self._client

    async def _request_with_retry(
        self, method: str, url: str, *, max_retries: int = 1, **kwargs: Any
    ) -> httpx.Response:
        """Make an HTTP request with simple retry on 429/5xx."""
        client = self._ensure_client()
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await client.request(method, url, **kwargs)
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < max_retries:
                        retry_after = float(resp.headers.get("Retry-After", 2))
                        await asyncio.sleep(min(retry_after, 5))
                        continue
                resp.raise_for_status()
                return resp
            except httpx.HTTPError as e:
                last_exc = e
                if attempt < max_retries:
                    await asyncio.sleep(2**attempt)
                    continue
                raise
        raise last_exc  # unreachable but satisfies type checker

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
