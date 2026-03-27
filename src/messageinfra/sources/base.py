"""Base source adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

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
