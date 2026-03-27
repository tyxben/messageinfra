"""Information source adapters."""

from .base import Source, SourceError
from .hackernews import HackerNewsSource
from .registry import SourceRegistry
from .rest import RestSource
from .rss import RssSource
from .search import DuckDuckGoSource

__all__ = [
    "DuckDuckGoSource",
    "HackerNewsSource",
    "RestSource",
    "RssSource",
    "Source",
    "SourceError",
    "SourceRegistry",
]
