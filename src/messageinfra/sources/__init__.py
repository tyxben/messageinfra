"""Information source adapters."""

from .alphavantage import AlphaVantageSource
from .arxiv import ArxivSource
from .base import BaseHTTPSource, Source, SourceError
from .devto import DevToSource
from .github import GitHubSource
from .hackernews import HackerNewsSource
from .lobsters import LobstersSource
from .newsapi import NewsApiSource
from .reddit import RedditSource
from .registry import SourceRegistry
from .rest import RestSource
from .rss import RssSource
from .search import DuckDuckGoSource
from .semanticscholar import SemanticScholarSource
from .serper import SerperSource
from .tavily import TavilySource

__all__ = [
    "AlphaVantageSource",
    "BaseHTTPSource",
    "ArxivSource",
    "DevToSource",
    "DuckDuckGoSource",
    "GitHubSource",
    "HackerNewsSource",
    "LobstersSource",
    "NewsApiSource",
    "RedditSource",
    "RestSource",
    "RssSource",
    "SemanticScholarSource",
    "SerperSource",
    "Source",
    "SourceError",
    "SourceRegistry",
    "TavilySource",
]
