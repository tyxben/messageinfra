"""Configuration for messageinfra."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _strip_inline_comment(value: str) -> str:
    """Strip unquoted inline comments from dotenv values."""
    quote: str | None = None
    escaped = False
    for idx, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char in ("'", '"'):
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
            continue
        if char == "#" and quote is None:
            return value[:idx].rstrip()
    return value.strip()


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader — no extra dependency needed."""
    import os

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = _strip_inline_comment(value).strip().strip("'\"")
        # Don't override existing env vars
        if key not in os.environ:
            os.environ[key] = value


class ProviderConfig(BaseModel):
    """LLM provider configuration."""

    name: str = "deepseek"
    api_key: str = ""
    model: str = ""
    fallbacks: list[str] = Field(default_factory=lambda: ["openai", "anthropic"])


class StorageConfig(BaseModel):
    """Storage configuration."""

    db_path: str = "messageinfra.db"
    max_items: int = 100_000


class BudgetConfig(BaseModel):
    """Budget limits per processing request."""

    max_cost_usd: float = 1.00
    max_tokens: int = 500_000  # 4 agents × ~30K tokens each × overhead


class Config(BaseModel):
    """Main configuration."""

    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    filter_threshold: float = 0.3
    max_batch_size: int = 50
    max_llm_concurrency: int = 6
    timeout_seconds: int = 30
    http_timeout: int = 15  # HTTP timeout for source adapters
    source_max_items: int = 20  # Default max items per source

    # Extra provider API keys keyed by provider name
    extra_providers: dict[str, str] = Field(default_factory=dict)

    # Source API keys (free-tier services that require auth)
    source_keys: dict[str, str] = Field(default_factory=dict)

    # Archive settings
    archive_retention_days: int = 30
    archive_dir: str = "archives"

    # Daily summary settings
    daily_summary_hour: int = 9  # Hour of day (0-23, local time) for daily summary

    # Scheduler default fetch interval (minutes). 720 = 12 hours.
    scheduler_interval_minutes: int = 720

    # DeepSeek peak-pricing protection for automatic scheduler runs.  Manual
    # run_once()/HTTP fetch calls remain immediate by design.
    deepseek_offpeak_only: bool = False
    deepseek_peak_windows: str = "09:00-12:00,14:00-18:00"
    deepseek_peak_guard_minutes: int = Field(default=15, ge=0, le=180)
    deepseek_peak_resume_buffer_minutes: int = Field(default=5, ge=0, le=60)

    # Path to user profile YAML (empty = auto-detect)
    profile_path: str = ""

    @classmethod
    def from_env(cls, env_file: str | None = None, **overrides: Any) -> Config:
        """Create config from .env file + environment variables.

        Loads .env automatically (project root or specified path).
        Env vars override .env values.
        """
        import os
        from pathlib import Path

        # Auto-load .env file
        env_path = Path(env_file) if env_file else None
        if env_path is None:
            # Search upward for .env
            for candidate in [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]:
                if candidate.is_file():
                    env_path = candidate
                    break
        if env_path and env_path.is_file():
            _load_dotenv(env_path)

        provider_name = os.environ.get("MESSAGEINFRA_PROVIDER", "deepseek")
        provider_key = os.environ.get("MESSAGEINFRA_API_KEY", "")
        if not provider_key:
            provider_key = os.environ.get(
                f"{provider_name.strip().upper()}_API_KEY",
                "",
            )
        provider_model = os.environ.get("MESSAGEINFRA_MODEL", "")
        if not provider_model and provider_name.strip().lower() == "deepseek":
            provider_model = "deepseek-v4-flash"
        db_path = os.environ.get("MESSAGEINFRA_DB", "messageinfra.db")

        extra: dict[str, str] = {}
        for key, val in os.environ.items():
            prefix = "MESSAGEINFRA_PROVIDER_"
            if key.startswith(prefix) and val:
                extra[key[len(prefix) :].lower()] = val

        # Source API keys — auto-detect from env
        source_keys: dict[str, str] = {}
        _source_env_map = {
            "newsapi": "NEWSAPI_API_KEY",
            "tavily": "TAVILY_API_KEY",
            "serper": "SERPER_API_KEY",
            "alphavantage": "ALPHAVANTAGE_API_KEY",
            "semanticscholar": "SEMANTICSCHOLAR_API_KEY",
        }
        for name, env_var in _source_env_map.items():
            val = os.environ.get(env_var, "")
            if val:
                source_keys[name] = val

        profile_path = os.environ.get("MESSAGEINFRA_PROFILE", "")

        # Archive settings — overridable via env for containerized deployments
        if "MESSAGEINFRA_ARCHIVE_RETENTION_DAYS" in os.environ:
            overrides.setdefault(
                "archive_retention_days",
                int(os.environ["MESSAGEINFRA_ARCHIVE_RETENTION_DAYS"]),
            )
        if "MESSAGEINFRA_ARCHIVE_DIR" in os.environ:
            overrides.setdefault("archive_dir", os.environ["MESSAGEINFRA_ARCHIVE_DIR"])

        # DeepSeek's announced peak pricing uses Beijing time.  Keep the
        # policy opt-in at the library level and let deployments enable it.
        if "MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY" in os.environ:
            raw = os.environ["MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY"].strip().lower()
            if raw in {"1", "true", "yes", "on"}:
                enabled = True
            elif raw in {"0", "false", "no", "off"}:
                enabled = False
            else:
                raise ValueError(
                    "MESSAGEINFRA_DEEPSEEK_OFFPEAK_ONLY must be a boolean"
                )
            overrides.setdefault("deepseek_offpeak_only", enabled)
        if "MESSAGEINFRA_DEEPSEEK_PEAK_WINDOWS" in os.environ:
            overrides.setdefault(
                "deepseek_peak_windows",
                os.environ["MESSAGEINFRA_DEEPSEEK_PEAK_WINDOWS"],
            )
        if "MESSAGEINFRA_DEEPSEEK_PEAK_GUARD_MINUTES" in os.environ:
            overrides.setdefault(
                "deepseek_peak_guard_minutes",
                int(os.environ["MESSAGEINFRA_DEEPSEEK_PEAK_GUARD_MINUTES"]),
            )
        if "MESSAGEINFRA_DEEPSEEK_PEAK_RESUME_BUFFER_MINUTES" in os.environ:
            overrides.setdefault(
                "deepseek_peak_resume_buffer_minutes",
                int(os.environ["MESSAGEINFRA_DEEPSEEK_PEAK_RESUME_BUFFER_MINUTES"]),
            )
        return cls(
            provider=ProviderConfig(
                name=provider_name,
                api_key=provider_key,
                model=provider_model,
            ),
            storage=StorageConfig(db_path=db_path),
            extra_providers=extra,
            source_keys=source_keys,
            profile_path=profile_path,
            **overrides,
        )

    def build_providers(self) -> dict[str, str]:
        """Build provider dict for arcana Runtime."""
        providers = {}
        if self.provider.api_key:
            providers[self.provider.name] = self.provider.api_key
        providers.update(self.extra_providers)
        return providers
