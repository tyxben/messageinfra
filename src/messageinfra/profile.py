"""User profile loading and prompt rendering for personalization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Default search paths (in priority order)
_SEARCH_PATHS = [
    Path("profile.yaml"),                     # project-level
    Path.home() / ".messageinfra" / "profile.yaml",  # user-level
]


def load_profile(path: str | Path | None = None) -> "UserProfile | None":
    """Load a UserProfile from a YAML file.

    Search order:
    1. Explicit path argument
    2. MESSAGEINFRA_PROFILE env var
    3. ./profile.yaml (project-level)
    4. ~/.messageinfra/profile.yaml (user-level)

    Returns None if no profile found (personalization will be skipped).
    """
    import os
    from .models import UserProfile

    # Explicit path
    if path:
        p = Path(path)
        if p.exists():
            return _load_from_file(p)
        logger.warning("Profile file not found: %s", p)
        return None

    # Env var
    env_path = os.environ.get("MESSAGEINFRA_PROFILE", "")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return _load_from_file(p)
        logger.warning("MESSAGEINFRA_PROFILE file not found: %s", p)
        return None

    # Search default paths
    for p in _SEARCH_PATHS:
        if p.exists():
            logger.info("Found profile at %s", p)
            return _load_from_file(p)

    logger.debug("No profile file found, personalization will be skipped")
    return None


def _load_from_file(path: Path) -> "UserProfile | None":
    """Load and validate a profile from a YAML file."""
    from .models import UserProfile

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            logger.warning("Profile file is not a YAML mapping: %s", path)
            return None
        return UserProfile.model_validate(raw)
    except yaml.YAMLError:
        logger.exception("Failed to parse profile YAML: %s", path)
        return None
    except Exception:
        logger.exception("Failed to load profile: %s", path)
        return None


def profile_to_prompt(profile: "UserProfile") -> str:
    """Convert a UserProfile into a natural-language prompt section.

    This is what the personalizer agent sees to understand the user.
    """
    lines = ["## User Profile"]

    if profile.name:
        lines.append(f"- **Name**: {profile.name}")
    if profile.role:
        lines.append(f"- **Role**: {profile.role}")

    if profile.current_focus:
        lines.append(f"- **Current Focus**: {', '.join(profile.current_focus)}")

    if profile.interests:
        lines.append("- **Interests** (by priority):")
        # Sort by weight descending
        sorted_interests = sorted(
            profile.interests,
            key=lambda x: x.get("weight", 0.5),
            reverse=True,
        )
        for interest in sorted_interests:
            topic = interest.get("topic", "unknown")
            weight = interest.get("weight", 0.5)
            depth = interest.get("depth") or ""
            decay = interest.get("time_decay") or ""
            preferred_types = interest.get("preferred_types") or []
            preferred_sources = interest.get("preferred_sources") or []
            note = interest.get("note", "")

            # Header line — include non-default depth/decay inline.
            header_extras = [f"weight: {weight}"]
            if depth and depth != "balanced":
                header_extras.append(f"depth: {depth}")
            if decay and decay != "normal":
                header_extras.append(f"decay: {decay}")
            lines.append(f"  - {topic} ({', '.join(header_extras)})")

            # Indented sub-lines — only render when non-empty.
            if preferred_types:
                lines.append(f"    types: {', '.join(preferred_types)}")
            if preferred_sources:
                lines.append(f"    sources: {', '.join(preferred_sources)}")
            if note:
                lines.append(f"    note: {note}")

    if profile.preferred_sources:
        lines.append(f"- **Preferred Sources**: {', '.join(profile.preferred_sources)}")

    if profile.min_credibility > 0:
        lines.append(f"- **Minimum Credibility Threshold**: {profile.min_credibility}")

    if profile.custom_instructions:
        lines.append(f"- **Custom Instructions**: {profile.custom_instructions.strip()}")

    return "\n".join(lines)
