"""Tests for messageinfra.profile — UserProfile loading and prompt rendering."""

from __future__ import annotations

import pytest
import yaml

from messageinfra.models import UserProfile
from messageinfra.profile import load_profile, profile_to_prompt


class TestLoadProfile:
    def test_load_from_explicit_path(self, tmp_path):
        p = tmp_path / "profile.yaml"
        p.write_text(yaml.dump({"name": "Test", "role": "developer"}))
        profile = load_profile(str(p))
        assert profile is not None
        assert profile.name == "Test"
        assert profile.role == "developer"

    def test_load_missing_file_returns_none(self):
        result = load_profile("/nonexistent/path/profile.yaml")
        assert result is None

    def test_load_invalid_yaml_returns_none(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("{{{{invalid yaml")
        result = load_profile(str(p))
        assert result is None

    def test_load_non_dict_yaml_returns_none(self, tmp_path):
        p = tmp_path / "list.yaml"
        p.write_text("- item1\n- item2")
        result = load_profile(str(p))
        assert result is None

    def test_load_empty_file_returns_none(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("")
        result = load_profile(str(p))
        assert result is None

    def test_load_full_profile(self, tmp_path):
        data = {
            "name": "Ty",
            "role": "developer",
            "interests": [{"topic": "AI", "weight": 1.0, "note": "building stuff"}],
            "current_focus": ["project X"],
            "preferred_sources": ["HN"],
            "min_credibility": 0.5,
            "custom_instructions": "Focus on practical stuff",
        }
        p = tmp_path / "profile.yaml"
        p.write_text(yaml.dump(data))
        profile = load_profile(str(p))
        assert profile is not None
        assert profile.name == "Ty"
        assert len(profile.interests) == 1
        assert profile.interests[0]["topic"] == "AI"
        assert profile.min_credibility == 0.5

    def test_load_auto_detect_project_level(self, tmp_path, monkeypatch):
        """If no explicit path, searches ./profile.yaml."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MESSAGEINFRA_PROFILE", raising=False)
        p = tmp_path / "profile.yaml"
        p.write_text(yaml.dump({"name": "Auto"}))
        profile = load_profile()
        assert profile is not None
        assert profile.name == "Auto"

    def test_load_no_profile_anywhere(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MESSAGEINFRA_PROFILE", raising=False)
        result = load_profile()
        assert result is None


class TestProfileToPrompt:
    def test_contains_name(self):
        profile = UserProfile(name="Ty")
        text = profile_to_prompt(profile)
        assert "Ty" in text

    def test_contains_role(self):
        profile = UserProfile(role="developer")
        text = profile_to_prompt(profile)
        assert "developer" in text

    def test_contains_interests_sorted_by_weight(self):
        profile = UserProfile(interests=[
            {"topic": "low", "weight": 0.2},
            {"topic": "high", "weight": 0.9},
        ])
        text = profile_to_prompt(profile)
        # High weight should come first
        assert text.index("high") < text.index("low")

    def test_contains_current_focus(self):
        profile = UserProfile(current_focus=["project X", "project Y"])
        text = profile_to_prompt(profile)
        assert "project X" in text

    def test_contains_custom_instructions(self):
        profile = UserProfile(custom_instructions="Skip marketing fluff")
        text = profile_to_prompt(profile)
        assert "Skip marketing fluff" in text

    def test_empty_profile_still_works(self):
        profile = UserProfile()
        text = profile_to_prompt(profile)
        assert "User Profile" in text
