"""ABC+ profile and watchlist helpers."""

from __future__ import annotations

import os

import pytest

from core.abc_plus import (
    ABC_PLUS_PROFILE,
    get_broad_watchlist,
    is_abc_plus_profile,
    knocking_cooldown_seconds,
    normalize_abc_plus_profile,
)
from core.profit_profiles import normalize_profit_profile, VALID_PROFILES


def test_ultra_5x_in_valid_profiles():
    assert "ultra_5x" in VALID_PROFILES


def test_profile_aliases():
    assert normalize_profit_profile("5xUltraAggressive") == "ultra_5x"
    assert normalize_profit_profile("abc_plus") == "ultra_5x"
    assert normalize_abc_plus_profile("5xultraaggressive") == ABC_PLUS_PROFILE


def test_watchlist_size():
    wl = get_broad_watchlist()
    assert len(wl) >= 50
    assert "NVDA" in wl
    assert "TSLA" in wl


def test_knocking_cooldown_market():
    cd = knocking_cooldown_seconds("regular", agent_cooldown=30)
    assert 60 <= cd <= 300


def test_knocking_cooldown_overnight():
    cd = knocking_cooldown_seconds("overnight", agent_cooldown=60)
    assert cd == 900


def test_is_abc_plus_profile_env(monkeypatch):
    monkeypatch.setenv("PROFIT_PROFILE", "ultra_5x")
    assert is_abc_plus_profile() is True
