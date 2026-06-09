"""5x run-progress tracker unit tests."""

from __future__ import annotations

import pytest

from core import run_progress as rp


@pytest.fixture()
def baseline_file(tmp_path, monkeypatch):
    path = tmp_path / "run_baseline.json"
    monkeypatch.setenv("ABC_RUN_BASELINE_PATH", str(path))
    monkeypatch.delenv("ABC_BASELINE_NLV", raising=False)
    monkeypatch.delenv("ABC_TARGET_MULTIPLE", raising=False)
    return path


def _entry(nlv: float) -> dict:
    return {"pnl": {"net_liquidation": nlv}}


def test_no_nlv_returns_none(baseline_file):
    assert rp.compute_run_progress([]) is None
    assert rp.compute_run_progress([{"pnl": {}}]) is None


def test_baseline_pins_on_first_sight(baseline_file):
    prog = rp.compute_run_progress([_entry(10_000.0)])
    assert prog["baseline_nlv"] == 10_000.0
    assert prog["multiple"] == 1.0
    assert baseline_file.is_file()
    # Later, NLV grows — baseline stays pinned.
    prog2 = rp.compute_run_progress([_entry(13_400.0)])
    assert prog2["baseline_nlv"] == 10_000.0
    assert prog2["multiple"] == 1.34
    assert prog2["target_multiple"] == 5.0


def test_latest_entry_wins(baseline_file):
    entries = [_entry(10_000.0), _entry(11_000.0), _entry(12_500.0)]
    prog = rp.compute_run_progress(entries)
    assert prog["current_nlv"] == 12_500.0


def test_env_baseline_override(baseline_file, monkeypatch):
    monkeypatch.setenv("ABC_BASELINE_NLV", "5000")
    prog = rp.compute_run_progress([_entry(25_000.0)])
    assert prog["baseline_nlv"] == 5000.0
    assert prog["multiple"] == 5.0
    assert prog["pct_to_target"] == 100.0


def test_explicit_current_nlv_wins(baseline_file):
    rp.compute_run_progress([_entry(10_000.0)])  # pin baseline at 10k
    prog = rp.compute_run_progress([_entry(10_000.0)], current_nlv=20_000.0)
    assert prog["current_nlv"] == 20_000.0
    assert prog["multiple"] == 2.0


def test_target_multiple_env(baseline_file, monkeypatch):
    monkeypatch.setenv("ABC_TARGET_MULTIPLE", "10")
    prog = rp.compute_run_progress([_entry(10_000.0)])
    assert prog["target_multiple"] == 10.0


def test_format_progress_line(baseline_file):
    assert "no NLV" in rp.format_progress_line(None)
    prog = rp.compute_run_progress([_entry(10_000.0)])
    line = rp.format_progress_line(prog)
    assert "1.00x of 5x" in line
    assert "$10,000" in line
