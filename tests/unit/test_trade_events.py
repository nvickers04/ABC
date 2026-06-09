"""Trade-event stream unit tests."""

from __future__ import annotations

import json

import pytest

from core import trade_events as te


@pytest.fixture()
def events_file(tmp_path, monkeypatch):
    path = tmp_path / "trade_events.jsonl"
    monkeypatch.setenv("ABC_TRADE_EVENTS_PATH", str(path))
    monkeypatch.delenv("TRADE_EVENTS_WEBHOOK_URL", raising=False)
    return path


def test_emit_appends_jsonl(events_file):
    te.emit_trade_event("order", symbol="nvda", details={"action": "bracket_order", "quantity": 10})
    te.emit_trade_event("stop_hit", symbol="MU", details={"pnl_pct": -7.2, "reason": "position_closed"})
    lines = events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["type"] == "order"
    assert first["symbol"] == "NVDA"  # uppercased
    assert first["details"]["quantity"] == 10


def test_read_recent_events_tails(events_file):
    for i in range(30):
        te.emit_trade_event("order", symbol=f"S{i}", details={})
    recent = te.read_recent_events(limit=5)
    assert len(recent) == 5
    assert recent[-1]["symbol"] == "S29"


def test_read_recent_skips_corrupt_lines(events_file):
    te.emit_trade_event("order", symbol="AAPL", details={})
    with events_file.open("a", encoding="utf-8") as fh:
        fh.write("not json\n")
    te.emit_trade_event("stop_hit", symbol="TSLA", details={})
    recent = te.read_recent_events()
    assert [e["symbol"] for e in recent] == ["AAPL", "TSLA"]


def test_missing_file_returns_empty(events_file):
    assert te.read_recent_events() == []


def test_emit_never_raises_on_unwritable_path(tmp_path, monkeypatch):
    # Point the events "file" at a directory — append must fail internally
    # without raising into the trading path.
    monkeypatch.setenv("ABC_TRADE_EVENTS_PATH", str(tmp_path))
    te.emit_trade_event("order", symbol="X", details={})  # must not raise


def test_format_human_lines(events_file):
    te.emit_trade_event("order", symbol="NVDA", details={"action": "bracket_order", "quantity": 10, "order_id": 7})
    te.emit_trade_event("stop_hit", symbol="MU", details={"pnl_pct": -7.2})
    te.emit_trade_event("emergency_flatten", details={"reason": "Daily loss -30.1%"})
    te.emit_trade_event("operator", details={"command": "pause", "reason": "lunch"})
    lines = [te.format_event_line(e) for e in te.read_recent_events()]
    assert "ORDER bracket_order NVDA x10 (order 7)" in lines[0]
    assert "STOP HIT MU -7.2%" in lines[1]
    assert "EMERGENCY FLATTEN: Daily loss -30.1%" in lines[2]
    assert "OPERATOR PAUSE: lunch" in lines[3]
