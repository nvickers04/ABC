"""Operator control plane (kill switch) unit tests."""

from __future__ import annotations

import asyncio
import json

import pytest

from core import operator_control as oc


@pytest.fixture()
def control_file(tmp_path, monkeypatch):
    path = tmp_path / "operator_control.json"
    monkeypatch.setenv("ABC_OPERATOR_CONTROL_PATH", str(path))
    return path


def test_missing_file_means_run(control_file):
    assert oc.read_control()["command"] == "run"


def test_write_and_read_roundtrip(control_file):
    oc.write_control("pause", reason="lunch")
    ctrl = oc.read_control()
    assert ctrl["command"] == "pause"
    assert ctrl["reason"] == "lunch"
    assert ctrl["ts"]


def test_corrupt_file_fails_safe_to_pause(control_file):
    control_file.write_text("{not json", encoding="utf-8")
    assert oc.read_control()["command"] == "pause"


def test_unknown_command_fails_safe_to_pause(control_file):
    control_file.write_text(json.dumps({"command": "yolo"}), encoding="utf-8")
    assert oc.read_control()["command"] == "pause"


def test_invalid_write_rejected(control_file):
    with pytest.raises(ValueError):
        oc.write_control("explode")


def test_acknowledge_flatten_degrades_to_pause(control_file):
    oc.write_control("flatten", reason="operator flatten")
    oc.acknowledge_flatten()
    ctrl = oc.read_control()
    assert ctrl["command"] == "pause"
    assert "flatten executed" in ctrl["reason"]
    # Idempotent: ack again does nothing surprising.
    oc.acknowledge_flatten()
    assert oc.read_control()["command"] == "pause"


def test_clear_control_returns_to_run(control_file):
    oc.write_control("pause")
    oc.clear_control()
    assert oc.read_control()["command"] == "run"


# ── Agent integration ─────────────────────────────────────────────


class _StubAgent:
    """Minimal stand-in exposing what _check_operator_control touches."""

    from core.agent import TradingAgent as _TA

    _check_operator_control = _TA._check_operator_control

    def __init__(self):
        self._halted = False
        self._last_cycle_summary = ""
        self.flatten_reasons: list[str] = []

    async def _emergency_flatten(self, reason: str):
        self.flatten_reasons.append(reason)
        self._halted = True


def test_agent_run_passthrough(control_file):
    agent = _StubAgent()
    assert asyncio.run(agent._check_operator_control()) is None


def test_agent_pause_short_circuits(control_file):
    oc.write_control("pause", reason="testing")
    agent = _StubAgent()
    result = asyncio.run(agent._check_operator_control())
    assert result == (oc.PAUSE_POLL_SECONDS, "operator_pause")
    assert not agent.flatten_reasons


def test_agent_flatten_flattens_once_then_pauses(control_file):
    oc.write_control("flatten", reason="get me out")
    agent = _StubAgent()
    result = asyncio.run(agent._check_operator_control())
    assert result == (oc.PAUSE_POLL_SECONDS, "operator_flatten")
    assert len(agent.flatten_reasons) == 1
    assert "OPERATOR FLATTEN" in agent.flatten_reasons[0]
    assert agent._halted is False  # paused, not halted — --resume works
    # Next poll: degraded to pause, no second flatten.
    result2 = asyncio.run(agent._check_operator_control())
    assert result2 == (oc.PAUSE_POLL_SECONDS, "operator_pause")
    assert len(agent.flatten_reasons) == 1


def test_agent_kill_flattens_and_halts(control_file):
    oc.write_control("kill", reason="done for today")
    agent = _StubAgent()
    cooldown, outcome = asyncio.run(agent._check_operator_control())
    assert outcome == "operator_kill"
    assert agent._halted is True
    assert len(agent.flatten_reasons) == 1
