"""Operator control plane — human kill switch for the autonomous trader.

The agent gives Grok full trading authority; this module gives the HUMAN
authority over Grok. A small JSON control file (``data/operator_control.json``)
is written by ``scripts/panic.py`` and polled by the agent loop at the start of
every cycle and every ReAct turn. No LLM, no broker, no Postgres in the loop —
just a file, so it works even when everything else is on fire.

Commands:

    run      — normal operation (default when file missing)
    pause    — skip cycles (no LLM calls, no orders); positions + stops stay live
    flatten  — emergency-flatten all positions once, then drop to ``pause``
    kill     — emergency-flatten and halt the agent for the day

State transitions are one-directional per write: the agent never un-pauses
itself; only the operator (``panic.py --resume``) returns control to Grok.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

OperatorCommand = Literal["run", "pause", "flatten", "kill"]

VALID_COMMANDS: frozenset[str] = frozenset({"run", "pause", "flatten", "kill"})

# Seconds between cycles while paused — short enough that --resume feels instant.
PAUSE_POLL_SECONDS = 10

_REPO_ROOT = Path(__file__).resolve().parents[1]


def control_path() -> Path:
    """Location of the operator control file (env override for tests)."""
    override = os.getenv("ABC_OPERATOR_CONTROL_PATH", "").strip()
    if override:
        return Path(override)
    return _REPO_ROOT / "data" / "operator_control.json"


def read_control() -> dict[str, Any]:
    """Read current operator command; missing/corrupt file means ``run``."""
    path = control_path()
    if not path.is_file():
        return {"command": "run", "reason": "", "ts": None}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # Corrupt control file fails SAFE: treat as pause so the operator
        # investigates rather than letting a garbled command mean "run".
        return {"command": "pause", "reason": "control file unreadable", "ts": None}
    cmd = str(raw.get("command", "run")).strip().lower()
    if cmd not in VALID_COMMANDS:
        cmd = "pause"
    return {
        "command": cmd,
        "reason": str(raw.get("reason", "")),
        "ts": raw.get("ts"),
        "requested_by": raw.get("requested_by", "operator"),
    }


def write_control(command: str, *, reason: str = "", requested_by: str = "operator") -> Path:
    """Write an operator command atomically (temp file + replace)."""
    cmd = str(command).strip().lower()
    if cmd not in VALID_COMMANDS:
        raise ValueError(f"command must be one of {sorted(VALID_COMMANDS)} (got {command!r})")
    path = control_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": cmd,
        "reason": reason,
        "requested_by": requested_by,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{int(time.time() * 1000)}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def clear_control() -> None:
    """Remove the control file (equivalent to ``run``)."""
    try:
        control_path().unlink(missing_ok=True)
    except OSError:
        pass


def acknowledge_flatten() -> None:
    """Called by the agent after executing operator ``flatten`` — degrade to pause.

    Prevents re-flattening every cycle while keeping the trader paused until
    the operator explicitly resumes.
    """
    ctrl = read_control()
    if ctrl.get("command") == "flatten":
        write_control(
            "pause",
            reason=f"flatten executed at {datetime.now(timezone.utc).isoformat()}",
            requested_by="agent_ack",
        )


__all__ = [
    "PAUSE_POLL_SECONDS",
    "VALID_COMMANDS",
    "acknowledge_flatten",
    "clear_control",
    "control_path",
    "read_control",
    "write_control",
]
