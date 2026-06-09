"""5x run progress — measure the fun.

ABC+ targets 5x. This module pins a baseline NLV the first time it sees one
(``data/run_baseline.json``) and reports the current multiple against the
target. Used by ``scripts/watch.py`` and ``scripts/dashboard.py``.

Reset the run: delete ``data/run_baseline.json`` or set ``ABC_BASELINE_NLV``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TARGET_MULTIPLE = 5.0


def baseline_path() -> Path:
    override = os.getenv("ABC_RUN_BASELINE_PATH", "").strip()
    if override:
        return Path(override)
    return _REPO_ROOT / "data" / "run_baseline.json"


def _load_baseline() -> dict[str, Any] | None:
    env_nlv = os.getenv("ABC_BASELINE_NLV", "").strip()
    if env_nlv:
        try:
            return {"nlv": float(env_nlv), "ts": None, "source": "env"}
        except ValueError:
            pass
    path = baseline_path()
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        nlv = float(raw.get("nlv", 0))
        if nlv > 0:
            return {"nlv": nlv, "ts": raw.get("ts"), "source": "file"}
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        pass
    return None


def _save_baseline(nlv: float) -> None:
    path = baseline_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"nlv": round(float(nlv), 2), "ts": datetime.now(timezone.utc).isoformat()},
            indent=2,
        ),
        encoding="utf-8",
    )


def ensure_baseline(current_nlv: float | None) -> dict[str, Any] | None:
    """Return the run baseline, pinning it from ``current_nlv`` on first sight."""
    base = _load_baseline()
    if base is not None:
        return base
    if current_nlv is not None and current_nlv > 0:
        _save_baseline(current_nlv)
        return {"nlv": float(current_nlv), "ts": datetime.now(timezone.utc).isoformat(), "source": "file"}
    return None


def _latest_nlv_from_entries(entries: list[dict[str, Any]]) -> float | None:
    for row in reversed(entries):
        pnl = row.get("pnl") or {}
        nlv = pnl.get("net_liquidation")
        if isinstance(nlv, (int, float)) and nlv > 0:
            return float(nlv)
    return None


def compute_run_progress(
    entries: list[dict[str, Any]] | None = None,
    *,
    current_nlv: float | None = None,
    target_multiple: float | None = None,
) -> dict[str, Any] | None:
    """Compute progress toward the 5x target.

    ``current_nlv`` wins when provided; otherwise the newest cycle-log entry
    with a recorded net_liquidation is used. Returns None when no NLV is known.
    """
    target = float(
        target_multiple
        or os.getenv("ABC_TARGET_MULTIPLE", "")
        or DEFAULT_TARGET_MULTIPLE
    )
    nlv = current_nlv
    if (nlv is None or nlv <= 0) and entries:
        nlv = _latest_nlv_from_entries(entries)
    if nlv is None or nlv <= 0:
        return None

    base = ensure_baseline(nlv)
    if base is None:
        return None

    multiple = nlv / base["nlv"] if base["nlv"] > 0 else 0.0
    started = base.get("ts")
    days = None
    if started:
        try:
            t0 = datetime.fromisoformat(str(started))
            days = max(0, (datetime.now(timezone.utc) - t0).days)
        except ValueError:
            pass
    return {
        "baseline_nlv": round(base["nlv"], 2),
        "current_nlv": round(nlv, 2),
        "multiple": round(multiple, 3),
        "target_multiple": target,
        "pct_to_target": round(min(100.0, max(0.0, (multiple - 1) / (target - 1) * 100)), 1)
        if target > 1 else None,
        "days_elapsed": days,
        "baseline_source": base.get("source"),
    }


def format_progress_line(progress: dict[str, Any] | None) -> str:
    """``1.34x of 5x  ($13,400 from $10,000, day 12, 8.5% of the way)``"""
    if not progress:
        return "5x progress: no NLV recorded yet"
    days = progress.get("days_elapsed")
    days_s = f", day {days}" if days is not None else ""
    pct = progress.get("pct_to_target")
    pct_s = f", {pct}% of the way" if pct is not None else ""
    return (
        f"{progress['multiple']:.2f}x of {progress['target_multiple']:.0f}x  "
        f"(${progress['current_nlv']:,.0f} from ${progress['baseline_nlv']:,.0f}"
        f"{days_s}{pct_s})"
    )


__all__ = [
    "DEFAULT_TARGET_MULTIPLE",
    "baseline_path",
    "compute_run_progress",
    "ensure_baseline",
    "format_progress_line",
]
