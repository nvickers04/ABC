"""Trade-event stream for humans — JSONL log + optional webhook push.

Health alerts already exist (``scripts/alert_watch.py``); this is the feed the
operator actually wants while an autonomous bot trades their account:

    "ORDER bracket_order NVDA x10 — filled (order 42)"
    "STOP HIT MU -7.2% — awaiting Grok re-reason"
    "EMERGENCY FLATTEN: Daily loss -30.1%"

Events append to ``logs/trade_events.jsonl`` (consumed by ``scripts/watch.py``)
and, when ``TRADE_EVENTS_WEBHOOK_URL`` is set, POST as JSON to that URL
(Discord/Slack-compatible: payload includes a preformatted ``content`` field).

Emission is fire-and-forget on a daemon thread — it must NEVER block or fail
the trading path.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.log_context import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WRITE_LOCK = threading.Lock()

EVENTS_FILENAME = "trade_events.jsonl"


def events_path() -> Path:
    override = os.getenv("ABC_TRADE_EVENTS_PATH", "").strip()
    if override:
        return Path(override)
    return _REPO_ROOT / "logs" / EVENTS_FILENAME


def _format_human(event: dict[str, Any]) -> str:
    """One-line human rendering (used for webhook ``content`` and watch view)."""
    etype = event.get("type", "?")
    sym = event.get("symbol", "")
    d = event.get("details") or {}
    if etype == "order":
        qty = d.get("quantity", "?")
        action = d.get("action", "order")
        oid = d.get("order_id", "")
        oid_s = f" (order {oid})" if oid else ""
        return f"ORDER {action} {sym} x{qty}{oid_s}"
    if etype == "stop_hit":
        pnl = d.get("pnl_pct")
        pnl_s = f" {pnl:+.1f}%" if isinstance(pnl, (int, float)) else ""
        return f"STOP HIT {sym}{pnl_s} — awaiting Grok re-reason"
    if etype == "emergency_flatten":
        return f"EMERGENCY FLATTEN: {d.get('reason', '')}"
    if etype == "operator":
        return f"OPERATOR {d.get('command', '?').upper()}: {d.get('reason', '')}"
    return f"{etype.upper()} {sym} {json.dumps(d, default=str)[:120]}"


def _post_webhook(url: str, event: dict[str, Any]) -> None:
    try:
        import urllib.request

        body = json.dumps(
            {"content": f"[ABC+] {_format_human(event)}", "event": event},
            default=str,
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "abc-plus-trade-events"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)  # noqa: S310 — operator-configured URL
    except Exception as exc:
        logger.debug("trade_events webhook failed (non-fatal): %s", exc)


def emit_trade_event(
    event_type: str,
    *,
    symbol: str = "",
    details: dict[str, Any] | None = None,
) -> None:
    """Record a trade event. Never raises; never blocks the caller."""
    event = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": str(event_type),
        "symbol": str(symbol or "").upper(),
        "details": dict(details or {}),
    }
    try:
        path = events_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, default=str)
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:
        logger.debug("trade_events file append failed (non-fatal): %s", exc)

    url = os.getenv("TRADE_EVENTS_WEBHOOK_URL", "").strip()
    if url:
        threading.Thread(target=_post_webhook, args=(url, event), daemon=True).start()


def read_recent_events(limit: int = 20) -> list[dict[str, Any]]:
    """Tail the events file (newest last). Used by scripts/watch.py."""
    path = events_path()
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                out.append(row)
        except json.JSONDecodeError:
            continue
    return out


def format_event_line(event: dict[str, Any]) -> str:
    """``HH:MM:SS  HUMAN TEXT`` rendering for terminal views."""
    ts = str(event.get("ts", ""))
    clock = ts[11:19] if len(ts) >= 19 else "??:??:??"
    return f"{clock}  {_format_human(event)}"


__all__ = [
    "emit_trade_event",
    "events_path",
    "format_event_line",
    "read_recent_events",
]
