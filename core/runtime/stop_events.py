"""Stop-hit detection and repersist context for ABC+.

When a position disappears (stop filled / auto-close), the host records the event
and injects mandatory re-reasoning context into the next cycle. Grok may only
re-enter if explicit high-confidence reasoning is provided.
"""

from __future__ import annotations

import time
from typing import Any

from core.log_context import get_logger

logger = get_logger(__name__)

# Process-local stop event log (also mirrored to WM section stop_events).
_recent_stop_events: list[dict[str, Any]] = []
_MAX_STOP_EVENTS = 20


def record_stop_event(
    *,
    symbol: str,
    reason: str = "stop_hit",
    entry_thesis: str = "",
    stop_price: float | None = None,
    pnl_pct: float | None = None,
    market_note: str = "",
) -> None:
    """Record a stop event for repersist discipline."""
    event = {
        "symbol": symbol.strip().upper(),
        "reason": reason,
        "entry_thesis": (entry_thesis or "")[:500],
        "stop_price": stop_price,
        "pnl_pct": pnl_pct,
        "market_note": (market_note or "")[:300],
        "ts": time.time(),
        "reentry_required": True,
        "reentered": False,
    }
    _recent_stop_events.append(event)
    if len(_recent_stop_events) > _MAX_STOP_EVENTS:
        del _recent_stop_events[:- _MAX_STOP_EVENTS]

    try:
        from core.runtime.working_memory_access import get_active_working_memory

        wm = get_active_working_memory()
        wm.add(
            section="stop_events",
            entry=f"STOP {event['symbol']}: {reason}",
            metadata=event,
            expires_in_minutes=240,
        )
    except Exception as exc:
        logger.debug("stop_event WM write skipped: %s", exc)

    logger.warning(
        "ABC+ STOP EVENT: %s reason=%s pnl_pct=%s — re-reason required before re-entry",
        symbol, reason, pnl_pct,
    )

    # Push to the operator's trade-event stream (watch.py + webhook).
    try:
        from core.trade_events import emit_trade_event

        emit_trade_event(
            "stop_hit",
            symbol=symbol,
            details={"reason": reason, "pnl_pct": pnl_pct, "entry_thesis": (entry_thesis or "")[:200]},
        )
    except Exception:
        pass


def get_recent_stop_events(*, max_age_seconds: float = 86_400) -> list[dict[str, Any]]:
    """Return recent stop events within max_age."""
    now = time.time()
    return [
        e for e in _recent_stop_events
        if (now - float(e.get("ts", 0))) <= max_age_seconds
    ]


def mark_reentry_reviewed(symbol: str) -> None:
    """Mark stop event as reviewed after Grok re-reasoned."""
    sym = symbol.strip().upper()
    for e in reversed(_recent_stop_events):
        if e.get("symbol") == sym and e.get("reentry_required"):
            e["reentry_required"] = False
            e["reentered"] = True
            break


def render_stop_reentry_block() -> str:
    """Prompt block injected when recent stops need explicit re-reasoning."""
    events = get_recent_stop_events(max_age_seconds=43_200)
    pending = [e for e in events if e.get("reentry_required")]
    if not pending:
        return ""

    lines = [
        "═══ STOP_HIT — RE-PERSIST DISCIPLINE (mandatory) ═══",
        "The following positions were stopped out. Before re-entering SAME or NEW names:",
        "- State why the stop fired (thesis break? noise? regime shift?)",
        "- State current market state and whether thesis is repaired.",
        "- Repersist ONLY if confidence ≥ 70% in explicit reasoning.",
        "- Otherwise stay flat and keep knocking for the next high-conviction bet.",
        "",
    ]
    for e in pending[-5:]:
        sym = e.get("symbol", "?")
        reason = e.get("reason", "stop_hit")
        thesis = e.get("entry_thesis") or "(no thesis recorded)"
        pnl = e.get("pnl_pct")
        pnl_s = f" P&L≈{pnl:+.1f}%" if pnl is not None else ""
        lines.append(f"  • {sym}: {reason}{pnl_s} | prior thesis: {thesis[:120]}")
    lines.append("")
    return "\n".join(lines)


async def detect_stop_closures(
    gateway: Any,
    prev_positions: dict[str, float],
) -> list[dict[str, Any]]:
    """Compare position snapshots; record stop events for disappeared longs."""
    if gateway is None:
        return []

    current: dict[str, float] = {}
    try:
        for item in gateway.get_cached_portfolio() or []:
            sym = item.contract.symbol.upper()
            qty = float(item.position)
            if qty != 0:
                current[sym] = qty
    except Exception as exc:
        logger.debug("detect_stop_closures portfolio read failed: %s", exc)
        return []

    closed: list[dict[str, Any]] = []
    for sym, prev_qty in prev_positions.items():
        if sym not in current and prev_qty > 0:
            # Position gone — likely stop or manual close; treat as stop for ABC+ discipline.
            record_stop_event(
                symbol=sym,
                reason="position_closed_stop_or_exit",
                entry_thesis=_lookup_thesis(sym),
                market_note="Position no longer in portfolio — verify open_orders for stop fill.",
            )
            closed.append({"symbol": sym, "prev_qty": prev_qty})

    return closed


def _lookup_thesis(symbol: str) -> str:
    """Pull Grok's most recent open thesis mentioning the symbol from WM."""
    try:
        from core.runtime.working_memory_access import get_active_working_memory

        wm = get_active_working_memory()
        sym = symbol.strip().upper()
        for entry in reversed(wm.get_all("open_theses") or []):
            text = (
                entry.get("entry_text") if isinstance(entry, dict)
                else getattr(entry, "entry_text", "")
            ) or ""
            meta = (
                entry.get("metadata") if isinstance(entry, dict)
                else getattr(entry, "metadata", None)
            ) or {}
            if sym == str(meta.get("symbol", "")).upper() or sym in text.upper():
                return str(text)[:500]
    except Exception:
        pass
    return ""


def snapshot_positions(gateway: Any) -> dict[str, float]:
    """Lightweight position map for next-cycle diff."""
    out: dict[str, float] = {}
    if gateway is None:
        return out
    try:
        for item in gateway.get_cached_portfolio() or []:
            sym = item.contract.symbol.upper()
            out[sym] = float(item.position)
    except Exception:
        pass
    return out


__all__ = [
    "detect_stop_closures",
    "get_recent_stop_events",
    "mark_reentry_reviewed",
    "record_stop_event",
    "render_stop_reentry_block",
    "snapshot_positions",
]
