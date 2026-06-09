"""Non-bypassable mandatory stop enforcement for ABC+ entries.

Every new risk entry must carry a hard stop (5–10% below entry) plus trailing
protection. The host blocks bare market/limit entries without stop context.
"""

from __future__ import annotations

import re as _re
from typing import Any

# Stock entry tools that must include stop protection (ABC+ mandatory).
_ENTRY_ACTIONS_REQUIRING_STOPS: frozenset[str] = frozenset({
    "market_order", "limit_order", "adaptive_order", "midprice_order",
    "relative_order", "moo_order", "loo_order", "snap_mid_order",
    "gtd_order", "fok_order", "ioc_order", "vwap_order", "twap_order",
    "iceberg_order",
})

# Actions that always satisfy stop requirement when params are valid.
_STOP_SATISFIED_ACTIONS: frozenset[str] = frozenset({
    "bracket_order", "oca_order", "stop_order", "stop_limit", "trailing_stop",
    "trailing_stop_limit", "protective_put",
})

_EXIT_INTENTS: frozenset[str] = frozenset({
    "exit", "close", "trim", "reduce", "rotation", "protect", "stop",
})


def _is_entry_intent(params: dict[str, Any]) -> bool:
    intent = str(params.get("intent") or "entry").lower()
    side = str(params.get("side") or "").upper()
    if intent in _EXIT_INTENTS:
        return False
    if side == "SELL" and intent == "entry":
        return False  # short entry blocked elsewhere in cash-only
    return True


# OCC / space / underscore option symbol shapes (e.g. AAPL260321C00150000,
# "SMCI C 31 20260220", SMCI_C_31_20260220). Options are defined-risk premium —
# the mandatory stock-stop rule does not apply; the dispatcher also redirects
# these to buy_option/close_option after this gate runs.
_OPT_SYMBOL_RES = (
    _re.compile(r"^[A-Z]{1,6}\d{6}[CP]\d{8}$"),
    _re.compile(r"^[A-Z]{1,6}\s+\d{6}[CP]\d{8}$"),
    _re.compile(r"^[A-Z]{1,6}\s*[CP]\s*\d+\.?\d*\s+\d{8}$"),
    _re.compile(r"^[A-Z]{1,6}_[CP]_\d+\.?\d*_\d{8}$"),
)


def _looks_like_option_symbol(symbol: str) -> bool:
    s = symbol.strip().upper()
    return any(rx.match(s) for rx in _OPT_SYMBOL_RES)


def _has_stop_params(params: dict[str, Any]) -> bool:
    """True when explicit stop protection is present in params."""
    if params.get("stop_loss") is not None:
        return True
    if params.get("stop_price") is not None:
        return True
    if params.get("stop_distance_pct") is not None:
        try:
            pct = float(params["stop_distance_pct"])
            if 0 < pct <= 25:
                return True
        except (TypeError, ValueError):
            pass
    if params.get("trail_pct") is not None or params.get("trail_percent") is not None:
        return True
    stop_type = str(params.get("stop_type") or "").lower()
    if stop_type in ("trailing", "fixed", "trail"):
        return True
    return False


def _has_pending_plan_context(symbol: str) -> bool:
    try:
        from memory import get_pending_order_context

        ctx = get_pending_order_context(symbol.strip().upper())
        if not ctx:
            return False
        return bool(
            ctx.get("stop_distance_pct")
            or ctx.get("stop_loss")
            or ctx.get("stop_type")
            or ctx.get("trail_pct")
        )
    except Exception:
        return False


def mandatory_stops_enabled() -> bool:
    """ABC+ always enforces; other profiles respect env override."""
    try:
        from core.abc_plus import is_abc_plus_active

        if is_abc_plus_active():
            return True
    except Exception:
        pass
    import os
    return os.getenv("ABC_MANDATORY_STOPS", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def validate_entry_stop(
    action: str,
    params: dict[str, Any] | None,
    *,
    simulation: bool = False,
) -> dict[str, str] | None:
    """Return error dict if entry lacks mandatory stops; None if OK."""
    if simulation:
        return None
    if not mandatory_stops_enabled():
        return None

    params = params or {}
    action = action.strip().lower()

    # 'sell' alias is always an exit or short attempt — exits must never be
    # blocked (reduce-risk path), and shorts are rejected by the cash-only guard.
    if action == "sell":
        return None

    # Option symbols are defined-risk; dispatcher redirects them to option tools.
    sym_check = params.get("symbol")
    if isinstance(sym_check, str) and _looks_like_option_symbol(sym_check):
        return None

    if action in _STOP_SATISFIED_ACTIONS:
        if action == "bracket_order" and params.get("stop_loss") is None:
            return {
                "error": (
                    "MANDATORY STOP: bracket_order requires stop_loss "
                    "(hard stop 5–10% below entry for ABC+)."
                ),
            }
        return None

    if action not in _ENTRY_ACTIONS_REQUIRING_STOPS and action not in ("buy", "sell", "plan_order"):
        return None

    if not _is_entry_intent(params):
        return None

    sym_raw = params.get("symbol")
    if not isinstance(sym_raw, str) or not sym_raw.strip():
        return None

    # plan_order with execute=true must include stops
    if action == "plan_order":
        if not params.get("execute"):
            return None
        stop_type = str(params.get("stop_type") or "").lower()
        if stop_type == "none":
            return {
                "error": (
                    "MANDATORY STOP: stop_type='none' is not allowed for ABC+ entries. "
                    "Use stop_distance_pct (5–10) + stop_type='trailing' or bracket_order."
                ),
            }
        if _has_stop_params(params):
            return None
        return {
            "error": (
                "MANDATORY STOP: plan_order(execute=true) requires stop_distance_pct "
                "(5–10%) and stop_type='trailing'|'fixed'."
            ),
        }

    if _has_stop_params(params):
        stop_type = str(params.get("stop_type") or "").lower()
        if stop_type == "none":
            return {
                "error": "MANDATORY STOP: stop_type='none' is forbidden on ABC+ entries.",
            }
        return None

    sym = sym_raw.strip().upper()
    if _has_pending_plan_context(sym):
        return None

    return {
        "error": (
            f"MANDATORY STOP: {action} on {sym} blocked — no stop protection. "
            "Use bracket_order with stop_loss + take_profit, or plan_order with "
            "stop_distance_pct (5–10%), stop_type='trailing', and trailing_stop after fill. "
            "ABC+ requires hard stop + trailing on every new bet."
        ),
        "hint": "bracket_order or plan_order(execute=true, stop_distance_pct=7, stop_type='trailing')",
    }


def clamp_stop_distance_pct(pct: float | None) -> float:
    """Clamp stop distance to ABC+ 5–10% band when set."""
    try:
        from core.risk_execution_config import get_risk_execution_config

        risk = get_risk_execution_config()
        lo = float(getattr(risk, "mandatory_stop_min_pct", 5.0))
        hi = float(getattr(risk, "mandatory_stop_max_pct", 10.0))
    except Exception:
        lo, hi = 5.0, 10.0
    if pct is None:
        return lo
    try:
        v = float(pct)
    except (TypeError, ValueError):
        return lo
    return round(max(lo, min(hi, v)), 2)


__all__ = [
    "clamp_stop_distance_pct",
    "mandatory_stops_enabled",
    "validate_entry_stop",
]
