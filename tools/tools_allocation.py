"""ABC+ allocation and universe tools — Grok controls screening and sizing."""

from __future__ import annotations

from typing import Any

from core.abc_plus import (
    GROK_ALLOCATION_WM_SECTION,
    GROK_UNIVERSE_WM_SECTION,
    get_broad_watchlist,
    get_grok_dynamic_symbols,
    is_abc_plus_active,
)
from core.log_context import get_logger
from core.stop_enforcement import clamp_stop_distance_pct

logger = get_logger(__name__)


async def handle_screen_watchlist(executor, params: dict) -> Any:
    """Return the broad ABC+ watchlist for Grok to screen each cycle.

    Grok selects 5–10 names based on momentum, attention, catalysts, and reasoning.
    Optional: top_n limits returned count; include_briefing adds briefing top composites.
    """
    top_n = int(params.get("top_n") or 85)
    include_briefing = bool(params.get("include_briefing", True))

    watchlist = get_broad_watchlist()
    grok_picks = get_grok_dynamic_symbols()
    merged = list(dict.fromkeys(grok_picks + watchlist))[:top_n]

    briefing_top: list[dict[str, Any]] = []
    if include_briefing:
        try:
            from tools.tools_research import handle_briefing

            br = await handle_briefing(executor, {"detail": "edge"})
            if isinstance(br, dict):
                data = br.get("data") if isinstance(br.get("data"), dict) else br
                candidates = (
                    (data or {}).get("action_required")
                    or (data or {}).get("top_composites")
                    or []
                )
                for row in candidates[:15]:
                    if isinstance(row, dict) and row.get("symbol"):
                        briefing_top.append({
                            "symbol": row["symbol"],
                            "composite": row.get("composite"),
                            "strength": row.get("strength"),
                        })
        except Exception as exc:
            logger.debug("screen_watchlist briefing skipped: %s", exc)

    return {
        "success": True,
        "data": {
            "watchlist_size": len(watchlist),
            "grok_dynamic_picks": grok_picks,
            "symbols": merged,
            "briefing_candidates": briefing_top,
            "abc_plus_active": is_abc_plus_active(),
            "instruction": (
                "Screen this list every cycle. Pick 5–10 names for momentum/breakout/catalyst "
                "setups. Register hot spots via register_grok_pick. Set allocation via "
                "allocate_portfolio before entries."
            ),
        },
        "is_realtime": True,
    }


async def handle_register_grok_pick(executor, params: dict) -> Any:
    """Register a symbol Grok spotted as hot (extends trade universe dynamically)."""
    sym = str(params.get("symbol") or "").strip().upper()
    if not sym:
        return {"success": False, "error": "symbol required"}
    reason = str(params.get("reason") or params.get("catalyst") or "")[:400]
    confidence = params.get("confidence")
    try:
        from core.runtime.working_memory_access import get_active_working_memory

        wm = get_active_working_memory()
        wm.add(
            section=GROK_UNIVERSE_WM_SECTION,
            entry=f"{sym}: {reason[:80]}" if reason else sym,
            metadata={
                "symbol": sym,
                "reason": reason,
                "confidence": confidence,
                "source": "grok_screen",
            },
            expires_in_minutes=int(params.get("expires_in_minutes") or 480),
        )
    except Exception as exc:
        return {"success": False, "error": f"WM write failed: {exc}"}

    return {
        "success": True,
        "data": {
            "symbol": sym,
            "registered": True,
            "reason": reason,
            "message": f"{sym} added to grok_universe — eligible for new entries.",
        },
        "is_realtime": False,
    }


async def handle_allocate_portfolio(executor, params: dict) -> Any:
    """Grok-controlled portfolio allocation — exact % per name and total exposure.

    Required: allocations=[{symbol, weight_pct, side?, stop_distance_pct?, confidence?}, ...]
    Optional: cash_reserve_pct, max_positions, total_exposure_pct, margin_justified
    """
    allocations = params.get("allocations")
    if not isinstance(allocations, list) or not allocations:
        return {"success": False, "error": "allocations list required"}

    cash_reserve = float(params.get("cash_reserve_pct") or 10.0)
    max_positions = int(params.get("max_positions") or 10)
    total_exposure = float(params.get("total_exposure_pct") or 100.0)
    margin_justified = bool(params.get("margin_justified", False))
    margin_reason = str(params.get("margin_reason") or "")[:400]

    if len(allocations) > max_positions:
        return {
            "success": False,
            "error": f"allocations count {len(allocations)} exceeds max_positions={max_positions}",
        }

    net_liq = executor.gateway.net_liquidation if executor.gateway else 0
    cash = executor.gateway.cash_value if executor.gateway else 0
    if net_liq <= 0:
        return {"success": False, "error": "Cannot allocate: net_liq unknown"}

    weight_sum = 0.0
    per_symbol: list[dict[str, Any]] = []
    errors: list[str] = []

    for row in allocations:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            errors.append("missing symbol in allocation row")
            continue
        try:
            w = float(row.get("weight_pct") or row.get("allocation_pct") or 0)
        except (TypeError, ValueError):
            errors.append(f"{sym}: invalid weight_pct")
            continue
        if w <= 0:
            continue
        weight_sum += w
        side = str(row.get("side") or "BUY").upper()
        confidence = row.get("confidence")
        stop_pct = row.get("stop_distance_pct")
        if stop_pct is not None:
            stop_pct = clamp_stop_distance_pct(float(stop_pct))
        else:
            stop_pct = clamp_stop_distance_pct(None)

        # ABC+ high conviction: scale risk 10–20% when confidence high
        base_risk = 1.5
        try:
            from core.risk_execution_config import get_risk_execution_config

            risk_cfg = get_risk_execution_config()
            base_risk = float(risk_cfg.risk_per_trade_pct or 1.5)
            if confidence is not None and float(confidence) >= 0.70:
                hi = float(getattr(risk_cfg, "high_conviction_risk_pct", base_risk * 2))
                base_risk = max(base_risk, hi)
        except Exception:
            pass

        target_dollars = net_liq * (w / 100.0)
        per_symbol.append({
            "symbol": sym,
            "weight_pct": round(w, 2),
            "side": side,
            "target_notional_usd": round(target_dollars, 2),
            "stop_distance_pct": stop_pct,
            "risk_per_trade_pct": round(base_risk, 2),
            "confidence": confidence,
            "margin_justified": margin_justified,
            "plan_hint": (
                f"calculate_size({sym}, {side}, stop_distance_pct={stop_pct}, "
                f"risk_per_trade_pct={base_risk}) then bracket_order or plan_order"
            ),
        })

    deployable = total_exposure - cash_reserve
    if weight_sum > deployable + 0.5:
        errors.append(
            f"weight sum {weight_sum:.1f}% exceeds deployable "
            f"{deployable:.1f}% (total_exposure={total_exposure}, reserve={cash_reserve})"
        )

    # Persist allocation plan for cross-cycle continuity
    try:
        from core.runtime.working_memory_access import get_active_working_memory

        wm = get_active_working_memory()
        wm.add(
            section=GROK_ALLOCATION_WM_SECTION,
            entry=f"alloc {weight_sum:.0f}% across {len(per_symbol)} names",
            metadata={
                "allocations": per_symbol,
                "total_weight_pct": weight_sum,
                "cash_reserve_pct": cash_reserve,
                "margin_justified": margin_justified,
                "margin_reason": margin_reason,
            },
            expires_in_minutes=120,
        )
    except Exception as exc:
        logger.debug("allocate_portfolio WM persist skipped: %s", exc)

    success = not errors
    return {
        "success": success,
        "data": {
            "allocations": per_symbol,
            "weight_sum_pct": round(weight_sum, 2),
            "cash_reserve_pct": cash_reserve,
            "deployable_pct": round(deployable, 2),
            "net_liq": round(net_liq, 2),
            "cash": round(cash, 2),
            "margin_justified": margin_justified,
            "margin_reason": margin_reason if margin_justified else None,
            "errors": errors,
        },
        "error": "; ".join(errors) if errors else None,
        "is_realtime": True,
    }


HANDLERS = {
    "screen_watchlist": handle_screen_watchlist,
    "register_grok_pick": handle_register_grok_pick,
    "allocate_portfolio": handle_allocate_portfolio,
}


def register_handlers(registry) -> None:
    registry.bind_handlers(HANDLERS)
