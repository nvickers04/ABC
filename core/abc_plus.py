"""ABC+ — autonomous 5x+ Grok ReAct mode helpers.

ABC+ gives Grok full control of universe screening, allocation, and aggressive
risk while the host enforces non-bypassable stops and repersist discipline.
"""

from __future__ import annotations

import os
from typing import Any

# Built-in ProfitConfig profile key (alias: 5xUltraAggressive / 5xultraaggressive).
ABC_PLUS_PROFILE = "ultra_5x"

_PROFILE_ALIASES: dict[str, str] = {
    "5xultraaggressive": ABC_PLUS_PROFILE,
    "5x_ultra_aggressive": ABC_PLUS_PROFILE,
    "abc_plus": ABC_PLUS_PROFILE,
    "abc+": ABC_PLUS_PROFILE,
}

# WM section where Grok registers dynamically spotted hot names (beyond static watchlist).
GROK_UNIVERSE_WM_SECTION = "grok_universe"

# WM section for Grok's per-cycle allocation plan (target % per symbol).
GROK_ALLOCATION_WM_SECTION = "allocation_plan"


def normalize_abc_plus_profile(profile: str) -> str:
    """Map user-facing profile names to the canonical ``ultra_5x`` key."""
    key = str(profile or "").strip().lower()
    return _PROFILE_ALIASES.get(key, key)


def is_abc_plus_profile(profile: str | None = None) -> bool:
    """True when ABC+ / 5xUltraAggressive profile is active."""
    if profile is None:
        profile = os.getenv("PROFIT_PROFILE", "").strip().lower()
    return normalize_abc_plus_profile(profile) == ABC_PLUS_PROFILE


def is_abc_plus_active() -> bool:
    """Runtime check against env + ProfitConfig label."""
    try:
        from core.profit_config_state import get_active_profile_label

        label = str(get_active_profile_label() or "").strip().lower()
        if label:
            return normalize_abc_plus_profile(label) == ABC_PLUS_PROFILE
    except Exception:
        pass
    return is_abc_plus_profile()


# Broad liquid high-beta watchlist (~85 names). Grok screens this every cycle;
# it is a starting pool, not a hard trade list — Grok may add names via grok_universe WM.
ABC_PLUS_WATCHLIST: tuple[str, ...] = (
    # AI / semicon / infra
    "NVDA", "AMD", "AVGO", "MU", "ARM", "SMCI", "MRVL", "INTC", "TSM", "ASML",
    "QCOM", "AMAT", "LRCX", "KLAC", "SNPS", "CDNS", "ANET", "DELL", "HPE",
    # Cloud / software / security
    "CRM", "NOW", "SNOW", "NET", "PLTR", "CRWD", "PANW", "ZS", "DDOG", "MDB",
    "AI", "PATH", "APP", "META", "GOOGL", "AMZN", "MSFT", "AAPL", "NFLX",
    # EV / mobility / momentum
    "TSLA", "RIVN", "LCID", "NIO", "XPEV", "LI", "UBER", "DASH", "ABNB",
    # Fintech / retail trading
    "SOFI", "HOOD", "COIN", "SQ", "PYPL", "SHOP",
    # Consumer / gaming growth
    "DKNG", "CAVA", "RBLX", "U", "SNAP", "PINS",
    # Healthcare / biotech beta
    "LLY", "UNH", "GILD", "MRNA", "BNTX",
    # Energy / materials
    "XOM", "OXY", "CVX", "SLB", "FCX", "NUE",
    # Financials
    "JPM", "GS", "MS", "BAC",
    # Industrial / transport
    "CAT", "UPS", "GE",
    # Staples / retail
    "COST", "WMT", "TGT",
    # China / EM proxy
    "BABA", "PDD", "JD",
)


def get_broad_watchlist() -> list[str]:
    """Return the ABC+ static watchlist (uppercase, deduped)."""
    seen: set[str] = set()
    out: list[str] = []
    for sym in ABC_PLUS_WATCHLIST:
        s = sym.strip().upper()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def get_grok_dynamic_symbols(conn: Any = None, *, limit: int = 32) -> list[str]:
    """Symbols Grok registered as hot picks (WM section ``grok_universe``)."""
    symbols: list[str] = []
    try:
        from core.runtime.working_memory_access import get_active_working_memory

        wm = get_active_working_memory()
        for entry in wm.get_all(GROK_UNIVERSE_WM_SECTION) or []:
            meta = entry.get("metadata") if isinstance(entry, dict) else {}
            if not isinstance(meta, dict):
                meta = getattr(entry, "metadata", None) or {}
            sym = meta.get("symbol") or (
                entry.get("entry_text") if isinstance(entry, dict) else getattr(entry, "entry_text", "")
            )
            if isinstance(sym, str) and sym.strip():
                symbols.append(sym.strip().upper().split(":")[0].split()[0])
    except Exception:
        pass
    if conn is not None:
        try:
            from core.runtime.focus_universe import get_focus_symbols

            symbols.extend(get_focus_symbols(conn, limit=limit))
        except Exception:
            pass
    seen: set[str] = set()
    out: list[str] = []
    for s in symbols:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:limit]


def get_trade_universe(conn: Any = None) -> set[str]:
    """Full set of symbols allowed for NEW entries under ABC+ rules.

    = broad watchlist ∪ Grok dynamic picks ∪ active attention ∪ open positions.
    """
    allowed = set(get_broad_watchlist())
    allowed.update(get_grok_dynamic_symbols(conn))
    try:
        from research.config import RESEARCH_UNIVERSE

        allowed.update(s.upper() for s in RESEARCH_UNIVERSE if isinstance(s, str))
    except Exception:
        pass
    if conn is not None:
        try:
            from core.runtime.focus_universe import get_focus_symbols
            from core.memory_config import get_memory_config

            allowed.update(
                get_focus_symbols(conn, limit=get_memory_config().focus_symbols_trade_universe_limit)
            )
        except Exception:
            pass
    return allowed


def knocking_cooldown_seconds(session: str, *, agent_cooldown: int | None = None) -> int:
    """ABC+ persistent 'knocking' cadence — always hunting for setups.

    Regular hours: 60–300s (1–5 min). Overnight: 900s (15 min).
    Agent may request longer via done.cooldown but floor keeps knocking alive.
    """
    sess = (session or "unknown").lower()
    if sess in ("regular", "premarket", "postmarket", "active_extended"):
        floor, ceiling = 60, 300
    elif sess in ("quiet_extended",):
        floor, ceiling = 120, 300
    else:
        floor, ceiling = 900, 900  # overnight / closed — 15 min knocking

    if agent_cooldown is not None:
        try:
            cd = int(agent_cooldown)
            return max(floor, min(ceiling, cd))
        except (TypeError, ValueError):
            pass
    return floor


def abc_plus_cycle_guidance() -> str:
    """Injected into every cycle user context when ABC+ is active."""
    return (
        "═══ ABC+ MODE (5xUltraAggressive) ═══\n"
        "You control the universe and allocation. Each cycle:\n"
        "1) screen_watchlist — scan the ~85-name pool + your grok_universe picks;\n"
        "   select 5–10 high-conviction momentum/breakout/catalyst names.\n"
        "2) allocate_portfolio — set exact % of NLV per name (total exposure, pyramiding).\n"
        "3) Every entry MUST include hard stop (5–10% below entry) + trailing stop "
        "(ATR-based or trail_pct). Use bracket_order or plan_order with stop_distance_pct "
        "+ stop_type='trailing'. Bare market/limit entries without stops are BLOCKED.\n"
        "4) On STOP_HIT context below: re-reason explicitly before re-entering same or new name.\n"
        "   Repersist only if confidence ≥ 70% in your done summary reasoning; else stay flat "
        "and keep knocking.\n"
        "5) Options leverage encouraged (long calls, debit spreads) for 5–10x effective exposure "
        "when thesis is strong. Margin allowed when margin_justified=true + reasoning in WM.\n"
        "6) Never end a cycle idle during market hours without screening — keep knocking.\n"
        "7) Target: fun autonomous 5x+ — size 10–20% risk per bet when conviction is high.\n\n"
    )


__all__ = [
    "ABC_PLUS_PROFILE",
    "ABC_PLUS_WATCHLIST",
    "GROK_ALLOCATION_WM_SECTION",
    "GROK_UNIVERSE_WM_SECTION",
    "abc_plus_cycle_guidance",
    "get_broad_watchlist",
    "get_grok_dynamic_symbols",
    "get_trade_universe",
    "is_abc_plus_active",
    "is_abc_plus_profile",
    "knocking_cooldown_seconds",
    "normalize_abc_plus_profile",
]
