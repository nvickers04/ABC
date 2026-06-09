"""Validated profitability presets applied across all ProfitConfig sub-configs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from core.loop_config import LoopConfig
from core.memory_config import MemoryConfig
from core.prompt_config import PromptConfig
from core.risk_execution_config import RiskExecutionConfig
from core.tool_registry import ToolRegistry

ProfitProfile = Literal["conservative", "balanced", "aggressive", "ultra_5x"]

PROFIT_PROFILE_ENV = "PROFIT_PROFILE"

VALID_PROFILES: frozenset[str] = frozenset({
    "conservative", "balanced", "aggressive", "ultra_5x",
})

_PROFILE_ALIASES: dict[str, str] = {
    "5xultraaggressive": "ultra_5x",
    "5x_ultra_aggressive": "ultra_5x",
    "abc_plus": "ultra_5x",
}

_PROFILE_NOTES: dict[str, str] = {
    "conservative": (
        "Capital preservation: tighter loss rails, lower LLM spend, stricter quality gates, "
        "smaller prompts, de-emphasized expensive tools."
    ),
    "balanced": "Default env-derived settings (no profile overlay).",
    "aggressive": (
        "Edge seeking: higher spend caps, looser gates, richer context, research tools favored "
        "(still bounded by safety rails)."
    ),
    "ultra_5x": (
        "ABC+ / 5xUltraAggressive: Grok-controlled universe & allocation, 10–20% risk per "
        "high-conviction bet, options leverage, 30% daily loss cap, mandatory stops + "
        "persistent knocking (1–5 min market / 15 min overnight). Fun 5x+ autonomous mode."
    ),
}

M = TypeVar("M", bound=BaseModel)


def normalize_profit_profile(profile: str) -> ProfitProfile | str:
    """Return a validated built-in or evolved profile name."""
    key = str(profile or "balanced").strip().lower()
    key = _PROFILE_ALIASES.get(key, key)
    if key in load_evolved_profile_registry():
        return key
    if key not in VALID_PROFILES:
        allowed = ", ".join(sorted(VALID_PROFILES | set(load_evolved_profile_registry())))
        raise ValueError(f"profit profile must be one of: {allowed} (got {profile!r})")
    return key  # type: ignore[return-value]


def _patch_model(model: M, updates: dict[str, Any]) -> M:
    if not updates:
        return model
    return type(model).model_validate({**model.model_dump(), **updates})


# ── Risk & execution ────────────────────────────────────────────────────────

RISK_PROFILE_PATCHES: dict[ProfitProfile, dict[str, Any]] = {
    "conservative": {
        "max_daily_loss_pct": 10.0,
        "intraday_drawdown_pct": 2.0,
        "max_daily_llm_cost": 3.0,
        "max_daily_multi_agent_research_usd": 0.35,
        "multi_agent_research_enabled": False,
        "cycle_sleep_seconds": 45,
        "researcher_daily_token_cap": 75_000,
        "max_daily_llm_completion_tokens": 60_000,
        "max_daily_llm_reasoning_tokens": 90_000,
    },
    "balanced": {},
    "aggressive": {
        "max_daily_loss_pct": 20.0,
        "intraday_drawdown_pct": 5.0,
        "max_daily_llm_cost": 6.5,
        "max_daily_multi_agent_research_usd": 1.25,
        "multi_agent_research_enabled": True,
        "cycle_sleep_seconds": 20,
        "researcher_daily_token_cap": 150_000,
        "max_daily_llm_completion_tokens": 100_000,
        "max_daily_llm_reasoning_tokens": 160_000,
    },
    # ABC+ / 5xUltraAggressive — fun autonomous 5x+ target
    "ultra_5x": {
        "max_daily_loss_pct": 30.0,
        "intraday_drawdown_pct": 12.0,
        "max_daily_llm_cost": 12.0,
        "max_daily_multi_agent_research_usd": 2.5,
        "multi_agent_research_enabled": True,
        "cycle_sleep_seconds": 60,
        "researcher_daily_token_cap": 200_000,
        "max_daily_llm_completion_tokens": 120_000,
        "max_daily_llm_reasoning_tokens": 200_000,
        "risk_per_trade_pct": 15.0,
        "high_conviction_risk_pct": 20.0,
        "eod_flatten_enabled": False,
        "allow_margin_when_justified": True,
        "mandatory_stops_enabled": True,
        "mandatory_stop_min_pct": 5.0,
        "mandatory_stop_max_pct": 10.0,
    },
}

# ── Agent loop ────────────────────────────────────────────────────────────────

LOOP_PROFILE_PATCHES: dict[ProfitProfile, dict[str, Any]] = {
    "conservative": {
        "react_max_turns_per_cycle": 10,
        "react_max_consecutive_tool_failures": 3,
        "react_max_failures_per_cycle": 5,
        "react_tool_feedback_max_chars": 3500,
        "react_playbook_max_chars": 900,
        "gap_guard_spy_move_pct": 1.5,
        "gap_guard_delay_minutes": 20,
        "min_rm_for_new_risk": 0.5,
        "limited_posture_rm_cap": 0.55,
        "minimal_posture_rm_cap": 0.30,
        "entry_scale_conservative": 0.5,
        "llm_tokens_limited_cap": 4500,
        "llm_tokens_degraded_cap": 2500,
    },
    "balanced": {},
    "aggressive": {
        "react_max_turns_per_cycle": 0,
        "react_max_consecutive_tool_failures": 8,
        "react_max_failures_per_cycle": 12,
        "react_tool_feedback_max_chars": 6000,
        "react_playbook_max_chars": 1500,
        "gap_guard_spy_move_pct": 2.5,
        "gap_guard_delay_minutes": 10,
        "min_rm_for_new_risk": 0.55,
        "limited_posture_rm_cap": 0.75,
        "minimal_posture_rm_cap": 0.5,
        "entry_scale_conservative": 0.75,
        "llm_tokens_limited_cap": 6500,
        "llm_tokens_degraded_cap": 4000,
    },
    "ultra_5x": {
        "react_max_turns_per_cycle": 0,
        "react_max_consecutive_tool_failures": 10,
        "react_max_failures_per_cycle": 15,
        "react_tool_feedback_max_chars": 7000,
        "react_playbook_max_chars": 1800,
        "gap_guard_spy_move_pct": 3.0,
        "gap_guard_delay_minutes": 8,
        "min_rm_for_new_risk": 0.45,
        "limited_posture_rm_cap": 0.90,
        "minimal_posture_rm_cap": 0.65,
        "entry_scale_conservative": 0.90,
        "llm_tokens_limited_cap": 8000,
        "llm_tokens_degraded_cap": 5000,
        "scheduler_after_hours_sleep_seconds": 900,
        "scheduler_after_hours_threshold_hour": 24,
        "knocking_min_cooldown_seconds": 60,
        "knocking_max_cooldown_seconds": 300,
        "knocking_overnight_cooldown_seconds": 900,
    },
}

# ── Memory & prompt budget ───────────────────────────────────────────────────

MEMORY_PROFILE_PATCHES: dict[ProfitProfile, dict[str, Any]] = {
    "conservative": {
        "cycle_wm_max_chars": 1800,
        "cycle_attention_max_chars": 900,
        "cycle_intuition_top_n": 2,
        "wm_render_cycle_max_entries": 2,
        "multi_agent_research_ttl_seconds": 1800,
        "research_ttl_ticker_seconds": 1200,
        "scorer_tier1_universe_size": 20,
        "scorer_deep_scan_top_n": 8,
        "scorer_trade_rec_top_n": 4,
        "combiner_ir_gate_min": 0.06,
        "combiner_category_weight_cap": 0.35,
        "template_evolution_cooldown_market_hours": 2400,
        "legacy_risk_multiplier_degraded": 0.35,
        "legacy_risk_multiplier_limited": 0.55,
    },
    "balanced": {},
    "aggressive": {
        "cycle_wm_max_chars": 3200,
        "cycle_attention_max_chars": 1600,
        "cycle_intuition_top_n": 4,
        "wm_render_cycle_max_entries": 4,
        "multi_agent_research_ttl_seconds": 7200,
        "research_ttl_ticker_seconds": 2400,
        "scorer_tier1_universe_size": 30,
        "scorer_deep_scan_top_n": 12,
        "scorer_trade_rec_top_n": 6,
        "combiner_ir_gate_min": 0.04,
        "combiner_category_weight_cap": 0.45,
        "template_evolution_cooldown_market_hours": 1200,
        "legacy_risk_multiplier_degraded": 0.55,
        "legacy_risk_multiplier_limited": 0.75,
    },
    "ultra_5x": {
        "cycle_wm_max_chars": 4000,
        "cycle_attention_max_chars": 2000,
        "cycle_intuition_top_n": 8,
        "wm_render_cycle_max_entries": 6,
        "multi_agent_research_ttl_seconds": 10800,
        "research_ttl_ticker_seconds": 3600,
        "scorer_tier1_universe_size": 85,
        "scorer_deep_scan_top_n": 15,
        "scorer_trade_rec_top_n": 10,
        "combiner_ir_gate_min": 0.03,
        "combiner_category_weight_cap": 0.50,
        "template_evolution_cooldown_market_hours": 900,
        "legacy_risk_multiplier_degraded": 0.70,
        "legacy_risk_multiplier_limited": 0.90,
        "focus_symbols_trade_universe_limit": 64,
    },
}

PROMPT_PROFILE_PATCHES: dict[ProfitProfile, dict[str, Any]] = {
    "conservative": {
        "llm_max_tokens": 6144,
        "llm_temperature": 0.0,
        "min_rr_paper": 2.5,
        "min_rr_aggressive_paper": 1.75,
        "high_conviction_confidence_floor": 0.85,
        "idle_cash_slack_pct": 20.0,
        "symbol_exec_poor_threshold": 0.4,
    },
    "balanced": {},
    "aggressive": {
        "llm_max_tokens": 10240,
        "llm_temperature": 0.05,
        "min_rr_paper": 1.8,
        "min_rr_aggressive_paper": 1.4,
        "high_conviction_confidence_floor": 0.70,
        "idle_cash_slack_pct": 40.0,
        "symbol_exec_poor_threshold": 0.30,
    },
    "ultra_5x": {
        "llm_max_tokens": 12288,
        "llm_temperature": 0.08,
        "min_rr_paper": 1.2,
        "min_rr_aggressive_paper": 1.0,
        "min_rr_live": 1.5,
        "high_conviction_confidence_floor": 0.55,
        "idle_cash_slack_pct": 15.0,
        "symbol_exec_poor_threshold": 0.25,
    },
}

# Tool weight multipliers (applied on top of registry defaults).
TOOL_WEIGHT_SCALE: dict[ProfitProfile, dict[str, float]] = {
    "conservative": {
        "research": 0.35,
        "chart_full": 0.5,
        "chart_swing": 0.6,
        "briefing": 0.85,
        "calculate_size": 1.2,
        "plan_order": 1.15,
        "limit_order": 1.1,
    },
    "balanced": {},
    "aggressive": {
        "research": 1.35,
        "chart_full": 1.15,
        "signal_breakdown": 1.1,
        "briefing": 1.05,
        "calculate_size": 1.0,
    },
    "ultra_5x": {
        "screen_watchlist": 2.0,
        "allocate_portfolio": 2.2,
        "register_grok_pick": 1.8,
        "research": 1.5,
        "bracket_order": 1.6,
        "plan_order": 1.5,
        "calculate_size": 1.4,
        "buy_option": 1.35,
        "vertical_spread": 1.3,
        "briefing": 1.1,
        "chart_intraday": 1.15,
    },
}

TOOL_DISABLE: dict[ProfitProfile, tuple[str, ...]] = {
    "conservative": (),
    "balanced": (),
    "aggressive": (),
    "ultra_5x": (),
}


def apply_risk_profile(risk: RiskExecutionConfig, profile: ProfitProfile) -> RiskExecutionConfig:
    return _patch_model(risk, RISK_PROFILE_PATCHES[profile])


def apply_loop_profile(loop: LoopConfig, profile: ProfitProfile) -> LoopConfig:
    return _patch_model(loop, LOOP_PROFILE_PATCHES[profile])


def apply_memory_profile(memory: MemoryConfig, profile: ProfitProfile) -> MemoryConfig:
    return _patch_model(memory, MEMORY_PROFILE_PATCHES[profile])


def apply_prompt_profile(prompt: PromptConfig, profile: ProfitProfile) -> PromptConfig:
    return _patch_model(prompt, PROMPT_PROFILE_PATCHES[profile])


def apply_tool_profile(registry: ToolRegistry, profile: ProfitProfile) -> None:
    """Mutate registry weights / enabled flags for a profile (in-place)."""
    for name in TOOL_DISABLE[profile]:
        if registry.get_spec(name):
            registry.set_enabled(name, False)
    for name, scale in TOOL_WEIGHT_SCALE[profile].items():
        spec = registry.get_spec(name)
        if not spec:
            continue
        base = _default_tool_weight(name, spec.profitability_weight)
        registry.set_weight(name, min(10.0, max(0.0, base * scale)))


def _default_tool_weight(name: str, current: float) -> float:
    """Use current weight as baseline (already includes category defaults)."""
    return float(current)


def profile_note(profile: ProfitProfile | str) -> str:
    if is_evolved_profile(str(profile)):
        return load_evolved_profile_registry()[str(profile)].note
    return _PROFILE_NOTES[profile]  # type: ignore[index]


def profile_change_lines(
    profile: ProfitProfile,
    *,
    risk: RiskExecutionConfig,
    loop: LoopConfig,
    memory: MemoryConfig,
    prompt: PromptConfig,
    tools: ToolRegistry,
) -> list[str]:
    """Human-readable lines describing non-default profile levers."""
    if profile == "balanced":
        return ["balanced: using environment defaults (no overlay)."]

    lines = [f"profile={profile!r}: {profile_note(profile)}"]
    for title, patches in (
        ("risk", RISK_PROFILE_PATCHES[profile]),
        ("loop", LOOP_PROFILE_PATCHES[profile]),
        ("memory", MEMORY_PROFILE_PATCHES[profile]),
        ("prompt", PROMPT_PROFILE_PATCHES[profile]),
    ):
        for key, val in sorted(patches.items()):
            lines.append(f"  {title}.{key} = {val!r}")
    weights = TOOL_WEIGHT_SCALE[profile]
    if weights:
        lines.append(f"  tools.weight_scale = {json.dumps(weights)}")
    disabled = [n for n in TOOL_DISABLE[profile] if tools.get_spec(n)]
    if disabled:
        lines.append(f"  tools.disabled = {disabled!r}")
    return lines


# ── Evolved profiles (genetic search / JSON registry) ─────────────────────────


@dataclass
class EvolvedProfileEntry:
    """Named profile stored under ``data/evolved_profiles.json``."""

    base_profile: ProfitProfile
    patches: dict[str, dict[str, Any]]
    note: str = ""
    genes: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_profile": self.base_profile,
            "patches": self.patches,
            "note": self.note,
            "genes": self.genes,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvolvedProfileEntry:
        return cls(
            base_profile=str(raw["base_profile"]).strip().lower(),  # type: ignore[arg-type]
            patches=dict(raw.get("patches") or {}),
            note=str(raw.get("note") or ""),
            genes={str(k): float(v) for k, v in (raw.get("genes") or {}).items()},
            metrics=dict(raw.get("metrics") or {}),
        )


def evolved_profiles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "evolved_profiles.json"


def load_evolved_profile_registry() -> dict[str, EvolvedProfileEntry]:
    path = evolved_profiles_path()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    profiles = raw.get("profiles") if isinstance(raw, dict) else raw
    if not isinstance(profiles, dict):
        return {}
    out: dict[str, EvolvedProfileEntry] = {}
    for name, body in profiles.items():
        if isinstance(body, dict):
            out[str(name).strip().lower()] = EvolvedProfileEntry.from_dict(body)
    return out


def save_evolved_profile(name: str, entry: EvolvedProfileEntry) -> Path:
    """Persist evolved profile to ``data/evolved_profiles.json``."""
    key = str(name).strip().lower()
    if not key or not re.match(r"^[a-z][a-z0-9_]{2,48}$", key):
        raise ValueError("profile name must be lowercase alphanumeric/underscore, 3–49 chars")
    if key in VALID_PROFILES:
        raise ValueError(f"cannot overwrite built-in profile {key!r}")
    reg = load_evolved_profile_registry()
    reg[key] = entry
    path = evolved_profiles_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "profiles": {k: v.to_dict() for k, v in reg.items()},
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def is_evolved_profile(name: str) -> bool:
    return str(name).strip().lower() in load_evolved_profile_registry()


def list_all_profit_profiles() -> list[str]:
    return sorted(VALID_PROFILES | set(load_evolved_profile_registry()))


def format_evolved_profile_python_block(name: str, entry: EvolvedProfileEntry) -> str:
    """Snippet suitable for pasting into ``profit_profiles.py`` documentation."""
    return (
        f"# Evolved profile {name!r} (loaded from data/evolved_profiles.json at runtime)\n"
        f"# base={entry.base_profile!r}  note={entry.note!r}\n"
        f"EVOLVED_{name.upper()}_PATCHES = {json.dumps(entry.patches, indent=4)}\n"
    )


__all__ = [
    "PROFIT_PROFILE_ENV",
    "LOOP_PROFILE_PATCHES",
    "MEMORY_PROFILE_PATCHES",
    "PROMPT_PROFILE_PATCHES",
    "RISK_PROFILE_PATCHES",
    "ProfitProfile",
    "VALID_PROFILES",
    "apply_loop_profile",
    "apply_memory_profile",
    "apply_prompt_profile",
    "apply_risk_profile",
    "apply_tool_profile",
    "EvolvedProfileEntry",
    "evolved_profiles_path",
    "format_evolved_profile_python_block",
    "is_evolved_profile",
    "list_all_profit_profiles",
    "load_evolved_profile_registry",
    "normalize_profit_profile",
    "profile_change_lines",
    "profile_note",
    "save_evolved_profile",
]
