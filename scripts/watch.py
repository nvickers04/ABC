#!/usr/bin/env python3
"""Live operator view — what is Grok doing RIGHT NOW?

Reads only local artifacts (cycle logs, trade events, operator control file),
so it needs no IBKR connection and no Postgres. Run it in a third terminal
beside the research host and trader::

    python scripts/watch.py            # refresh every 5s
    python scripts/watch.py -n 2       # refresh every 2s
    python scripts/watch.py --once     # print one snapshot and exit

Panels:
  - header: profile, mode, operator control state, trader liveness
  - 5x progress: baseline -> current NLV multiple vs target
  - book: open positions from the latest cycle snapshot
  - last cycle: outcome, Grok's done-summary (verdicts), next knock ETA
  - spend: LLM cost today vs cap
  - events: recent orders / stop hits / operator actions
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

_W = 78  # render width


def _hr(char: str = "─") -> str:
    return char * _W


def _age_str(ts_iso: str | None) -> str:
    if not ts_iso:
        return "?"
    try:
        t0 = datetime.fromisoformat(str(ts_iso))
        secs = (datetime.now(timezone.utc) - t0).total_seconds()
    except ValueError:
        return "?"
    if secs < 90:
        return f"{secs:.0f}s ago"
    if secs < 5400:
        return f"{secs / 60:.0f}m ago"
    return f"{secs / 3600:.1f}h ago"


def _load_entries() -> list[dict[str, Any]]:
    try:
        from core.profit_cycle_logger import find_latest_log_file, load_daily_entries

        entries = load_daily_entries()
        if entries:
            return entries
        latest = find_latest_log_file()
        if latest and latest.is_file():
            import json

            data = json.loads(latest.read_text(encoding="utf-8"))
            return list(data.get("entries") or [])
    except Exception:
        pass
    return []


def _last_positions(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int | None]:
    for row in reversed(entries):
        pos = row.get("positions") or []
        if pos:
            return pos, row.get("cycle_id")
    return [], None


def _next_knock_eta(last: dict[str, Any]) -> str:
    try:
        t0 = datetime.fromisoformat(str(last.get("ts")))
        cooldown = int(last.get("cooldown_seconds") or 0)
        eta = t0.timestamp() + cooldown - datetime.now(timezone.utc).timestamp()
        if eta <= 0:
            return "due now (or running)"
        if eta < 120:
            return f"in ~{eta:.0f}s"
        return f"in ~{eta / 60:.0f}m"
    except (ValueError, TypeError):
        return "?"


def render() -> str:
    lines: list[str] = []
    entries = _load_entries()
    last = entries[-1] if entries else {}

    # ── Header ──
    profile = str(last.get("profit_profile") or os.getenv("PROFIT_PROFILE", "balanced"))
    mode = str(last.get("trading_mode") or os.getenv("TRADING_MODE", "paper"))
    try:
        from core.operator_control import read_control

        ctrl = read_control()
        ctrl_s = ctrl.get("command", "run").upper()
        if ctrl_s != "RUN" and ctrl.get("reason"):
            ctrl_s += f" ({str(ctrl['reason'])[:30]})"
    except Exception:
        ctrl_s = "?"

    liveness = "no cycles logged"
    if last:
        liveness = f"cycle {last.get('cycle_id')} {_age_str(last.get('ts'))}"

    lines.append(_hr("═"))
    lines.append(f"  ABC+ WATCH   profile={profile}  mode={mode}  control={ctrl_s}")
    lines.append(f"  trader: {liveness}   session={last.get('session', '?')}   "
                 f"next knock: {_next_knock_eta(last) if last else '?'}")
    lines.append(_hr("═"))

    # ── 5x progress ──
    try:
        from core.run_progress import compute_run_progress, format_progress_line

        prog = compute_run_progress(entries)
        lines.append(f"  5x RUN     {format_progress_line(prog)}")
    except Exception as exc:
        lines.append(f"  5x RUN     unavailable ({exc})")

    # ── Spend ──
    pnl = (last.get("pnl") or {}) if last else {}
    llm = pnl.get("llm_cost_usd")
    cap = None
    try:
        cap = ((last.get("config") or {}).get("risk") or {}).get("max_daily_llm_cost")
    except Exception:
        pass
    if llm is not None:
        cap_s = f" / ${float(cap):.2f}" if cap else ""
        lines.append(f"  LLM SPEND  ${float(llm):.2f}{cap_s} today   "
                     f"realized P&L ${float(pnl.get('cumulative_realized_pnl_usd', 0)):+,.2f}")
    lines.append(_hr())

    # ── Book ──
    positions, pos_cycle = _last_positions(entries)
    if positions:
        lines.append(f"  BOOK (as of cycle {pos_cycle})")
        for p in positions[:12]:
            upnl = float(p.get("unrealized_pnl", 0) or 0)
            mv = float(p.get("market_value", 0) or 0)
            lines.append(
                f"    {str(p.get('symbol', '?')):6} {str(p.get('sec_type', '')):4} "
                f"x{p.get('quantity'):<9} mv ${mv:>11,.2f}   uPnL ${upnl:>+10,.2f}"
            )
    else:
        lines.append("  BOOK       flat (no positions in today's snapshots)")
    lines.append(_hr())

    # ── Last cycle verdicts ──
    if last:
        lines.append(f"  LAST CYCLE #{last.get('cycle_id')}  outcome={last.get('outcome')}  "
                     f"cooldown={last.get('cooldown_seconds')}s")
        summary = str(last.get("cycle_summary") or "").strip()
        if summary:
            # Wrap the done-summary (Grok's verdicts) to the panel width.
            words = summary.split()
            line = "    "
            for w in words:
                if len(line) + len(w) + 1 > _W - 2:
                    lines.append(line)
                    line = "    " + w
                else:
                    line = f"{line} {w}" if line.strip() else f"    {w}"
            if line.strip():
                lines.append(line)
        actions = last.get("cycle_actions") or []
        if actions:
            lines.append(f"    actions: {', '.join(str(a) for a in actions[-6:])}")
        lines.append(_hr())

    # ── Recent stop hits (from the cross-process event stream; the in-memory
    # reentry_required flag lives in the trader process and isn't visible here) ──
    try:
        from core.trade_events import read_recent_events

        stop_hits = [
            e for e in read_recent_events(limit=40)
            if e.get("type") == "stop_hit"
        ]
        if stop_hits:
            lines.append("  RECENT STOP HITS (Grok must re-reason before repersisting)")
            for e in stop_hits[-4:]:
                d = e.get("details") or {}
                pnl_e = d.get("pnl_pct")
                pnl_s = f" {pnl_e:+.1f}%" if isinstance(pnl_e, (int, float)) else ""
                lines.append(f"    {e.get('symbol')}{pnl_s}: {d.get('reason', 'stop_hit')}"[: _W - 1])
            lines.append(_hr())
    except Exception:
        pass

    # ── Trade events ──
    try:
        from core.trade_events import format_event_line, read_recent_events

        events = read_recent_events(limit=8)
        lines.append("  RECENT EVENTS")
        if events:
            for ev in events:
                lines.append(f"    {format_event_line(ev)}"[: _W - 1])
        else:
            lines.append("    (none yet — events appear when orders fill or stops hit)")
    except Exception:
        lines.append("  RECENT EVENTS unavailable")

    lines.append(_hr("═"))
    lines.append(f"  refreshed {datetime.now().strftime('%H:%M:%S')}   "
                 "pause: python scripts/panic.py --pause   flatten: --flatten [--now]")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live ABC+ operator view (local artifacts only)")
    parser.add_argument("-n", "--interval", type=float, default=5.0, help="Refresh seconds (default 5)")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    args = parser.parse_args(argv)

    try:
        from core.log_context import ensure_utf8_stdio

        ensure_utf8_stdio()
    except Exception:
        pass

    if args.once:
        print(render())
        return 0

    try:
        while True:
            frame = render()
            # Clear screen portably; fall back to a separator when not a TTY.
            if sys.stdout.isatty():
                os.system("cls" if os.name == "nt" else "clear")
            else:
                print("\n" + "#" * _W)
            print(frame)
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
