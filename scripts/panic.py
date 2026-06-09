#!/usr/bin/env python3
"""Operator kill switch — control the autonomous trader WITHOUT the LLM.

The trader polls ``data/operator_control.json`` at the start of every cycle
and every ReAct turn. This script writes it. The human always outranks Grok.

Usage::

    python scripts/panic.py --status              # what is the bot doing?
    python scripts/panic.py --pause  [-r "lunch"] # stop trading, keep positions+stops
    python scripts/panic.py --resume              # hand control back to Grok
    python scripts/panic.py --flatten             # close EVERYTHING on next poll, then pause
    python scripts/panic.py --flatten --now       # close EVERYTHING immediately via IBKR
    python scripts/panic.py --kill                # flatten + halt for the day

``--pause`` is safe to use liberally: hard stops and trailing stops live on
IBKR's servers (GTC), so existing positions stay protected while paused.

``--now`` connects to TWS/Gateway directly from this process — works even if
the trader is dead. Requires TWS up; uses IBKR_CLIENT_ID+offset to avoid
colliding with a live trader session.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _emit_operator_event(command: str, reason: str) -> None:
    try:
        from core.trade_events import emit_trade_event

        emit_trade_event("operator", details={"command": command, "reason": reason})
    except Exception:
        pass


def _trader_liveness() -> str:
    """One-line trader status from the newest cycle log entry."""
    try:
        from core.profit_cycle_logger import load_daily_entries

        entries = load_daily_entries()
        if not entries:
            return "trader: no cycles logged today"
        last = entries[-1]
        ts = str(last.get("ts", ""))[:19].replace("T", " ")
        age = ""
        try:
            t0 = datetime.fromisoformat(str(last.get("ts")))
            mins = (datetime.now(timezone.utc) - t0).total_seconds() / 60
            age = f" ({mins:.0f} min ago)"
        except ValueError:
            pass
        return (
            f"trader: cycle {last.get('cycle_id')} outcome={last.get('outcome')} "
            f"at {ts} UTC{age}"
        )
    except Exception as exc:
        return f"trader: status unavailable ({exc})"


def _print_status() -> int:
    from core.operator_control import control_path, read_control

    ctrl = read_control()
    print("Operator control")
    print(f"  command:   {ctrl.get('command', 'run').upper()}")
    if ctrl.get("reason"):
        print(f"  reason:    {ctrl['reason']}")
    if ctrl.get("ts"):
        print(f"  since:     {ctrl['ts']}")
    print(f"  file:      {control_path()}")
    print(f"  {_trader_liveness()}")

    # Positions from the last cycle snapshot (no broker needed).
    try:
        from core.profit_cycle_logger import load_daily_entries

        entries = load_daily_entries()
        for row in reversed(entries):
            pos = row.get("positions") or []
            if pos:
                print(f"  positions (as of cycle {row.get('cycle_id')}):")
                for p in pos:
                    print(
                        f"    {p.get('symbol'):6} x{p.get('quantity'):<8} "
                        f"uPnL ${p.get('unrealized_pnl', 0):+,.2f}"
                    )
                break
        else:
            print("  positions: none recorded in today's cycles")
    except Exception:
        pass
    return 0


async def _direct_flatten() -> int:
    """Connect to IBKR from this process and flatten everything now."""
    import os

    from data.broker_gateway import create_gateway

    # Offset client id so we never collide with a live trader session.
    base_id = int(os.getenv("IBKR_CLIENT_ID", "1") or 1)
    os.environ["IBKR_CLIENT_ID"] = str(base_id + 50)

    print("Connecting to IBKR for direct flatten ...")
    gateway = await create_gateway({})
    try:
        for attempt in range(3):
            result = await gateway.flatten_all()
            errors = result.get("errors", [])
            closed = result.get("positions_closed", 0)
            total = result.get("positions_total", 0)
            print(f"Flatten attempt {attempt + 1}: {closed}/{total} closed, {len(errors)} errors")
            if not errors or closed >= total:
                return 0
        print("WARNING: flatten incomplete after 3 attempts — check TWS manually!")
        return 1
    finally:
        try:
            disconnect = getattr(gateway, "disconnect", None)
            if disconnect is not None:
                res = disconnect()
                if hasattr(res, "__await__"):
                    await res
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Operator kill switch for the ABC+ trader (no LLM involved)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="Show control state and trader liveness")
    group.add_argument("--pause", action="store_true", help="Pause trading (positions + stops stay live)")
    group.add_argument("--resume", action="store_true", help="Return control to Grok")
    group.add_argument("--flatten", action="store_true", help="Close all positions, then pause")
    group.add_argument("--kill", action="store_true", help="Close all positions and halt for the day")
    parser.add_argument("-r", "--reason", default="", help="Reason recorded with the command")
    parser.add_argument(
        "--now",
        action="store_true",
        help="With --flatten: also connect to IBKR directly and flatten immediately",
    )
    args = parser.parse_args(argv)

    try:
        from core.log_context import ensure_utf8_stdio

        ensure_utf8_stdio()
    except Exception:
        pass

    if args.status:
        return _print_status()

    from core.operator_control import write_control

    if args.pause:
        path = write_control("pause", reason=args.reason or "operator pause")
        _emit_operator_event("pause", args.reason)
        print(f"PAUSED — trader will skip cycles within ~1 poll. Control: {path}")
        print("Existing positions keep their GTC stops. Resume: python scripts/panic.py --resume")
        return 0

    if args.resume:
        path = write_control("run", reason=args.reason or "operator resume")
        _emit_operator_event("resume", args.reason)
        print(f"RESUMED — Grok has control again. Control: {path}")
        return 0

    if args.kill:
        path = write_control("kill", reason=args.reason or "operator kill")
        _emit_operator_event("kill", args.reason)
        print(f"KILL requested — trader will flatten and halt on next poll. Control: {path}")
        return 0

    if args.flatten:
        path = write_control("flatten", reason=args.reason or "operator flatten")
        _emit_operator_event("flatten", args.reason)
        print(f"FLATTEN requested — trader will close everything on next poll. Control: {path}")
        if args.now:
            import asyncio

            try:
                return asyncio.run(_direct_flatten())
            except Exception as exc:
                print(f"Direct flatten failed: {exc}")
                print("The flatten request is still queued for the trader's next poll.")
                return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
