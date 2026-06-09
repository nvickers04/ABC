"""Shared pytest fixtures for the ABC test suite (PR27).

This conftest hoists the ``_isolated_db`` autouse fixture that was
previously copy-pasted at the top of every test file. The fixture
swaps ``memory._DB_PATH`` to a tmp path, calls ``memory.reset_state``
to clear all module-level state (pending dicts, calibration version,
cached connection), then ``init_db()`` for a fresh schema.

Tests that need a different setup can override ``_isolated_db``
locally — pytest's nearest-fixture rule means a same-named fixture in
a test module wins over this one.
"""

from __future__ import annotations

import pytest

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # load .env for DATABASE_URL etc in test runs (dev convenience)
except Exception:
    pass  # dotenv optional; tests may still fail if no PG vars at all


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    """Redirect memory module to a fresh temp DB for every test.
    Gracefully skips (xfail) DB-dependent tests if Postgres is unreachable
    (common in dev without Tailscale / infra/postgres up). This eliminates
    hard errors and lets `pytest` report clean passes + skips.
    """
    import memory
    import pytest
    from psycopg import OperationalError as PgOperationalError
    db_path = tmp_path / "test.db"
    memory.reset_state(db_path=db_path)
    try:
        memory.init_db()
    except (RuntimeError, PgOperationalError, Exception) as e:
        if "PostgreSQL" in str(e) or "connection" in str(e).lower() or "permission" in str(e).lower():
            pytest.skip(f"Postgres unavailable (dev env): {e}")
        raise
    yield
    try:
        memory.reset_state()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _isolated_profit_profile():
    """Reset active-profile state between tests.

    Two pollution vectors caused order-dependent failures across the suite:
    - ``core.profit_config_state._active_profile_label`` (ContextVar) is set
      by profile/simulation tests and never cleared, and
    - production code (e.g. ``execute_profile_rollback``) mutates
      ``os.environ["PROFIT_PROFILE"]`` directly, escaping monkeypatch.

    Start every test with a clean label and restore the env var afterwards.
    """
    import os

    from core.profit_config_state import set_active_profile_label

    def _reset() -> None:
        set_active_profile_label(None)
        # A/B test activation flips ContextVars that suppress e.g. the
        # profile rollback guard — clear them too (same pollution class).
        try:
            from core import profile_ab_test as _ab

            _ab._ab_active.set(False)
            _ab._ab_log_meta.set(None)
        except Exception:
            pass

    # Pop (not preserve) at start: production code mutates os.environ directly
    # (activate_ab_profile, execute_profile_rollback, parametrized snapshot
    # tests), so "restore previous" would just perpetuate the leak. Every test
    # starts from the balanced default unless it sets the profile itself.
    os.environ.pop("PROFIT_PROFILE", None)
    _reset()
    yield
    _reset()
    os.environ.pop("PROFIT_PROFILE", None)


@pytest.fixture
def db():
    """Return the test DB connection."""
    from memory import get_db
    return get_db()
