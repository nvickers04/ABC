"""TRADER_IN_PROCESS_SCORER env parsing.

``core.config`` binds module constants from the ``RiskExecutionConfig``
singleton, which is ``lru_cache``d — so tests must reload BOTH the risk
config (clears the cache) and ``core.config`` (rebinds constants) after
changing the env var.
"""

import importlib

import pytest

from core.risk_execution_config import reload_risk_execution_config


@pytest.fixture()
def _reload_config(monkeypatch):
    import core.config as cc

    yield cc
    monkeypatch.delenv("TRADER_IN_PROCESS_SCORER", raising=False)
    reload_risk_execution_config()
    importlib.reload(cc)


def test_trader_ips_never_aliases(_reload_config, monkeypatch):
    monkeypatch.setenv("TRADER_IN_PROCESS_SCORER", "remote_only")
    reload_risk_execution_config()
    importlib.reload(_reload_config)
    assert _reload_config.TRADER_IN_PROCESS_SCORER_NEVER is True


def test_trader_ips_auto_default(_reload_config, monkeypatch):
    # load_dotenv() on reload repopulates from .env if the var is unset; pin auto so
    # operator .env (e.g. never) does not override this assertion.
    monkeypatch.setenv("TRADER_IN_PROCESS_SCORER", "auto")
    reload_risk_execution_config()
    importlib.reload(_reload_config)
    assert _reload_config.TRADER_IN_PROCESS_SCORER_NEVER is False
