from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from src.prob_engine.contract_logic import ABOVE_STRIKE, BELOW_STRIKE
import src.prob_engine.volatility as vol_module


class _StubTicker:
    def __init__(self, options, chain_map):
        self.options = list(options)
        self._chain_map = dict(chain_map)

    def option_chain(self, expiry):
        return self._chain_map[expiry]


def _build_chain(calls_rows, puts_rows):
    return SimpleNamespace(
        calls=pd.DataFrame(calls_rows),
        puts=pd.DataFrame(puts_rows),
    )


def _patch_yfinance(monkeypatch, stub_ticker):
    monkeypatch.setattr(vol_module, "YFINANCE_AVAILABLE", True)
    monkeypatch.setattr(vol_module, "YFINANCE_IMPORT_ERROR", "")
    monkeypatch.setattr(
        vol_module,
        "yf",
        SimpleNamespace(Ticker=lambda _symbol: stub_ticker),
    )


def test_fetch_target_iv_uses_call_for_above_direction(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-20"],
        chain_map={
            "2026-02-20": _build_chain(
                calls_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.31},
                    {"strike": 110.0, "impliedVolatility": 0.50},
                ],
                puts_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.60},
                ],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("TSLA", 101.0, date(2026, 2, 20), ABOVE_STRIKE)

    assert result.error == ""
    assert result.option_side == "call"
    assert result.resolved_strike == pytest.approx(100.0)
    assert result.iv_percent == pytest.approx(31.0)


def test_fetch_target_iv_uses_put_for_below_direction(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-20"],
        chain_map={
            "2026-02-20": _build_chain(
                calls_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.15},
                ],
                puts_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.44},
                ],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("TSLA", 99.0, date(2026, 2, 20), BELOW_STRIKE)

    assert result.error == ""
    assert result.option_side == "put"
    assert result.iv_percent == pytest.approx(44.0)


def test_fetch_target_iv_expiry_uses_nearest_on_or_after(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-14", "2026-02-21", "2026-03-20"],
        chain_map={
            "2026-02-21": _build_chain(
                calls_rows=[{"strike": 100.0, "impliedVolatility": 0.22}],
                puts_rows=[{"strike": 100.0, "impliedVolatility": 0.28}],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("AAPL", 100.0, date(2026, 2, 15), ABOVE_STRIKE)

    assert result.error == ""
    assert result.resolved_expiry == "2026-02-21"
    assert "on/after" in result.source_note.lower()


def test_fetch_target_iv_falls_back_to_nearest_absolute_when_no_later_expiry(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-01", "2026-02-10"],
        chain_map={
            "2026-02-10": _build_chain(
                calls_rows=[{"strike": 100.0, "impliedVolatility": 0.26}],
                puts_rows=[{"strike": 100.0, "impliedVolatility": 0.33}],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("NVDA", 102.0, date(2026, 2, 20), ABOVE_STRIKE)

    assert result.error == ""
    assert result.resolved_expiry == "2026-02-10"
    assert "nearest available expiry" in result.source_note.lower()


def test_fetch_target_iv_selects_nearest_strike_with_valid_iv(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-20"],
        chain_map={
            "2026-02-20": _build_chain(
                calls_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.0},
                    {"strike": 105.0, "impliedVolatility": 0.35},
                    {"strike": 107.0, "impliedVolatility": float("nan")},
                ],
                puts_rows=[],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("MSFT", 106.0, date(2026, 2, 20), ABOVE_STRIKE)

    assert result.error == ""
    assert result.resolved_strike == pytest.approx(105.0)
    assert result.iv_percent == pytest.approx(35.0)


def test_fetch_target_iv_fallbacks_to_other_side_when_primary_side_invalid(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-20"],
        chain_map={
            "2026-02-20": _build_chain(
                calls_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.0},
                ],
                puts_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.42},
                ],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("META", 100.0, date(2026, 2, 20), ABOVE_STRIKE)

    assert result.error == ""
    assert result.option_side == "put"
    assert result.iv_percent == pytest.approx(42.0)
    assert "fallback" in result.source_note.lower()


def test_fetch_target_iv_returns_error_when_no_valid_iv_anywhere(monkeypatch) -> None:
    ticker = _StubTicker(
        options=["2026-02-20"],
        chain_map={
            "2026-02-20": _build_chain(
                calls_rows=[
                    {"strike": 100.0, "impliedVolatility": 0.0},
                ],
                puts_rows=[
                    {"strike": 100.0, "impliedVolatility": None},
                ],
            )
        },
    )
    _patch_yfinance(monkeypatch, ticker)

    result = vol_module.fetch_target_iv_percent("AMD", 100.0, date(2026, 2, 20), ABOVE_STRIKE)

    assert result.iv_percent is None
    assert result.error
    assert "no valid implied volatility" in result.error.lower()
