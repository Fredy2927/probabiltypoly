from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

import src.prob_engine.iv_fetcher as iv_fetcher
from src.prob_engine.iv_solver import IVResult


class _StubTicker:
    def __init__(self, options, chain_map, close=100.0):
        self.options = list(options)
        self._chain_map = dict(chain_map)
        self._close = float(close)

    def option_chain(self, expiry):
        return self._chain_map[expiry]

    def history(self, period="1d"):
        del period
        return pd.DataFrame({"Close": [self._close]})


def _build_chain(calls_rows, puts_rows):
    return SimpleNamespace(
        calls=pd.DataFrame(calls_rows),
        puts=pd.DataFrame(puts_rows),
    )


def _patch_yfinance(monkeypatch, ticker):
    monkeypatch.setattr(
        iv_fetcher,
        "yf",
        SimpleNamespace(Ticker=lambda _symbol: ticker),
    )


def _mk_iv(vol_decimal: float, converged: bool = True) -> IVResult:
    return IVResult(
        implied_volatility_decimal=float(vol_decimal),
        implied_volatility_pct=float(vol_decimal) * 100.0,
        option_price=1.0,
        converged=bool(converged),
        iterations=5,
        error="",
    )


def _clear_cache() -> None:
    clear = getattr(iv_fetcher.calculate_iv_from_chain, "clear", None)
    if callable(clear):
        clear()


def _entry(strike: float, option_type: str) -> iv_fetcher.OptionChainEntry:
    return iv_fetcher.OptionChainEntry(
        strike=float(strike),
        bid=1.0,
        ask=1.1,
        mid=1.05,
        last_price=1.05,
        volume=10,
        open_interest=100,
        option_type=option_type,
        expiry="2026-02-20",
        in_the_money=False,
        bid_ask_spread=0.1,
        bid_ask_spread_pct=9.5238095238,
    )


def test_find_closest_expiry_exact_match() -> None:
    expiry, days_diff = iv_fetcher.find_closest_expiry(
        ["2026-02-14", "2026-02-21"],
        date(2026, 2, 21),
    )

    assert expiry == "2026-02-21"
    assert days_diff == 0


def test_find_closest_expiry_prefers_after_when_tied() -> None:
    expiry, days_diff = iv_fetcher.find_closest_expiry(
        ["2026-02-08", "2026-02-12"],
        date(2026, 2, 10),
    )

    assert expiry == "2026-02-12"
    assert days_diff == 2


def test_find_atm_options_selects_nearest_strike() -> None:
    calls = [_entry(95.0, "call"), _entry(100.0, "call"), _entry(105.0, "call")]
    puts = [_entry(100.0, "put"), _entry(110.0, "put")]

    result = iv_fetcher.find_atm_options(calls, puts, spot_price=102.0)

    assert result.atm_strike == pytest.approx(100.0)
    assert result.call is not None
    assert result.put is not None
    assert result.call.strike == pytest.approx(100.0)
    assert result.put.strike == pytest.approx(100.0)


def test_calculate_iv_from_chain_uses_solver_and_averages_call_put(monkeypatch) -> None:
    _clear_cache()

    expiry = "2026-04-17"
    ticker = _StubTicker(
        options=[expiry],
        chain_map={
            expiry: _build_chain(
                calls_rows=[
                    {
                        "strike": 100.0,
                        "bid": 2.0,
                        "ask": 2.4,
                        "lastPrice": 2.2,
                        "volume": 100,
                        "openInterest": 1000,
                        "inTheMoney": True,
                        "impliedVolatility": "9999.0",
                    }
                ],
                puts_rows=[
                    {
                        "strike": 100.0,
                        "bid": 1.8,
                        "ask": 2.2,
                        "lastPrice": 2.0,
                        "volume": 150,
                        "openInterest": 1200,
                        "inTheMoney": False,
                        "impliedVolatility": "-1234.0",
                    }
                ],
            )
        },
        close=100.0,
    )
    _patch_yfinance(monkeypatch, ticker)

    solver_calls = []

    def _solver_stub(bid, ask, S, K, T, r, option_type):
        solver_calls.append(
            {
                "bid": bid,
                "ask": ask,
                "S": S,
                "K": K,
                "T": T,
                "r": r,
                "option_type": option_type,
            }
        )
        vol = 0.20 if option_type == "call" else 0.30
        iv_mid = _mk_iv(vol)
        return {"iv_bid": iv_mid, "iv_ask": iv_mid, "iv_mid": iv_mid}

    monkeypatch.setattr(iv_fetcher, "calculate_iv_from_bid_ask", _solver_stub)

    result = iv_fetcher.calculate_iv_from_chain(
        ticker="AAPL",
        target_expiry=date(2026, 4, 17),
        risk_free_rate=0.04,
        spot_price=100.0,
    )

    assert result.converged is True
    assert result.call_iv is not None
    assert result.put_iv is not None
    assert result.call_iv.implied_volatility_pct == pytest.approx(20.0)
    assert result.put_iv.implied_volatility_pct == pytest.approx(30.0)
    assert result.iv_percent == pytest.approx(25.0)
    assert any(call["option_type"] == "call" for call in solver_calls)
    assert any(call["option_type"] == "put" for call in solver_calls)
    assert any(call["bid"] == pytest.approx(2.0) and call["ask"] == pytest.approx(2.4) for call in solver_calls)
    assert any(call["bid"] == pytest.approx(1.8) and call["ask"] == pytest.approx(2.2) for call in solver_calls)


def test_calculate_iv_from_chain_warns_for_wide_spreads(monkeypatch) -> None:
    _clear_cache()

    expiry = "2026-03-20"
    ticker = _StubTicker(
        options=[expiry],
        chain_map={
            expiry: _build_chain(
                calls_rows=[
                    {
                        "strike": 100.0,
                        "bid": 1.0,
                        "ask": 2.0,
                        "lastPrice": 1.5,
                        "volume": 10,
                        "openInterest": 100,
                        "inTheMoney": True,
                    }
                ],
                puts_rows=[
                    {
                        "strike": 100.0,
                        "bid": 1.0,
                        "ask": 2.0,
                        "lastPrice": 1.5,
                        "volume": 10,
                        "openInterest": 100,
                        "inTheMoney": False,
                    }
                ],
            )
        },
        close=100.0,
    )
    _patch_yfinance(monkeypatch, ticker)

    monkeypatch.setattr(
        iv_fetcher,
        "calculate_iv_from_bid_ask",
        lambda **kwargs: {"iv_bid": _mk_iv(0.2), "iv_ask": _mk_iv(0.2), "iv_mid": _mk_iv(0.2)},
    )

    result = iv_fetcher.calculate_iv_from_chain(
        ticker="MSFT",
        target_expiry=date(2026, 3, 20),
        risk_free_rate=0.04,
        spot_price=100.0,
    )

    assert any("Call spread is wide" in warning for warning in result.warnings)
    assert any("Put spread is wide" in warning for warning in result.warnings)


def test_calculate_iv_from_chain_warns_for_expiry_mismatch(monkeypatch) -> None:
    _clear_cache()

    expiry = "2026-07-17"
    ticker = _StubTicker(
        options=[expiry],
        chain_map={
            expiry: _build_chain(
                calls_rows=[
                    {
                        "strike": 100.0,
                        "bid": 2.0,
                        "ask": 2.2,
                        "lastPrice": 2.1,
                        "volume": 100,
                        "openInterest": 200,
                        "inTheMoney": True,
                    }
                ],
                puts_rows=[
                    {
                        "strike": 100.0,
                        "bid": 2.0,
                        "ask": 2.2,
                        "lastPrice": 2.1,
                        "volume": 100,
                        "openInterest": 200,
                        "inTheMoney": False,
                    }
                ],
            )
        },
        close=100.0,
    )
    _patch_yfinance(monkeypatch, ticker)

    monkeypatch.setattr(
        iv_fetcher,
        "calculate_iv_from_bid_ask",
        lambda **kwargs: {"iv_bid": _mk_iv(0.2), "iv_ask": _mk_iv(0.2), "iv_mid": _mk_iv(0.2)},
    )

    result = iv_fetcher.calculate_iv_from_chain(
        ticker="NVDA",
        target_expiry=date(2026, 6, 1),
        risk_free_rate=0.04,
        spot_price=100.0,
    )

    assert any("Closest available expiry is" in warning for warning in result.warnings)


def test_calculate_iv_from_chain_handles_no_options(monkeypatch) -> None:
    _clear_cache()

    ticker = _StubTicker(
        options=[],
        chain_map={},
        close=100.0,
    )
    _patch_yfinance(monkeypatch, ticker)

    result = iv_fetcher.calculate_iv_from_chain(
        ticker="QQQ",
        target_expiry=date(2026, 2, 20),
        risk_free_rate=0.04,
        spot_price=100.0,
    )

    assert result.converged is False
    assert any("No options expiries available" in warning for warning in result.warnings)


def test_calculate_iv_from_chain_handles_zero_bid_ask(monkeypatch) -> None:
    _clear_cache()

    expiry = "2026-02-20"
    ticker = _StubTicker(
        options=[expiry],
        chain_map={
            expiry: _build_chain(
                calls_rows=[
                    {
                        "strike": 100.0,
                        "bid": 0.0,
                        "ask": 1.0,
                        "lastPrice": 0.5,
                        "volume": 10,
                        "openInterest": 20,
                        "inTheMoney": True,
                    }
                ],
                puts_rows=[
                    {
                        "strike": 100.0,
                        "bid": 0.0,
                        "ask": 1.0,
                        "lastPrice": 0.5,
                        "volume": 10,
                        "openInterest": 20,
                        "inTheMoney": False,
                    }
                ],
            )
        },
        close=100.0,
    )
    _patch_yfinance(monkeypatch, ticker)

    result = iv_fetcher.calculate_iv_from_chain(
        ticker="SPY",
        target_expiry=date(2026, 2, 20),
        risk_free_rate=0.04,
        spot_price=100.0,
    )

    assert result.converged is False
    assert any("Could not find liquid options" in warning for warning in result.warnings)
