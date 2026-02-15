from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from math import isfinite
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import streamlit as st
except Exception:  # pragma: no cover - optional import behavior
    st = None

try:
    import yfinance as yf
except Exception:  # pragma: no cover - optional import behavior
    yf = None

from .iv_solver import IVResult, calculate_iv_from_bid_ask


@dataclass(frozen=True)
class OptionChainEntry:
    strike: float
    bid: float
    ask: float
    mid: float
    last_price: float
    volume: int
    open_interest: int
    option_type: str
    expiry: str
    in_the_money: bool
    bid_ask_spread: float
    bid_ask_spread_pct: float


@dataclass(frozen=True)
class ATMOptions:
    spot_price: float
    atm_strike: float
    call: Optional[OptionChainEntry]
    put: Optional[OptionChainEntry]
    expiry_used: str
    expiry_requested: str
    days_to_expiry: int


@dataclass(frozen=True)
class IVFetchResult:
    iv_decimal: float
    iv_percent: float
    call_iv: Optional[IVResult]
    put_iv: Optional[IVResult]
    call_option: Optional[OptionChainEntry]
    put_option: Optional[OptionChainEntry]
    atm_strike: float
    spot_price: float
    expiry_used: str
    source: str
    timestamp: str
    converged: bool
    warnings: List[str] = field(default_factory=list)
    nearby_strikes: List[Dict] = field(default_factory=list)


def _no_cache(func):
    return func


def _cache_data_ttl_300(func):
    if st is None:
        return _no_cache(func)
    return st.cache_data(ttl=300, show_spinner=False)(func)


def _to_float(value: object) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(parsed):
        return None
    return parsed


def _to_int(value: object) -> int:
    try:
        if value is None:
            return 0
        if isinstance(value, float) and np.isnan(value):
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def _parse_expiry(value: str) -> Optional[date]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _default_result(
    *,
    spot_price: float,
    expiry_used: str,
    warnings: Optional[List[str]] = None,
    call_option: Optional[OptionChainEntry] = None,
    put_option: Optional[OptionChainEntry] = None,
    call_iv: Optional[IVResult] = None,
    put_iv: Optional[IVResult] = None,
    atm_strike: float = 0.0,
    nearby_strikes: Optional[List[Dict]] = None,
) -> IVFetchResult:
    return IVFetchResult(
        iv_decimal=0.0,
        iv_percent=0.0,
        call_iv=call_iv,
        put_iv=put_iv,
        call_option=call_option,
        put_option=put_option,
        atm_strike=float(atm_strike),
        spot_price=float(spot_price),
        expiry_used=str(expiry_used or ""),
        source="Yahoo Finance bid/ask + local Black-Scholes IV solver",
        timestamp=datetime.now(timezone.utc).isoformat(),
        converged=False,
        warnings=list(warnings or []),
        nearby_strikes=list(nearby_strikes or []),
    )


def get_available_expiries(ticker: str) -> List[str]:
    if yf is None:
        return []

    normalized = str(ticker or "").strip().upper()
    if not normalized:
        return []

    try:
        stock = yf.Ticker(normalized)
        options = list(stock.options or [])
    except Exception:
        return []

    expiries: List[str] = []
    for expiry in options:
        text = str(expiry or "").strip()
        if not text:
            continue
        if _parse_expiry(text) is None:
            continue
        expiries.append(text)
    return sorted(set(expiries))


def find_closest_expiry(
    available_expiries: List[str],
    target_expiry: date,
) -> Tuple[str, int]:
    if not available_expiries:
        raise ValueError("No available expiries.")

    if not isinstance(target_expiry, date):
        raise ValueError("target_expiry must be a date.")

    parsed: List[Tuple[str, date, int]] = []
    for expiry_text in available_expiries:
        parsed_date = _parse_expiry(expiry_text)
        if parsed_date is None:
            continue
        day_delta = (parsed_date - target_expiry).days
        parsed.append((str(expiry_text), parsed_date, day_delta))

    if not parsed:
        raise ValueError("No valid expiry dates available.")

    for expiry_text, _, day_delta in parsed:
        if day_delta == 0:
            return expiry_text, 0

    selected_text, _, selected_delta = min(
        parsed,
        key=lambda item: (
            abs(item[2]),
            0 if item[2] >= 0 else 1,
            item[2] if item[2] >= 0 else -item[2],
        ),
    )
    return selected_text, abs(int(selected_delta))


def fetch_option_chain(
    ticker: str,
    expiry: str,
) -> Tuple[List[OptionChainEntry], List[OptionChainEntry]]:
    if yf is None:
        return [], []

    normalized = str(ticker or "").strip().upper()
    if not normalized:
        return [], []

    try:
        stock = yf.Ticker(normalized)
        chain = stock.option_chain(expiry)
    except Exception:
        return [], []

    calls_df = getattr(chain, "calls", None)
    puts_df = getattr(chain, "puts", None)

    def _build_entries(df: object, option_type: str) -> List[OptionChainEntry]:
        if df is None:
            return []

        records: List[OptionChainEntry] = []
        try:
            iter_rows = df.iterrows()
        except Exception:
            return []

        for _, row in iter_rows:
            strike = _to_float(row.get("strike"))
            bid = _to_float(row.get("bid"))
            ask = _to_float(row.get("ask"))
            last_price = _to_float(row.get("lastPrice"))

            if strike is None or bid is None or ask is None:
                continue
            if bid <= 0.0 or ask <= 0.0 or bid >= ask:
                continue

            mid = (bid + ask) / 2.0
            spread = ask - bid
            spread_pct = (spread / mid * 100.0) if mid > 0.0 else 0.0

            records.append(
                OptionChainEntry(
                    strike=float(strike),
                    bid=float(bid),
                    ask=float(ask),
                    mid=float(mid),
                    last_price=float(last_price) if last_price is not None else float(mid),
                    volume=_to_int(row.get("volume")),
                    open_interest=_to_int(row.get("openInterest")),
                    option_type=option_type,
                    expiry=str(expiry),
                    in_the_money=bool(row.get("inTheMoney", False)),
                    bid_ask_spread=float(spread),
                    bid_ask_spread_pct=float(spread_pct),
                )
            )

        records.sort(key=lambda entry: entry.strike)
        return records

    return _build_entries(calls_df, "call"), _build_entries(puts_df, "put")


def find_atm_options(
    calls: List[OptionChainEntry],
    puts: List[OptionChainEntry],
    spot_price: float,
) -> ATMOptions:
    if spot_price <= 0.0:
        raise ValueError("spot_price must be positive.")

    unique_strikes = sorted({entry.strike for entry in calls + puts})
    if not unique_strikes:
        raise ValueError("No valid strikes available.")

    atm_strike = min(unique_strikes, key=lambda strike: abs(float(strike) - float(spot_price)))

    calls_by_strike = {entry.strike: entry for entry in calls}
    puts_by_strike = {entry.strike: entry for entry in puts}

    call = calls_by_strike.get(atm_strike)
    put = puts_by_strike.get(atm_strike)

    expiry_used = ""
    if call is not None:
        expiry_used = call.expiry
    elif put is not None:
        expiry_used = put.expiry

    parsed_expiry = _parse_expiry(expiry_used)
    days_to_expiry = 0
    if parsed_expiry is not None:
        days_to_expiry = max((parsed_expiry - date.today()).days, 0)

    return ATMOptions(
        spot_price=float(spot_price),
        atm_strike=float(atm_strike),
        call=call,
        put=put,
        expiry_used=expiry_used,
        expiry_requested=expiry_used,
        days_to_expiry=days_to_expiry,
    )


def _calculate_single_side_iv(
    option: Optional[OptionChainEntry],
    *,
    spot: float,
    strike: float,
    t_years: float,
    risk_free_rate: float,
    option_type: str,
) -> Optional[IVResult]:
    if option is None or option.bid <= 0.0 or option.ask <= 0.0 or option.bid >= option.ask:
        return None

    solved = calculate_iv_from_bid_ask(
        bid=float(option.bid),
        ask=float(option.ask),
        S=float(spot),
        K=float(strike),
        T=float(t_years),
        r=float(risk_free_rate),
        option_type=option_type,
    )
    iv_mid = solved.get("iv_mid")
    return iv_mid if isinstance(iv_mid, IVResult) else None


def _build_nearby_strike_smile(
    *,
    calls: List[OptionChainEntry],
    puts: List[OptionChainEntry],
    atm_strike: float,
    spot: float,
    t_years: float,
    risk_free_rate: float,
) -> List[Dict]:
    nearby: List[Dict] = []

    sorted_strikes = sorted({entry.strike for entry in calls + puts})
    if not sorted_strikes:
        return nearby

    try:
        atm_idx = sorted_strikes.index(atm_strike)
    except ValueError:
        return nearby

    calls_by_strike = {entry.strike: entry for entry in calls}
    puts_by_strike = {entry.strike: entry for entry in puts}

    for offset in (-2, -1, 0, 1, 2):
        idx = atm_idx + offset
        if idx < 0 or idx >= len(sorted_strikes):
            continue

        strike = sorted_strikes[idx]
        call_iv = _calculate_single_side_iv(
            calls_by_strike.get(strike),
            spot=spot,
            strike=strike,
            t_years=t_years,
            risk_free_rate=risk_free_rate,
            option_type="call",
        )
        put_iv = _calculate_single_side_iv(
            puts_by_strike.get(strike),
            spot=spot,
            strike=strike,
            t_years=t_years,
            risk_free_rate=risk_free_rate,
            option_type="put",
        )

        nearby.append(
            {
                "strike": float(strike),
                "call_iv_pct": (
                    float(call_iv.implied_volatility_pct)
                    if call_iv is not None and call_iv.converged
                    else None
                ),
                "put_iv_pct": (
                    float(put_iv.implied_volatility_pct)
                    if put_iv is not None and put_iv.converged
                    else None
                ),
                "distance_from_atm_pct": ((float(strike) - float(spot)) / float(spot) * 100.0) if spot > 0.0 else 0.0,
            }
        )

    return nearby


@_cache_data_ttl_300
def calculate_iv_from_chain(
    ticker: str,
    target_expiry: date,
    risk_free_rate: float,
    spot_price: Optional[float] = None,
) -> IVFetchResult:
    normalized_ticker = str(ticker or "").strip().upper()
    if not normalized_ticker:
        return _default_result(
            spot_price=0.0,
            expiry_used="",
            warnings=["Ticker is required."],
        )

    if not isinstance(target_expiry, date):
        return _default_result(
            spot_price=0.0,
            expiry_used="",
            warnings=["Target expiry is invalid."],
        )

    spot = _to_float(spot_price)
    if spot is None:
        if yf is None:
            return _default_result(
                spot_price=0.0,
                expiry_used="",
                warnings=["yfinance is unavailable."],
            )
        try:
            stock = yf.Ticker(normalized_ticker)
            history = stock.history(period="1d")
            if history is None or history.empty:
                return _default_result(
                    spot_price=0.0,
                    expiry_used="",
                    warnings=[f"No spot price available for {normalized_ticker}."],
                )
            close_series = history.get("Close")
            if close_series is None or close_series.dropna().empty:
                return _default_result(
                    spot_price=0.0,
                    expiry_used="",
                    warnings=[f"No close price available for {normalized_ticker}."],
                )
            spot = float(close_series.dropna().iloc[-1])
        except Exception as exc:
            return _default_result(
                spot_price=0.0,
                expiry_used="",
                warnings=[f"Failed to fetch spot price: {exc}"],
            )

    if spot is None or spot <= 0.0:
        return _default_result(
            spot_price=float(spot or 0.0),
            expiry_used="",
            warnings=["Spot price must be positive."],
        )

    expiries = get_available_expiries(normalized_ticker)
    if not expiries:
        return _default_result(
            spot_price=float(spot),
            expiry_used="",
            warnings=[f"No options expiries available for {normalized_ticker}."],
        )

    try:
        best_expiry, days_diff = find_closest_expiry(expiries, target_expiry)
    except ValueError as exc:
        return _default_result(
            spot_price=float(spot),
            expiry_used="",
            warnings=[str(exc)],
        )

    calls, puts = fetch_option_chain(normalized_ticker, best_expiry)
    if not calls and not puts:
        return _default_result(
            spot_price=float(spot),
            expiry_used=best_expiry,
            warnings=["Could not find liquid options with valid bid/ask."],
        )

    try:
        atm = find_atm_options(calls, puts, float(spot))
    except ValueError as exc:
        return _default_result(
            spot_price=float(spot),
            expiry_used=best_expiry,
            warnings=[str(exc)],
        )

    expiry_used_date = _parse_expiry(best_expiry)
    if expiry_used_date is None:
        return _default_result(
            spot_price=float(spot),
            expiry_used=best_expiry,
            warnings=["Resolved expiry is invalid."],
            call_option=atm.call,
            put_option=atm.put,
            atm_strike=float(atm.atm_strike),
        )

    days_to_expiry = max((expiry_used_date - date.today()).days, 1)
    t_years = max(days_to_expiry / 365.25, 1.0 / 365.25)

    warnings: List[str] = []
    call_iv = _calculate_single_side_iv(
        atm.call,
        spot=float(spot),
        strike=float(atm.atm_strike),
        t_years=t_years,
        risk_free_rate=float(risk_free_rate),
        option_type="call",
    )
    put_iv = _calculate_single_side_iv(
        atm.put,
        spot=float(spot),
        strike=float(atm.atm_strike),
        t_years=t_years,
        risk_free_rate=float(risk_free_rate),
        option_type="put",
    )

    call_converged = bool(call_iv is not None and call_iv.converged)
    put_converged = bool(put_iv is not None and put_iv.converged)

    if call_converged and put_converged:
        assert call_iv is not None
        assert put_iv is not None
        if abs(call_iv.implied_volatility_pct - put_iv.implied_volatility_pct) > 5.0:
            warnings.append(
                f"Call IV ({call_iv.implied_volatility_pct:.1f}%) and Put IV ({put_iv.implied_volatility_pct:.1f}%) diverge by more than 5%. Data may be stale or illiquid."
            )
        final_iv_decimal = (call_iv.implied_volatility_decimal + put_iv.implied_volatility_decimal) / 2.0
        converged = True
    elif call_converged:
        assert call_iv is not None
        final_iv_decimal = float(call_iv.implied_volatility_decimal)
        converged = True
        warnings.append("Only call IV available.")
    elif put_converged:
        assert put_iv is not None
        final_iv_decimal = float(put_iv.implied_volatility_decimal)
        converged = True
        warnings.append("Only put IV available.")
    else:
        final_iv_decimal = 0.0
        converged = False
        warnings.append("Could not solve IV from any option.")

    if atm.call is not None and atm.call.bid_ask_spread_pct > 20.0:
        warnings.append(
            f"Call spread is wide ({atm.call.bid_ask_spread_pct:.1f}%). IV may be imprecise."
        )
    if atm.put is not None and atm.put.bid_ask_spread_pct > 20.0:
        warnings.append(
            f"Put spread is wide ({atm.put.bid_ask_spread_pct:.1f}%). IV may be imprecise."
        )
    if days_diff > 7:
        warnings.append(
            f"Closest available expiry is {days_diff} days from target. IV may not accurately represent target horizon."
        )

    nearby_strikes = _build_nearby_strike_smile(
        calls=calls,
        puts=puts,
        atm_strike=float(atm.atm_strike),
        spot=float(spot),
        t_years=t_years,
        risk_free_rate=float(risk_free_rate),
    )

    return IVFetchResult(
        iv_decimal=float(final_iv_decimal),
        iv_percent=float(final_iv_decimal) * 100.0,
        call_iv=call_iv,
        put_iv=put_iv,
        call_option=atm.call,
        put_option=atm.put,
        atm_strike=float(atm.atm_strike),
        spot_price=float(spot),
        expiry_used=best_expiry,
        source="Yahoo Finance bid/ask + local Black-Scholes IV solver",
        timestamp=datetime.now(timezone.utc).isoformat(),
        converged=bool(converged),
        warnings=warnings,
        nearby_strikes=nearby_strikes,
    )
