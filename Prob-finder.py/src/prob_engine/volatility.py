from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Any, List, Optional, Sequence, Tuple

import pandas as pd

from .contract_logic import ABOVE_STRIKE, BELOW_STRIKE, normalize_contract_direction

try:
    import yfinance as yf

    YFINANCE_AVAILABLE = True
    YFINANCE_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - import-path specific
    yf = None
    YFINANCE_AVAILABLE = False
    YFINANCE_IMPORT_ERROR = str(exc)


@dataclass(frozen=True)
class OptionIVResult:
    iv_percent: Optional[float]
    symbol: str
    requested_expiry: str
    resolved_expiry: Optional[str]
    requested_strike: float
    resolved_strike: Optional[float]
    option_side: Optional[str]
    source_note: str
    error: str


def _to_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(parsed):
        return None
    return parsed


def _parse_expiry_dates(expiries: Sequence[str]) -> List[Tuple[date, str]]:
    parsed: List[Tuple[date, str]] = []
    for raw in expiries:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            parsed_date = date.fromisoformat(text)
        except ValueError:
            continue
        parsed.append((parsed_date, text))
    parsed.sort(key=lambda item: item[0])
    return parsed


def _resolve_expiry(expiries: Sequence[str], requested_expiry: date) -> Tuple[Optional[str], str, str]:
    parsed = _parse_expiry_dates(expiries)
    if not parsed:
        return None, "", "No option expiries available for ticker."

    on_or_after = [item for item in parsed if item[0] >= requested_expiry]
    if on_or_after:
        selected_date, selected_text = on_or_after[0]
        if selected_date == requested_expiry:
            return selected_text, "", ""
        return (
            selected_text,
            "Exact expiry unavailable; used nearest option expiry on/after requested date.",
            "",
        )

    selected_date, selected_text = min(
        parsed,
        key=lambda item: abs((item[0] - requested_expiry).days),
    )
    del selected_date
    return (
        selected_text,
        "No later option expiry available; used nearest available expiry.",
        "",
    )


def _pick_best_row(chain_df: Any, target_strike: float) -> Tuple[Optional[float], Optional[float], str]:
    if chain_df is None:
        return None, None, "Option chain side is unavailable."
    if not isinstance(chain_df, pd.DataFrame):
        return None, None, "Option chain side is malformed."
    if chain_df.empty:
        return None, None, "Option chain side has no contracts."
    if "strike" not in chain_df.columns or "impliedVolatility" not in chain_df.columns:
        return None, None, "Option chain side is missing strike/impliedVolatility columns."

    candidates: List[Tuple[float, float, float]] = []
    for _, row in chain_df.iterrows():
        strike = _to_float(row.get("strike"))
        iv_decimal = _to_float(row.get("impliedVolatility"))
        if strike is None or iv_decimal is None:
            continue
        if iv_decimal <= 0.0:
            continue
        candidates.append((abs(strike - target_strike), strike, iv_decimal))

    if not candidates:
        return None, None, "No contracts with valid positive implied volatility."

    _, resolved_strike, iv_decimal = min(candidates, key=lambda item: item[0])
    return iv_decimal * 100.0, resolved_strike, ""


def _error_result(
    symbol: str,
    requested_expiry: date,
    requested_strike: float,
    error: str,
    resolved_expiry: Optional[str] = None,
    option_side: Optional[str] = None,
    source_note: str = "",
) -> OptionIVResult:
    return OptionIVResult(
        iv_percent=None,
        symbol=symbol,
        requested_expiry=requested_expiry.isoformat(),
        resolved_expiry=resolved_expiry,
        requested_strike=float(requested_strike),
        resolved_strike=None,
        option_side=option_side,
        source_note=source_note,
        error=str(error),
    )


def fetch_target_iv_percent(
    symbol: str,
    target_strike: float,
    expiry_date: date,
    contract_direction: str,
) -> OptionIVResult:
    normalized_symbol = str(symbol or "").strip().upper()
    requested_strike = _to_float(target_strike)
    requested_strike_for_result = float(requested_strike) if requested_strike is not None else 0.0
    requested_expiry_for_result = expiry_date if isinstance(expiry_date, date) else date.today()
    if not normalized_symbol:
        return _error_result("", requested_expiry_for_result, requested_strike_for_result, "Ticker is required.")
    if requested_strike is None or requested_strike <= 0.0:
        return _error_result(
            normalized_symbol,
            requested_expiry_for_result,
            requested_strike_for_result,
            "Target strike must be greater than 0.",
        )
    if not isinstance(expiry_date, date):
        return _error_result(normalized_symbol, date.today(), requested_strike, "Expiry date is invalid.")
    if not YFINANCE_AVAILABLE:
        return _error_result(
            normalized_symbol,
            expiry_date,
            requested_strike,
            f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}",
        )

    try:
        ticker = yf.Ticker(normalized_symbol)
    except Exception as exc:  # pragma: no cover - network-path specific
        return _error_result(normalized_symbol, expiry_date, requested_strike, f"Could not initialize ticker: {exc}")

    try:
        options = list(ticker.options or [])
    except Exception as exc:  # pragma: no cover - network-path specific
        return _error_result(normalized_symbol, expiry_date, requested_strike, f"Could not fetch option expiries: {exc}")

    resolved_expiry, expiry_note, expiry_error = _resolve_expiry(options, expiry_date)
    if expiry_error or resolved_expiry is None:
        return _error_result(normalized_symbol, expiry_date, requested_strike, expiry_error or "Could not resolve option expiry.")

    try:
        chain = ticker.option_chain(resolved_expiry)
    except Exception as exc:  # pragma: no cover - network-path specific
        return _error_result(
            normalized_symbol,
            expiry_date,
            requested_strike,
            f"Could not fetch option chain for {resolved_expiry}: {exc}",
            resolved_expiry=resolved_expiry,
        )

    normalized_direction = normalize_contract_direction(contract_direction, default=ABOVE_STRIKE)
    primary_side = "call" if normalized_direction == ABOVE_STRIKE else "put"
    fallback_side = "put" if primary_side == "call" else "call"

    call_chain = getattr(chain, "calls", None)
    put_chain = getattr(chain, "puts", None)
    chain_by_side = {
        "call": call_chain,
        "put": put_chain,
    }

    iv_percent, resolved_strike, primary_error = _pick_best_row(chain_by_side[primary_side], requested_strike)
    notes: List[str] = []
    if expiry_note:
        notes.append(expiry_note)

    if iv_percent is not None and resolved_strike is not None:
        return OptionIVResult(
            iv_percent=float(iv_percent),
            symbol=normalized_symbol,
            requested_expiry=expiry_date.isoformat(),
            resolved_expiry=resolved_expiry,
            requested_strike=float(requested_strike),
            resolved_strike=float(resolved_strike),
            option_side=primary_side,
            source_note=" ".join(notes).strip(),
            error="",
        )

    fallback_iv, fallback_strike, fallback_error = _pick_best_row(chain_by_side[fallback_side], requested_strike)
    if fallback_iv is not None and fallback_strike is not None:
        notes.append(
            f"Primary {primary_side} IV unavailable; used {fallback_side} IV fallback."
        )
        return OptionIVResult(
            iv_percent=float(fallback_iv),
            symbol=normalized_symbol,
            requested_expiry=expiry_date.isoformat(),
            resolved_expiry=resolved_expiry,
            requested_strike=float(requested_strike),
            resolved_strike=float(fallback_strike),
            option_side=fallback_side,
            source_note=" ".join(notes).strip(),
            error="",
        )

    combined_error = f"{primary_side}: {primary_error} {fallback_side}: {fallback_error}".strip()
    return _error_result(
        normalized_symbol,
        expiry_date,
        requested_strike,
        f"No valid implied volatility found at target strike. {combined_error}",
        resolved_expiry=resolved_expiry,
        source_note=" ".join(notes).strip(),
    )
