from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

TREASURY_TICKERS: Dict[str, str] = {
    "^IRX": "13-week T-bill",
    "^FVX": "5-year Treasury note",
    "^TNX": "10-year Treasury note",
    "^TYX": "30-year Treasury bond",
}

TICKER_TENOR_YEARS: Dict[str, float] = {
    "^IRX": 13.0 / 52.0,
    "^FVX": 5.0,
    "^TNX": 10.0,
    "^TYX": 30.0,
}

DEFAULT_CACHE_PATH = Path("risk_free_cache.json")
DEFAULT_TTL_SECONDS = 6 * 3600

_MEMORY_CACHE: Dict[str, object] = {}


class RiskFreeRateError(RuntimeError):
    pass


@dataclass(frozen=True)
class RiskFreeRateResult:
    rate_decimal: float
    rate_percent: float
    selected_symbol: str
    selected_label: str
    selection_reason: str
    source: str
    fetched_at: str
    age_hours: float
    yields_percent: Dict[str, float]
    warning: str = ""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat()


def _parse_iso(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _extract_quote_percent(ticker_obj) -> float:
    last_error = ""

    try:
        fast_info = ticker_obj.fast_info
    except Exception as exc:  # pragma: no cover - network-path specific
        fast_info = None
        last_error = str(exc)

    if fast_info:
        for key in (
            "lastPrice",
            "last_price",
            "regularMarketPrice",
            "regular_market_price",
            "previousClose",
            "previous_close",
        ):
            value = fast_info.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                last_error = f"invalid fast_info value for key '{key}'"

    try:
        hist = ticker_obj.history(period="5d", interval="1d", auto_adjust=False, prepost=False)
    except Exception as exc:  # pragma: no cover - network-path specific
        raise RiskFreeRateError(f"history fetch failed: {exc}") from exc

    if hist is None or hist.empty:
        if last_error:
            raise RiskFreeRateError(last_error)
        raise RiskFreeRateError("empty history response")

    close_series = hist.get("Close")
    if close_series is None:
        raise RiskFreeRateError("history response has no Close column")

    close_series = close_series.dropna()
    if close_series.empty:
        raise RiskFreeRateError("history Close values are empty")

    return float(close_series.iloc[-1])


def fetch_treasury_yields_percent() -> Dict[str, float]:
    try:
        import yfinance as yf
    except Exception as exc:  # pragma: no cover - import-path specific
        raise RiskFreeRateError(f"yfinance is unavailable: {exc}") from exc

    yields_percent: Dict[str, float] = {}
    failures = []

    for symbol in TREASURY_TICKERS:
        try:
            ticker_obj = yf.Ticker(symbol)
            yields_percent[symbol] = _extract_quote_percent(ticker_obj)
        except Exception as exc:  # pragma: no cover - network-path specific
            failures.append(f"{symbol}: {exc}")

    if failures:
        joined = "; ".join(failures)
        raise RiskFreeRateError(f"Could not fetch Treasury yields ({joined})")

    return yields_percent


def _write_cache_file(cache_path: Path, fetched_at: str, yields_percent: Dict[str, float]) -> None:
    payload = {"fetched_at": fetched_at, "yields_percent": yields_percent}
    tmp_path = cache_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(cache_path)


def _read_cache_file(cache_path: Path) -> Optional[Tuple[str, Dict[str, float]]]:
    if not cache_path.exists():
        return None
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict):
        return None
    fetched_at = payload.get("fetched_at")
    yields_percent = payload.get("yields_percent")
    if not isinstance(fetched_at, str) or not isinstance(yields_percent, dict):
        return None

    cleaned: Dict[str, float] = {}
    for symbol in TREASURY_TICKERS:
        value = yields_percent.get(symbol)
        try:
            cleaned[symbol] = float(value)
        except (TypeError, ValueError):
            return None
    return fetched_at, cleaned


def _interpolate(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x1 <= x0:
        return y0
    w = (x - x0) / (x1 - x0)
    w = max(0.0, min(1.0, w))
    return y0 + w * (y1 - y0)


def select_rate_from_yields(
    t_years: float,
    yields_decimal: Dict[str, float],
) -> Tuple[float, str, str, str]:
    if t_years <= 0.0:
        raise ValueError("t_years must be greater than 0.")

    required = {"^IRX", "^FVX", "^TNX", "^TYX"}
    missing = sorted(required.difference(yields_decimal.keys()))
    if missing:
        raise ValueError(f"Missing yields for symbols: {', '.join(missing)}")

    days = t_years * 365.25

    if days <= 1.0:
        symbol = "^IRX"
        label = TREASURY_TICKERS[symbol]
        reason = "T <= 1 day: using 13-week T-bill."
        return yields_decimal[symbol], symbol, label, reason
    if days <= 7.0:
        symbol = "^IRX"
        label = TREASURY_TICKERS[symbol]
        reason = "T <= 7 days: using 13-week T-bill."
        return yields_decimal[symbol], symbol, label, reason
    if days <= 30.0:
        symbol = "^IRX"
        label = TREASURY_TICKERS[symbol]
        reason = "T <= 30 days: using 13-week T-bill."
        return yields_decimal[symbol], symbol, label, reason
    if days <= 90.0:
        symbol = "^IRX"
        label = TREASURY_TICKERS[symbol]
        reason = "T <= 90 days: using 13-week T-bill."
        return yields_decimal[symbol], symbol, label, reason
    if t_years <= 1.0:
        irx = yields_decimal["^IRX"]
        fvx = yields_decimal["^FVX"]
        rate = _interpolate(t_years, TICKER_TENOR_YEARS["^IRX"], irx, TICKER_TENOR_YEARS["^FVX"], fvx)
        symbol = "^IRX->^FVX"
        label = "Interpolated 13-week to 5-year"
        reason = "T <= 1 year: interpolating between 13-week T-bill and 5-year Treasury."
        return rate, symbol, label, reason
    if t_years <= 5.0:
        symbol = "^FVX"
        label = TREASURY_TICKERS[symbol]
        reason = "T <= 5 years: using 5-year Treasury note."
        return yields_decimal[symbol], symbol, label, reason
    if t_years <= 10.0:
        fvx = yields_decimal["^FVX"]
        tnx = yields_decimal["^TNX"]
        rate = _interpolate(t_years, TICKER_TENOR_YEARS["^FVX"], fvx, TICKER_TENOR_YEARS["^TNX"], tnx)
        symbol = "^FVX->^TNX"
        label = "Interpolated 5-year to 10-year"
        reason = "T <= 10 years: interpolating between 5-year and 10-year Treasury."
        return rate, symbol, label, reason

    symbol = "^TYX"
    label = TREASURY_TICKERS[symbol]
    reason = "T > 10 years: using 30-year Treasury bond."
    return yields_decimal[symbol], symbol, label, reason


def _build_result(
    t_years: float,
    yields_percent: Dict[str, float],
    fetched_at: str,
    source: str,
    warning: str = "",
) -> RiskFreeRateResult:
    yields_decimal = {k: float(v) / 100.0 for k, v in yields_percent.items()}
    rate_decimal, symbol, label, reason = select_rate_from_yields(t_years, yields_decimal)
    age_hours = max((_utc_now() - _parse_iso(fetched_at)).total_seconds() / 3600.0, 0.0)
    return RiskFreeRateResult(
        rate_decimal=float(rate_decimal),
        rate_percent=float(rate_decimal) * 100.0,
        selected_symbol=symbol,
        selected_label=label,
        selection_reason=reason,
        source=source,
        fetched_at=fetched_at,
        age_hours=age_hours,
        yields_percent={k: float(v) for k, v in yields_percent.items()},
        warning=warning,
    )


def resolve_risk_free_rate(
    t_years: float,
    auto_fetch: bool = True,
    manual_rate_decimal: Optional[float] = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
) -> RiskFreeRateResult:
    if t_years <= 0.0:
        raise ValueError("t_years must be greater than 0.")
    if manual_rate_decimal is not None and manual_rate_decimal < 0.0:
        raise ValueError("manual_rate_decimal cannot be negative.")

    if not auto_fetch:
        if manual_rate_decimal is None:
            raise RiskFreeRateError("Manual risk-free rate is required when auto_fetch is disabled.")
        now_iso = _to_iso(_utc_now())
        return RiskFreeRateResult(
            rate_decimal=float(manual_rate_decimal),
            rate_percent=float(manual_rate_decimal) * 100.0,
            selected_symbol="MANUAL",
            selected_label="Manual override",
            selection_reason="Auto-fetch disabled: using manual input.",
            source="manual",
            fetched_at=now_iso,
            age_hours=0.0,
            yields_percent={},
            warning="",
        )

    now = _utc_now()
    warning = ""

    mem_fetched_at = _MEMORY_CACHE.get("fetched_at")
    mem_yields = _MEMORY_CACHE.get("yields_percent")
    if isinstance(mem_fetched_at, str) and isinstance(mem_yields, dict):
        try:
            age_seconds = (now - _parse_iso(mem_fetched_at)).total_seconds()
            if age_seconds <= ttl_seconds:
                return _build_result(t_years, mem_yields, mem_fetched_at, source="session_cache")
        except Exception:
            pass

    try:
        yields_percent = fetch_treasury_yields_percent()
        fetched_at = _to_iso(now)
        _MEMORY_CACHE["fetched_at"] = fetched_at
        _MEMORY_CACHE["yields_percent"] = yields_percent
        try:
            _write_cache_file(cache_path, fetched_at, yields_percent)
        except OSError:
            pass
        return _build_result(t_years, yields_percent, fetched_at, source="live")
    except Exception as exc:
        warning = "Could not fetch risk-free rate. Using manual input or last known value."
        fetch_error = str(exc)

    file_cache = _read_cache_file(cache_path)
    if file_cache is not None:
        fetched_at, yields_percent = file_cache
        return _build_result(
            t_years,
            yields_percent,
            fetched_at,
            source="file_cache",
            warning=f"{warning} ({fetch_error})",
        )

    if isinstance(mem_fetched_at, str) and isinstance(mem_yields, dict):
        return _build_result(
            t_years,
            mem_yields,
            mem_fetched_at,
            source="session_cache_stale",
            warning=f"{warning} ({fetch_error})",
        )

    if manual_rate_decimal is not None:
        now_iso = _to_iso(_utc_now())
        return RiskFreeRateResult(
            rate_decimal=float(manual_rate_decimal),
            rate_percent=float(manual_rate_decimal) * 100.0,
            selected_symbol="MANUAL",
            selected_label="Manual fallback",
            selection_reason="Auto-fetch failed and no cache available: using manual input.",
            source="manual_fallback",
            fetched_at=now_iso,
            age_hours=0.0,
            yields_percent={},
            warning=f"{warning} ({fetch_error})",
        )

    raise RiskFreeRateError(f"Could not fetch risk-free rate and no fallback is available ({fetch_error}).")


def risk_free_result_to_dict(result: RiskFreeRateResult) -> Dict[str, object]:
    return asdict(result)

