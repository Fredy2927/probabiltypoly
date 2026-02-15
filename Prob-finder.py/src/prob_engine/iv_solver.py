from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Dict

from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class IVResult:
    implied_volatility_decimal: float
    implied_volatility_pct: float
    option_price: float
    converged: bool
    iterations: int
    error: str = ""


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str,
) -> float:
    if S <= 0.0 or K <= 0.0 or T <= 0.0:
        return 0.0

    discount = exp(-r * T)
    if sigma <= 0.0:
        if option_type.lower() == "call":
            return max(0.0, S - K * discount)
        return max(0.0, K * discount - S)

    vol_sqrt_t = sigma * sqrt(T)
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if option_type.lower() == "call":
        return S * norm.cdf(d1) - K * discount * norm.cdf(d2)
    return K * discount * norm.cdf(-d2) - S * norm.cdf(-d1)


def _arbitrage_bounds(S: float, K: float, T: float, r: float, option_type: str) -> tuple[float, float]:
    discount = exp(-r * T)
    if option_type.lower() == "call":
        return max(0.0, S - K * discount), S
    return max(0.0, K * discount - S), K * discount


def calculate_implied_volatility(
    option_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    tol: float = 1e-8,
    max_iterations: int = 200,
) -> IVResult:
    if S <= 0.0 or K <= 0.0:
        return IVResult(0.0, 0.0, float(option_price), False, 0, "S and K must be positive.")
    if T <= 0.0:
        return IVResult(0.0, 0.0, float(option_price), False, 0, "T must be positive.")
    if option_type.lower() not in {"call", "put"}:
        return IVResult(0.0, 0.0, float(option_price), False, 0, "option_type must be 'call' or 'put'.")
    if not isfinite(option_price) or option_price <= 0.0:
        return IVResult(0.0, 0.0, float(option_price), False, 0, "Option price must be > 0.")

    lower, upper = _arbitrage_bounds(S, K, T, r, option_type)
    epsilon = 1e-8
    if option_price < (lower - epsilon) or option_price > (upper + epsilon):
        return IVResult(
            0.0,
            0.0,
            float(option_price),
            False,
            0,
            "Option price is outside arbitrage bounds.",
        )

    sigma_low = 1e-6
    sigma_high = 5.0

    def objective(sig: float) -> float:
        return black_scholes_price(S, K, T, r, sig, option_type) - option_price

    low_val = objective(sigma_low)
    high_val = objective(sigma_high)

    if low_val * high_val > 0.0:
        sigma_high = 10.0
        high_val = objective(sigma_high)
        if low_val * high_val > 0.0:
            return IVResult(
                0.0,
                0.0,
                float(option_price),
                False,
                0,
                "Could not bracket implied volatility root.",
            )

    try:
        root, info = brentq(
            objective,
            sigma_low,
            sigma_high,
            xtol=tol,
            maxiter=max_iterations,
            full_output=True,
        )
    except Exception as exc:
        return IVResult(0.0, 0.0, float(option_price), False, 0, f"IV solve failed: {exc}")

    return IVResult(
        implied_volatility_decimal=float(root),
        implied_volatility_pct=float(root) * 100.0,
        option_price=float(option_price),
        converged=bool(info.converged),
        iterations=int(info.iterations),
        error="" if bool(info.converged) else "Solver did not converge.",
    )


def calculate_iv_from_bid_ask(
    bid: float,
    ask: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
) -> Dict[str, IVResult]:
    if bid <= 0.0 or ask <= 0.0:
        invalid = IVResult(0.0, 0.0, 0.0, False, 0, "Bid/ask must be > 0.")
        return {
            "iv_bid": invalid,
            "iv_ask": invalid,
            "iv_mid": invalid,
        }
    if bid >= ask:
        invalid = IVResult(0.0, 0.0, 0.0, False, 0, "Bid must be less than ask.")
        return {
            "iv_bid": invalid,
            "iv_ask": invalid,
            "iv_mid": invalid,
        }

    mid = (bid + ask) / 2.0
    return {
        "iv_bid": calculate_implied_volatility(bid, S, K, T, r, option_type),
        "iv_ask": calculate_implied_volatility(ask, S, K, T, r, option_type),
        "iv_mid": calculate_implied_volatility(mid, S, K, T, r, option_type),
    }
