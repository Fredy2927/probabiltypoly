from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import numpy as np
import scipy.stats as stats


def _optional_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp_probability(value: float) -> float:
    return float(min(max(float(value), 0.0001), 0.9999))


def should_refresh_ui(
    new_prices: Dict[str, Dict[str, Any]],
    old_prices: Dict[str, Dict[str, Any]],
    *,
    last_refresh_ts: float,
    now_ts: float,
    min_interval: float = 1.0,
    min_price_change: float = 0.005,
) -> bool:
    if (float(now_ts) - float(last_refresh_ts)) < float(min_interval):
        return False

    if not isinstance(new_prices, dict) or not new_prices:
        return False
    if not isinstance(old_prices, dict):
        old_prices = {}

    for token_id, new_data in new_prices.items():
        if not isinstance(new_data, dict):
            continue
        old_data = old_prices.get(token_id, {})
        if not isinstance(old_data, dict):
            old_data = {}

        for field in ("best_ask", "best_bid", "mid_price", "last_trade_price"):
            new_value = _optional_float(new_data.get(field))
            old_value = _optional_float(old_data.get(field))
            if new_value is None:
                continue
            if old_value is None:
                return True
            if abs(float(new_value) - float(old_value)) >= float(min_price_change):
                return True

    return False


def render_contract_row_html(data: Dict[str, Any]) -> str:
    question = html.escape(str(data.get("question", "") or ""))
    yes_ask = _optional_float(data.get("yes_ask"))
    no_ask = _optional_float(data.get("no_ask"))
    spread = _optional_float(data.get("spread"))
    model_prob = _optional_float(data.get("model_probability"))
    best_edge = _optional_float(data.get("best_edge"))
    kelly_bet = _optional_float(data.get("kelly_bet_dollars"))

    yes_text = f"{yes_ask:.0%}" if yes_ask is not None else "N/A"
    no_text = f"{no_ask:.0%}" if no_ask is not None else "N/A"
    spread_text = f"{spread:.0%}" if spread is not None else "N/A"
    model_text = f"{model_prob:.0%}" if model_prob is not None else "N/A"
    edge_text = f"{best_edge:+.1%}" if best_edge is not None else "N/A"
    kelly_text = f"${kelly_bet:,.2f}" if kelly_bet is not None else "N/A"
    edge_color = "#28a745" if (best_edge is not None and best_edge > 0.08) else "#dc3545"

    return (
        "<div class='live-contract-row'>"
        f"<span class='live-contract-row-q'>{question[:90]}</span>"
        f"<span>YES: {yes_text}</span>"
        f"<span>NO: {no_text}</span>"
        f"<span>Spread: {spread_text}</span>"
        f"<span>Model: {model_text}</span>"
        f"<span style='color:{edge_color};'>Edge: {edge_text}</span>"
        f"<span>{kelly_text}</span>"
        "</div>"
    )


def _extract_contract_arrays(
    markets: List[Dict[str, Any]],
    iv_map: Dict[str, float],
) -> Dict[str, Any]:
    n = len(markets)

    yes_ask = np.zeros(n, dtype=float)
    no_ask = np.zeros(n, dtype=float)
    spread = np.full(n, np.nan, dtype=float)
    strikes = np.full(n, np.nan, dtype=float)
    ivs = np.full(n, np.nan, dtype=float)
    strike_keys: List[str] = []

    for idx, market_data in enumerate(markets):
        snapshot = market_data.get("snapshot") if isinstance(market_data.get("snapshot"), dict) else {}
        yes_raw = _optional_float(snapshot.get("yes_ask"))
        yes_fallback = _optional_float(snapshot.get("yes_price"))
        no_raw = _optional_float(snapshot.get("no_ask"))
        no_fallback = _optional_float(snapshot.get("no_price"))

        if yes_raw is None:
            yes_raw = yes_fallback
        if yes_raw is None:
            yes_raw = 0.5
        yes_val = _clamp_probability(float(yes_raw))

        if no_raw is None:
            no_raw = no_fallback
        if no_raw is None:
            no_raw = 1.0 - float(yes_val)
        no_val = _clamp_probability(float(no_raw))

        yes_ask[idx] = float(yes_val)
        no_ask[idx] = float(no_val)

        spread_val = _optional_float(snapshot.get("spread"))
        if spread_val is not None:
            spread[idx] = float(spread_val)

        strike_val = _optional_float(market_data.get("target_price"))
        if strike_val is None:
            target_meta = market_data.get("target_meta")
            if isinstance(target_meta, dict):
                strike_val = _optional_float(target_meta.get("target_price"))
        if strike_val is not None and strike_val > 0.0:
            strikes[idx] = float(strike_val)

        strike_key = str(market_data.get("strike_key", "")).strip()
        if not strike_key and strike_val is not None:
            strike_key = f"{float(strike_val):.8f}".rstrip("0").rstrip(".") or "0"
        strike_keys.append(strike_key)

        iv_percent = _optional_float(iv_map.get(strike_key)) if strike_key else None
        if iv_percent is not None:
            ivs[idx] = float(iv_percent) / 100.0

    return {
        "yes_ask": yes_ask,
        "no_ask": no_ask,
        "spread": spread,
        "strikes": strikes,
        "ivs": ivs,
        "strike_keys": strike_keys,
    }


def _compute_model_probabilities(
    *,
    strikes: np.ndarray,
    ivs: np.ndarray,
    strike_keys: List[str],
    precomputed_model_probs: Optional[Dict[str, float]],
    spot_price: Optional[float],
    risk_free_rate: float,
    T: float,
) -> np.ndarray:
    n = strikes.size
    model_probs = np.full(n, np.nan, dtype=float)

    if isinstance(precomputed_model_probs, dict) and precomputed_model_probs:
        for idx, strike_key in enumerate(strike_keys):
            prob_val = _optional_float(precomputed_model_probs.get(strike_key))
            if prob_val is None:
                continue
            model_probs[idx] = float(min(max(prob_val, 0.0), 1.0))

    if spot_price is None or float(spot_price) <= 0.0 or float(T) <= 0.0:
        return model_probs

    unresolved = np.isnan(model_probs)
    if not unresolved.any():
        return model_probs

    valid = unresolved & ~np.isnan(strikes) & ~np.isnan(ivs) & (ivs >= 0.0)
    if not valid.any():
        return model_probs

    valid_indices = np.where(valid)[0]
    strike_values = strikes[valid_indices]
    sigma_values = ivs[valid_indices]

    computed = np.zeros(valid_indices.size, dtype=float)

    positive_sigma_mask = sigma_values > 0.0
    if positive_sigma_mask.any():
        sigma_pos = sigma_values[positive_sigma_mask]
        strike_pos = strike_values[positive_sigma_mask]
        sqrt_t = np.sqrt(float(T))
        mu_adj = float(risk_free_rate) - 0.5 * (sigma_pos**2)
        ln_ratio = np.log(strike_pos / float(spot_price))
        d2 = (-ln_ratio + (mu_adj * float(T))) / (sigma_pos * sqrt_t)
        computed[positive_sigma_mask] = stats.norm.cdf(d2)

    zero_sigma_mask = ~positive_sigma_mask
    if zero_sigma_mask.any():
        terminal = float(spot_price) * float(np.exp(float(risk_free_rate) * float(T)))
        computed[zero_sigma_mask] = (terminal >= strike_values[zero_sigma_mask]).astype(float)

    computed = np.clip(computed, 0.0, 1.0)
    model_probs[valid_indices] = computed
    return model_probs


def batch_update_contracts(
    *,
    markets: List[Dict[str, Any]],
    spot_price: Optional[float],
    iv_map: Dict[str, float],
    ws_prices: Optional[Dict[str, Dict[str, Any]]] = None,
    bankroll: float,
    kelly_fraction: float,
    risk_free_rate: float,
    T: float,
    min_edge_threshold: float = 0.08,
    max_bet_fraction: float = 0.05,
    precomputed_model_probs: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    del ws_prices
    if not markets:
        return []

    extracted = _extract_contract_arrays(markets, iv_map)
    yes_ask = extracted["yes_ask"]
    no_ask = extracted["no_ask"]
    spread = extracted["spread"]
    strikes = extracted["strikes"]
    ivs = extracted["ivs"]
    strike_keys = extracted["strike_keys"]

    model_probs = _compute_model_probabilities(
        strikes=strikes,
        ivs=ivs,
        strike_keys=strike_keys,
        precomputed_model_probs=precomputed_model_probs,
        spot_price=spot_price,
        risk_free_rate=float(risk_free_rate),
        T=float(T),
    )

    dead_zone = np.maximum(0.0, (yes_ask + no_ask) - 1.0)
    implied_no_prob = 1.0 - no_ask

    edge_yes = np.full(len(markets), np.nan, dtype=float)
    edge_no = np.full(len(markets), np.nan, dtype=float)
    best_edge = np.full(len(markets), np.nan, dtype=float)
    kelly_bets = np.full(len(markets), np.nan, dtype=float)
    kelly_directions: np.ndarray = np.array(["" for _ in markets], dtype=object)
    kelly_reasons: np.ndarray = np.array(["" for _ in markets], dtype=object)

    valid_model = ~np.isnan(model_probs)
    if valid_model.any():
        model = model_probs[valid_model]
        yes = yes_ask[valid_model]
        no = no_ask[valid_model]

        edge_yes_vals = model - yes
        edge_no_vals = (1.0 - model) - no
        edge_yes[valid_model] = edge_yes_vals
        edge_no[valid_model] = edge_no_vals

        b_yes = (1.0 / yes) - 1.0
        b_no = (1.0 / no) - 1.0

        ev_yes = (model * b_yes) - (1.0 - model)
        ev_no = ((1.0 - model) * b_no) - model

        choose_yes = ev_yes >= ev_no
        best_ev = np.where(choose_yes, ev_yes, ev_no)
        best_edge_vals = np.where(choose_yes, edge_yes_vals, edge_no_vals)

        full_yes = (b_yes * model - (1.0 - model)) / b_yes
        full_no = (b_no * (1.0 - model) - model) / b_no
        full_selected = np.where(choose_yes, full_yes, full_no)

        directions = np.where(choose_yes, "YES", "NO")
        reasons = np.array(["ok" for _ in range(best_ev.size)], dtype=object)
        no_bet = np.zeros(best_ev.size, dtype=bool)

        non_positive_ev = best_ev <= 0.0
        no_bet |= non_positive_ev
        reasons[non_positive_ev] = "non_positive_ev"

        edge_below = (~no_bet) & (best_edge_vals < float(min_edge_threshold))
        no_bet |= edge_below
        reasons[edge_below] = "edge_below_threshold"

        non_positive_kelly = (~no_bet) & (full_selected <= 0.0)
        no_bet |= non_positive_kelly
        reasons[non_positive_kelly] = "non_positive_kelly"

        full_selected = np.maximum(0.0, full_selected)
        fractional = full_selected * float(kelly_fraction)
        capped = np.minimum(fractional, float(max_bet_fraction))
        recommended = np.where(no_bet, 0.0, capped * float(bankroll))

        directions = np.where(no_bet, "NO BET", directions)

        selected_indices = np.where(valid_model)[0]
        best_edge[selected_indices] = best_edge_vals
        kelly_bets[selected_indices] = recommended
        kelly_directions[selected_indices] = directions
        kelly_reasons[selected_indices] = reasons

    results: List[Dict[str, Any]] = []
    for idx, market_data in enumerate(markets):
        model_probability = None if np.isnan(model_probs[idx]) else float(model_probs[idx])
        iv_percent = None if np.isnan(ivs[idx]) else float(ivs[idx] * 100.0)
        edge_yes_val = None if np.isnan(edge_yes[idx]) else float(edge_yes[idx])
        edge_no_val = None if np.isnan(edge_no[idx]) else float(edge_no[idx])
        best_edge_val = None if np.isnan(best_edge[idx]) else float(best_edge[idx])

        kelly_bet = None if np.isnan(kelly_bets[idx]) else float(kelly_bets[idx])
        kelly_direction = str(kelly_directions[idx]).strip() or None
        kelly_reason = str(kelly_reasons[idx]).strip()

        if kelly_direction == "NO BET":
            best_side = None
        elif kelly_direction in {"YES", "NO"}:
            best_side = str(kelly_direction)
        else:
            best_side = None

        results.append(
            {
                "market": market_data.get("market") if isinstance(market_data.get("market"), dict) else {},
                "contract_id": str(market_data.get("contract_id", "")),
                "question": str(market_data.get("question", "")),
                "target_meta": market_data.get("target_meta") if isinstance(market_data.get("target_meta"), dict) else {},
                "target_price": _optional_float(market_data.get("target_price")),
                "strike_key": str(strike_keys[idx]),
                "snapshot": market_data.get("snapshot") if isinstance(market_data.get("snapshot"), dict) else {},
                "yes_ask": float(yes_ask[idx]),
                "no_ask": float(no_ask[idx]),
                "spread": None if np.isnan(spread[idx]) else float(spread[idx]),
                "model_probability": model_probability,
                "model_iv": iv_percent,
                "edge_yes": edge_yes_val,
                "edge_no": edge_no_val,
                "best_edge": best_edge_val,
                "best_side": best_side,
                "kelly_bet_dollars": kelly_bet,
                "kelly_direction": kelly_direction,
                "kelly_reason": kelly_reason,
                "implied_yes_prob": float(yes_ask[idx]),
                "no_ask_price": float(no_ask[idx]),
                "implied_no_prob": float(implied_no_prob[idx]),
                "dead_zone": float(dead_zone[idx]),
            }
        )

    return results
