from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .types import AnalyticalResult, MarketInputs, ProbabilityEstimate, SimulationResult

FINISH_ABOVE = "FINISH_ABOVE"
TOUCH_ANYTIME = "TOUCH_ANYTIME"
ABOVE_STRIKE = "ABOVE_STRIKE"
BELOW_STRIKE = "BELOW_STRIKE"
NOT_AVAILABLE = "N/A"

CONTRACT_TYPE_VALUES = (FINISH_ABOVE, TOUCH_ANYTIME)
CONTRACT_DIRECTION_VALUES = (ABOVE_STRIKE, BELOW_STRIKE)


def _clamp_probability(value: float) -> float:
    return float(min(max(float(value), 0.0), 1.0))


def normalize_contract_type(value: Any, default: str = FINISH_ABOVE, allow_na: bool = False) -> str:
    text = str(value or "").strip().upper()
    allowed = set(CONTRACT_TYPE_VALUES)
    if allow_na:
        allowed.add(NOT_AVAILABLE)
    if text in allowed:
        return text
    if default in allowed:
        return default
    return NOT_AVAILABLE if allow_na else FINISH_ABOVE


def normalize_contract_direction(value: Any, default: str = ABOVE_STRIKE, allow_na: bool = False) -> str:
    text = str(value or "").strip().upper()
    allowed = set(CONTRACT_DIRECTION_VALUES)
    if allow_na:
        allowed.add(NOT_AVAILABLE)
    if text in allowed:
        return text
    if default in allowed:
        return default
    return NOT_AVAILABLE if allow_na else ABOVE_STRIKE


def invert_probability_estimate(estimate: ProbabilityEstimate) -> ProbabilityEstimate:
    value = _clamp_probability(1.0 - estimate.value)
    ci_low = _clamp_probability(1.0 - estimate.ci_high)
    ci_high = _clamp_probability(1.0 - estimate.ci_low)
    return ProbabilityEstimate(
        value=value,
        std_error=float(estimate.std_error),
        ci_low=min(ci_low, ci_high),
        ci_high=max(ci_low, ci_high),
    )


def mirrored_inputs_for_below_touch(inputs: MarketInputs) -> MarketInputs:
    if inputs.S0 <= 0.0 or inputs.K <= 0.0:
        raise ValueError("S0 and K must be greater than 0 for mirrored below-touch inputs.")
    sigma_sq = float(inputs.sigma) ** 2
    return MarketInputs(
        S0=1.0 / float(inputs.S0),
        K=1.0 / float(inputs.K),
        T=float(inputs.T),
        r=sigma_sq - float(inputs.r),
        mu=sigma_sq - float(inputs.mu),
        sigma=float(inputs.sigma),
        mode=str(inputs.mode),
    )


def select_directional_finish(
    analytical_result: AnalyticalResult,
    simulation_result: SimulationResult,
    contract_direction: str,
) -> Tuple[float, ProbabilityEstimate]:
    direction = normalize_contract_direction(contract_direction)
    if direction == BELOW_STRIKE:
        return _clamp_probability(1.0 - analytical_result.finish_above), invert_probability_estimate(
            simulation_result.finish
        )
    return _clamp_probability(analytical_result.finish_above), simulation_result.finish


def select_directional_touch(
    analytical_result_above: AnalyticalResult,
    simulation_result_above: SimulationResult,
    contract_direction: str,
    analytical_touch_below: Optional[float] = None,
    simulation_touch_below: Optional[ProbabilityEstimate] = None,
) -> Tuple[float, ProbabilityEstimate]:
    direction = normalize_contract_direction(contract_direction)
    if direction == BELOW_STRIKE:
        if analytical_touch_below is None or simulation_touch_below is None:
            raise ValueError("Below-strike touch probability requires mirrored analytical and simulation estimates.")
        return _clamp_probability(analytical_touch_below), simulation_touch_below
    return _clamp_probability(analytical_result_above.touch_anytime), simulation_result_above.touch


def select_primary_probability(contract_type: str, finish_probability: float, touch_probability: float) -> float:
    normalized_type = normalize_contract_type(contract_type)
    if normalized_type == TOUCH_ANYTIME:
        return _clamp_probability(touch_probability)
    return _clamp_probability(finish_probability)


def select_primary_estimate(
    contract_type: str,
    finish_estimate: ProbabilityEstimate,
    touch_estimate: ProbabilityEstimate,
) -> ProbabilityEstimate:
    normalized_type = normalize_contract_type(contract_type)
    if normalized_type == TOUCH_ANYTIME:
        return touch_estimate
    return finish_estimate


def probability_event_label(contract_direction: str) -> str:
    direction = normalize_contract_direction(contract_direction)
    if direction == BELOW_STRIKE:
        return "P(price <= strike)"
    return "P(price >= strike)"


def build_primary_probability_source(contract_type: str, contract_direction: str) -> str:
    normalized_type = normalize_contract_type(contract_type)
    normalized_direction = normalize_contract_direction(contract_direction)
    base = "finish" if normalized_type == FINISH_ABOVE else "touch"
    direction = "above_strike" if normalized_direction == ABOVE_STRIKE else "below_strike"
    return f"analytical_{base}_{direction}"


def build_session_probability_payload(
    contract_type: str,
    contract_direction: str,
    finish_probability: float,
    touch_probability: float,
) -> Dict[str, Any]:
    normalized_type = normalize_contract_type(contract_type, default=FINISH_ABOVE)
    normalized_direction = normalize_contract_direction(contract_direction, default=ABOVE_STRIKE)
    primary_probability = select_primary_probability(
        normalized_type,
        finish_probability,
        touch_probability,
    )
    return {
        "latest_model_probability": float(primary_probability),
        "kelly_prefill_probability": float(primary_probability),
        "latest_model_probability_source": build_primary_probability_source(
            normalized_type,
            normalized_direction,
        ),
        "latest_contract_type": normalized_type,
        "latest_contract_direction": normalized_direction,
    }


def normalize_trade_contract_metadata(trade: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(trade)
    normalized["contract_type"] = normalize_contract_type(
        normalized.get("contract_type"),
        default=NOT_AVAILABLE,
        allow_na=True,
    )
    normalized["contract_direction"] = normalize_contract_direction(
        normalized.get("contract_direction"),
        default=NOT_AVAILABLE,
        allow_na=True,
    )
    return normalized
