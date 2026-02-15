from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class KellyInputs:
    your_probability: float
    market_probability: float
    bankroll: float
    kelly_fraction: float = 0.5
    min_edge_threshold: float = 0.08
    max_bet_fraction: float = 0.05
    warn_full_kelly_fraction: float = 0.15
    no_market_probability: Optional[float] = None


@dataclass(frozen=True)
class KellySideBreakdown:
    direction: str
    prob_win: float
    price_used: float
    b_odds: float
    edge: float
    ev_per_dollar: float
    full_kelly_fraction: float
    fractional_kelly_fraction: float


@dataclass(frozen=True)
class KellyRecommendation:
    recommended_direction: str
    full_kelly_fraction: float
    fractional_kelly_fraction: float
    capped_fraction: float
    full_kelly_bet_dollars: float
    fractional_bet_dollars: float
    recommended_bet_dollars: float
    expected_value_per_dollar: float
    edge_percentage: float
    risk_level_color: str
    warnings: List[str] = field(default_factory=list)
    reason: str = ""
    yes: KellySideBreakdown = field(default_factory=lambda: KellySideBreakdown("YES", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    no: KellySideBreakdown = field(default_factory=lambda: KellySideBreakdown("NO", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


def _validate_kelly_inputs(inputs: KellyInputs) -> None:
    errors: List[str] = []

    if not (0.0 <= inputs.your_probability <= 1.0):
        errors.append("your_probability must be in [0, 1].")
    if not (0.0 < inputs.market_probability < 1.0):
        errors.append("market_probability must be in (0, 1).")
    if inputs.no_market_probability is not None and not (0.0 < inputs.no_market_probability < 1.0):
        errors.append("no_market_probability must be in (0, 1) when provided.")
    if inputs.bankroll <= 0.0:
        errors.append("bankroll must be greater than 0.")
    if not (0.1 <= inputs.kelly_fraction <= 1.0):
        errors.append("kelly_fraction must be in [0.1, 1.0].")
    if not (0.0 <= inputs.min_edge_threshold <= 1.0):
        errors.append("min_edge_threshold must be in [0, 1].")
    if not (0.0 < inputs.max_bet_fraction <= 1.0):
        errors.append("max_bet_fraction must be in (0, 1].")
    if not (0.0 < inputs.warn_full_kelly_fraction <= 1.0):
        errors.append("warn_full_kelly_fraction must be in (0, 1].")

    if errors:
        raise ValueError(" ".join(errors))


def _compute_side(direction: str, your_probability: float, side_market_probability: float, kelly_fraction: float) -> KellySideBreakdown:
    price_used = side_market_probability
    if direction == "YES":
        prob_win = your_probability
        edge = your_probability - side_market_probability
    else:
        prob_win = 1.0 - your_probability
        edge = (1.0 - your_probability) - side_market_probability

    b_odds = (1.0 / price_used) - 1.0
    ev_per_dollar = prob_win * b_odds - (1.0 - prob_win)
    full_kelly_fraction = (b_odds * prob_win - (1.0 - prob_win)) / b_odds
    fractional_kelly_fraction = max(0.0, full_kelly_fraction) * kelly_fraction

    return KellySideBreakdown(
        direction=direction,
        prob_win=prob_win,
        price_used=price_used,
        b_odds=b_odds,
        edge=edge,
        ev_per_dollar=ev_per_dollar,
        full_kelly_fraction=full_kelly_fraction,
        fractional_kelly_fraction=fractional_kelly_fraction,
    )


def _get_risk_color(recommended_direction: str, capped_fraction: float) -> str:
    if recommended_direction == "NO BET" or capped_fraction <= 0.0:
        return "red"
    if capped_fraction < 0.025:
        return "yellow"
    return "green"


def compute_kelly_recommendation(inputs: KellyInputs) -> KellyRecommendation:
    _validate_kelly_inputs(inputs)

    yes_market_probability = float(inputs.market_probability)
    no_market_probability = float(inputs.no_market_probability) if inputs.no_market_probability is not None else (1.0 - yes_market_probability)

    yes = _compute_side("YES", inputs.your_probability, yes_market_probability, inputs.kelly_fraction)
    no = _compute_side("NO", inputs.your_probability, no_market_probability, inputs.kelly_fraction)

    warnings: List[str] = []
    best_side = yes if yes.ev_per_dollar >= no.ev_per_dollar else no
    positive_candidates = [side for side in (yes, no) if side.ev_per_dollar > 0.0]

    if not positive_candidates:
        return KellyRecommendation(
            recommended_direction="NO BET",
            full_kelly_fraction=0.0,
            fractional_kelly_fraction=0.0,
            capped_fraction=0.0,
            full_kelly_bet_dollars=0.0,
            fractional_bet_dollars=0.0,
            recommended_bet_dollars=0.0,
            expected_value_per_dollar=best_side.ev_per_dollar,
            edge_percentage=best_side.edge,
            risk_level_color="red",
            warnings=warnings,
            reason="non_positive_ev",
            yes=yes,
            no=no,
        )

    selected = max(positive_candidates, key=lambda side: side.ev_per_dollar)

    if selected.edge < inputs.min_edge_threshold:
        return KellyRecommendation(
            recommended_direction="NO BET",
            full_kelly_fraction=max(0.0, selected.full_kelly_fraction),
            fractional_kelly_fraction=selected.fractional_kelly_fraction,
            capped_fraction=0.0,
            full_kelly_bet_dollars=max(0.0, selected.full_kelly_fraction) * inputs.bankroll,
            fractional_bet_dollars=selected.fractional_kelly_fraction * inputs.bankroll,
            recommended_bet_dollars=0.0,
            expected_value_per_dollar=selected.ev_per_dollar,
            edge_percentage=selected.edge,
            risk_level_color="red",
            warnings=warnings,
            reason="edge_below_threshold",
            yes=yes,
            no=no,
        )

    if selected.full_kelly_fraction <= 0.0:
        return KellyRecommendation(
            recommended_direction="NO BET",
            full_kelly_fraction=max(0.0, selected.full_kelly_fraction),
            fractional_kelly_fraction=selected.fractional_kelly_fraction,
            capped_fraction=0.0,
            full_kelly_bet_dollars=max(0.0, selected.full_kelly_fraction) * inputs.bankroll,
            fractional_bet_dollars=selected.fractional_kelly_fraction * inputs.bankroll,
            recommended_bet_dollars=0.0,
            expected_value_per_dollar=selected.ev_per_dollar,
            edge_percentage=selected.edge,
            risk_level_color="red",
            warnings=warnings,
            reason="non_positive_kelly",
            yes=yes,
            no=no,
        )

    full_kelly_fraction = max(0.0, selected.full_kelly_fraction)
    fractional_kelly_fraction = full_kelly_fraction * inputs.kelly_fraction
    capped_fraction = min(fractional_kelly_fraction, inputs.max_bet_fraction)

    risk_level_color = _get_risk_color(selected.direction, capped_fraction)

    return KellyRecommendation(
        recommended_direction=selected.direction,
        full_kelly_fraction=full_kelly_fraction,
        fractional_kelly_fraction=fractional_kelly_fraction,
        capped_fraction=capped_fraction,
        full_kelly_bet_dollars=full_kelly_fraction * inputs.bankroll,
        fractional_bet_dollars=fractional_kelly_fraction * inputs.bankroll,
        recommended_bet_dollars=capped_fraction * inputs.bankroll,
        expected_value_per_dollar=selected.ev_per_dollar,
        edge_percentage=selected.edge,
        risk_level_color=risk_level_color,
        warnings=warnings,
        reason="ok",
        yes=yes,
        no=no,
    )
