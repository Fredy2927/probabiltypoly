from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import List, Optional

from .types import DAYS_PER_YEAR, AnalyticalResult, MarketInputs, ProbabilityEstimate, SimulationResult


@dataclass(frozen=True)
class ConfidenceScore:
    total_score: int
    time_score: int
    distance_score: int
    simulation_score: int
    model_score: int
    label: str
    color: str
    explanations: List[str]
    warnings: List[str]


def _classify_total(total: int) -> tuple[str, str]:
    if total >= 75:
        return "High", "green"
    if total >= 50:
        return "Medium", "yellow"
    if total >= 25:
        return "Low", "orange"
    return "Very Low", "red"


def compute_confidence(
    inputs: MarketInputs,
    analytical_result: AnalyticalResult,
    simulation_result: SimulationResult,
    market_probability: Optional[float] = None,
    primary_probability: Optional[float] = None,
    primary_simulation_estimate: Optional[ProbabilityEstimate] = None,
) -> ConfidenceScore:
    # market_probability reserved for future use.
    # Planned: compare model vs market probability as additional confidence signal.
    # Large disagreement may indicate either model misspecification or market mispricing.
    _ = market_probability

    if inputs.T <= 0:
        return ConfidenceScore(
            total_score=0,
            time_score=0,
            distance_score=0,
            simulation_score=0,
            model_score=0,
            label="Very Low",
            color="red",
            explanations=["Invalid or expired time horizon."],
            warnings=["Contract has expired or time is zero. Do not trade."],
        )

    explanations: List[str] = []
    warnings: List[str] = []

    t_days = inputs.T * DAYS_PER_YEAR
    if t_days < 0.5:
        time_score = 5
        time_expl = "Extremely short expiry. Model unreliable."
    elif t_days < 1:
        time_score = 10
        time_expl = "Very short expiry. Intraday noise dominates."
    elif t_days < 2:
        time_score = 15
        time_expl = "Short expiry. Moderate time uncertainty."
    elif t_days <= 7:
        time_score = 25
        time_expl = "Ideal timeframe for model accuracy."
    elif t_days <= 14:
        time_score = 22
        time_expl = "Good timeframe. Slightly more uncertainty."
    elif t_days <= 30:
        time_score = 18
        time_expl = "Longer horizon. Drift assumptions matter more."
    elif t_days <= 90:
        time_score = 12
        time_expl = "Long horizon. Regime changes possible."
    else:
        time_score = 8
        time_expl = "Very long horizon. Model assumptions likely to break."
    explanations.append(f"Time: {time_expl}")

    if inputs.S0 > 0:
        distance_pct = abs(inputs.K - inputs.S0) / inputs.S0
    else:
        distance_pct = 1.0
    sigma_move = inputs.sigma * sqrt(max(inputs.T, 0.0))
    if sigma_move > 0:
        distance_in_sigmas = distance_pct / sigma_move
    else:
        distance_in_sigmas = 999.0

    if distance_in_sigmas < 0.1:
        distance_score = 8
        distance_expl = "Extremely close to strike. Essentially a coin flip."
    elif distance_in_sigmas < 0.3:
        distance_score = 15
        distance_expl = "Close to strike. Small moves change outcome."
    elif distance_in_sigmas < 0.5:
        distance_score = 20
        distance_expl = "Moderate distance. Reasonable predictability."
    elif distance_in_sigmas <= 1.0:
        distance_score = 25
        distance_expl = "Good distance from strike. Model has clear directional view."
    elif distance_in_sigmas <= 1.5:
        distance_score = 22
        distance_expl = "Far from strike. High directional confidence."
    elif distance_in_sigmas <= 2.0:
        distance_score = 18
        distance_expl = "Very far from strike. Probability near extreme."
    else:
        distance_score = 12
        distance_expl = "Extremely far from strike. Almost certain outcome but watch for tail risk."
    explanations.append(f"Distance: {distance_expl}")

    selected_probability = analytical_result.finish_above
    if primary_probability is not None:
        selected_probability = float(min(max(float(primary_probability), 0.0), 1.0))
    selected_simulation_estimate = primary_simulation_estimate or simulation_result.finish

    discrepancy = abs(selected_probability - selected_simulation_estimate.value)
    std_error = selected_simulation_estimate.std_error
    ci_width = selected_simulation_estimate.ci_high - selected_simulation_estimate.ci_low

    if inputs.sigma == 0:
        simulation_score = 25
        sim_explanations = ["Zero volatility case. Monte Carlo variance is not expected."]
    else:
        simulation_score = 25
        sim_explanations: List[str] = []
        if discrepancy > 0.05:
            simulation_score -= 10
            sim_explanations.append(f"Analytical and MC disagree by {discrepancy:.1%}. Possible model issue.")
        elif discrepancy > 0.02:
            simulation_score -= 5
            sim_explanations.append(f"Minor analytical/MC discrepancy of {discrepancy:.1%}.")

        if ci_width > 0.05:
            simulation_score -= 8
            sim_explanations.append(f"Wide confidence interval ({ci_width:.1%}). Consider more simulation paths.")
        elif ci_width > 0.02:
            simulation_score -= 3
            sim_explanations.append(f"Moderate CI width ({ci_width:.1%}).")

        if std_error > 0.01:
            simulation_score -= 5
            sim_explanations.append(f"High standard error ({std_error:.4f}). Increase path count.")

        simulation_score = max(0, simulation_score)
        if not sim_explanations:
            sim_explanations.append("Analytical and MC agree. Simulation is stable.")
    explanations.append(f"Simulation: {' '.join(sim_explanations)}")

    model_score = 25
    model_explanations: List[str] = []

    if inputs.sigma > 0.80:
        model_score -= 10
        model_explanations.append("Very high volatility. Fat tail risk is significant. GBM may understate extremes.")
    elif inputs.sigma > 0.50:
        model_score -= 5
        model_explanations.append("High volatility. Consider fat tail adjustment.")

    if inputs.sigma < 0.05:
        model_score -= 8
        model_explanations.append("Very low volatility input. Verify IV is current and correct.")

    if inputs.sigma == 0:
        model_score -= 5
        model_explanations.append("Zero volatility input. Verify this is intentional.")

    if inputs.mode == "REAL_WORLD":
        model_score -= 3
        model_explanations.append("Using real-world drift (CAPM). Drift estimate adds uncertainty vs risk-neutral.")

    prob = selected_probability
    if 0.40 <= prob <= 0.60:
        model_score -= 5
        model_explanations.append("Probability near 50%. Small model errors can flip the bet direction.")

    model_score = max(0, model_score)
    if not model_explanations:
        model_explanations.append("Model assumptions are reasonable for this scenario.")
    explanations.append(f"Model: {' '.join(model_explanations)}")

    time_score = max(0, min(25, time_score))
    distance_score = max(0, min(25, distance_score))
    simulation_score = max(0, min(25, simulation_score))
    model_score = max(0, min(25, model_score))

    total_score = time_score + distance_score + simulation_score + model_score
    total_score = max(0, min(100, total_score))
    label, color = _classify_total(total_score)

    if total_score < 50:
        warnings.append("Consider skipping this trade or reducing bet size significantly.")
    if time_score <= 10:
        warnings.append("Timeframe is problematic. Prefer weekly expiry contracts.")
    if distance_in_sigmas < 0.2:
        warnings.append("Price is extremely close to strike. This is nearly a coin flip.")
    if discrepancy > 0.05 and inputs.sigma != 0:
        warnings.append("Model outputs are inconsistent. Do not trust this estimate.")
    if inputs.sigma > 0.80:
        warnings.append("Extreme volatility. GBM likely underestimates tail probabilities.")

    return ConfidenceScore(
        total_score=total_score,
        time_score=time_score,
        distance_score=distance_score,
        simulation_score=simulation_score,
        model_score=model_score,
        label=label,
        color=color,
        explanations=explanations,
        warnings=warnings,
    )
