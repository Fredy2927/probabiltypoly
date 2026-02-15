import pytest

from src.prob_engine import (
    MarketInputs,
    ProbabilityEstimate,
    AnalyticalResult,
    SimulationResult,
    compute_confidence,
)


def _sim_result(finish_value: float, std_error: float, ci_low: float, ci_high: float) -> SimulationResult:
    finish = ProbabilityEstimate(value=finish_value, std_error=std_error, ci_low=ci_low, ci_high=ci_high)
    touch = ProbabilityEstimate(value=min(1.0, finish_value + 0.1), std_error=std_error, ci_low=ci_low, ci_high=ci_high)
    return SimulationResult(finish=finish, touch=touch)


def test_ideal_scenario_scores_high() -> None:
    inputs = MarketInputs(S0=100.0, K=110.0, T=7.0 / 365.25, r=0.04, mu=0.08, sigma=0.25, mode="RISK_NEUTRAL")
    analytical = AnalyticalResult(finish_above=0.72, touch_anytime=0.84)
    simulated = _sim_result(0.71, 0.004, 0.70, 0.72)

    score = compute_confidence(inputs, analytical, simulated)
    assert score.total_score >= 80


def test_short_expiry_has_low_time_score() -> None:
    inputs = MarketInputs(S0=100.0, K=101.0, T=0.4 / 365.25, r=0.04, mu=0.08, sigma=0.2, mode="RISK_NEUTRAL")
    score = compute_confidence(inputs, AnalyticalResult(0.51, 0.6), _sim_result(0.50, 0.01, 0.49, 0.51))
    assert score.time_score <= 10


def test_large_discrepancy_reduces_simulation_score() -> None:
    inputs = MarketInputs(S0=100.0, K=108.0, T=5.0 / 365.25, r=0.04, mu=0.08, sigma=0.3, mode="RISK_NEUTRAL")
    score = compute_confidence(inputs, AnalyticalResult(0.85, 0.9), _sim_result(0.70, 0.012, 0.66, 0.75))
    assert score.simulation_score <= 10


def test_extreme_volatility_reduces_model_score() -> None:
    inputs = MarketInputs(S0=100.0, K=120.0, T=10.0 / 365.25, r=0.04, mu=0.08, sigma=0.90, mode="RISK_NEUTRAL")
    score = compute_confidence(inputs, AnalyticalResult(0.63, 0.8), _sim_result(0.62, 0.007, 0.60, 0.64))
    assert score.model_score < 25


def test_label_color_mapping_matches_total() -> None:
    inputs = MarketInputs(S0=100.0, K=100.0, T=7.0 / 365.25, r=0.04, mu=0.08, sigma=0.25, mode="RISK_NEUTRAL")
    analytical = AnalyticalResult(finish_above=0.5, touch_anytime=0.7)
    simulated = _sim_result(0.5, 0.001, 0.499, 0.501)
    score = compute_confidence(inputs, analytical, simulated)

    total = score.total_score
    if total >= 75:
        expected = ("High", "green")
    elif total >= 50:
        expected = ("Medium", "yellow")
    elif total >= 25:
        expected = ("Low", "orange")
    else:
        expected = ("Very Low", "red")
    actual = (score.label, score.color)
    assert actual == expected
    assert 0 <= score.total_score <= 100
    assert 0 <= score.time_score <= 25
    assert 0 <= score.distance_score <= 25
    assert 0 <= score.simulation_score <= 25
    assert 0 <= score.model_score <= 25


def test_warnings_populate_for_bad_scenario() -> None:
    inputs = MarketInputs(S0=100.0, K=100.05, T=0.2 / 365.25, r=0.04, mu=0.08, sigma=0.95, mode="REAL_WORLD")
    score = compute_confidence(inputs, AnalyticalResult(0.55, 0.7), _sim_result(0.47, 0.02, 0.40, 0.54))
    assert len(score.warnings) > 0
    assert any("coin flip" in warning.lower() or "skip" in warning.lower() for warning in score.warnings)


def test_zero_time_returns_hard_fail_result() -> None:
    inputs = MarketInputs(S0=100.0, K=100.0, T=0.0, r=0.04, mu=0.08, sigma=0.3, mode="RISK_NEUTRAL")
    score = compute_confidence(inputs, AnalyticalResult(0.5, 0.6), _sim_result(0.5, 0.01, 0.49, 0.51))
    assert score.total_score == 0
    assert score.label == "Very Low"
    assert score.color == "red"
    assert "Invalid or expired time horizon." in score.explanations
    assert any("Do not trade" in warning for warning in score.warnings)


def test_zero_sigma_behavior_applies_expected_rules() -> None:
    inputs = MarketInputs(S0=100.0, K=110.0, T=7.0 / 365.25, r=0.04, mu=0.08, sigma=0.0, mode="RISK_NEUTRAL")
    score = compute_confidence(inputs, AnalyticalResult(1.0, 1.0), _sim_result(1.0, 0.0, 1.0, 1.0))
    assert score.simulation_score == 25
    assert score.distance_score == 12
    assert score.model_score <= 20
    assert any("Zero volatility input" in explanation for explanation in score.explanations)


def test_primary_probability_override_changes_model_score_near_50_penalty() -> None:
    inputs = MarketInputs(S0=100.0, K=110.0, T=7.0 / 365.25, r=0.04, mu=0.08, sigma=0.2, mode="RISK_NEUTRAL")
    analytical = AnalyticalResult(finish_above=0.80, touch_anytime=0.50)
    finish = ProbabilityEstimate(value=0.80, std_error=0.005, ci_low=0.79, ci_high=0.81)
    touch = ProbabilityEstimate(value=0.50, std_error=0.005, ci_low=0.49, ci_high=0.51)
    simulated = SimulationResult(finish=finish, touch=touch)

    baseline = compute_confidence(inputs, analytical, simulated)
    overridden = compute_confidence(
        inputs,
        analytical,
        simulated,
        primary_probability=analytical.touch_anytime,
        primary_simulation_estimate=touch,
    )

    assert baseline.model_score - overridden.model_score >= 5
