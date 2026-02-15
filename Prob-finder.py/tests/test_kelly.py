import pytest

from src.prob_engine import KellyInputs, compute_kelly_recommendation


def test_yes_recommendation_with_cap() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.65,
            market_probability=0.50,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    assert rec.recommended_direction == "YES"
    assert rec.capped_fraction == pytest.approx(0.05)
    assert rec.recommended_bet_dollars == pytest.approx(50.0)
    assert rec.risk_level_color == "green"
    assert rec.warnings == []


def test_no_recommendation_when_no_side_has_better_ev() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.20,
            market_probability=0.45,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    assert rec.recommended_direction == "NO"
    assert rec.expected_value_per_dollar > 0.0
    assert rec.edge_percentage >= 0.08


def test_no_bet_when_edge_below_threshold() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.54,
            market_probability=0.50,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    assert rec.recommended_direction == "NO BET"
    assert rec.reason == "edge_below_threshold"
    assert rec.risk_level_color == "red"


def test_no_bet_when_ev_non_positive() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.50,
            market_probability=0.50,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    assert rec.recommended_direction == "NO BET"
    assert rec.reason == "non_positive_ev"


def test_fractional_kelly_scales_with_fraction_input() -> None:
    rec_half = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.60,
            market_probability=0.30,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )
    rec_tenth = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.60,
            market_probability=0.30,
            bankroll=1000.0,
            kelly_fraction=0.1,
        )
    )

    assert rec_tenth.full_kelly_fraction == pytest.approx(rec_half.full_kelly_fraction)
    assert rec_tenth.fractional_kelly_fraction == pytest.approx(rec_half.full_kelly_fraction * 0.1)
    assert rec_tenth.recommended_bet_dollars <= rec_half.recommended_bet_dollars


def test_color_classification_yellow_for_small_positive_fraction() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.13,
            market_probability=0.05,
            bankroll=1000.0,
            kelly_fraction=0.1,
        )
    )

    assert rec.recommended_direction == "YES"
    assert 0.0 < rec.capped_fraction < 0.025
    assert rec.risk_level_color == "yellow"


def test_formula_consistency_fixed_example() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.60,
            market_probability=0.40,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    # YES side expected values for p=0.6 and b=(1/0.4)-1 = 1.5:
    # EV = 0.6*1.5 - 0.4 = 0.5
    # Kelly = 0.5 / 1.5 = 0.333333...
    assert rec.yes.ev_per_dollar == pytest.approx(0.5)
    assert rec.yes.full_kelly_fraction == pytest.approx(1.0 / 3.0)


def test_explicit_no_probability_is_used_for_pricing() -> None:
    rec = compute_kelly_recommendation(
        KellyInputs(
            your_probability=0.30,
            market_probability=0.35,
            no_market_probability=0.60,
            bankroll=1000.0,
            kelly_fraction=0.5,
        )
    )

    assert rec.yes.price_used == pytest.approx(0.35)
    assert rec.no.price_used == pytest.approx(0.60)
    assert rec.recommended_direction == "NO"
    assert rec.no.edge == pytest.approx(0.10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"your_probability": -0.1, "market_probability": 0.5, "bankroll": 1000.0, "kelly_fraction": 0.5},
        {"your_probability": 0.5, "market_probability": 1.0, "bankroll": 1000.0, "kelly_fraction": 0.5},
        {"your_probability": 0.5, "market_probability": 0.5, "no_market_probability": 1.0, "bankroll": 1000.0, "kelly_fraction": 0.5},
        {"your_probability": 0.5, "market_probability": 0.5, "bankroll": 0.0, "kelly_fraction": 0.5},
        {"your_probability": 0.5, "market_probability": 0.5, "bankroll": 1000.0, "kelly_fraction": 0.05},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs) -> None:
    with pytest.raises(ValueError):
        compute_kelly_recommendation(KellyInputs(**kwargs))
