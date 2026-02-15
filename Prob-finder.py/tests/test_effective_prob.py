from __future__ import annotations

import pytest

import src.prob_engine.polymarket_live as pml


def test_breakeven_and_rr_calculation() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.55,
        yes_ask=0.57,
        no_bid=0.43,
        no_ask=0.45,
        model_probability=0.60,
    )

    assert eff.breakeven_prob_yes == pytest.approx(0.57)
    assert eff.breakeven_prob_no == pytest.approx(0.45)
    assert eff.effective_prob_buy_yes == pytest.approx(0.57)
    assert eff.effective_prob_buy_no == pytest.approx(0.45)
    assert eff.effective_rr_yes == pytest.approx((1.0 - 0.57) / 0.57)
    assert eff.effective_rr_no == pytest.approx((1.0 - 0.45) / 0.45)


def test_edge_positive_when_model_above_yes_ask() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.55,
        yes_ask=0.57,
        no_bid=0.43,
        no_ask=0.45,
        model_probability=0.70,
    )

    assert eff.edge_if_buy_yes is not None
    assert eff.edge_if_buy_yes > 0.0


def test_edge_negative_when_model_below_yes_ask() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.55,
        yes_ask=0.57,
        no_bid=0.43,
        no_ask=0.45,
        model_probability=0.50,
    )

    assert eff.edge_if_buy_yes is not None
    assert eff.edge_if_buy_yes < 0.0


@pytest.mark.parametrize(
    "model_probability,yes_bid,yes_ask,no_bid,no_ask,expected",
    [
        (0.72, 0.55, 0.57, 0.43, 0.45, "BUY YES"),
        (0.25, 0.63, 0.65, 0.28, 0.30, "BUY NO"),
        (0.62, 0.55, 0.57, 0.43, 0.45, "NO EDGE after spread"),
    ],
)
def test_recommended_action_logic(
    model_probability: float,
    yes_bid: float,
    yes_ask: float,
    no_bid: float,
    no_ask: float,
    expected: str,
) -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        model_probability=model_probability,
    )
    assert eff.recommended_action == expected


def test_spread_impact_calculation() -> None:
    impact = pml.calculate_spread_impact_pct(yes_bid=0.55, yes_ask=0.57, mid_price=0.56)
    assert impact == pytest.approx((0.02 / 0.56) * 100.0)


def test_zero_spread() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.50,
        yes_ask=0.50,
        no_bid=0.50,
        no_ask=0.50,
        model_probability=0.50,
    )
    assert eff.spread_yes == pytest.approx(0.0)
    assert eff.spread_no == pytest.approx(0.0)
    assert pml.calculate_spread_impact_pct(yes_bid=0.50, yes_ask=0.50, mid_price=0.50) == pytest.approx(0.0)


def test_very_wide_spread() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.20,
        yes_ask=0.80,
        no_bid=0.20,
        no_ask=0.80,
        model_probability=0.50,
    )
    assert eff.spread_yes == pytest.approx(0.60)
    assert eff.spread_no == pytest.approx(0.60)
    assert pml.calculate_spread_impact_pct(yes_bid=0.20, yes_ask=0.80, mid_price=0.50) == pytest.approx(120.0)


def test_model_probability_none_no_crash() -> None:
    eff = pml.calculate_effective_probability(
        yes_bid=0.55,
        yes_ask=0.57,
        no_bid=0.43,
        no_ask=0.45,
        model_probability=None,
    )
    assert eff.model_probability is None
    assert eff.edge_if_buy_yes is None
    assert eff.edge_if_buy_no is None
    assert eff.recommended_action is None


def test_detect_asset_class_crypto() -> None:
    detected = pml.detect_asset_class("Will Bitcoin be above $120k on Friday?")
    assert detected["asset_class"] == "crypto"
    assert detected["range_pct"] == 30
    assert detected["detected_from"] in {"bitcoin", "btc", "crypto"}


def test_detect_asset_class_unknown_default() -> None:
    detected = pml.detect_asset_class("Who wins this election market?")
    assert detected["asset_class"] == "unknown"
    assert detected["range_pct"] == 20
    assert detected["label"] == "Unknown Asset (±20%)"
