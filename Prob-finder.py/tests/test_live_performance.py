from __future__ import annotations

import pytest

from src.prob_engine import KellyInputs, MarketInputs, analytical_gbm, compute_kelly_recommendation
from src.prob_engine.live_performance import (
    batch_update_contracts,
    render_contract_row_html,
    should_refresh_ui,
)


def test_cached_analytical_gbm_matches_analytical_gbm() -> None:
    import app

    inputs = MarketInputs(
        S0=102.5,
        K=110.0,
        T=21.0 / 365.25,
        r=0.038,
        mu=0.0,
        sigma=0.41,
        mode="RISK_NEUTRAL",
    )
    expected = analytical_gbm(inputs)

    finish_above, touch_anytime = app.cached_analytical_gbm(
        S0=inputs.S0,
        K=inputs.K,
        T=inputs.T,
        r=inputs.r,
        sigma=inputs.sigma,
        mode=inputs.mode,
    )

    assert finish_above == pytest.approx(expected.finish_above, rel=1e-12, abs=1e-12)
    assert touch_anytime == pytest.approx(expected.touch_anytime, rel=1e-12, abs=1e-12)


def test_batch_update_kelly_matches_individual_kelly() -> None:
    markets = [
        {
            "contract_id": "c1",
            "question": "BTC above 100k",
            "target_price": 100000.0,
            "strike_key": "100000",
            "snapshot": {"yes_ask": 0.44, "no_ask": 0.59, "yes_price": 0.43, "spread": 0.02},
            "target_meta": {"target_price": 100000.0},
        },
        {
            "contract_id": "c2",
            "question": "BTC above 120k",
            "target_price": 120000.0,
            "strike_key": "120000",
            "snapshot": {"yes_ask": 0.24, "no_ask": 0.78, "yes_price": 0.25, "spread": 0.03},
            "target_meta": {"target_price": 120000.0},
        },
    ]

    precomputed = {"100000": 0.58, "120000": 0.31}
    results = batch_update_contracts(
        markets=markets,
        spot_price=103000.0,
        iv_map={"100000": 42.0, "120000": 45.0},
        ws_prices={},
        bankroll=2000.0,
        kelly_fraction=0.5,
        risk_free_rate=0.04,
        T=14.0 / 365.25,
        precomputed_model_probs=precomputed,
    )

    assert len(results) == 2

    for row in results:
        model = float(row["model_probability"])
        yes_ask = float(row["implied_yes_prob"])
        no_ask = float(row["no_ask_price"])
        kelly = compute_kelly_recommendation(
            KellyInputs(
                your_probability=model,
                market_probability=yes_ask,
                no_market_probability=no_ask,
                bankroll=2000.0,
                kelly_fraction=0.5,
            )
        )

        assert row["kelly_direction"] == kelly.recommended_direction
        assert float(row["kelly_bet_dollars"] or 0.0) == pytest.approx(
            float(kelly.recommended_bet_dollars),
            abs=1e-9,
        )


def test_should_refresh_ui_debounce_logic() -> None:
    new_prices = {"token-1": {"best_ask": 0.512}}
    old_prices = {"token-1": {"best_ask": 0.510}}

    assert (
        should_refresh_ui(
            new_prices,
            old_prices,
            last_refresh_ts=100.0,
            now_ts=100.5,
            min_interval=1.0,
            min_price_change=0.001,
        )
        is False
    )

    assert (
        should_refresh_ui(
            new_prices,
            old_prices,
            last_refresh_ts=100.0,
            now_ts=101.2,
            min_interval=1.0,
            min_price_change=0.01,
        )
        is False
    )

    assert (
        should_refresh_ui(
            new_prices,
            old_prices,
            last_refresh_ts=100.0,
            now_ts=101.2,
            min_interval=1.0,
            min_price_change=0.001,
        )
        is True
    )


def test_compact_html_rendering() -> None:
    html = render_contract_row_html(
        {
            "question": "Will BTC close > 100k <script>alert(1)</script>",
            "yes_ask": 0.44,
            "no_ask": 0.57,
            "spread": 0.02,
            "model_probability": 0.61,
            "best_edge": 0.11,
            "kelly_bet_dollars": 123.45,
        }
    )

    assert "live-contract-row" in html
    assert "YES:" in html
    assert "Model:" in html
    assert "Edge:" in html
    assert "$123.45" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
