import pytest

from src.prob_engine import (
    ABOVE_STRIKE,
    BELOW_STRIKE,
    FINISH_ABOVE,
    NOT_AVAILABLE,
    TOUCH_ANYTIME,
    MarketInputs,
    SimulationConfig,
    analytical_gbm,
    build_session_probability_payload,
    normalize_trade_contract_metadata,
    select_directional_finish,
    select_directional_touch,
    select_primary_probability,
    simulate_gbm,
)


def _base_inputs() -> MarketInputs:
    return MarketInputs(
        S0=100.0,
        K=110.0,
        T=30.0 / 365.25,
        r=0.04,
        mu=0.08,
        sigma=0.25,
        mode="REAL_WORLD",
    )


def _base_sim_cfg() -> SimulationConfig:
    return SimulationConfig(n_paths=20_000, steps_per_day=12, seed=42, sample_paths=10)


def test_finish_above_selects_finish_probability() -> None:
    primary = select_primary_probability(FINISH_ABOVE, finish_probability=0.37, touch_probability=0.62)
    assert primary == pytest.approx(0.37)


def test_touch_anytime_selects_touch_probability() -> None:
    primary = select_primary_probability(TOUCH_ANYTIME, finish_probability=0.37, touch_probability=0.62)
    assert primary == pytest.approx(0.62)


def test_below_direction_inverts_finish_probability_and_ci() -> None:
    inputs = _base_inputs()
    cfg = _base_sim_cfg()
    analytical = analytical_gbm(inputs)
    simulated = simulate_gbm(inputs, cfg, use_bridge=True)

    finish_below, finish_below_sim = select_directional_finish(analytical, simulated, BELOW_STRIKE)

    assert finish_below == pytest.approx(1.0 - analytical.finish_above)
    assert finish_below_sim.value == pytest.approx(1.0 - simulated.finish.value)
    assert finish_below_sim.ci_low == pytest.approx(1.0 - simulated.finish.ci_high)
    assert finish_below_sim.ci_high == pytest.approx(1.0 - simulated.finish.ci_low)


def test_touch_probability_not_below_finish_for_above_case() -> None:
    inputs = _base_inputs()
    cfg = _base_sim_cfg()
    analytical = analytical_gbm(inputs)
    simulated = simulate_gbm(inputs, cfg, use_bridge=True)

    finish_prob, finish_sim = select_directional_finish(analytical, simulated, ABOVE_STRIKE)
    touch_prob, touch_sim = select_directional_touch(analytical, simulated, ABOVE_STRIKE)

    assert touch_prob >= finish_prob
    assert touch_sim.value >= finish_sim.value


def test_session_payload_stores_primary_probability() -> None:
    finish_payload = build_session_probability_payload(
        FINISH_ABOVE,
        ABOVE_STRIKE,
        finish_probability=0.41,
        touch_probability=0.73,
    )
    touch_payload = build_session_probability_payload(
        TOUCH_ANYTIME,
        ABOVE_STRIKE,
        finish_probability=0.41,
        touch_probability=0.73,
    )

    assert finish_payload["latest_model_probability"] == pytest.approx(0.41)
    assert touch_payload["latest_model_probability"] == pytest.approx(0.73)
    assert finish_payload["kelly_prefill_probability"] == pytest.approx(0.41)
    assert touch_payload["kelly_prefill_probability"] == pytest.approx(0.73)


def test_trade_record_includes_contract_type_field() -> None:
    raw_trade = {"id": "t1", "contract_type": FINISH_ABOVE, "contract_direction": ABOVE_STRIKE}
    normalized = normalize_trade_contract_metadata(raw_trade)

    assert "contract_type" in normalized
    assert normalized["contract_type"] == FINISH_ABOVE


def test_missing_contract_type_defaults_to_na() -> None:
    raw_trade = {"id": "t2"}
    normalized = normalize_trade_contract_metadata(raw_trade)

    assert normalized["contract_type"] == NOT_AVAILABLE
    assert normalized["contract_direction"] == NOT_AVAILABLE

