import pytest

from src.prob_engine import MarketInputs, SimulationConfig, analytical_gbm, simulate_gbm, validate_inputs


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


def _base_sim_cfg(seed: int = 42) -> SimulationConfig:
    return SimulationConfig(n_paths=20_000, steps_per_day=7, seed=seed, sample_paths=100)


def test_validate_rejects_invalid_inputs() -> None:
    bad_inputs = MarketInputs(S0=0.0, K=-1.0, T=0.0, r=0.04, mu=0.08, sigma=-0.1, mode="BAD")
    bad_cfg = SimulationConfig(n_paths=999, steps_per_day=0, seed=42, sample_paths=0)

    with pytest.raises(ValueError):
        validate_inputs(bad_inputs, bad_cfg)


def test_zero_volatility_is_safe_and_deterministic() -> None:
    inputs = MarketInputs(S0=100.0, K=110.0, T=10.0 / 365.25, r=0.04, mu=0.08, sigma=0.0, mode="REAL_WORLD")
    cfg = _base_sim_cfg()

    analytical = analytical_gbm(inputs)
    simulated = simulate_gbm(inputs, cfg, use_bridge=True)

    assert analytical.finish_above in (0.0, 1.0)
    assert analytical.touch_anytime in (0.0, 1.0)
    assert simulated.finish.std_error == 0.0
    assert simulated.touch.std_error == 0.0
    assert simulated.finish.value == simulated.finish.ci_low == simulated.finish.ci_high
    assert simulated.touch.value == simulated.touch.ci_low == simulated.touch.ci_high


def test_probability_bounds_and_touch_not_below_finish() -> None:
    inputs = _base_inputs()
    cfg = _base_sim_cfg()

    analytical = analytical_gbm(inputs)
    simulated = simulate_gbm(inputs, cfg, use_bridge=True)

    assert 0.0 <= analytical.finish_above <= 1.0
    assert 0.0 <= analytical.touch_anytime <= 1.0
    assert 0.0 <= simulated.finish.value <= 1.0
    assert 0.0 <= simulated.touch.value <= 1.0
    assert simulated.touch.value >= simulated.finish.value


def test_seed_reproducibility() -> None:
    inputs = _base_inputs()
    cfg_a = _base_sim_cfg(seed=123)
    cfg_b = _base_sim_cfg(seed=123)

    res_a = simulate_gbm(inputs, cfg_a, use_bridge=True)
    res_b = simulate_gbm(inputs, cfg_b, use_bridge=True)

    assert res_a.finish.value == res_b.finish.value
    assert res_a.touch.value == res_b.touch.value
    assert res_a.finish.std_error == res_b.finish.std_error
    assert res_a.touch.std_error == res_b.touch.std_error


def test_brownian_bridge_adjustment_is_not_lower_than_discrete() -> None:
    inputs = _base_inputs()
    cfg = _base_sim_cfg(seed=99)

    bridge = simulate_gbm(inputs, cfg, use_bridge=True)
    naive = simulate_gbm(inputs, cfg, use_bridge=False)

    assert bridge.touch.value >= naive.touch.value
