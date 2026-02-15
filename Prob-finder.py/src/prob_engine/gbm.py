from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.stats as stats

from .types import (
    DAYS_PER_YEAR,
    AnalyticalResult,
    MarketInputs,
    ProbabilityEstimate,
    SimulationConfig,
    SimulationResult,
)
from .validation import validate_inputs


def _clamp_probability(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def _estimate_probability(hits: np.ndarray) -> ProbabilityEstimate:
    n = int(hits.size)
    if n <= 0:
        return ProbabilityEstimate(value=0.0, std_error=0.0, ci_low=0.0, ci_high=0.0)

    p = float(np.mean(hits))
    se = float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
    z = 1.96
    ci_low = _clamp_probability(p - z * se)
    ci_high = _clamp_probability(p + z * se)
    return ProbabilityEstimate(
        value=_clamp_probability(p),
        std_error=se,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def _deterministic_probabilities(inputs: MarketInputs) -> Tuple[float, float]:
    drift = inputs.get_drift()
    terminal = inputs.S0 * np.exp(drift * inputs.T)
    finish = 1.0 if terminal >= inputs.K else 0.0

    if inputs.K <= inputs.S0:
        touch = 1.0
    elif drift > 0 and terminal >= inputs.K:
        touch = 1.0
    else:
        touch = 0.0

    return finish, touch


def analytical_gbm(inputs: MarketInputs) -> AnalyticalResult:
    sigma = inputs.sigma
    if sigma == 0:
        finish, touch = _deterministic_probabilities(inputs)
        return AnalyticalResult(finish_above=finish, touch_anytime=touch)

    drift = inputs.get_drift()
    mu_adj = drift - 0.5 * sigma**2
    sqrt_T = np.sqrt(inputs.T)
    ln_ratio = np.log(inputs.K / inputs.S0)

    d2 = (-ln_ratio + mu_adj * inputs.T) / (sigma * sqrt_T)
    prob_finish = _clamp_probability(float(stats.norm.cdf(d2)))

    if ln_ratio <= 0:
        prob_touch = 1.0
    else:
        d1_touch = (-ln_ratio + mu_adj * inputs.T) / (sigma * sqrt_T)
        d2_touch = (-ln_ratio - mu_adj * inputs.T) / (sigma * sqrt_T)
        exponent = np.clip((2.0 * mu_adj * ln_ratio) / (sigma**2), -700.0, 700.0)
        term2 = float(np.exp(exponent) * stats.norm.cdf(d2_touch))
        prob_touch = _clamp_probability(float(stats.norm.cdf(d1_touch) + term2))

    return AnalyticalResult(
        finish_above=prob_finish,
        touch_anytime=prob_touch,
    )


def simulate_gbm(
    inputs: MarketInputs,
    sim_cfg: SimulationConfig,
    use_bridge: bool = True,
) -> SimulationResult:
    validate_inputs(inputs, sim_cfg)

    if inputs.sigma == 0:
        finish, touch = _deterministic_probabilities(inputs)
        fixed_estimate_finish = ProbabilityEstimate(finish, 0.0, finish, finish)
        fixed_estimate_touch = ProbabilityEstimate(touch, 0.0, touch, touch)
        return SimulationResult(
            finish=fixed_estimate_finish,
            touch=fixed_estimate_touch,
            diagnostics={
                "n_paths": sim_cfg.n_paths,
                "total_steps": int(max(10, np.ceil(inputs.T * DAYS_PER_YEAR * sim_cfg.steps_per_day))),
                "seed": sim_cfg.seed,
                "steps_per_day": sim_cfg.steps_per_day,
                "use_bridge": use_bridge,
                "touch_discrete": touch,
                "touch_bias_adjustment": 0.0,
                "finish_ci_width": 0.0,
                "touch_ci_width": 0.0,
            },
            plot_paths=None,
            plot_touch_hits=None,
        )

    n_paths = sim_cfg.n_paths
    total_steps = int(max(10, np.ceil(inputs.T * DAYS_PER_YEAR * sim_cfg.steps_per_day)))
    dt = inputs.T / total_steps
    sigma = inputs.sigma
    sigma_sq = sigma**2
    rng = np.random.default_rng(sim_cfg.seed)

    drift = inputs.get_drift()
    drift_step = (drift - 0.5 * sigma_sq) * dt
    vol_step = sigma * np.sqrt(dt)
    target_log = np.log(inputs.K / inputs.S0)

    sample_paths = min(sim_cfg.sample_paths, n_paths)
    sampled_prices = np.empty((total_steps + 1, sample_paths), dtype=float)
    sampled_prices[0, :] = inputs.S0

    x_prev = np.zeros(n_paths, dtype=float)
    hit_touch_discrete = x_prev >= target_log
    hit_touch = hit_touch_discrete.copy()

    for step_idx in range(total_steps):
        z = rng.normal(0.0, 1.0, n_paths)
        x_next = x_prev + drift_step + vol_step * z

        endpoint_hit = (x_prev >= target_log) | (x_next >= target_log)
        hit_touch_discrete |= endpoint_hit
        step_hit = endpoint_hit.copy()

        if use_bridge:
            mask = (~endpoint_hit) & (target_log > x_prev) & (target_log > x_next)
            if np.any(mask):
                expo = -2.0 * (target_log - x_prev[mask]) * (target_log - x_next[mask]) / (sigma_sq * dt)
                cross_prob = np.exp(np.clip(expo, -700.0, 0.0))
                step_hit[mask] = rng.random(np.count_nonzero(mask)) < cross_prob

        hit_touch |= step_hit
        x_prev = x_next

        sampled_prices[step_idx + 1, :] = inputs.S0 * np.exp(x_next[:sample_paths])

    hit_finish = x_prev >= target_log
    finish_est = _estimate_probability(hit_finish)
    touch_est = _estimate_probability(hit_touch)
    touch_discrete_est = _estimate_probability(hit_touch_discrete)

    return SimulationResult(
        finish=finish_est,
        touch=touch_est,
        diagnostics={
            "n_paths": n_paths,
            "total_steps": total_steps,
            "seed": sim_cfg.seed,
            "steps_per_day": sim_cfg.steps_per_day,
            "use_bridge": use_bridge,
            "touch_discrete": touch_discrete_est.value,
            "touch_bias_adjustment": touch_est.value - touch_discrete_est.value,
            "finish_ci_width": finish_est.ci_high - finish_est.ci_low,
            "touch_ci_width": touch_est.ci_high - touch_est.ci_low,
        },
        plot_paths=sampled_prices,
        plot_touch_hits=hit_touch[:sample_paths],
    )


def simulate_gbm_lean(
    inputs: MarketInputs,
    sim_cfg: SimulationConfig,
) -> Tuple[float, float]:
    validate_inputs(inputs, sim_cfg)

    if inputs.sigma == 0:
        return _deterministic_probabilities(inputs)

    n_paths = sim_cfg.n_paths
    total_steps = int(max(10, np.ceil(inputs.T * DAYS_PER_YEAR * sim_cfg.steps_per_day)))
    dt = inputs.T / total_steps

    current = np.full(n_paths, float(inputs.S0), dtype=float)
    running_max = current.copy()

    drift_dt = (inputs.get_drift() - 0.5 * (inputs.sigma**2)) * dt
    vol_sqrt_dt = inputs.sigma * np.sqrt(dt)
    rng = np.random.default_rng(sim_cfg.seed)

    for _ in range(total_steps):
        z = rng.standard_normal(n_paths)
        current = current * np.exp(drift_dt + vol_sqrt_dt * z)
        running_max = np.maximum(running_max, current)

    finish_above = float(np.mean(current >= float(inputs.K)))
    touch_above = float(np.mean(running_max >= float(inputs.K)))
    return finish_above, touch_above
