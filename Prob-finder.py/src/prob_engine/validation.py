from __future__ import annotations

from .types import MarketInputs, SimulationConfig


def validate_inputs(inputs: MarketInputs, sim_cfg: SimulationConfig) -> None:
    errors = []

    if inputs.S0 <= 0:
        errors.append("Current price (S0) must be greater than 0.")
    if inputs.K <= 0:
        errors.append("Target price (K) must be greater than 0.")
    if inputs.T <= 0:
        errors.append("Time horizon (T) must be greater than 0.")
    if inputs.sigma < 0:
        errors.append("Volatility (sigma) cannot be negative.")
    if inputs.mode not in {"RISK_NEUTRAL", "REAL_WORLD"}:
        errors.append("Mode must be either 'RISK_NEUTRAL' or 'REAL_WORLD'.")

    if sim_cfg.n_paths < 1000:
        errors.append("Simulation paths (n_paths) must be at least 1000.")
    if sim_cfg.steps_per_day < 1:
        errors.append("steps_per_day must be at least 1.")
    if sim_cfg.sample_paths < 1:
        errors.append("sample_paths must be at least 1.")

    if errors:
        raise ValueError(" ".join(errors))
