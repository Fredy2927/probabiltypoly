from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class MarketInputs:
    S0: float
    K: float
    T: float
    r: float
    mu: float
    sigma: float
    mode: str

    def get_drift(self) -> float:
        if self.mode == "RISK_NEUTRAL":
            return self.r
        return self.mu


@dataclass(frozen=True)
class SimulationConfig:
    n_paths: int
    steps_per_day: int
    seed: int = 42
    sample_paths: int = 100


@dataclass(frozen=True)
class ProbabilityEstimate:
    value: float
    std_error: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class AnalyticalResult:
    finish_above: float
    touch_anytime: float


@dataclass
class SimulationResult:
    finish: ProbabilityEstimate
    touch: ProbabilityEstimate
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    plot_paths: Optional[np.ndarray] = None
    plot_touch_hits: Optional[np.ndarray] = None
