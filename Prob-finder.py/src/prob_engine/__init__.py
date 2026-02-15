from .confidence import ConfidenceScore, compute_confidence
from .contract_logic import (
    ABOVE_STRIKE,
    BELOW_STRIKE,
    CONTRACT_DIRECTION_VALUES,
    CONTRACT_TYPE_VALUES,
    FINISH_ABOVE,
    NOT_AVAILABLE,
    TOUCH_ANYTIME,
    build_primary_probability_source,
    build_session_probability_payload,
    invert_probability_estimate,
    mirrored_inputs_for_below_touch,
    normalize_contract_direction,
    normalize_contract_type,
    normalize_trade_contract_metadata,
    probability_event_label,
    select_directional_finish,
    select_directional_touch,
    select_primary_estimate,
    select_primary_probability,
)
from .gbm import analytical_gbm, simulate_gbm, simulate_gbm_lean
from .kelly import KellyInputs, KellyRecommendation, KellySideBreakdown, compute_kelly_recommendation
from .risk_free import (
    RiskFreeRateError,
    RiskFreeRateResult,
    resolve_risk_free_rate,
    risk_free_result_to_dict,
    select_rate_from_yields,
)
from .iv_fetcher import (
    IVFetchResult,
    ATMOptions,
    OptionChainEntry,
    calculate_iv_from_chain,
    get_available_expiries,
    fetch_option_chain,
    find_atm_options,
    find_closest_expiry,
)
from .volatility import OptionIVResult, fetch_target_iv_percent
from .types import (
    AnalyticalResult,
    MarketInputs,
    ProbabilityEstimate,
    SimulationConfig,
    SimulationResult,
)
from .validation import validate_inputs

try:
    from .polymarket import (
        FILTER_PRESETS,
        MarketFilter,
        fetch_market_by_id,
        fetch_markets_for_event,
        fetch_markets_for_event_url,
        fetch_markets,
        filter_markets,
        get_orderbook,
        parse_market_prices,
        search_markets,
    )
except Exception:
    FILTER_PRESETS = {}
    MarketFilter = None

    def _missing_polymarket(*args, **kwargs):
        raise ImportError("Polymarket module is unavailable in this environment.")

    fetch_market_by_id = _missing_polymarket
    fetch_markets_for_event = _missing_polymarket
    fetch_markets_for_event_url = _missing_polymarket
    fetch_markets = _missing_polymarket
    filter_markets = _missing_polymarket
    get_orderbook = _missing_polymarket
    parse_market_prices = _missing_polymarket
    search_markets = _missing_polymarket

try:
    from .polymarket_live import (
        ASSET_RANGES,
        EffectiveProbability,
        calculate_effective_probability,
        calculate_spread_impact_pct,
        detect_asset_class,
        extract_target_price,
        fetch_event_markets,
        fetch_orderbook,
        parse_polymarket_url,
    )
except Exception:
    def _missing_polymarket_live(*args, **kwargs):
        raise ImportError("Polymarket live module is unavailable in this environment.")

    extract_target_price = _missing_polymarket_live
    fetch_event_markets = _missing_polymarket_live
    fetch_orderbook = _missing_polymarket_live
    parse_polymarket_url = _missing_polymarket_live
    detect_asset_class = _missing_polymarket_live
    calculate_effective_probability = _missing_polymarket_live
    calculate_spread_impact_pct = _missing_polymarket_live
    ASSET_RANGES = {}
    EffectiveProbability = None

try:
    from .polymarket_ws import PolymarketWebSocket
except Exception:
    class _MissingPolymarketWebSocket:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            raise ImportError(
                "Polymarket websocket module is unavailable in this environment."
            )

    PolymarketWebSocket = _MissingPolymarketWebSocket

__all__ = [
    "ABOVE_STRIKE",
    "AnalyticalResult",
    "BELOW_STRIKE",
    "ConfidenceScore",
    "CONTRACT_DIRECTION_VALUES",
    "CONTRACT_TYPE_VALUES",
    "FINISH_ABOVE",
    "MarketInputs",
    "NOT_AVAILABLE",
    "ProbabilityEstimate",
    "SimulationConfig",
    "SimulationResult",
    "TOUCH_ANYTIME",
    "ASSET_RANGES",
    "EffectiveProbability",
    "analytical_gbm",
    "build_primary_probability_source",
    "build_session_probability_payload",
    "invert_probability_estimate",
    "KellyInputs",
    "KellyRecommendation",
    "KellySideBreakdown",
    "FILTER_PRESETS",
    "MarketFilter",
    "RiskFreeRateError",
    "RiskFreeRateResult",
    "compute_confidence",
    "compute_kelly_recommendation",
    "fetch_market_by_id",
    "fetch_markets_for_event",
    "fetch_markets_for_event_url",
    "fetch_markets",
    "fetch_event_markets",
    "fetch_orderbook",
    "filter_markets",
    "get_orderbook",
    "extract_target_price",
    "detect_asset_class",
    "calculate_effective_probability",
    "calculate_spread_impact_pct",
    "mirrored_inputs_for_below_touch",
    "normalize_contract_direction",
    "normalize_contract_type",
    "normalize_trade_contract_metadata",
    "parse_market_prices",
    "parse_polymarket_url",
    "PolymarketWebSocket",
    "probability_event_label",
    "resolve_risk_free_rate",
    "risk_free_result_to_dict",
    "search_markets",
    "select_directional_finish",
    "select_directional_touch",
    "select_primary_estimate",
    "select_primary_probability",
    "select_rate_from_yields",
    "simulate_gbm",
    "simulate_gbm_lean",
    "validate_inputs",
    "IVFetchResult",
    "ATMOptions",
    "OptionChainEntry",
    "calculate_iv_from_chain",
    "get_available_expiries",
    "fetch_option_chain",
    "find_atm_options",
    "find_closest_expiry",
    "OptionIVResult",
    "fetch_target_iv_percent",
]
