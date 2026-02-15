import json
import logging
import math
import os
import re
import sys
import html
import threading
import time as time_module
import uuid
from functools import wraps
from dataclasses import asdict
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.prob_engine.saved_markets import (
    delete_market as delete_saved_market_file,
    load_saved_markets as load_saved_markets_file,
    save_market as save_saved_market_file,
    update_last_used as update_saved_market_last_used_file,
)

DEBUG_LOG_ENABLED = os.getenv("APP_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
LIVE_DEBUG_ENABLED = os.getenv("LIVE_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
LIVE_TERMINAL_DEBUG_ENABLED = os.getenv("LIVE_TERMINAL_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}
_app_log_level_name = os.getenv("APP_LOG_LEVEL", "").strip().upper()
if not _app_log_level_name:
    _app_log_level_name = "INFO" if (DEBUG_LOG_ENABLED or LIVE_DEBUG_ENABLED or LIVE_TERMINAL_DEBUG_ENABLED) else "WARNING"
APP_LOG_LEVEL = getattr(logging, _app_log_level_name, logging.WARNING)

_root_logger = logging.getLogger()
if not _root_logger.handlers:
    logging.basicConfig(
        level=APP_LOG_LEVEL,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
else:
    _root_logger.setLevel(APP_LOG_LEVEL)

LOGGER = logging.getLogger("prob_finder")
LOGGER.setLevel(APP_LOG_LEVEL)
logger = LOGGER
_DEBUG_LAST_EVENT_SIG: Optional[str] = None
_DEBUG_LAST_EVENT_TS: float = 0.0
_LIVE_DEBUG_LAST_EVENT_TS: Dict[str, float] = {}

try:
    import yfinance as yf

    YFINANCE_AVAILABLE = True
    YFINANCE_IMPORT_ERROR = ""
except Exception as exc:
    yf = None
    YFINANCE_AVAILABLE = False
    YFINANCE_IMPORT_ERROR = str(exc)

try:
    from src.prob_engine import (
        ABOVE_STRIKE,
        BELOW_STRIKE,
        FINISH_ABOVE,
        NOT_AVAILABLE,
        TOUCH_ANYTIME,
        ConfidenceScore,
        KellyInputs,
        build_session_probability_payload,
        mirrored_inputs_for_below_touch,
        normalize_contract_direction,
        normalize_contract_type,
        normalize_trade_contract_metadata,
        probability_event_label,
        RiskFreeRateError,
        compute_confidence,
        compute_kelly_recommendation,
        calculate_iv_from_chain,
        get_available_expiries,
        fetch_target_iv_percent,
        analytical_gbm,
        select_directional_finish,
        select_directional_touch,
        select_primary_estimate,
        select_primary_probability,
        resolve_risk_free_rate,
        risk_free_result_to_dict,
        MarketInputs,
        SimulationConfig,
        simulate_gbm,
        validate_inputs,
    )

    CALC_ENGINE_AVAILABLE = True
    CALC_ENGINE_ERROR = ""
except Exception as exc:
    ABOVE_STRIKE = "ABOVE_STRIKE"
    BELOW_STRIKE = "BELOW_STRIKE"
    FINISH_ABOVE = "FINISH_ABOVE"
    TOUCH_ANYTIME = "TOUCH_ANYTIME"
    NOT_AVAILABLE = "N/A"

    def normalize_contract_type(value: Any, default: str = FINISH_ABOVE, allow_na: bool = False) -> str:
        del value, allow_na
        return default

    def normalize_contract_direction(value: Any, default: str = ABOVE_STRIKE, allow_na: bool = False) -> str:
        del value, allow_na
        return default

    def probability_event_label(contract_direction: str) -> str:
        del contract_direction
        return "P(price >= strike)"

    def normalize_trade_contract_metadata(trade: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(trade)
        normalized["contract_type"] = normalize_contract_type(
            normalized.get("contract_type"),
            default=NOT_AVAILABLE,
            allow_na=True,
        )
        normalized["contract_direction"] = normalize_contract_direction(
            normalized.get("contract_direction"),
            default=NOT_AVAILABLE,
            allow_na=True,
        )
        return normalized

    def fetch_target_iv_percent(
        symbol: str,
        target_strike: float,
        expiry_date: date,
        contract_direction: str,
    ):
        del symbol, target_strike, expiry_date, contract_direction
        raise RuntimeError("IV lookup is unavailable because calculator engine imports failed.")

    def calculate_iv_from_chain(
        ticker: str,
        target_expiry: date,
        risk_free_rate: float,
        spot_price: Optional[float] = None,
    ):
        del ticker, target_expiry, risk_free_rate, spot_price
        raise RuntimeError("IV fetcher is unavailable because calculator engine imports failed.")

    def get_available_expiries(ticker: str) -> List[str]:
        del ticker
        raise RuntimeError("Expiry lookup is unavailable because calculator engine imports failed.")

    CALC_ENGINE_AVAILABLE = False
    CALC_ENGINE_ERROR = str(exc)

try:
    import src.prob_engine.polymarket as polymarket_api
    from src.prob_engine.polymarket import (
        FILTER_PRESETS,
        MarketFilter,
        fetch_market_by_id,
        fetch_markets_for_event_url,
        fetch_markets,
        filter_markets,
        get_orderbook,
        parse_market_prices,
        search_markets,
    )
    get_ok = getattr(polymarket_api, "get_ok", lambda: True)

    POLYMARKET_AVAILABLE = True
    POLYMARKET_ERROR = ""
except Exception as exc:
    polymarket_api = None
    FILTER_PRESETS = {}
    MarketFilter = None
    get_ok = lambda: False
    POLYMARKET_AVAILABLE = False
    POLYMARKET_ERROR = str(exc)

try:
    from src.prob_engine import (
        calculate_effective_probability,
        calculate_spread_impact_pct,
        detect_asset_class,
        extract_target_price,
        fetch_event_markets,
        fetch_orderbook as fetch_live_orderbook,
        parse_polymarket_url,
    )

    LIVE_MARKET_AVAILABLE = True
    LIVE_MARKET_ERROR = ""
except Exception as exc:
    # Fallback path for environments where src.prob_engine package exports are stale.
    try:
        from src.prob_engine.polymarket_live import (
            calculate_effective_probability,
            calculate_spread_impact_pct,
            detect_asset_class,
            extract_target_price,
            fetch_event_markets,
            fetch_orderbook as fetch_live_orderbook,
            parse_polymarket_url,
        )
        try:
            from src.prob_engine.polymarket_ws import PolymarketWebSocket
        except Exception:
            PolymarketWebSocket = None
        LIVE_MARKET_AVAILABLE = True
        LIVE_MARKET_ERROR = ""
        LOGGER.warning(
            "Recovered Live Market imports from direct modules after package import failed: %s",
            exc,
        )
    except Exception as fallback_exc:
        PolymarketWebSocket = None
        LIVE_MARKET_AVAILABLE = False
        LIVE_MARKET_ERROR = f"{exc}; fallback import failed: {fallback_exc}"

        def parse_polymarket_url(url: str) -> Dict[str, Optional[str]]:
            del url
            raise RuntimeError("Live market helpers are unavailable in this environment.")

        def fetch_event_markets(slug: str) -> Dict[str, Any]:
            del slug
            raise RuntimeError("Live market helpers are unavailable in this environment.")

        def extract_target_price(question: str) -> Dict[str, Any]:
            del question
            return {
                "asset": None,
                "target_price": None,
                "target_upper": None,
                "direction": None,
                "raw_question": "",
                "parse_success": False,
            }

        def detect_asset_class(question: str) -> Dict[str, Any]:
            del question
            return {
                "asset_class": "unknown",
                "range_pct": 20,
                "label": "Unknown Asset (±20%)",
                "reason": "Could not detect asset type. Using default range.",
                "detected_from": None,
            }

        def calculate_effective_probability(
            yes_bid: float,
            yes_ask: float,
            no_bid: float,
            no_ask: float,
            model_probability: Optional[float] = None,
        ):
            del yes_bid, yes_ask, no_bid, no_ask, model_probability
            raise RuntimeError("Effective probability helper is unavailable in this environment.")

        def calculate_spread_impact_pct(
            yes_bid: float,
            yes_ask: float,
            mid_price: Optional[float] = None,
        ) -> float:
            del yes_bid, yes_ask, mid_price
            return 0.0

        def fetch_live_orderbook(token_id: str) -> Dict[str, Any]:
            del token_id
            raise RuntimeError("Live orderbook helper is unavailable in this environment.")

try:
    from src.prob_engine.ws_manager import WebSocketManager
except Exception:
    WebSocketManager = None

try:
    from src.prob_engine.live_performance import (
        batch_update_contracts,
        render_contract_row_html,
        should_refresh_ui as should_refresh_ui_core,
    )
except Exception:
    def batch_update_contracts(*args, **kwargs) -> List[Dict[str, Any]]:
        del args, kwargs
        return []

    def render_contract_row_html(data: Dict[str, Any]) -> str:
        return f"<div>{html.escape(str(data.get('question', '')))}</div>"

    def should_refresh_ui_core(
        new_prices: Dict[str, Dict[str, Any]],
        old_prices: Dict[str, Dict[str, Any]],
        *,
        last_refresh_ts: float,
        now_ts: float,
        min_interval: float = 1.0,
        min_price_change: float = 0.005,
    ) -> bool:
        del old_prices, last_refresh_ts, min_interval, min_price_change
        return bool(new_prices) and bool(now_ts)


TRADES_FILE = Path("trades.json")
APP_SETTINGS_FILE = Path("app_settings.json")
RISK_FREE_CACHE_FILE = Path("risk_free_cache.json")
SAVED_MARKETS_FILE = Path("saved_markets.json")
TRADE_STATUSES = ["OPEN", "WON", "LOST", "CANCELLED"]
TRADE_DIRECTIONS = ["YES", "NO"]
CLOSED_STATUSES = {"WON", "LOST", "CANCELLED"}
CONTRACT_TYPE_LABEL_TO_VALUE = {
    "Close At or Above Strike at Expiry": FINISH_ABOVE,
    "Hit Strike at Any Point Before Expiry": TOUCH_ANYTIME,
}
CONTRACT_DIRECTION_LABEL_TO_VALUE = {
    "Above Strike": ABOVE_STRIKE,
    "Below Strike": BELOW_STRIKE,
}
CONTRACT_TYPE_VALUES = [FINISH_ABOVE, TOUCH_ANYTIME]
CONTRACT_DIRECTION_VALUES = [ABOVE_STRIKE, BELOW_STRIKE]
TRADE_CONTRACT_TYPE_OPTIONS = [FINISH_ABOVE, TOUCH_ANYTIME, NOT_AVAILABLE]


def timed(label: str):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            started = time_module.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time_module.perf_counter() - started
            if elapsed > 0.1:
                logger.info("PERF | %s | %.3fs", label, elapsed)
            return result

        return wrapper

    return decorator


analytical_gbm = timed("analytical_gbm")(analytical_gbm)
simulate_gbm = timed("simulate_gbm")(simulate_gbm)
compute_kelly_recommendation = timed("compute_kelly_recommendation")(compute_kelly_recommendation)
fetch_event_markets = timed("fetch_event_markets")(fetch_event_markets)
batch_update_contracts = timed("batch_contracts")(batch_update_contracts)


# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Probability Calculator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- LIGHT THEME CSS ---
st.markdown(
    """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
    }

    div[data-testid="metric-container"] {
        background-color: #F0F2F6;
        border: 1px solid #D1D5DB;
        padding: 15px;
        border-radius: 10px;
        color: #000000;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    div[data-testid="metric-container"] > label[data-testid="stMetricLabel"] > div {
        color: #4B5563 !important;
        font-weight: 500;
    }

    div[data-testid="metric-container"] > div[data-testid="stMetricValue"] > div {
        color: #111827 !important;
        font-weight: 700;
    }

    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }

    .stButton > button[kind="primary"] {
        background: #16A34A;
        color: #FFFFFF;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        transition: all 0.2s ease-in-out;
    }

    .stButton > button[kind="primary"]:hover {
        background: #15803D;
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(22, 163, 74, 0.25);
    }

    div[data-testid="stStatusWidget"] {
        display: none !important;
    }

    h1, h2, h3 {
        color: #111827 !important;
    }

    .live-stat-card {
        border-radius: 8px;
        padding: 7px 9px;
        min-height: 66px;
        box-sizing: border-box;
        position: relative;
        overflow: hidden;
        transition: background 0.18s ease, border-color 0.18s ease, opacity 0.18s ease;
    }

    .live-stat-card--neutral {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
    }

    .live-stat-card--model {
        background: #ECFDF5;
        border: 1px solid #16A34A;
    }

    .live-stat-card--kelly {
        background: #EFF6FF;
        border: 1px solid #2563EB;
    }

    .live-stat-card-label {
        font-size: 11px;
        color: #6B7280;
        line-height: 1.1;
    }

    .live-stat-card-value {
        font-weight: 700;
        line-height: 1.1;
        margin-top: 2px;
    }

    .live-stat-card-subtext {
        font-size: 11px;
        color: #6B7280;
        margin-top: 3px;
        line-height: 1.2;
    }

    .live-stat-card-value--neutral {
        color: #111827;
    }

    .live-stat-card-value--model {
        color: #166534;
    }

    .live-stat-card-value--kelly {
        color: #1D4ED8;
    }

    .live-kelly-hover-label {
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 18px;
        font-weight: 700;
        opacity: 0;
        transition: opacity 0.18s ease;
        pointer-events: none;
    }

    [class*="st-key-live_kelly_action_card_"] {
        position: relative;
        min-height: 66px;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stVerticalBlock"] {
        position: relative;
        min-height: 66px;
        gap: 0 !important;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stElementContainer"]:has(> div[data-testid="stPopover"]) {
        position: absolute !important;
        inset: 0 !important;
        margin: 0 !important;
        z-index: 3 !important;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stElementContainer"]:has(.live-stat-card--kelly-action) {
        position: relative;
        z-index: 1;
        margin: 0 !important;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stPopover"] {
        position: absolute;
        inset: 0;
        z-index: 3;
        margin: 0 !important;
        padding: 0 !important;
        height: 100% !important;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stPopover"] button {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
        color: transparent !important;
        cursor: pointer;
    }

    [class*="st-key-live_kelly_action_card_"] div[data-testid="stPopover"] button p,
    [class*="st-key-live_kelly_action_card_"] div[data-testid="stPopover"] button svg {
        opacity: 0 !important;
        display: none !important;
    }

    [class*="st-key-live_kelly_action_card_"]:hover .live-stat-card--kelly-action {
        background: #1D4ED8;
        border-color: #1D4ED8;
    }

    [class*="st-key-live_kelly_action_card_"]:hover .live-stat-card--kelly-action .live-stat-card-body {
        opacity: 0;
    }

    [class*="st-key-live_kelly_action_card_"]:hover .live-kelly-hover-label {
        opacity: 1;
    }

    .live-contract-table {
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        overflow: hidden;
    }

    .live-contract-row {
        display: grid;
        grid-template-columns: 2.7fr repeat(6, 1fr);
        gap: 8px;
        padding: 8px 10px;
        border-bottom: 1px solid #F3F4F6;
        align-items: center;
        font-size: 0.86rem;
    }

    .live-contract-row:last-child {
        border-bottom: none;
    }

    .live-contract-row-header {
        background: #F9FAFB;
        font-weight: 700;
        color: #4B5563;
    }

    .live-contract-row-q {
        color: #111827;
        font-weight: 600;
    }

    @media (max-width: 1000px) {
        .live-contract-row {
            grid-template-columns: 1fr;
            gap: 4px;
        }
    }

    [class*="st-key-live_table_log_trade_"] button {
        padding: 0.12rem 0.45rem !important;
        min-height: 1.55rem !important;
        height: 1.55rem !important;
        width: auto !important;
        font-size: 0.74rem !important;
        line-height: 1 !important;
        border-radius: 6px !important;
        border: 1px solid #D1D5DB !important;
        background: #FFFFFF !important;
        color: #4B5563 !important;
        box-shadow: none !important;
    }

    [class*="st-key-live_table_log_trade_"] button:disabled {
        color: #9CA3AF !important;
        border-color: #E5E7EB !important;
        background: #F9FAFB !important;
        opacity: 1 !important;
    }

    [class*="st-key-live_table_shell"] {
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        overflow: hidden;
        background: #FFFFFF;
    }

    [class*="st-key-live_table_header"] {
        background: #F9FAFB;
        border-bottom: 1px solid #E5E7EB;
        padding: 0.45rem 0.5rem 0.3rem 0.5rem;
    }

    [class*="st-key-live_table_row_"] {
        border-bottom: 1px solid #EEF2F7;
        padding: 0.28rem 0.5rem;
    }

    [class*="st-key-live_table_row_"] div[data-testid="stVerticalBlock"] {
        gap: 0 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. TRADE LOGGER HELPERS
# -----------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_trade_id() -> str:
    return str(uuid.uuid4())


def _as_iso_date(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        value = stripped
    parsed = float(value)
    if np.isnan(parsed):
        return None
    return parsed


def _optional_float_safe(value: Any) -> Optional[float]:
    try:
        return _optional_float(value)
    except (TypeError, ValueError):
        return None


def debug_event(message: str, **fields: Any) -> None:
    global _DEBUG_LAST_EVENT_SIG
    global _DEBUG_LAST_EVENT_TS
    if not DEBUG_LOG_ENABLED:
        return
    if fields:
        try:
            serialized = json.dumps(fields, default=str, sort_keys=True)
        except Exception:
            serialized = str(fields)
        event_sig = f"{str(message)}|{serialized}"
        now_ts = time_module.time()
        if _DEBUG_LAST_EVENT_SIG == event_sig and (now_ts - _DEBUG_LAST_EVENT_TS) < 5.0:
            return
        _DEBUG_LAST_EVENT_SIG = event_sig
        _DEBUG_LAST_EVENT_TS = now_ts
        LOGGER.info("[debug] %s | %s", str(message), serialized)
    else:
        event_sig = str(message)
        now_ts = time_module.time()
        if _DEBUG_LAST_EVENT_SIG == event_sig and (now_ts - _DEBUG_LAST_EVENT_TS) < 5.0:
            return
        _DEBUG_LAST_EVENT_SIG = event_sig
        _DEBUG_LAST_EVENT_TS = now_ts
        LOGGER.info("[debug] %s", str(message))


def live_debug_event(message: str, *, min_interval_seconds: float = 5.0, **fields: Any) -> None:
    if not LIVE_DEBUG_ENABLED:
        return
    msg = str(message)
    now_ts = time_module.time()
    last_ts = float(_LIVE_DEBUG_LAST_EVENT_TS.get(msg, 0.0))
    if (now_ts - last_ts) < float(min_interval_seconds):
        return
    _LIVE_DEBUG_LAST_EVENT_TS[msg] = now_ts
    if fields:
        try:
            serialized = json.dumps(fields, default=str, sort_keys=True)
        except Exception:
            serialized = str(fields)
        LOGGER.info("[live-debug] %s | %s", msg, serialized)
    else:
        LOGGER.info("[live-debug] %s", msg)


def _terminal_live_debug(message: str, **fields: Any) -> None:
    if not LIVE_TERMINAL_DEBUG_ENABLED:
        return
    prefix = f"[live-terminal {datetime.now().isoformat(timespec='seconds')}] {str(message)}"
    if not fields:
        print(prefix)
        return
    try:
        serialized = json.dumps(fields, default=str, sort_keys=True)
    except Exception:
        serialized = str(fields)
    print(f"{prefix} | {serialized}")


def _log_live_ws_status(ws_connected: bool, ws_status: Dict[str, Any]) -> None:
    last_state = str(st.session_state.get("live_ws_last_logged_state", ""))
    thread_alive = bool(ws_status.get("thread_alive", False)) if isinstance(ws_status, dict) else False
    last_error = str(ws_status.get("last_error", "")).strip() if isinstance(ws_status, dict) else ""
    subscription_count = int(ws_status.get("subscription_count", 0)) if isinstance(ws_status, dict) else 0
    state = "connected" if ws_connected else "disconnected"
    state_signature = f"{state}|{thread_alive}|{subscription_count}|{last_error}"
    now_ts = time_module.time()
    last_ts = float(st.session_state.get("live_ws_last_logged_state_ts", 0.0))
    if state_signature == last_state and (now_ts - last_ts) < 10.0:
        return
    st.session_state["live_ws_last_logged_state"] = state_signature
    st.session_state["live_ws_last_logged_state_ts"] = now_ts
    LOGGER.debug(
        "Live Market websocket status: connected=%s thread_alive=%s subscriptions=%s last_error=%s",
        ws_connected,
        thread_alive,
        subscription_count,
        last_error or "none",
    )
    _terminal_live_debug(
        "ws_status",
        connected=ws_connected,
        thread_alive=thread_alive,
        subscription_count=subscription_count,
        last_error=(last_error or "none"),
    )


def _confidence_band_color(score: int) -> str:
    if score >= 20:
        return "#16A34A"
    if score >= 13:
        return "#CA8A04"
    if score >= 7:
        return "#EA580C"
    return "#DC2626"


def _confidence_cell_style(score: Optional[float]) -> str:
    parsed = _optional_float_safe(score)
    if parsed is None:
        return ""
    color = _confidence_band_color(int(parsed))
    return f"background-color: {color}; color: #FFFFFF;"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_current_price_for_ticker(symbol: str) -> Tuple[Optional[float], Optional[str]]:
    normalized = symbol.strip().upper()
    if not normalized:
        return None, "Ticker is empty."
    if not YFINANCE_AVAILABLE:
        return None, f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}"

    try:
        ticker = yf.Ticker(normalized)
    except Exception as exc:
        return None, f"Could not initialize yfinance ticker for {normalized}: {exc}"

    last_error: Optional[str] = None
    fast_info = None
    try:
        fast_info = ticker.fast_info
    except Exception as exc:
        last_error = str(exc)

    if fast_info:
        for key in (
            "lastPrice",
            "last_price",
            "regularMarketPrice",
            "regular_market_price",
            "previousClose",
            "previous_close",
        ):
            value = fast_info.get(key)
            if value is None:
                continue
            try:
                return float(value), None
            except (TypeError, ValueError):
                last_error = f"Invalid fast_info price for key '{key}'"

    try:
        hist = ticker.history(period="1d", interval="1m", auto_adjust=False, prepost=True)
        if hist is None or hist.empty:
            hist = ticker.history(period="5d", interval="1d", auto_adjust=False, prepost=False)
        if hist is not None and not hist.empty:
            close_series = hist.get("Close")
            if close_series is not None:
                close_series = close_series.dropna()
                if not close_series.empty:
                    return float(close_series.iloc[-1]), None
        if last_error:
            return None, f"Could not fetch quote for {normalized}: {last_error}"
        return None, f"No quote found for {normalized}."
    except Exception as exc:
        if last_error:
            return None, f"Could not fetch quote for {normalized}: {last_error}; fallback failed: {exc}"
        return None, f"Could not fetch quote for {normalized}: {exc}"


@timed("fetch_live_price")
@st.cache_data(ttl=10, show_spinner=False)
def fetch_live_price(ticker: str) -> float:
    normalized = str(ticker or "").strip().upper()
    if not normalized:
        raise RuntimeError("Ticker is empty.")
    if not YFINANCE_AVAILABLE:
        raise RuntimeError(f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}")
    try:
        stock = yf.Ticker(normalized)
        history = stock.history(period="1d")
        if history is None or history.empty:
            history = stock.history(period="5d", interval="1d")
        if history is None or history.empty:
            raise RuntimeError(f"No price history for {normalized}.")
        close_series = history.get("Close")
        if close_series is None or close_series.dropna().empty:
            raise RuntimeError(f"No closing price for {normalized}.")
        return float(close_series.dropna().iloc[-1])
    except Exception as exc:
        raise RuntimeError(f"Could not fetch quote for {normalized}: {exc}") from exc


@st.cache_data(ttl=10, show_spinner=False)
def fetch_prices_batch(tickers: Tuple[str, ...]) -> Dict[str, float]:
    normalized = tuple(sorted({str(t).strip().upper() for t in tickers if str(t).strip()}))
    if not normalized:
        return {}
    if not YFINANCE_AVAILABLE:
        raise RuntimeError(f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}")

    data = yf.download(
        list(normalized),
        period="1d",
        group_by="ticker",
        threads=True,
        progress=False,
    )
    results: Dict[str, float] = {}
    for ticker in normalized:
        try:
            if len(normalized) == 1:
                close_series = data["Close"]
            else:
                close_series = data[ticker]["Close"]
            close_series = close_series.dropna()
            if close_series.empty:
                continue
            results[ticker] = float(close_series.iloc[-1])
        except Exception:
            continue
    return results


@st.cache_data(ttl=900, show_spinner=False)
def fetch_beta_for_ticker(symbol: str) -> Tuple[Optional[float], Optional[str]]:
    normalized = symbol.strip().upper()
    if not normalized:
        return None, "Ticker is empty."
    if not YFINANCE_AVAILABLE:
        return None, f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}"

    try:
        ticker = yf.Ticker(normalized)
    except Exception as exc:
        return None, f"Could not initialize yfinance ticker for {normalized}: {exc}"

    errors: List[str] = []

    info_payload = None
    try:
        info_payload = ticker.info
    except Exception as exc:
        errors.append(f"info failed: {exc}")

    if isinstance(info_payload, dict):
        for key in ("beta", "beta3Year", "beta3YearMonthly"):
            value = _optional_float_safe(info_payload.get(key))
            if value is not None:
                return float(value), None

    try:
        get_info_payload = ticker.get_info()
    except Exception as exc:
        errors.append(f"get_info failed: {exc}")
    else:
        if isinstance(get_info_payload, dict):
            for key in ("beta", "beta3Year", "beta3YearMonthly"):
                value = _optional_float_safe(get_info_payload.get(key))
                if value is not None:
                    return float(value), None

    try:
        fast_info = ticker.fast_info
    except Exception as exc:
        errors.append(f"fast_info failed: {exc}")
    else:
        if fast_info:
            value = _optional_float_safe(fast_info.get("beta"))
            if value is not None:
                return float(value), None

    if errors:
        return None, f"Could not fetch beta for {normalized}: {'; '.join(errors)}"
    return None, f"No beta value found for {normalized}."


@st.cache_data(ttl=300, show_spinner=False)
def fetch_target_iv_percent_cached(
    symbol: str,
    target_strike: float,
    expiry_iso: str,
    contract_direction: str,
) -> Dict[str, Any]:
    try:
        expiry_value = date.fromisoformat(str(expiry_iso))
    except ValueError:
        return {
            "iv_percent": None,
            "symbol": str(symbol or "").strip().upper(),
            "requested_expiry": str(expiry_iso),
            "resolved_expiry": None,
            "requested_strike": float(target_strike),
            "resolved_strike": None,
            "option_side": None,
            "source_note": "",
            "error": "Expiry date is invalid.",
        }
    result = fetch_target_iv_percent(
        symbol=symbol,
        target_strike=float(target_strike),
        expiry_date=expiry_value,
        contract_direction=contract_direction,
    )
    return asdict(result)


@st.cache_data(max_entries=1000, show_spinner=False)
def cached_analytical_gbm(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    mode: str,
) -> Tuple[float, float]:
    params = MarketInputs(
        S0=float(S0),
        K=float(K),
        T=float(T),
        r=float(r),
        mu=float(r),
        sigma=float(sigma),
        mode=str(mode),
    )
    result = analytical_gbm(params)
    return float(result.finish_above), float(result.touch_anytime)


@st.cache_data(ttl=300, show_spinner=False)
def cached_fetch_event(slug: str) -> Dict[str, Any]:
    return fetch_event_markets(str(slug))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_get_expiries(ticker: str) -> List[str]:
    return list(get_available_expiries(str(ticker)))


def should_refresh_ui(
    new_prices: Dict[str, Dict[str, Any]],
    old_prices: Dict[str, Dict[str, Any]],
    min_interval: float = 1.0,
    min_price_change: float = 0.005,
) -> bool:
    now_ts = time_module.time()
    last_refresh = _to_float_default(st.session_state.get("last_ui_refresh"), default=0.0)
    should_refresh = should_refresh_ui_core(
        new_prices,
        old_prices,
        last_refresh_ts=last_refresh,
        now_ts=now_ts,
        min_interval=float(min_interval),
        min_price_change=float(min_price_change),
    )
    if should_refresh:
        st.session_state["last_ui_refresh"] = now_ts
    return bool(should_refresh)


def should_poll_orderbook(ws_connected: bool, last_poll: float) -> bool:
    now_ts = time_module.time()
    if ws_connected:
        return (now_ts - float(last_poll)) > 60.0
    return (now_ts - float(last_poll)) > 20.0


def preload_market_data(ticker: str, t_years: Optional[float]) -> Dict[str, Any]:
    import concurrent.futures

    results: Dict[str, Any] = {"spot": None, "expiries": [], "risk_free_rate": None}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures: Dict[str, Any] = {
            "spot": pool.submit(fetch_live_price, str(ticker).strip().upper()),
            "expiries": pool.submit(cached_get_expiries, str(ticker).strip().upper()),
        }
        if t_years is not None and t_years > 0.0:
            futures["risk_free_rate"] = pool.submit(
                resolve_risk_free_rate,
                float(t_years),
                True,
                float(st.session_state.get("calc_rf_pct", 4.0)) / 100.0,
                RISK_FREE_CACHE_FILE,
                6 * 3600,
            )

        for key, future in futures.items():
            try:
                value = future.result(timeout=2.0)
            except Exception:
                continue
            if key == "risk_free_rate":
                try:
                    results["risk_free_rate"] = float(value.rate_decimal)
                except Exception:
                    continue
            elif key == "spot":
                try:
                    results["spot"] = float(value)
                except Exception:
                    continue
            elif key == "expiries":
                try:
                    results["expiries"] = list(value)
                except Exception:
                    continue
    return results


def compute_time_horizon(
    start_date: date,
    expiry_date: date,
    horizon_basis: str,
    expiry_time_value: Optional[time] = None,
) -> Tuple[Optional[float], Optional[float], Optional[str], Optional[str]]:
    expiry_time_value = expiry_time_value or time(hour=16, minute=0)
    expiry_dt = datetime.combine(expiry_date, expiry_time_value)
    if horizon_basis == "Market Open to Close (Hours)":
        now_dt = datetime.now()
        market_open_dt = datetime.combine(start_date, time(hour=9, minute=30))
        # Use the current time for intraday precision, but never before market open.
        start_dt = max(market_open_dt, now_dt) if now_dt.date() >= start_date else market_open_dt
        horizon_hours = (expiry_dt - start_dt).total_seconds() / 3600.0
        if horizon_hours <= 0:
            return None, None, None, "Expiry date/time must be after the current time for market-hours mode."
        horizon_days = horizon_hours / 24.0
        t_years = horizon_hours / (24.0 * 365.25)
        return t_years, horizon_days, f"{horizon_hours:.2f} Hours", None

    now_dt = datetime.now()
    start_dt = now_dt if now_dt.date() >= start_date else datetime.combine(start_date, time.min)
    horizon_days = (expiry_dt - start_dt).total_seconds() / 86400.0
    if horizon_days <= 0:
        return None, None, None, "Expiry date/time must be after the current time."
    t_years = horizon_days / 365.25
    return t_years, horizon_days, f"{horizon_days:.2f} Days", None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_market_datetime(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _to_float_default(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _days_left(end_dt: Optional[datetime]) -> Optional[float]:
    if end_dt is None:
        return None
    return (end_dt - _utc_now()).total_seconds() / 86400.0


def _human_time_remaining(end_dt: Optional[datetime]) -> str:
    if end_dt is None:
        return "Unknown"
    seconds_left = int((end_dt - _utc_now()).total_seconds())
    if seconds_left <= 0:
        return "Expired"
    days, rem = divmod(seconds_left, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {minutes}m"
    if hours > 0:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def _extract_market_token_id(market: Dict[str, Any]) -> Optional[str]:
    tokens = market.get("tokens")
    if isinstance(tokens, list) and tokens:
        yes_candidate = None
        first_candidate = None
        for token in tokens:
            if not isinstance(token, dict):
                continue
            token_id = str(
                token.get("token_id")
                or token.get("tokenId")
                or token.get("asset_id")
                or token.get("id")
                or ""
            ).strip()
            if not token_id:
                continue
            if first_candidate is None:
                first_candidate = token_id
            outcome = str(token.get("outcome") or "").strip().lower()
            if outcome == "yes":
                yes_candidate = token_id
        return yes_candidate or first_candidate

    clob_ids = market.get("clobTokenIds") or market.get("clob_token_ids")
    if isinstance(clob_ids, list) and clob_ids:
        return str(clob_ids[0]).strip()
    if isinstance(clob_ids, str):
        text = clob_ids.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except json.JSONDecodeError:
            return text
    return None


def _extract_asset_and_strike(question: str) -> Tuple[Optional[str], Optional[float]]:
    text = str(question or "").strip()
    if not text:
        return None, None

    asset_map = [
        (r"\bbitcoin\b|\bbtc\b", "BTC"),
        (r"\bethereum\b|\beth\b", "ETH"),
        (r"\bsolana\b|\bsol\b", "SOL"),
        (r"\bspy\b|\bs&p\b|\bspx\b", "SPY"),
        (r"\bgold\b", "GOLD"),
        (r"\boil\b", "OIL"),
    ]
    asset = None
    lowered = text.lower()
    for pattern, symbol in asset_map:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            asset = symbol
            break

    strike = None
    strike_patterns = [
        r"above\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"below\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"over\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"under\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    ]
    for pattern in strike_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).replace(",", "")
        try:
            strike = float(candidate)
            break
        except ValueError:
            continue

    return asset, strike


def _live_strike_key(strike: float) -> str:
    normalized = f"{float(strike):.8f}".rstrip("0").rstrip(".")
    return normalized if normalized else "0"


def _format_live_strike_label(strike: float) -> str:
    numeric = float(strike)
    if numeric.is_integer():
        return f"{int(numeric):,}"
    return f"{numeric:,.2f}"


def _collect_live_market_strikes(event_data: Dict[str, Any]) -> List[float]:
    markets = event_data.get("markets") if isinstance(event_data, dict) else None
    if not isinstance(markets, list):
        return []

    strikes_by_key: Dict[str, float] = {}
    for market in markets:
        if not isinstance(market, dict):
            continue
        question = str(market.get("question", "")).strip()
        target_meta = market.get("target_meta")
        if not isinstance(target_meta, dict):
            target_meta = extract_target_price(question)
        strike = _optional_float_safe(target_meta.get("target_price"))
        if strike is None:
            continue
        strikes_by_key[_live_strike_key(float(strike))] = float(strike)

    return sorted(strikes_by_key.values())


def _collect_visible_live_contract_strikes(event_data: Dict[str, Any]) -> List[float]:
    markets = event_data.get("markets") if isinstance(event_data, dict) else None
    if not isinstance(markets, list):
        return []

    event_title = str(event_data.get("event_title") or "Polymarket Event")
    first_question = ""
    if markets and isinstance(markets[0], dict):
        first_question = str(markets[0].get("question", "")).strip()
    detect_source = event_title if event_title.strip().lower() != "polymarket event" else first_question
    detected_class = detect_asset_class(detect_source or first_question)

    spot_symbol = _resolve_live_spot_symbol(event_title, markets, detected_class)
    spot_price: Optional[float] = None
    if spot_symbol:
        current_symbol = str(st.session_state.get("live_spot_symbol", "")).strip().upper()
        if current_symbol == str(spot_symbol).strip().upper():
            spot_price = _optional_float_safe(st.session_state.get("live_spot_price"))
        if spot_price is None:
            spot_price, _ = fetch_current_price_for_ticker(spot_symbol)

    default_range = 15
    current_range = int(_to_float_default(st.session_state.get("live_range_slider_pct"), default=default_range))
    current_range = max(1, min(50, current_range))
    show_all_default = bool(spot_price is None)
    show_all = bool(st.session_state.get("live_show_all_contracts", show_all_default))
    if spot_price is None:
        show_all = True

    strikes_by_key: Dict[str, float] = {}
    for market in markets:
        if not isinstance(market, dict):
            continue
        question = str(market.get("question", "")).strip()
        target_meta = market.get("target_meta")
        if not isinstance(target_meta, dict):
            target_meta = extract_target_price(question)
        strike = _optional_float_safe(target_meta.get("target_price"))
        if strike is None:
            continue

        distance_pct: Optional[float] = None
        if spot_price is not None and float(spot_price) > 0.0:
            distance_pct = abs(float(strike) - float(spot_price)) / float(spot_price) * 100.0
        if (
            spot_price is not None
            and (not show_all)
            and distance_pct is not None
            and distance_pct > float(current_range)
        ):
            continue

        strikes_by_key[_live_strike_key(float(strike))] = float(strike)

    return sorted(strikes_by_key.values())


def _live_market_contract_id(market: Dict[str, Any], fallback_index: int = 0) -> str:
    for field in ("id", "market_id", "condition_id", "conditionId", "slug", "market_slug"):
        value = str(market.get(field, "")).strip()
        if value:
            return value
    yes_token, _ = _extract_yes_no_token_ids(market)
    if yes_token:
        return str(yes_token)
    question = str(market.get("question", "")).strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", question).strip("-")
    if slug:
        return slug[:64]
    return f"contract-{int(fallback_index)}"


def _first_live_market_question(event_data: Optional[Dict[str, Any]]) -> str:
    if not isinstance(event_data, dict):
        return ""
    markets = event_data.get("markets")
    if not isinstance(markets, list):
        return ""
    for market in markets:
        if not isinstance(market, dict):
            continue
        question = str(market.get("question", "")).strip()
        if question:
            return question
    return ""


def _slugify_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return slug or "saved-market"


def _derive_saved_market_label(raw_url: str, event_data: Optional[Dict[str, Any]]) -> str:
    if isinstance(event_data, dict):
        event_slug = str(event_data.get("event_slug", "")).strip().lower()
        if event_slug:
            return _slugify_label(event_slug)[:80]
        parsed_url = event_data.get("parsed_url")
        if isinstance(parsed_url, dict):
            event_part = str(parsed_url.get("event_slug", "")).strip().lower()
            market_part = str(parsed_url.get("market_slug", "")).strip().lower()
            market_id = str(parsed_url.get("market_id", "")).strip().lower()
            if event_part and market_part:
                return _slugify_label(f"{event_part}-{market_part}")[:80]
            if event_part:
                return _slugify_label(event_part)[:80]
            if market_part:
                return _slugify_label(market_part)[:80]
            if market_id:
                return _slugify_label(market_id)[:80]

    try:
        parsed = parse_polymarket_url(raw_url)
    except Exception:
        parsed = {}
    if isinstance(parsed, dict):
        event_part = str(parsed.get("event_slug", "")).strip().lower()
        market_part = str(parsed.get("market_slug", "")).strip().lower()
        market_id = str(parsed.get("market_id", "")).strip().lower()
        if event_part and market_part:
            return _slugify_label(f"{event_part}-{market_part}")[:80]
        if event_part:
            return _slugify_label(event_part)[:80]
        if market_part:
            return _slugify_label(market_part)[:80]
        if market_id:
            return _slugify_label(market_id)[:80]

    fallback = str(raw_url or "").strip().rstrip("/").split("/")[-1]
    return _slugify_label(fallback)[:80]


def _collect_current_iv_inputs() -> Dict[str, float]:
    iv_inputs: Dict[str, float] = {}
    for key, value in st.session_state.items():
        if not str(key).startswith("iv_"):
            continue
        iv_value = _optional_float_safe(value)
        if iv_value is None:
            continue
        contract_id = str(key).replace("iv_", "", 1).strip()
        if not contract_id:
            continue
        iv_inputs[contract_id] = float(iv_value)
    return iv_inputs


def _collect_live_market_contract_ids(event_data: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(event_data, dict):
        return []
    markets = event_data.get("markets")
    if not isinstance(markets, list):
        return []
    contract_ids: List[str] = []
    seen = set()
    for idx, market in enumerate(markets):
        if not isinstance(market, dict):
            continue
        contract_id = _live_market_contract_id(market, fallback_index=idx)
        if not contract_id or contract_id in seen:
            continue
        seen.add(contract_id)
        contract_ids.append(contract_id)
    return contract_ids


def _collect_saved_market_iv_inputs(event_data: Optional[Dict[str, Any]]) -> Dict[str, float]:
    iv_inputs: Dict[str, float] = {}
    strike_map = st.session_state.get("live_iv_by_strike")
    strike_iv_map: Dict[str, float] = {}
    if isinstance(strike_map, dict):
        for raw_key, raw_value in strike_map.items():
            iv_value = _optional_float_safe(raw_value)
            if iv_value is None:
                continue
            strike_iv_map[str(raw_key)] = float(iv_value)

    if isinstance(event_data, dict):
        markets = event_data.get("markets")
        if isinstance(markets, list):
            for idx, market in enumerate(markets):
                if not isinstance(market, dict):
                    continue
                contract_id = _live_market_contract_id(market, fallback_index=idx)
                session_iv = _optional_float_safe(st.session_state.get(f"iv_{contract_id}"))
                if session_iv is not None:
                    iv_inputs[contract_id] = float(session_iv)
                    continue
                target_meta = market.get("target_meta")
                if not isinstance(target_meta, dict):
                    target_meta = extract_target_price(str(market.get("question", "")))
                strike = _optional_float_safe(target_meta.get("target_price"))
                if strike is None:
                    continue
                strike_key = _live_strike_key(float(strike))
                mapped_iv = _optional_float_safe(strike_iv_map.get(strike_key))
                if mapped_iv is not None:
                    iv_inputs[contract_id] = float(mapped_iv)

            # Fallback to any direct contract IV keys only for this currently loaded market.
            current_iv_inputs = _collect_current_iv_inputs()
            for contract_id in _collect_live_market_contract_ids(event_data):
                if contract_id in iv_inputs:
                    continue
                iv_value = _optional_float_safe(current_iv_inputs.get(contract_id))
                if iv_value is not None:
                    iv_inputs[contract_id] = float(iv_value)
            return iv_inputs

    # If no market context is loaded, preserve existing manual IV entries.
    for contract_id, iv_value in _collect_current_iv_inputs().items():
        iv_inputs[contract_id] = float(iv_value)
    return iv_inputs


def _collect_live_iv_by_strike() -> Dict[str, float]:
    normalized: Dict[str, float] = {}
    raw_map = st.session_state.get("live_iv_by_strike")
    if not isinstance(raw_map, dict):
        return normalized
    for raw_key, raw_value in raw_map.items():
        iv_value = _optional_float_safe(raw_value)
        if iv_value is None:
            continue
        strike_value = _optional_float_safe(raw_key)
        if strike_value is not None:
            strike_key = _live_strike_key(float(strike_value))
        else:
            strike_key = str(raw_key).strip()
        if not strike_key:
            continue
        normalized[strike_key] = float(iv_value)
    return normalized


def _apply_saved_market_iv_inputs(
    iv_inputs: Dict[str, Any],
    iv_by_strike: Optional[Dict[str, Any]] = None,
) -> int:
    normalized_inputs: Dict[str, float] = {}
    for contract_id, raw_iv in (iv_inputs or {}).items():
        iv_value = _optional_float_safe(raw_iv)
        if iv_value is None:
            continue
        cid = str(contract_id).strip()
        if not cid:
            continue
        normalized_inputs[cid] = float(iv_value)
        st.session_state[f"iv_{cid}"] = float(iv_value)
    normalized_strike_map: Dict[str, float] = {}
    for raw_key, raw_value in (iv_by_strike or {}).items():
        iv_value = _optional_float_safe(raw_value)
        if iv_value is None:
            continue
        strike_value = _optional_float_safe(raw_key)
        if strike_value is not None:
            strike_key = _live_strike_key(float(strike_value))
        else:
            strike_key = str(raw_key).strip()
        if not strike_key:
            continue
        normalized_strike_map[strike_key] = float(iv_value)
    st.session_state["live_pending_iv_inputs"] = normalized_inputs
    st.session_state["live_pending_iv_by_strike"] = normalized_strike_map
    st.session_state["live_prefill_sidebar_ivs_from_map"] = True
    return max(len(normalized_inputs), len(normalized_strike_map))


def _sync_contract_ivs_from_strike_map(
    event_data: Optional[Dict[str, Any]],
    strike_iv_map: Optional[Dict[str, Any]],
) -> None:
    if not isinstance(event_data, dict) or not isinstance(strike_iv_map, dict):
        return
    markets = event_data.get("markets")
    if not isinstance(markets, list):
        return

    for idx, market in enumerate(markets):
        if not isinstance(market, dict):
            continue
        target_meta = market.get("target_meta")
        if not isinstance(target_meta, dict):
            target_meta = extract_target_price(str(market.get("question", "")))
        strike = _optional_float_safe(target_meta.get("target_price"))
        if strike is None:
            continue
        strike_key = _live_strike_key(float(strike))
        iv_value = _optional_float_safe(strike_iv_map.get(strike_key))
        if iv_value is None:
            continue
        contract_id = _live_market_contract_id(market, fallback_index=idx)
        iv_key = f"iv_{contract_id}"
        previous_value = _optional_float_safe(st.session_state.get(iv_key))
        st.session_state[iv_key] = float(iv_value)
        if previous_value is None or abs(float(previous_value) - float(iv_value)) > 1e-9:
            logger.debug(
                "IV CHANGED | contract=%s | new_iv=%.2f%%",
                contract_id,
                float(iv_value),
            )


def _apply_pending_saved_ivs_to_live_map(event_data: Optional[Dict[str, Any]]) -> None:
    if not isinstance(event_data, dict):
        return
    pending = st.session_state.get("live_pending_iv_inputs")
    pending_strike_map = st.session_state.get("live_pending_iv_by_strike")
    has_pending_contract_inputs = isinstance(pending, dict) and bool(pending)
    has_pending_strike_inputs = isinstance(pending_strike_map, dict) and bool(pending_strike_map)
    if not has_pending_contract_inputs and not has_pending_strike_inputs:
        return

    markets = event_data.get("markets")
    if not isinstance(markets, list):
        return

    strike_map = dict(st.session_state.get("live_iv_by_strike") or {})
    if isinstance(pending_strike_map, dict):
        for raw_key, raw_value in pending_strike_map.items():
            iv_value = _optional_float_safe(raw_value)
            if iv_value is None:
                continue
            strike_value = _optional_float_safe(raw_key)
            strike_key = _live_strike_key(float(strike_value)) if strike_value is not None else str(raw_key).strip()
            if not strike_key:
                continue
            strike_map[strike_key] = float(iv_value)

    for idx, market in enumerate(markets):
        if not isinstance(market, dict):
            continue
        contract_id = _live_market_contract_id(market, fallback_index=idx)
        iv_value = _optional_float_safe(pending.get(contract_id)) if isinstance(pending, dict) else None
        if iv_value is None:
            continue
        st.session_state[f"iv_{contract_id}"] = float(iv_value)
        target_meta = market.get("target_meta")
        if not isinstance(target_meta, dict):
            target_meta = extract_target_price(str(market.get("question", "")))
        strike = _optional_float_safe(target_meta.get("target_price"))
        if strike is None:
            continue
        strike_key = _live_strike_key(float(strike))
        previous_value = _optional_float_safe(strike_map.get(strike_key))
        strike_map[strike_key] = float(iv_value)
        if previous_value is None or abs(float(previous_value) - float(iv_value)) > 1e-9:
            logger.debug(
                "IV CHANGED | contract=%s | new_iv=%.2f%%",
                contract_id,
                float(iv_value),
            )

    st.session_state["live_iv_by_strike"] = strike_map
    _sync_contract_ivs_from_strike_map(event_data, strike_map)
    st.session_state["live_pending_iv_inputs"] = {}
    st.session_state["live_pending_iv_by_strike"] = {}
    st.session_state["live_prefill_sidebar_ivs_from_map"] = True


def _compute_live_model_probabilities(
    event_data: Dict[str, Any],
    *,
    spot_price: Optional[float],
    iv_by_strike: Dict[str, float],
) -> Dict[str, float]:
    if not CALC_ENGINE_AVAILABLE:
        return {}
    if spot_price is None or float(spot_price) <= 0.0:
        return {}
    if not iv_by_strike:
        return {}

    expiry_dt = _infer_live_event_expiry(event_data)
    if expiry_dt is None:
        return {}

    expiry_local = expiry_dt.astimezone()
    expiry_time_local = expiry_local.time().replace(second=0, microsecond=0, tzinfo=None)
    t_years, _, _, horizon_error = compute_time_horizon(
        start_date=date.today(),
        expiry_date=expiry_local.date(),
        horizon_basis="Calendar Days",
        expiry_time_value=expiry_time_local,
    )
    if horizon_error or t_years is None:
        return {}

    manual_rate_decimal = float(st.session_state.get("calc_rf_pct", 4.0)) / 100.0
    rf_rate = float(manual_rate_decimal)
    try:
        rf_result = resolve_risk_free_rate(
            t_years=float(t_years),
            auto_fetch=True,
            manual_rate_decimal=float(manual_rate_decimal),
            cache_path=RISK_FREE_CACHE_FILE,
            ttl_seconds=6 * 3600,
        )
        rf_rate = float(rf_result.rate_decimal)
    except Exception:
        pass

    precomputed = {
        "sqrt_T": float(np.sqrt(float(t_years))),
        "risk_free": float(rf_rate),
        "T": float(t_years),
        "spot": float(spot_price),
        "drift_term": float((float(rf_rate) - 0.5) * float(t_years)),
        "ln_strikes": {},
    }

    strike_probabilities: Dict[str, float] = {}
    probability_rows: List[Dict[str, Any]] = []
    for strike in _collect_live_market_strikes(event_data):
        strike_key = _live_strike_key(float(strike))
        iv_percent = _optional_float_safe(iv_by_strike.get(strike_key))
        if iv_percent is None:
            continue
        try:
            finish_prob, _ = cached_analytical_gbm(
                S0=float(spot_price),
                K=float(strike),
                T=float(t_years),
                r=float(rf_rate),
                sigma=float(iv_percent) / 100.0,
                mode="RISK_NEUTRAL",
            )
            prob_above = float(finish_prob)
        except Exception:
            continue
        strike_probabilities[strike_key] = float(prob_above)
        precomputed["ln_strikes"][strike_key] = float(np.log(float(strike) / float(spot_price)))
        probability_rows.append(
            {
                "Strike": float(strike),
                "IV %": float(iv_percent),
                "P(>=K)": float(prob_above),
                "P(<K)": float(max(0.0, min(1.0, 1.0 - prob_above))),
            }
        )
    st.session_state["live_precomputed"] = precomputed
    st.session_state["live_strike_probability_rows"] = probability_rows
    return strike_probabilities


def _should_emit_live_log(event_key: str, signature: str, min_interval_seconds: float = 8.0) -> bool:
    cache = st.session_state.get("live_log_cache")
    if not isinstance(cache, dict):
        cache = {}
    now_ts = time_module.time()
    previous = cache.get(event_key)
    if isinstance(previous, dict):
        prev_sig = str(previous.get("signature", ""))
        prev_ts = _to_float_default(previous.get("ts"), default=0.0)
        if prev_sig == signature and (now_ts - prev_ts) < float(min_interval_seconds):
            return False
    cache[event_key] = {"signature": signature, "ts": now_ts}
    st.session_state["live_log_cache"] = cache
    return True


def _maybe_refresh_live_spot_price() -> None:
    if not bool(st.session_state.get("auto_refresh_price", True)):
        return
    ticker = str(st.session_state.get("live_spot_symbol", "")).strip().upper()
    if not ticker:
        return
    now_ts = time_module.time()
    last_fetch = _to_float_default(st.session_state.get("last_price_fetch"), default=0.0)
    if (now_ts - last_fetch) < 10.0:
        return
    try:
        price = float(fetch_live_price(ticker))
    except Exception as error:
        logger.error("FETCH FAILED | %s | %s", ticker, str(error))
        st.session_state["live_spot_error"] = str(error)
        st.session_state["last_price_fetch"] = now_ts
        st.session_state["live_spot_price_changed"] = False
        return

    previous_price = _optional_float_safe(st.session_state.get("live_spot_price"))
    st.session_state["live_spot_price"] = float(price)
    st.session_state["live_spot_error"] = ""
    st.session_state["last_price_fetch"] = now_ts
    st.session_state["live_last_price_update_label"] = datetime.now().strftime("%H:%M:%S")
    st.session_state["live_spot_price_changed"] = (
        previous_price is None or abs(float(previous_price) - float(price)) >= 1e-6
    )
    logger.debug("REFRESH | tick | %s = $%s | next in 10s", ticker, f"{float(price):,.2f}")
    logger.debug("PRICE UPDATE | %s | $%s | source=yfinance", ticker, f"{float(price):,.2f}")


def _parse_live_custom_strikes(raw_text: str) -> Tuple[List[float], List[str]]:
    text = str(raw_text or "").strip()
    if not text:
        return [], []

    strikes_by_key: Dict[str, float] = {}
    invalid_tokens: List[str] = []
    for token in re.split(r"[\s,;]+", text):
        candidate = str(token or "").strip()
        if not candidate:
            continue
        cleaned = candidate.replace("$", "")
        parsed = _optional_float_safe(cleaned)
        if parsed is None or float(parsed) <= 0.0:
            invalid_tokens.append(candidate)
            continue
        strikes_by_key[_live_strike_key(float(parsed))] = float(parsed)
    return sorted(strikes_by_key.values()), invalid_tokens


def _parse_live_custom_ivs(raw_text: str) -> Tuple[List[float], List[str]]:
    text = str(raw_text or "").strip()
    if not text:
        return [], []

    values: List[float] = []
    invalid_tokens: List[str] = []
    for token in re.split(r"[\s,;]+", text):
        candidate = str(token or "").strip()
        if not candidate:
            continue
        parsed = _optional_float_safe(candidate)
        if parsed is None or not (0.01 <= float(parsed) <= 99.99):
            invalid_tokens.append(candidate)
            continue
        values.append(float(parsed))
    return values, invalid_tokens


def _live_strike_range_step_text(strikes: List[float]) -> str:
    if not strikes:
        return "No strikes available."
    ordered = sorted(float(value) for value in strikes)
    if len(ordered) == 1:
        return f"IV needed for strike \\${ordered[0]:,.2f}."

    diffs = [ordered[idx + 1] - ordered[idx] for idx in range(len(ordered) - 1)]
    positive_diffs = [diff for diff in diffs if diff > 0.0]
    if not positive_diffs:
        return f"IV range: \\${ordered[0]:,.2f} to \\${ordered[-1]:,.2f}."

    rounded_steps = [round(step, 8) for step in positive_diffs]
    step_text: str
    if len(set(rounded_steps)) == 1:
        step_text = f"${rounded_steps[0]:,.2f}"
    else:
        step_text = f"~${float(np.median(rounded_steps)):,.2f} (varies)"
    return f"IV range: \\${ordered[0]:,.2f} to \\${ordered[-1]:,.2f} | Step: {step_text}"


def _infer_live_event_expiry(event_data: Dict[str, Any]) -> Optional[datetime]:
    markets = event_data.get("markets") if isinstance(event_data, dict) else None
    if not isinstance(markets, list):
        return None

    candidates: List[datetime] = []
    for market in markets:
        if not isinstance(market, dict):
            continue
        end_dt = _parse_market_datetime(
            market.get("end_date")
            or market.get("endDate")
            or market.get("end_date_iso")
            or market.get("endDateIso")
        )
        if end_dt is not None:
            candidates.append(end_dt)
    if not candidates:
        return None

    now_dt = _utc_now()
    future_candidates = sorted(dt for dt in candidates if dt > now_dt)
    if future_candidates:
        return future_candidates[0]
    return sorted(candidates)[-1]


def _render_live_market_sidebar_iv_inputs() -> None:
    if bool(st.session_state.pop("live_reset_sidebar_strikes_and_ivs", False)):
        st.session_state["live_custom_strikes_text"] = ""
        st.session_state["live_custom_ivs_text"] = ""
    if bool(st.session_state.pop("live_reset_sidebar_ivs", False)):
        st.session_state["live_custom_ivs_text"] = ""

    st.markdown("---")
    st.markdown("### Strike Probabilities")
    event_data = st.session_state.get("live_event_data")
    if not isinstance(event_data, dict):
        st.caption("Load a live event first.")
        return

    markets = event_data.get("markets")
    if not isinstance(markets, list):
        markets = []

    event_title = str(event_data.get("event_title") or "Polymarket Event")
    first_question = ""
    if markets and isinstance(markets[0], dict):
        first_question = str(markets[0].get("question", "")).strip()
    detect_source = event_title if event_title.strip().lower() != "polymarket event" else first_question
    detected_class = detect_asset_class(detect_source or first_question)
    ticker_symbol = _resolve_live_spot_symbol(event_title, markets, detected_class)
    expiry_dt = _infer_live_event_expiry(event_data)

    st.caption("Paste IVs to map directly onto currently shown contracts (top to bottom).")
    strikes = _collect_visible_live_contract_strikes(event_data)
    if not strikes:
        st.caption("No visible contracts with strikes. Adjust filters or load another market.")
        return

    strikes = sorted(float(value) for value in strikes)
    st.caption(_live_strike_range_step_text(strikes))

    if len(strikes) > 30:
        st.caption(f"Showing first 30 of {len(strikes)} strikes.")
        strikes = strikes[:30]

    should_prefill_sidebar_ivs = bool(st.session_state.get("live_prefill_sidebar_ivs_from_map", False))
    if should_prefill_sidebar_ivs:
        existing_map = st.session_state.get("live_iv_by_strike")
        if isinstance(existing_map, dict):
            iv_tokens: List[str] = []
            for strike in strikes:
                strike_key = _live_strike_key(float(strike))
                iv_value = _optional_float_safe(existing_map.get(strike_key))
                if iv_value is None:
                    continue
                iv_tokens.append(f"{float(iv_value):.2f}".rstrip("0").rstrip("."))
            if iv_tokens:
                st.session_state["live_custom_ivs_text"] = ", ".join(iv_tokens)
        st.session_state["live_prefill_sidebar_ivs_from_map"] = False

    st.text_input(
        "IVs (%, comma separated)",
        key="live_custom_ivs_text",
        placeholder="e.g. 45.0, 42.5, 40.0",
    )
    iv_values, invalid_iv_tokens = _parse_live_custom_ivs(st.session_state.get("live_custom_ivs_text", ""))
    if invalid_iv_tokens:
        shown = ", ".join(invalid_iv_tokens[:3])
        suffix = "..." if len(invalid_iv_tokens) > 3 else ""
        st.caption(f"Ignored invalid IV values: {shown}{suffix}")

    if st.button("Clear Strike IVs", key="live_clear_iv_inputs", width="stretch"):
        st.session_state["live_reset_sidebar_ivs"] = True
        st.session_state["live_iv_by_strike"] = {}
        st.session_state["live_strike_probability_rows"] = []
        st.rerun()

    allowed_keys = {_live_strike_key(value) for value in strikes}
    updated_map: Dict[str, float] = {}
    for idx, strike in enumerate(strikes):
        if idx >= len(iv_values):
            break
        strike_key = _live_strike_key(strike)
        if strike_key not in allowed_keys:
            continue
        updated_map[strike_key] = float(iv_values[idx])

    if iv_values:
        if len(iv_values) < len(strikes):
            st.caption(
                f"Mapped {len(iv_values)} IV values to the lowest {len(iv_values)} strikes. "
                f"{len(strikes) - len(iv_values)} strike(s) have no IV."
            )
        elif len(iv_values) > len(strikes):
            st.caption(f"Used first {len(strikes)} IV values. Ignored {len(iv_values) - len(strikes)} extra value(s).")
        else:
            st.caption("IV values mapped to contracts in ascending strike order.")
    else:
        st.caption("Paste IVs in ascending-strike order: first IV -> lowest strike.")

    st.session_state["live_iv_by_strike"] = updated_map
    _sync_contract_ivs_from_strike_map(event_data, updated_map)
    mapping_pairs = [
        {
            "contract_rank": idx + 1,
            "strike": float(strike),
            "iv_percent": float(updated_map.get(_live_strike_key(strike))),
        }
        for idx, strike in enumerate(strikes)
        if _live_strike_key(strike) in updated_map
    ]
    mapping_signature = json.dumps(mapping_pairs, sort_keys=True)
    if mapping_signature != str(st.session_state.get("live_last_iv_mapping_signature", "")):
        st.session_state["live_last_iv_mapping_signature"] = mapping_signature
        _terminal_live_debug(
            "iv_mapping_applied",
            mapped_count=len(mapping_pairs),
            visible_contracts=len(strikes),
            iv_values_supplied=len(iv_values),
            mapping_preview=mapping_pairs[:12],
        )

    if not CALC_ENGINE_AVAILABLE:
        st.caption("Probability engine unavailable for strike calculations.")
        return
    if not ticker_symbol:
        st.caption("Could not infer ticker from this slug/event.")
        return
    if expiry_dt is None:
        st.caption("Could not infer expiry from this slug/event.")
        return

    spot_price = _optional_float_safe(st.session_state.get("live_spot_price"))
    spot_error = str(st.session_state.get("live_spot_error", ""))
    if spot_price is None:
        spot_price, spot_error = fetch_current_price_for_ticker(ticker_symbol)
    if spot_price is None:
        st.caption(f"Spot unavailable for {ticker_symbol}: {spot_error or 'Unknown error'}")
        return

    expiry_local = expiry_dt.astimezone()
    expiry_time_local = expiry_local.time().replace(second=0, microsecond=0, tzinfo=None)
    t_years, _, _, horizon_error = compute_time_horizon(
        start_date=date.today(),
        expiry_date=expiry_local.date(),
        horizon_basis="Calendar Days",
        expiry_time_value=expiry_time_local,
    )
    if horizon_error or t_years is None:
        st.caption(horizon_error or "Invalid expiry horizon.")
        return

    manual_rate_decimal = float(st.session_state.get("calc_rf_pct", 4.0)) / 100.0
    rf_rate = float(manual_rate_decimal)
    rf_label = f"Manual fallback ({manual_rate_decimal * 100.0:.2f}%)"
    try:
        rf_result = resolve_risk_free_rate(
            t_years=float(t_years),
            auto_fetch=True,
            manual_rate_decimal=float(manual_rate_decimal),
            cache_path=RISK_FREE_CACHE_FILE,
            ttl_seconds=6 * 3600,
        )
        rf_rate = float(rf_result.rate_decimal)
        rf_label = f"{rf_result.selected_label} ({rf_result.rate_percent:.2f}%)"
    except Exception:
        pass

    probability_rows: List[Dict[str, Any]] = []
    for strike in strikes:
        strike_key = _live_strike_key(strike)
        iv_percent = _optional_float_safe(updated_map.get(strike_key))
        if iv_percent is None:
            continue
        try:
            params = MarketInputs(
                S0=float(spot_price),
                K=float(strike),
                T=float(t_years),
                r=float(rf_rate),
                mu=0.0,
                sigma=float(iv_percent) / 100.0,
                mode="RISK_NEUTRAL",
            )
            analytical = analytical_gbm(params)
            prob_above = float(analytical.finish_above)
        except Exception:
            continue
        probability_rows.append(
            {
                "Strike": float(strike),
                "IV %": float(iv_percent),
                "P(>=K)": float(prob_above),
                "P(<K)": float(max(0.0, min(1.0, 1.0 - prob_above))),
            }
        )

    st.caption(
        f"Ticker `{ticker_symbol}` | Spot ${float(spot_price):,.2f} | "
        f"Expiry {expiry_local.strftime('%Y-%m-%d %H:%M')} | r {rf_label}"
    )
    if not probability_rows:
        st.caption("Enter IV values to calculate probabilities.")
        st.session_state["live_strike_probability_rows"] = []
        return
    st.session_state["live_strike_probability_rows"] = probability_rows


def _price_color(price: float) -> str:
    distance = abs(float(price) - 0.5)
    if distance < 0.1:
        return "#FEF3C7"
    return "#DCFCE7"


def _format_cents(probability: Optional[float], *, decimals: int = 2) -> str:
    value = _optional_float_safe(probability)
    if value is None:
        return "N/A"
    return f"{value * 100.0:.{decimals}f}c"


def _clamp_probability(probability: float) -> float:
    return max(0.0001, min(0.9999, float(probability)))


def _derive_yes_no_asks(
    *,
    yes_ask: Optional[float],
    no_ask: Optional[float],
    yes_fallback: Optional[float] = None,
    no_fallback: Optional[float] = None,
) -> Tuple[float, float]:
    yes_val = _optional_float_safe(yes_ask)
    if yes_val is None:
        yes_val = _optional_float_safe(yes_fallback)
    if yes_val is None:
        yes_val = 0.5
    yes_val = _clamp_probability(float(yes_val))

    no_val = _optional_float_safe(no_ask)
    if no_val is None:
        no_val = _optional_float_safe(no_fallback)
    if no_val is None:
        no_val = 1.0 - float(yes_val)
    no_val = _clamp_probability(float(no_val))
    return float(yes_val), float(no_val)


def _compute_spread_context(yes_ask: float, no_ask: float) -> Dict[str, float]:
    yes = _clamp_probability(float(yes_ask))
    no = _clamp_probability(float(no_ask))
    dead_zone = max(0.0, (yes + no) - 1.0)
    return {
        "dead_zone": float(dead_zone),
        "buy_yes_need_above": float(yes),
        "buy_no_need_below": float(1.0 - no),
    }


def _compute_side_edges(model_prob: float, yes_ask: float, no_ask: float) -> Dict[str, float]:
    model = max(0.0, min(1.0, float(model_prob)))
    yes = _clamp_probability(float(yes_ask))
    no = _clamp_probability(float(no_ask))
    return {
        "edge_yes": float(model - yes),
        "edge_no": float((1.0 - model) - no),
    }


def _spread_width_label(dead_zone: float) -> str:
    value = float(max(0.0, dead_zone))
    if value > 0.10:
        return "Very wide spread"
    if value > 0.05:
        return "Moderate spread"
    if value > 0.0:
        return "Tight spread"
    return "No spread cost"


def _render_live_compact_stat(
    col,
    label: str,
    value: str,
    subtext: Optional[str] = None,
    *,
    accent: str = "neutral",
    value_size_px: int = 22,
) -> None:
    col.markdown(
        _live_compact_card_html(
            label=label,
            value=value,
            subtext=subtext,
            accent=accent,
            value_size_px=value_size_px,
        ),
        unsafe_allow_html=True,
    )


def _live_compact_card_html(
    *,
    label: str,
    value: str,
    subtext: Optional[str] = None,
    accent: str = "neutral",
    value_size_px: int = 22,
    extra_classes: str = "",
    extra_inner_html: str = "",
) -> str:
    accent_value = accent if accent in {"neutral", "model", "kelly"} else "neutral"
    label_safe = html.escape(str(label))
    value_safe = html.escape(str(value))
    subtext_safe = html.escape(str(subtext)) if subtext is not None else ""
    class_suffix = f" {extra_classes.strip()}" if str(extra_classes).strip() else ""
    sub_html = f"<div class='live-stat-card-subtext'>{subtext_safe}</div>" if subtext is not None else ""
    return (
        f"<div class='live-stat-card live-stat-card--{accent_value}{class_suffix}'>"
        "<div class='live-stat-card-body'>"
        f"<div class='live-stat-card-label'>{label_safe}</div>"
        f"<div class='live-stat-card-value live-stat-card-value--{accent_value}' style='font-size:{int(value_size_px)}px;'>{value_safe}</div>"
        f"{sub_html}"
        "</div>"
        f"{extra_inner_html}"
        "</div>"
    )


def _render_live_ws_debug_panel(ws_connected: bool, ws_status: Dict[str, Any]) -> None:
    status = ws_status if isinstance(ws_status, dict) else {}
    thread_alive = bool(status.get("thread_alive", False))
    keepalive_alive = bool(status.get("keepalive_thread_alive", False))
    subscription_count = int(_to_float_default(status.get("subscription_count"), default=0.0))
    price_count = int(_to_float_default(status.get("price_count"), default=0.0))
    last_msg_age = _optional_float_safe(status.get("last_message_age_seconds"))
    last_error = str(status.get("last_error") or "").strip()

    age_text = f"{float(last_msg_age):.1f}s" if last_msg_age is not None else "n/a"
    status_line = (
        f"WS Debug | connected={ws_connected} | thread={thread_alive} | keepalive={keepalive_alive} | "
        f"subs={subscription_count} | prices={price_count} | last_msg_age={age_text}"
    )
    st.caption(status_line)
    if last_error:
        st.caption(f"WS Last Error: {last_error}")


def _is_missing_websocket_dependency(error_text: Any) -> bool:
    text = str(error_text or "").strip().lower()
    return (
        "websocket-client package is unavailable" in text
        or "no module named 'websocket'" in text
    )


def _extract_yes_no_token_ids(market: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    yes_token: Optional[str] = None
    no_token: Optional[str] = None
    fallback: List[str] = []

    for token in market.get("tokens", []):
        if not isinstance(token, dict):
            continue
        token_id = str(token.get("token_id") or token.get("tokenId") or token.get("asset_id") or token.get("id") or "").strip()
        if not token_id:
            continue
        fallback.append(token_id)
        outcome = str(token.get("outcome") or "").strip().lower()
        if outcome == "yes" and yes_token is None:
            yes_token = token_id
        elif outcome == "no" and no_token is None:
            no_token = token_id

    if yes_token is None and fallback:
        yes_token = fallback[0]
    if no_token is None and len(fallback) > 1:
        no_token = fallback[1]
    return yes_token, no_token


def _collect_live_token_ids(event_data: Dict[str, Any]) -> List[str]:
    token_ids: List[str] = []
    seen = set()
    for market in event_data.get("markets", []):
        if not isinstance(market, dict):
            continue
        for token in market.get("tokens", []):
            if not isinstance(token, dict):
                continue
            token_id = str(token.get("token_id") or "").strip()
            if not token_id or token_id in seen:
                continue
            seen.add(token_id)
            token_ids.append(token_id)
    return token_ids


def _stop_live_ws_client() -> None:
    ws_client = st.session_state.get("live_ws_client")
    if ws_client is None and WebSocketManager is None:
        return
    live_debug_event("live_ws_stop_requested")
    try:
        if ws_client is not None and hasattr(ws_client, "disconnect"):
            ws_client.disconnect()
        elif ws_client is not None and hasattr(ws_client, "stop"):
            ws_client.stop()
        elif WebSocketManager is not None:
            WebSocketManager.get_instance().disconnect()
    except Exception:
        pass
    st.session_state["live_ws_client"] = None
    st.session_state["live_ws_connected"] = False


def _start_live_ws_client(token_ids: List[str], *, force: bool = False) -> Optional[str]:
    normalized_ids = [token_id for token_id in token_ids if str(token_id).strip()]
    st.session_state["live_ws_last_reconnect_attempt"] = time_module.time()
    if force:
        st.session_state["live_ws_disabled_reason"] = ""
    if not normalized_ids:
        LOGGER.debug("Live Market websocket subscription status: subscribed=no count=0 connected=False")
        return "No market tokens were found to subscribe."
    blocked_reason = str(st.session_state.get("live_ws_disabled_reason", "")).strip()
    if blocked_reason and not force:
        return blocked_reason
    if WebSocketManager is None:
        error_text = "websocket-client is not available in this environment."
        st.session_state["live_ws_disabled_reason"] = error_text
        return error_text

    try:
        ws_client = WebSocketManager.get_instance()
        connect_error = ws_client.connect_and_subscribe(normalized_ids)
        if connect_error:
            return str(connect_error)
        # Give the socket a brief window to complete handshake in background.
        for _ in range(5):
            if bool(getattr(ws_client, "connected", False)):
                break
            time_module.sleep(0.2)
    except ImportError as exc:
        error_text = str(exc)
        if _is_missing_websocket_dependency(error_text):
            st.session_state["live_ws_disabled_reason"] = error_text
        return error_text
    except Exception as exc:
        return f"Failed to start websocket connection: {exc}"

    st.session_state["live_ws_disabled_reason"] = ""
    st.session_state["live_ws_client"] = ws_client
    st.session_state["live_ws_connected"] = bool(ws_client.connected)
    ws_status = ws_client.get_status() if hasattr(ws_client, "get_status") else {}
    subscription_count = len(normalized_ids)
    LOGGER.debug(
        "Live Market websocket subscription status: subscribed=%s count=%s connected=%s",
        "yes" if subscription_count > 0 else "no",
        subscription_count,
        bool(ws_client.connected),
    )
    live_debug_event(
        "live_ws_started",
        subscription_count=len(normalized_ids),
        connected=bool(ws_client.connected),
        ws_status=ws_status,
    )
    return None


def _asset_to_quote_symbol(asset: Optional[str]) -> Optional[str]:
    if asset is None:
        return None
    mapping = {
        "BTC": "BTC-USD",
        "BITCOIN": "BTC-USD",
        "XBT": "BTC-USD",
        "ETH": "ETH-USD",
        "ETHEREUM": "ETH-USD",
        "SOL": "SOL-USD",
        "SOLANA": "SOL-USD",
        "AAPL": "AAPL",
        "TSLA": "TSLA",
        "NVDA": "NVDA",
        "MSFT": "MSFT",
        "META": "META",
        "AMZN": "AMZN",
        "GOOGL": "GOOGL",
        "NFLX": "NFLX",
        "AMD": "AMD",
        "SPY": "SPY",
        "QQQ": "QQQ",
        "IWM": "IWM",
        "DIA": "DIA",
        "S&P": "SPY",
        "NASDAQ": "QQQ",
        "DOW": "DIA",
        "INDEX": "SPY",
        "GOLD": "GC=F",
        "XAU": "GC=F",
        "GLD": "GLD",
        "XAUUSD": "GC=F",
        "OIL": "CL=F",
        "CRUDE": "CL=F",
        "WTI": "CL=F",
        "BRENT": "BZ=F",
        "USO": "USO",
        "CL": "CL=F",
        "EURUSD": "EURUSD=X",
        "EUR": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "GBP": "GBPUSD=X",
        "JPY": "JPY=X",
        "USD": "DX-Y.NYB",
        "FOREX": "EURUSD=X",
        "DOLLAR": "DX-Y.NYB",
    }
    token = str(asset).strip().upper()
    direct = mapping.get(token)
    if direct:
        return direct

    for key, symbol in mapping.items():
        if re.fullmatch(r"[A-Z0-9]+", key):
            if re.search(rf"(?<![A-Z0-9]){re.escape(key)}(?![A-Z0-9])", token):
                return symbol
        elif key in token:
            return symbol
    return None


def _format_rr_value(rr: Optional[float]) -> str:
    value = _optional_float_safe(rr)
    if value is None:
        return "N/A"
    if np.isinf(value):
        return "1:∞"
    return f"1:{float(value):.2f}"


@timed("poll_live_orderbooks")
def _poll_live_orderbooks(event_data: Dict[str, Any], *, max_retries: int = 3) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    token_ids = _collect_live_token_ids(event_data)
    cache: Dict[str, Dict[str, Any]] = dict(st.session_state.get("live_orderbook_cache") or {})
    errors: List[str] = []
    live_debug_event("live_orderbook_poll_start", token_count=len(token_ids), max_retries=max_retries)

    for token_id in token_ids:
        last_error = ""
        for attempt in range(max_retries):
            try:
                cache[token_id] = fetch_live_orderbook(token_id)
                last_error = ""
                break
            except RuntimeError as exc:
                last_error = str(exc)
                if "429" in last_error and attempt < (max_retries - 1):
                    time_module.sleep(float(2 ** attempt))
                    continue
                if "429" in last_error:
                    errors.append("Polymarket orderbook rate-limited (429); some prices may be stale.")
                else:
                    errors.append(f"Failed to fetch orderbook for token {token_id[:8]}: {last_error}")
                break
            except Exception as exc:
                last_error = str(exc)
                errors.append(f"Failed to fetch orderbook for token {token_id[:8]}: {last_error}")
                break

    st.session_state["live_orderbook_cache"] = cache
    st.session_state["live_orderbook_last_refresh_iso"] = now_iso()
    st.session_state["live_last_orderbook_poll_ts"] = time_module.time()
    live_debug_event("live_orderbook_poll_complete", cached_count=len(cache), error_count=len(errors))
    return cache, errors


def _build_live_market_snapshot(
    market: Dict[str, Any],
    ws_prices: Dict[str, Dict[str, Any]],
    orderbook_cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    yes_token, no_token = _extract_yes_no_token_ids(market)
    yes_ws = ws_prices.get(str(yes_token), {}) if yes_token else {}
    no_ws = ws_prices.get(str(no_token), {}) if no_token else {}
    yes_ob = orderbook_cache.get(str(yes_token), {}) if yes_token else {}
    no_ob = orderbook_cache.get(str(no_token), {}) if no_token else {}

    base_yes = _optional_float_safe(market.get("yes_price"))
    base_no = _optional_float_safe(market.get("no_price"))

    yes_price = (
        _optional_float_safe(yes_ws.get("mid_price"))
        or _optional_float_safe(yes_ws.get("last_trade_price"))
        or _optional_float_safe(yes_ob.get("mid_price"))
        or base_yes
    )
    no_price = (
        _optional_float_safe(no_ws.get("mid_price"))
        or _optional_float_safe(no_ws.get("last_trade_price"))
        or _optional_float_safe(no_ob.get("mid_price"))
        or base_no
    )

    if yes_price is None and no_price is not None:
        yes_price = max(0.0, min(1.0, 1.0 - no_price))
    if no_price is None and yes_price is not None:
        no_price = max(0.0, min(1.0, 1.0 - yes_price))
    if yes_price is None:
        yes_price = 0.0
    if no_price is None:
        no_price = max(0.0, min(1.0, 1.0 - yes_price))

    yes_bid = (
        _optional_float_safe(yes_ws.get("best_bid"))
        or _optional_float_safe(yes_ob.get("best_bid"))
    )
    yes_ask = (
        _optional_float_safe(yes_ws.get("best_ask"))
        or _optional_float_safe(yes_ob.get("best_ask"))
        or _optional_float_safe(yes_ws.get("mid_price"))
        or _optional_float_safe(yes_ob.get("mid_price"))
        or yes_price
    )
    no_bid = (
        _optional_float_safe(no_ws.get("best_bid"))
        or _optional_float_safe(no_ob.get("best_bid"))
    )
    no_ask = (
        _optional_float_safe(no_ws.get("best_ask"))
        or _optional_float_safe(no_ob.get("best_ask"))
        or _optional_float_safe(no_ws.get("mid_price"))
        or _optional_float_safe(no_ob.get("mid_price"))
        or no_price
    )

    yes_mid = (
        _optional_float_safe(yes_ws.get("mid_price"))
        or _optional_float_safe(yes_ob.get("mid_price"))
        or ((yes_bid + yes_ask) / 2.0 if (yes_bid is not None and yes_ask is not None) else None)
    )
    no_mid = (
        _optional_float_safe(no_ws.get("mid_price"))
        or _optional_float_safe(no_ob.get("mid_price"))
        or ((no_bid + no_ask) / 2.0 if (no_bid is not None and no_ask is not None) else None)
    )
    spread_yes = (yes_ask - yes_bid) if (yes_bid is not None and yes_ask is not None) else None
    spread_no = (no_ask - no_bid) if (no_bid is not None and no_ask is not None) else None
    mid_price = yes_mid
    if mid_price is None and no_mid is not None:
        mid_price = max(0.0, min(1.0, 1.0 - no_mid))
    if mid_price is None:
        mid_price = _optional_float_safe(yes_price)
    spread = spread_yes

    latest_update = yes_ws.get("last_update") or no_ws.get("last_update") or st.session_state.get("live_orderbook_last_refresh_iso")
    return {
        "yes_token": yes_token,
        "no_token": no_token,
        "yes_price": float(yes_price),
        "no_price": float(no_price),
        "yes_bid": float(yes_bid) if yes_bid is not None else None,
        "yes_ask": float(yes_ask) if yes_ask is not None else None,
        "no_bid": float(no_bid) if no_bid is not None else None,
        "no_ask": float(no_ask) if no_ask is not None else None,
        "best_bid": yes_bid,
        "best_ask": yes_ask,
        "spread": float(spread) if spread is not None else None,
        "spread_yes": float(spread_yes) if spread_yes is not None else None,
        "spread_no": float(spread_no) if spread_no is not None else None,
        "mid_price": float(mid_price) if mid_price is not None else None,
        "last_update": latest_update,
        "yes_orderbook": yes_ob if isinstance(yes_ob, dict) else {},
        "no_orderbook": no_ob if isinstance(no_ob, dict) else {},
    }


def _select_contract_fields(direction: Optional[str]) -> Tuple[str, str]:
    normalized = str(direction or "").strip().lower()
    contract_type = TOUCH_ANYTIME if normalized == "touch" else FINISH_ABOVE
    contract_direction = BELOW_STRIKE if normalized == "below" else ABOVE_STRIKE
    return contract_type, contract_direction


def _resolve_live_spot_symbol(
    event_title: str,
    markets: List[Dict[str, Any]],
    detected_asset: Dict[str, Any],
) -> Optional[str]:
    candidate_terms: List[str] = []
    detected_from = str(detected_asset.get("detected_from") or "").strip()
    if detected_from:
        candidate_terms.append(detected_from)
    if event_title.strip():
        candidate_terms.append(event_title.strip())
    for market in markets[:3]:
        if not isinstance(market, dict):
            continue
        question = str(market.get("question", "")).strip()
        if question:
            candidate_terms.append(question)
        target_meta = market.get("target_meta")
        if isinstance(target_meta, dict):
            asset_hint = str(target_meta.get("asset") or "").strip()
            if asset_hint:
                candidate_terms.append(asset_hint)

    for term in candidate_terms:
        resolved = _asset_to_quote_symbol(term)
        if resolved:
            return resolved

    return None


def _prefill_trade_from_live_market(
    *,
    market: Dict[str, Any],
    question: str,
    target_meta: Dict[str, Any],
    direction: str,
    asset_label: str,
    entry_price_actual: float,
    entry_price_mid: Optional[float],
    spread_at_entry: Optional[float],
    effective_edge: Optional[float],
) -> None:
    market_probability_entry = min(max(float(entry_price_actual), 0.0001), 0.9999)
    contract_type, contract_direction = _select_contract_fields(target_meta.get("direction"))
    strike_price = _optional_float_safe(target_meta.get("target_price"))
    expiry_dt = _parse_market_datetime(
        market.get("end_date")
        or market.get("endDate")
        or market.get("end_date_iso")
        or market.get("endDateIso")
    )

    st.session_state["trade_date_placed"] = date.today()
    st.session_state["trade_asset_input"] = asset_label.strip() or "UNKNOWN"
    st.session_state["trade_contract_input"] = question.strip()
    st.session_state["trade_strike_price_input"] = float(strike_price) if strike_price is not None else 0.0
    st.session_state["trade_expiry_date"] = expiry_dt.date() if expiry_dt is not None else date.today()
    st.session_state["trade_contract_type_input"] = contract_type
    st.session_state["trade_contract_direction_input"] = contract_direction
    st.session_state["trade_market_price_entry_input"] = float(market_probability_entry)
    st.session_state["trade_direction_input"] = str(direction).upper()
    st.session_state["trade_entry_price_mid_input"] = (
        float(entry_price_mid) if entry_price_mid is not None else float(market_probability_entry)
    )
    st.session_state["trade_entry_price_actual_input"] = float(market_probability_entry)
    st.session_state["trade_spread_at_entry_input"] = _optional_float_safe(spread_at_entry)
    st.session_state["trade_effective_edge_input"] = _optional_float_safe(effective_edge)

    model_probability = _optional_float_safe(st.session_state.get("latest_model_probability"))
    if model_probability is not None:
        st.session_state["trade_model_probability_input"] = float(model_probability)
        bankroll_for_kelly = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
        kelly_fraction_for_calc = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))
        if str(direction).upper() == "YES":
            yes_market_prob_for_kelly = market_probability_entry
            no_market_prob_for_kelly = min(max(1.0 - market_probability_entry, 0.0001), 0.9999)
        else:
            no_market_prob_for_kelly = market_probability_entry
            yes_market_prob_for_kelly = min(max(1.0 - market_probability_entry, 0.0001), 0.9999)
        try:
            live_kelly_inputs = KellyInputs(
                your_probability=float(model_probability),
                market_probability=float(yes_market_prob_for_kelly),
                no_market_probability=float(no_market_prob_for_kelly),
                bankroll=float(bankroll_for_kelly),
                kelly_fraction=float(kelly_fraction_for_calc),
            )
            live_kelly_rec = compute_kelly_recommendation(live_kelly_inputs)
        except ValueError:
            pass
        else:
            st.session_state["latest_kelly_recommendation"] = asdict(live_kelly_rec)
            st.session_state["latest_kelly_source"] = "live_market_ask_price"
            st.session_state["kelly_prefill_probability"] = float(model_probability)
            st.session_state["kelly_your_probability_pct"] = float(model_probability) * 100.0
            st.session_state["kelly_market_probability_pct"] = float(yes_market_prob_for_kelly) * 100.0

    st.session_state["trade_prefill_pending"] = True
    st.session_state["pending_page_redirect"] = "Trade Log"
    st.rerun()


def _log_open_trade_from_live_market(
    *,
    market: Dict[str, Any],
    question: str,
    target_meta: Dict[str, Any],
    direction: str,
    asset_label: str,
    market_probability_entry: float,
    entry_price_mid: Optional[float],
    spread_at_entry: Optional[float],
    effective_edge: Optional[float],
    kelly_recommended_amount: float,
) -> Tuple[bool, str]:
    latest_confidence_payload = st.session_state.get("latest_confidence_payload") or {}
    latest_confidence_score = _optional_float_safe(st.session_state.get("latest_confidence_score"))
    latest_rf_context = st.session_state.get("latest_risk_free_context") or {}
    latest_rf_rate_decimal = _optional_float_safe(latest_rf_context.get("rate_decimal"))
    latest_rf_source = str(latest_rf_context.get("source", ""))
    latest_rf_label = str(latest_rf_context.get("selected_label", ""))
    latest_rf_fetched_at = str(latest_rf_context.get("fetched_at", ""))

    contract_type, contract_direction = _select_contract_fields(target_meta.get("direction"))
    strike_price = _optional_float_safe(target_meta.get("target_price"))
    expiry_dt = _parse_market_datetime(
        market.get("end_date")
        or market.get("endDate")
        or market.get("end_date_iso")
        or market.get("endDateIso")
    )

    model_probability = _optional_float_safe(st.session_state.get("latest_model_probability"))
    if model_probability is None:
        model_probability = _optional_float_safe(st.session_state.get("trade_model_probability_input"))
    if model_probability is None:
        model_probability = 0.5

    kelly_amount = max(0.0, float(kelly_recommended_amount))
    if kelly_amount <= 0.0:
        return False, "Cannot log trade: Bet amount must be > 0."

    normalized_direction = str(direction or "").upper()
    if normalized_direction not in {"YES", "NO"}:
        return False, "Cannot log trade: Direction must be YES or NO."

    trade = {
        "id": new_trade_id(),
        "date_placed": date.today().isoformat(),
        "asset": (asset_label or "UNKNOWN").strip() or "UNKNOWN",
        "contract": question.strip(),
        "contract_type": normalize_contract_type(contract_type, default=FINISH_ABOVE),
        "contract_direction": normalize_contract_direction(contract_direction, default=ABOVE_STRIKE),
        "strike_price": float(strike_price) if strike_price is not None else 0.0,
        "expiry_date": expiry_dt.date().isoformat() if expiry_dt is not None else date.today().isoformat(),
        "model_probability": float(max(0.0001, min(0.9999, float(model_probability)))),
        "market_price_entry": float(max(0.0001, min(0.9999, float(market_probability_entry)))),
        "entry_price_mid": (
            float(max(0.0001, min(0.9999, float(entry_price_mid))))
            if entry_price_mid is not None
            else float(max(0.0001, min(0.9999, float(market_probability_entry))))
        ),
        "entry_price_actual": float(max(0.0001, min(0.9999, float(market_probability_entry)))),
        "spread_at_entry": _optional_float_safe(spread_at_entry),
        "effective_edge": _optional_float_safe(effective_edge),
        "direction": normalized_direction,
        "bet_amount": float(kelly_amount),
        "kelly_recommended_amount": float(kelly_amount),
        "risk_free_rate_used": latest_rf_rate_decimal,
        "risk_free_source": latest_rf_source,
        "risk_free_label": latest_rf_label,
        "risk_free_fetched_at": latest_rf_fetched_at,
        "status": "OPEN",
        "close_price": None,
        "profit_manual_input": None,
        "confidence_score": int(latest_confidence_score) if latest_confidence_score is not None else None,
        "confidence_label": str(latest_confidence_payload.get("label", "N/A")),
        "confidence_breakdown": {
            "time_score": int(latest_confidence_payload.get("time_score", 0)),
            "distance_score": int(latest_confidence_payload.get("distance_score", 0)),
            "simulation_score": int(latest_confidence_payload.get("simulation_score", 0)),
            "model_score": int(latest_confidence_payload.get("model_score", 0)),
        }
        if latest_confidence_payload
        else {},
        "confidence_warnings": list(latest_confidence_payload.get("warnings", []))
        if latest_confidence_payload
        else [],
        "notes": "Logged from Live Market Kelly action.",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "resolved_at": None,
    }

    try:
        validate_trade_input(trade)
        normalized_trade = recompute_derived_fields(trade)
    except ValueError as exc:
        return False, f"Cannot log trade: {exc}"

    trades: List[Dict[str, Any]] = list(st.session_state.get("trades", []))
    trades.append(normalized_trade)
    try:
        save_trades(trades)
    except OSError as exc:
        return False, f"Failed to save trade: {exc}"

    st.session_state["trades"] = trades
    return True, (
        f"Trade logged: {normalized_direction} | {question[:36]} | "
        f"bet=${float(kelly_amount):,.2f}"
    )


def _load_live_event_from_url(raw_url: str) -> Dict[str, Any]:
    parsed = parse_polymarket_url(raw_url)
    slug = parsed.get("event_slug") or parsed.get("market_slug") or parsed.get("market_id")
    if not slug:
        raise ValueError("Could not parse URL. Paste a valid Polymarket event or market URL.")

    event_data = cached_fetch_event(str(slug))
    markets = event_data.get("markets") if isinstance(event_data, dict) else None
    if not isinstance(markets, list):
        markets = []
    enriched_markets: List[Dict[str, Any]] = []
    for market in markets:
        market_copy = dict(market) if isinstance(market, dict) else {}
        market_copy["target_meta"] = extract_target_price(str(market_copy.get("question", "")))
        enriched_markets.append(market_copy)

    live_debug_event(
        "live_event_loaded",
        slug=str(slug),
        event_slug=str(event_data.get("event_slug", "")),
        market_count=len(enriched_markets),
    )
    logger.debug(
        "MARKET LOADED | %s | contracts=%s",
        str(raw_url).strip(),
        len(enriched_markets),
    )

    return {
        "event_title": str(event_data.get("event_title", "Polymarket Event")) if isinstance(event_data, dict) else "Polymarket Event",
        "event_slug": str(event_data.get("event_slug", "")).strip().lower() if isinstance(event_data, dict) else "",
        "raw_url": str(raw_url).strip(),
        "parsed_url": parsed,
        "markets": enriched_markets,
    }


def _build_saved_gamma_snapshot(event_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(event_data, dict):
        return None
    markets = event_data.get("markets")
    if not isinstance(markets, list):
        return None

    snapshot_markets: List[Dict[str, Any]] = []
    for market in markets:
        if not isinstance(market, dict):
            continue
        market_copy = dict(market)
        if not isinstance(market_copy.get("target_meta"), dict):
            market_copy["target_meta"] = extract_target_price(str(market_copy.get("question", "")))
        snapshot_markets.append(market_copy)

    parsed_url = event_data.get("parsed_url")
    normalized_parsed_url = dict(parsed_url) if isinstance(parsed_url, dict) else {}
    return {
        "event_title": str(event_data.get("event_title", "Polymarket Event")).strip() or "Polymarket Event",
        "event_slug": str(event_data.get("event_slug", "")).strip().lower(),
        "raw_url": str(event_data.get("raw_url", "")).strip(),
        "parsed_url": normalized_parsed_url,
        "markets": snapshot_markets,
        "saved_at": now_iso(),
    }


def _load_live_event_from_snapshot(snapshot: Dict[str, Any], raw_url: str) -> Dict[str, Any]:
    if not isinstance(snapshot, dict):
        raise ValueError("Saved snapshot is not valid.")
    markets = snapshot.get("markets")
    if not isinstance(markets, list) or not markets:
        raise ValueError("Saved snapshot has no market data.")

    enriched_markets: List[Dict[str, Any]] = []
    for market in markets:
        if not isinstance(market, dict):
            continue
        market_copy = dict(market)
        if not isinstance(market_copy.get("target_meta"), dict):
            market_copy["target_meta"] = extract_target_price(str(market_copy.get("question", "")))
        enriched_markets.append(market_copy)
    if not enriched_markets:
        raise ValueError("Saved snapshot has no valid contracts.")

    parsed = snapshot.get("parsed_url")
    if not isinstance(parsed, dict):
        try:
            parsed = parse_polymarket_url(raw_url)
        except Exception:
            parsed = {}

    resolved_url = str(raw_url or snapshot.get("raw_url", "")).strip()
    event_data = {
        "event_title": str(snapshot.get("event_title", "Polymarket Event")).strip() or "Polymarket Event",
        "event_slug": str(snapshot.get("event_slug", "")).strip().lower(),
        "raw_url": resolved_url,
        "parsed_url": dict(parsed) if isinstance(parsed, dict) else {},
        "markets": enriched_markets,
    }
    logger.debug(
        "MARKET LOADED | %s | contracts=%s | source=saved_gamma_snapshot",
        resolved_url,
        len(enriched_markets),
    )
    return event_data


def _live_ws_refresh_seconds() -> float:
    return max(
        0.10,
        _to_float_default(os.getenv("LIVE_WS_REFRESH_SECONDS"), 1.0),
    )


def _live_rest_refresh_seconds() -> float:
    return max(
        5.0,
        _to_float_default(os.getenv("LIVE_REST_REFRESH_SECONDS"), 20.0),
    )


def _render_live_market_static_context(event_data: Dict[str, Any]) -> bool:
    event_markets = event_data.get("markets")
    markets: List[Dict[str, Any]] = event_markets if isinstance(event_markets, list) else []
    if not markets:
        st.info("No markets found for this event.")
        return False

    event_title = str(event_data.get("event_title") or "Polymarket Event")
    source_url = str(event_data.get("raw_url") or st.session_state.get("live_url_text", ""))
    st.subheader(event_title)
    st.caption(f"Markets: {len(markets)} | URL: {source_url}")
    if st.session_state.get("live_last_fetch_iso"):
        st.caption(f"Last fetch: {st.session_state.get('live_last_fetch_iso')}")
    ws_client = st.session_state.get("live_ws_client")
    ws_connected = bool(ws_client is not None and getattr(ws_client, "connected", False))
    if ws_connected:
        st.caption("Live websocket connected")
    else:
        st.caption("Websocket disconnected")

    first_question = ""
    if markets and isinstance(markets[0], dict):
        first_question = str(markets[0].get("question", "")).strip()
    detect_source = event_title if event_title.strip().lower() != "polymarket event" else first_question
    detected_class = detect_asset_class(detect_source or first_question)
    st.caption(f"{detected_class['label']} | {detected_class['reason']}")

    _apply_pending_saved_ivs_to_live_map(event_data)

    spot_symbol = _resolve_live_spot_symbol(event_title, markets, detected_class)
    previous_symbol = str(st.session_state.get("live_spot_symbol", "")).strip().upper()
    spot_price = _optional_float_safe(st.session_state.get("live_spot_price"))
    spot_error = str(st.session_state.get("live_spot_error", ""))

    if spot_symbol:
        normalized_spot_symbol = str(spot_symbol).strip().upper()
        if previous_symbol != normalized_spot_symbol:
            spot_price = None
            spot_error = ""
            st.session_state["last_price_fetch"] = 0.0
        if spot_price is None:
            try:
                spot_price = float(fetch_live_price(normalized_spot_symbol))
                spot_error = ""
                st.session_state["live_last_price_update_label"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["last_price_fetch"] = time_module.time()
                logger.debug(
                    "PRICE UPDATE | %s | $%s | source=yfinance",
                    normalized_spot_symbol,
                    f"{float(spot_price):,.2f}",
                )
            except Exception as error:
                spot_price = None
                spot_error = str(error)
                logger.error("FETCH FAILED | %s | %s", normalized_spot_symbol, str(error))
    else:
        spot_error = "Could not map this event to a quote symbol."

    st.session_state["live_spot_symbol"] = str(spot_symbol or "")
    st.session_state["live_spot_price"] = float(spot_price) if spot_price is not None else None
    st.session_state["live_spot_error"] = str(spot_error or "")
    last_update_label = str(st.session_state.get("live_last_price_update_label", "")).strip()
    if spot_price is not None and spot_symbol:
        if not last_update_label:
            last_update_label = datetime.now().strftime("%H:%M:%S")
            st.session_state["live_last_price_update_label"] = last_update_label
        st.caption(f"Last price update: {last_update_label} | {spot_symbol}: ${float(spot_price):,.2f}")

    slider_col, range_col = st.columns([2, 1])
    default_range = 15
    with slider_col:
        range_slider = int(
            st.number_input(
                "Max distance from spot (%)",
                min_value=1,
                max_value=50,
                value=int(st.session_state.get("live_range_slider_pct", default_range)),
                step=1,
                key="live_range_slider_pct",
            )
        )
    with range_col:
        if spot_price is not None:
            lower_bound = float(spot_price) * (1.0 - float(range_slider) / 100.0)
            upper_bound = float(spot_price) * (1.0 + float(range_slider) / 100.0)
            st.caption("Filter range")
            st.markdown(
                f"<div style='font-size:1.1rem;font-weight:600;'>${lower_bound:,.1f} to ${upper_bound:,.1f}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Filter range: spot unavailable")

    show_all_default = bool(spot_price is None)
    show_all = st.checkbox("Show all contracts", value=show_all_default, key="live_show_all_contracts")

    if spot_price is None:
        st.warning(f"Spot price unavailable. Showing all contracts. {spot_error or ''}".strip())
        show_all = True

    total_count = 0
    filtered_count = 0
    for market in markets:
        if not isinstance(market, dict):
            continue
        total_count += 1
        question = str(market.get("question", "")).strip()
        target_meta = market.get("target_meta")
        if not isinstance(target_meta, dict):
            target_meta = extract_target_price(question)
        target_price = _optional_float_safe(target_meta.get("target_price"))
        parse_success = bool(target_meta.get("parse_success")) and target_price is not None
        distance_pct: Optional[float] = None
        if spot_price is not None and parse_success and float(spot_price) > 0.0 and target_price is not None:
            distance_pct = abs(float(target_price) - float(spot_price)) / float(spot_price) * 100.0
        if spot_price is not None and (not show_all) and distance_pct is not None and distance_pct > float(range_slider):
            continue
        filtered_count += 1

    st.caption(f"Showing {filtered_count} of {total_count} contracts")
    return True


@timed("render_live")
def _render_live_market_prices_panel() -> None:
    event_data = st.session_state.get("live_event_data")
    if not isinstance(event_data, dict):
        st.info("Load a Polymarket event or market URL to begin.")
        return

    trade_log_notice = str(st.session_state.pop("live_trade_log_notice", "")).strip()
    if trade_log_notice:
        st.success(trade_log_notice)
    trade_log_error = str(st.session_state.pop("live_trade_log_error", "")).strip()
    if trade_log_error:
        st.error(trade_log_error)

    event_markets = event_data.get("markets")
    markets: List[Dict[str, Any]] = event_markets if isinstance(event_markets, list) else []
    if not markets:
        st.info("No markets found for this event.")
        return

    _apply_pending_saved_ivs_to_live_map(event_data)
    _maybe_refresh_live_spot_price()

    ws_client = st.session_state.get("live_ws_client")
    ws_connected = bool(ws_client is not None and getattr(ws_client, "connected", False))
    ws_status = ws_client.get_status() if (ws_client is not None and hasattr(ws_client, "get_status")) else {}
    st.session_state["live_ws_connected"] = ws_connected
    _log_live_ws_status(ws_connected, ws_status if isinstance(ws_status, dict) else {})

    if ws_connected:
        live_debug_event("live_ws_connected", ws_status=ws_status if isinstance(ws_status, dict) else {})
        st.session_state["live_ws_fallback_notified"] = False
    else:
        if isinstance(ws_status, dict):
            live_debug_event("live_ws_disconnected", ws_status=ws_status)
        if not bool(st.session_state.get("live_ws_fallback_notified", False)):
            live_debug_event("live_ws_fallback_to_rest")
            st.session_state["live_ws_fallback_notified"] = True

    auto_refresh_enabled = bool(st.session_state.get("auto_refresh_price", True))
    ws_refresh_interval = _live_ws_refresh_seconds()
    rest_refresh_interval = _live_rest_refresh_seconds()
    refresh_interval = ws_refresh_interval if ws_connected else rest_refresh_interval

    now_ts = time_module.time()
    next_refresh_epoch = float(st.session_state.get("live_next_refresh_epoch", 0.0))
    did_poll_orderbook = False
    if next_refresh_epoch <= 0.0:
        st.session_state["live_next_refresh_epoch"] = now_ts + refresh_interval
    elif auto_refresh_enabled and now_ts >= next_refresh_epoch:
        live_debug_event("live_auto_refresh_tick", ws_connected=ws_connected, interval_seconds=refresh_interval)
        last_poll = _to_float_default(st.session_state.get("live_last_orderbook_poll_ts"), default=0.0)
        if should_poll_orderbook(ws_connected, last_poll):
            orderbook_cache, poll_errors = _poll_live_orderbooks(event_data)
            st.session_state["live_orderbook_cache"] = orderbook_cache
            did_poll_orderbook = True
            for warning_text in poll_errors[:1]:
                live_debug_event("live_poll_warning", warning=warning_text)
        st.session_state["live_next_refresh_epoch"] = now_ts + refresh_interval
    elif not auto_refresh_enabled:
        st.session_state["live_next_refresh_epoch"] = now_ts + refresh_interval

    ws_prices_raw = ws_client.get_latest_prices() if ws_client is not None else {}
    ws_prices = ws_prices_raw if isinstance(ws_prices_raw, dict) else {}
    previous_ws_prices = st.session_state.get("live_last_ws_prices", {})
    if not isinstance(previous_ws_prices, dict):
        previous_ws_prices = {}

    min_ui_interval = max(0.2, _to_float_default(os.getenv("LIVE_UI_MIN_INTERVAL_SECONDS"), 1.0))
    min_ui_price_change = max(0.0001, _to_float_default(os.getenv("LIVE_UI_MIN_PRICE_CHANGE"), 0.005))
    ui_price_changed = False
    if auto_refresh_enabled:
        ui_price_changed = should_refresh_ui(
            ws_prices,
            previous_ws_prices,
            min_interval=min_ui_interval,
            min_price_change=min_ui_price_change,
        )

    ws_last_update = {
        str(token_id): data.get("last_update")
        for token_id, data in ws_prices.items()
        if isinstance(data, dict)
    }
    ws_snapshot = {
        "prices": dict(ws_prices),
        "last_update": ws_last_update,
        "captured_at": now_iso(),
    }
    st.session_state["ws_price_store"] = ws_snapshot["prices"]
    st.session_state["ws_last_update"] = ws_snapshot["last_update"]
    st.session_state["live_last_ws_prices"] = ws_snapshot["prices"]

    current_ws_counter = 0
    if ws_client is not None and hasattr(ws_client, "get_update_counter"):
        current_ws_counter = int(_to_float_default(ws_client.get_update_counter(), default=0.0))
    last_ws_counter = int(_to_float_default(st.session_state.get("last_ws_counter"), default=0.0))
    if current_ws_counter > last_ws_counter:
        st.session_state["last_ws_counter"] = current_ws_counter
        if not hasattr(st, "fragment") and ui_price_changed:
            rerun_now = time_module.time()
            last_rerun_ts = _to_float_default(st.session_state.get("last_ws_rerun_ts"), default=0.0)
            if (rerun_now - last_rerun_ts) >= min_ui_interval:
                st.session_state["last_ws_rerun_ts"] = rerun_now
                st.rerun()

    status_placeholder = st.empty()
    update_placeholder = st.empty()
    table_placeholder = st.empty()

    ws_status_label = "connected" if ws_connected else "disconnected"
    status_placeholder.caption(
        f"Connection: websocket {ws_status_label} | auto-refresh {'on' if auto_refresh_enabled else 'off'} | UI debounce {min_ui_interval:.1f}s"
    )

    spot_price = _optional_float_safe(st.session_state.get("live_spot_price"))
    spot_symbol = str(st.session_state.get("live_spot_symbol", "")).strip().upper()
    last_update_label = str(st.session_state.get("live_last_price_update_label", "")).strip()
    if spot_price is not None and spot_symbol and last_update_label:
        update_placeholder.caption(f"Last price update: {last_update_label} | {spot_symbol}: ${float(spot_price):,.2f}")

    spot_price_changed = bool(st.session_state.pop("live_spot_price_changed", False))
    filter_signature = json.dumps(
        {
            "range_pct": int(_to_float_default(st.session_state.get("live_range_slider_pct"), default=15.0)),
            "show_all": bool(st.session_state.get("live_show_all_contracts", False)),
        },
        sort_keys=True,
    )
    previous_filter_signature = str(st.session_state.get("live_filter_signature", ""))
    filter_changed = filter_signature != previous_filter_signature
    st.session_state["live_filter_signature"] = filter_signature
    recompute_required = bool(
        did_poll_orderbook
        or ui_price_changed
        or spot_price_changed
        or filter_changed
        or st.session_state.get("live_force_recompute", False)
    )
    st.session_state["live_force_recompute"] = False

    cached_batch_rows = st.session_state.get("live_last_batch_rows")
    batch_rows: List[Dict[str, Any]]
    if not recompute_required and isinstance(cached_batch_rows, list) and cached_batch_rows:
        batch_rows = cached_batch_rows
    else:
        orderbook_cache = st.session_state.get("live_orderbook_cache", {})
        if not isinstance(orderbook_cache, dict):
            orderbook_cache = {}

        default_range = 15
        range_slider = int(_to_float_default(st.session_state.get("live_range_slider_pct"), default=default_range))
        range_slider = max(1, min(50, range_slider))
        show_all_default = bool(spot_price is None)
        show_all = bool(st.session_state.get("live_show_all_contracts", show_all_default))
        if spot_price is None:
            show_all = True

        sorted_markets: List[Dict[str, Any]] = []
        for idx, market in enumerate(markets):
            if not isinstance(market, dict):
                continue
            question = str(market.get("question", "")).strip() or "Untitled market"
            target_meta = market.get("target_meta")
            if not isinstance(target_meta, dict):
                target_meta = extract_target_price(question)

            distance_pct: Optional[float] = None
            target_price = _optional_float_safe(target_meta.get("target_price"))
            parse_success = bool(target_meta.get("parse_success")) and target_price is not None
            if spot_price is not None and parse_success and float(spot_price) > 0.0 and target_price is not None:
                distance_pct = abs(float(target_price) - float(spot_price)) / float(spot_price) * 100.0
            if spot_price is not None and (not show_all) and distance_pct is not None and distance_pct > float(range_slider):
                continue

            snapshot = _build_live_market_snapshot(market, ws_prices, orderbook_cache)
            distance_sort = float(distance_pct) if distance_pct is not None else 10_000.0 + float(idx)
            strike_sort = float(target_price) if target_price is not None else 10_000_000.0 + float(idx)
            strike_key = _live_strike_key(float(target_price)) if target_price is not None else ""
            sorted_markets.append(
                {
                    "market": market,
                    "contract_id": _live_market_contract_id(market, fallback_index=idx),
                    "question": question,
                    "target_meta": target_meta,
                    "snapshot": snapshot,
                    "target_price": target_price,
                    "strike_key": strike_key,
                    "distance_pct": distance_pct,
                    "distance_sort": distance_sort,
                    "strike_sort": strike_sort,
                }
            )

        sorted_markets.sort(
            key=lambda item: (
                float(item.get("strike_sort", 0.0)),
                float(item.get("distance_sort", 0.0)),
            )
        )

        if not sorted_markets:
            table_placeholder.info("No contracts available under current filters.")
            st.session_state["live_last_batch_rows"] = []
            st.session_state["live_compact_rows_html"] = ""
            return

        model_iv_by_strike: Dict[str, float] = {}
        session_iv_map = st.session_state.get("live_iv_by_strike")
        if isinstance(session_iv_map, dict):
            for key, raw_iv in session_iv_map.items():
                iv_value = _optional_float_safe(raw_iv)
                if iv_value is None:
                    continue
                model_iv_by_strike[str(key)] = float(iv_value)

        model_signature = json.dumps(
            {
                "event_slug": str(event_data.get("event_slug", "")),
                "spot": round(float(spot_price), 8) if spot_price is not None else None,
                "ivs": [(k, round(v, 6)) for k, v in sorted(model_iv_by_strike.items())],
            },
            sort_keys=True,
        )
        if model_signature != str(st.session_state.get("live_model_prob_signature", "")):
            refreshed_model_probs = _compute_live_model_probabilities(
                event_data,
                spot_price=spot_price,
                iv_by_strike=model_iv_by_strike,
            )
            st.session_state["live_model_prob_by_strike"] = refreshed_model_probs
            st.session_state["live_model_prob_signature"] = model_signature

        model_prob_by_strike: Dict[str, float] = {}
        cached_prob_map = st.session_state.get("live_model_prob_by_strike")
        if isinstance(cached_prob_map, dict):
            for strike_key, raw_prob in cached_prob_map.items():
                prob_value = _optional_float_safe(raw_prob)
                if prob_value is None:
                    continue
                model_prob_by_strike[str(strike_key)] = float(prob_value)

        precomputed = st.session_state.get("live_precomputed") if isinstance(st.session_state.get("live_precomputed"), dict) else {}
        t_years = _optional_float_safe(precomputed.get("T")) if isinstance(precomputed, dict) else None
        rf_rate = _optional_float_safe(precomputed.get("risk_free")) if isinstance(precomputed, dict) else None

        if t_years is None or t_years <= 0.0:
            expiry_dt = _infer_live_event_expiry(event_data)
            if expiry_dt is not None:
                expiry_local = expiry_dt.astimezone()
                expiry_time_local = expiry_local.time().replace(second=0, microsecond=0, tzinfo=None)
                t_years, _, _, _ = compute_time_horizon(
                    start_date=date.today(),
                    expiry_date=expiry_local.date(),
                    horizon_basis="Calendar Days",
                    expiry_time_value=expiry_time_local,
                )
        if rf_rate is None:
            rf_rate = float(st.session_state.get("calc_rf_pct", 4.0)) / 100.0

        bankroll_for_kelly = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
        kelly_fraction_for_calc = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))

        batch_rows = batch_update_contracts(
            markets=sorted_markets,
            spot_price=spot_price,
            iv_map=model_iv_by_strike,
            ws_prices=ws_prices,
            bankroll=float(bankroll_for_kelly),
            kelly_fraction=float(kelly_fraction_for_calc),
            risk_free_rate=float(rf_rate),
            T=float(t_years or 0.0),
            precomputed_model_probs=model_prob_by_strike,
        )

        st.session_state["live_last_batch_rows"] = batch_rows

    if not batch_rows:
        table_placeholder.info("No contracts available under current filters.")
        st.session_state["live_compact_rows_html"] = ""
        return

    latest_updates = []
    for row in batch_rows:
        snapshot = row.get("snapshot") if isinstance(row.get("snapshot"), dict) else {}
        update_value = snapshot.get("last_update")
        if update_value:
            latest_updates.append(str(update_value))
    if latest_updates:
        update_placeholder.caption(f"Latest contract update: {latest_updates[-1]}")

    st.caption("Compact rows update every tick; expand a contract for details/analyze.")

    with table_placeholder.container():
        with st.container(key="live_table_shell"):
            with st.container(key="live_table_header"):
                try:
                    header_cols = st.columns(
                        [2.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.55],
                        gap="small",
                        vertical_alignment="center",
                    )
                except TypeError:
                    header_cols = st.columns(
                        [2.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.55],
                        gap="small",
                    )
                header_labels = ["Contract", "YES Ask", "NO Ask", "Spread", "Model", "Edge", "Kelly", "Log"]
                for col, label in zip(header_cols, header_labels):
                    col.markdown(f"**{label}**")

            for market_idx, row in enumerate(batch_rows):
                question = str(row.get("question", ""))
                contract_id = str(row.get("contract_id", ""))
                target_meta = row.get("target_meta") if isinstance(row.get("target_meta"), dict) else {}
                snapshot = row.get("snapshot") if isinstance(row.get("snapshot"), dict) else {}
                edge_yes = _optional_float_safe(row.get("edge_yes"))
                edge_no = _optional_float_safe(row.get("edge_no"))
                best_edge = _optional_float_safe(row.get("best_edge"))
                model_probability = _optional_float_safe(row.get("model_probability"))
                implied_yes_prob = float(row.get("implied_yes_prob", 0.5))
                no_ask_price = float(row.get("no_ask_price", 0.5))

                suggested_direction = str(row.get("kelly_direction") or "").upper()
                if suggested_direction not in {"YES", "NO"}:
                    if edge_yes is not None and edge_no is not None:
                        suggested_direction = "YES" if float(edge_yes) >= float(edge_no) else "NO"
                    else:
                        suggested_direction = "YES"
                default_bet_amount = float(_optional_float_safe(row.get("kelly_bet_dollars")) or 0.0)

                entry_price_actual = float(implied_yes_prob) if suggested_direction == "YES" else float(no_ask_price)
                entry_price_mid = _optional_float_safe(snapshot.get("mid_price"))
                if entry_price_mid is None:
                    entry_price_mid = float(snapshot.get("yes_price", entry_price_actual))
                effective_edge = edge_yes if suggested_direction == "YES" else edge_no
                can_log_trade = default_bet_amount > 0.0 and suggested_direction in {"YES", "NO"}
                action_key_suffix = f"{contract_id}_{market_idx}"

                with st.container(key=f"live_table_row_{action_key_suffix}"):
                    try:
                        row_cols = st.columns(
                            [2.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.55],
                            gap="small",
                            vertical_alignment="center",
                        )
                    except TypeError:
                        row_cols = st.columns(
                            [2.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.55],
                            gap="small",
                        )

                    edge_color = "#16A34A" if (best_edge is not None and float(best_edge) > 0.0) else "#DC2626"
                    row_cols[0].markdown(
                        f"<span style='font-weight:600'>{html.escape(question[:95])}</span>",
                        unsafe_allow_html=True,
                    )
                    row_cols[1].markdown(_format_cents(row.get("yes_ask"), decimals=1))
                    row_cols[2].markdown(_format_cents(row.get("no_ask"), decimals=1))
                    row_cols[3].markdown(_format_cents(row.get("spread"), decimals=1))
                    row_cols[4].markdown(
                        f"{float(model_probability) * 100.0:.1f}%" if model_probability is not None else "N/A"
                    )
                    row_cols[5].markdown(
                        f"<span style='color:{edge_color}'>{float(best_edge):+.1%}</span>"
                        if best_edge is not None
                        else "N/A",
                        unsafe_allow_html=True,
                    )
                    if can_log_trade:
                        row_cols[6].markdown(f"{suggested_direction} trade ${default_bet_amount:,.2f}")
                    else:
                        row_cols[6].markdown("$0.00")
                    if row_cols[7].button(
                        "Log",
                        key=f"live_table_log_trade_{action_key_suffix}",
                        use_container_width=False,
                        disabled=(not can_log_trade),
                    ):
                        asset_label = str(target_meta.get("asset") or st.session_state.get("live_spot_symbol") or "UNKNOWN")
                        success, message = _log_open_trade_from_live_market(
                            market=row.get("market") if isinstance(row.get("market"), dict) else {},
                            question=question,
                            target_meta=target_meta,
                            direction=suggested_direction,
                            asset_label=asset_label,
                            market_probability_entry=float(entry_price_actual),
                            entry_price_mid=_optional_float_safe(entry_price_mid),
                            spread_at_entry=_optional_float_safe(snapshot.get("spread")),
                            effective_edge=_optional_float_safe(effective_edge),
                            kelly_recommended_amount=float(default_bet_amount),
                        )
                        if success:
                            st.session_state["live_trade_log_notice"] = message
                        else:
                            st.session_state["live_trade_log_error"] = message
                        st.rerun()

        for market_idx, row in enumerate(batch_rows):
            question = str(row.get("question", ""))
            contract_id = str(row.get("contract_id", ""))
            target_meta = row.get("target_meta") if isinstance(row.get("target_meta"), dict) else {}
            snapshot = row.get("snapshot") if isinstance(row.get("snapshot"), dict) else {}
            model_probability = _optional_float_safe(row.get("model_probability"))
            edge_yes = _optional_float_safe(row.get("edge_yes"))
            edge_no = _optional_float_safe(row.get("edge_no"))
            implied_yes_prob = float(row.get("implied_yes_prob", 0.5))
            no_ask_price = float(row.get("no_ask_price", 0.5))
            dead_zone = float(row.get("dead_zone", 0.0))
            implied_no_prob = float(row.get("implied_no_prob", 0.5))

            suggested_direction = str(row.get("kelly_direction") or "").upper()
            if suggested_direction not in {"YES", "NO"}:
                if edge_yes is not None and edge_no is not None:
                    suggested_direction = "YES" if float(edge_yes) >= float(edge_no) else "NO"
                else:
                    suggested_direction = "YES"
            action_key_suffix = f"{contract_id}_{market_idx}"
            entry_price_actual = float(implied_yes_prob) if suggested_direction == "YES" else float(no_ask_price)
            entry_price_mid = _optional_float_safe(snapshot.get("mid_price"))
            if entry_price_mid is None:
                entry_price_mid = float(snapshot.get("yes_price", entry_price_actual))
            effective_edge = edge_yes if suggested_direction == "YES" else edge_no

            with st.expander(f"Details: {question[:80]}", expanded=False):
                detail_cols = st.columns(4)
                detail_cols[0].caption(f"Strike: {_optional_float_safe(row.get('target_price')) or 'N/A'}")
                detail_cols[1].caption(f"YES ask: {_format_cents(row.get('yes_ask'), decimals=1)}")
                detail_cols[2].caption(f"NO ask: {_format_cents(row.get('no_ask'), decimals=1)}")
                detail_cols[3].caption(f"Spread: {_format_cents(row.get('spread'), decimals=1)}")

                if model_probability is not None:
                    st.caption(
                        f"Model {model_probability * 100.0:.1f}% | "
                        f"Need > {implied_yes_prob * 100.0:.1f}% for YES or < {implied_no_prob * 100.0:.1f}% for NO | "
                        f"Dead zone {dead_zone * 100.0:.1f}%"
                    )

                if st.button("Analyze", key=f"live_analyze_trade_{action_key_suffix}"):
                    asset_label = str(target_meta.get("asset") or st.session_state.get("live_spot_symbol") or "UNKNOWN")
                    _prefill_trade_from_live_market(
                        market=row.get("market") if isinstance(row.get("market"), dict) else {},
                        question=question,
                        target_meta=target_meta,
                        direction=suggested_direction,
                        asset_label=asset_label,
                        entry_price_actual=float(entry_price_actual),
                        entry_price_mid=_optional_float_safe(entry_price_mid),
                        spread_at_entry=_optional_float_safe(snapshot.get("spread")),
                        effective_edge=_optional_float_safe(effective_edge),
                    )



def _render_live_market_prices_fragment_body() -> None:
    _render_live_market_prices_panel()


if hasattr(st, "fragment"):
    _render_live_market_prices_fragment = st.fragment(
        run_every=_live_ws_refresh_seconds()
    )(_render_live_market_prices_fragment_body)
else:
    _render_live_market_prices_fragment = _render_live_market_prices_fragment_body


@st.cache_data(ttl=60, show_spinner=False)
def fetch_polymarket_markets_cached(
    refresh_nonce: int,
    limit: int,
    offset: int,
    active: bool,
    closed: bool,
    search_query: str,
    event_url: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    del refresh_nonce
    if not POLYMARKET_AVAILABLE:
        debug_event("polymarket_unavailable", import_error=POLYMARKET_ERROR)
        return [], {"status_code": None, "message": POLYMARKET_ERROR}

    started = time_module.perf_counter()
    clob_ok = get_ok()
    fetch_mode = "default"
    if event_url.strip():
        fetch_mode = "event_url"
        markets = fetch_markets_for_event_url(
            event_url.strip(),
            active=active,
            closed=closed,
            limit=0,
        )
    elif search_query.strip():
        fetch_mode = "search"
        # For keyword mode, search across the full searchable set.
        markets = search_markets(search_query.strip(), limit=0)
    else:
        fetch_mode = "list"
        markets = fetch_markets(limit=limit, offset=offset, active=active, closed=closed)

    error_info: Dict[str, Any] = {}
    if polymarket_api is not None:
        error_info = polymarket_api.get_last_api_error()
    error_info["clob_ok"] = bool(clob_ok)
    debug_event(
        "polymarket_fetch_completed",
        mode=fetch_mode,
        clob_ok=bool(clob_ok),
        market_count=len(markets or []),
        search_query=search_query.strip(),
        event_url=event_url.strip(),
        elapsed_ms=round((time_module.perf_counter() - started) * 1000.0, 2),
        error_info=error_info,
    )

    return list(markets or []), error_info


def load_trades() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not TRADES_FILE.exists():
        return [], None

    try:
        with TRADES_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return [], f"Failed to parse {TRADES_FILE.name}: {exc}"
    except OSError as exc:
        return [], f"Failed to read {TRADES_FILE.name}: {exc}"

    if not isinstance(data, list):
        return [], f"{TRADES_FILE.name} must contain a JSON array of trades."

    normalized: List[Dict[str, Any]] = []
    for raw in data:
        if not isinstance(raw, dict):
            continue
        trade = {
            "id": str(raw.get("id") or new_trade_id()),
            "date_placed": _as_iso_date(raw.get("date_placed", date.today().isoformat())),
            "asset": str(raw.get("asset", "")).strip(),
            "contract": str(raw.get("contract", "")).strip(),
            "contract_type": normalize_contract_type(
                raw.get("contract_type"),
                default=NOT_AVAILABLE,
                allow_na=True,
            ),
            "contract_direction": normalize_contract_direction(
                raw.get("contract_direction"),
                default=NOT_AVAILABLE,
                allow_na=True,
            ),
            "strike_price": float(raw.get("strike_price", 0.0) or 0.0),
            "expiry_date": _as_iso_date(raw.get("expiry_date", date.today().isoformat())),
            "model_probability": float(raw.get("model_probability", 0.5) or 0.5),
            "market_price_entry": float(raw.get("market_price_entry", 0.5) or 0.5),
            "entry_price_mid": _optional_float_safe(raw.get("entry_price_mid")),
            "entry_price_actual": _optional_float_safe(raw.get("entry_price_actual")),
            "spread_at_entry": _optional_float_safe(raw.get("spread_at_entry")),
            "effective_edge": _optional_float_safe(raw.get("effective_edge")),
            "direction": str(raw.get("direction", "YES")).upper(),
            "bet_amount": float(raw.get("bet_amount", 0.0) or 0.0),
            "kelly_recommended_amount": float(raw.get("kelly_recommended_amount", 0.0) or 0.0),
            "risk_free_rate_used": _optional_float_safe(raw.get("risk_free_rate_used")),
            "risk_free_source": str(raw.get("risk_free_source", "")),
            "risk_free_label": str(raw.get("risk_free_label", "")),
            "risk_free_fetched_at": str(raw.get("risk_free_fetched_at", "")),
            "status": str(raw.get("status", "OPEN")).upper(),
            "close_price": _optional_float_safe(raw.get("close_price")),
            "profit_manual_input": _optional_float_safe(raw.get("profit_manual_input")),
            "confidence_score": _optional_float_safe(raw.get("confidence_score")),
            "confidence_label": str(raw.get("confidence_label", "N/A")),
            "confidence_breakdown": raw.get("confidence_breakdown")
            if isinstance(raw.get("confidence_breakdown"), dict)
            else {},
            "confidence_warnings": raw.get("confidence_warnings")
            if isinstance(raw.get("confidence_warnings"), list)
            else [],
            "notes": str(raw.get("notes", "")),
            "created_at": str(raw.get("created_at") or now_iso()),
            "updated_at": str(raw.get("updated_at") or now_iso()),
            "resolved_at": raw.get("resolved_at"),
        }

        trade = normalize_trade_contract_metadata(trade)

        if trade["direction"] not in TRADE_DIRECTIONS:
            trade["direction"] = "YES"
        if trade["status"] not in TRADE_STATUSES:
            trade["status"] = "OPEN"
        if trade["confidence_score"] is not None:
            trade["confidence_score"] = int(max(0, min(100, float(trade["confidence_score"]))))
        if not trade["confidence_label"]:
            trade["confidence_label"] = "N/A"
        if trade["entry_price_actual"] is None:
            trade["entry_price_actual"] = float(trade["market_price_entry"])
        if trade["entry_price_mid"] is None:
            trade["entry_price_mid"] = float(trade["market_price_entry"])

        try:
            trade = recompute_derived_fields(trade)
        except Exception:
            trade["edge_entry"] = float(raw.get("edge_entry", 0.0) or 0.0)
            trade["pnl_realized"] = float(raw.get("pnl_realized", 0.0) or 0.0)

        normalized.append(trade)

    return normalized, None


def save_trades(trades: List[Dict[str, Any]]) -> None:
    tmp_path = TRADES_FILE.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(trades, f, indent=2)
    os.replace(tmp_path, TRADES_FILE)


def load_app_settings() -> Tuple[Dict[str, Any], Optional[str]]:
    default_settings: Dict[str, Any] = {
        "permanent_bankroll": 1000.0,
        "permanent_kelly_fraction": 0.5,
        "risk_free_auto_fetch": True,
        "risk_free_manual_percent": 4.0,
    }

    if not APP_SETTINGS_FILE.exists():
        return default_settings, None

    try:
        with APP_SETTINGS_FILE.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        return default_settings, f"Failed to parse {APP_SETTINGS_FILE.name}: {exc}"
    except OSError as exc:
        return default_settings, f"Failed to read {APP_SETTINGS_FILE.name}: {exc}"

    if not isinstance(raw, dict):
        return default_settings, f"{APP_SETTINGS_FILE.name} must contain a JSON object."

    try:
        permanent_bankroll = float(raw.get("permanent_bankroll", 1000.0))
    except (TypeError, ValueError):
        return default_settings, "Invalid permanent bankroll in settings; using default."
    try:
        permanent_kelly_fraction = float(raw.get("permanent_kelly_fraction", 0.5))
    except (TypeError, ValueError):
        return default_settings, "Invalid permanent Kelly fraction in settings; using default."
    try:
        risk_free_manual_percent = float(raw.get("risk_free_manual_percent", 4.0))
    except (TypeError, ValueError):
        return default_settings, "Invalid manual risk-free setting in settings; using default."
    risk_free_auto_fetch = bool(raw.get("risk_free_auto_fetch", True))

    if permanent_bankroll <= 0.0:
        return default_settings, "Permanent bankroll must be > 0; using default."
    if not (0.1 <= permanent_kelly_fraction <= 1.0):
        return default_settings, "Permanent Kelly fraction must be in [0.1, 1.0]; using default."
    if risk_free_manual_percent < 0.0:
        return default_settings, "Manual risk-free rate must be >= 0; using default."

    return {
        "permanent_bankroll": permanent_bankroll,
        "permanent_kelly_fraction": permanent_kelly_fraction,
        "risk_free_auto_fetch": risk_free_auto_fetch,
        "risk_free_manual_percent": risk_free_manual_percent,
    }, None


def save_app_settings(settings: Dict[str, Any]) -> None:
    tmp_path = APP_SETTINGS_FILE.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp_path, APP_SETTINGS_FILE)


def load_saved_markets() -> List[Dict[str, Any]]:
    return load_saved_markets_file(SAVED_MARKETS_FILE)


def save_market(market: Dict[str, Any]) -> None:
    save_saved_market_file(market, SAVED_MARKETS_FILE)


def delete_market(market_id: str) -> None:
    delete_saved_market_file(market_id, SAVED_MARKETS_FILE)


def update_last_used(market_id: str) -> None:
    update_saved_market_last_used_file(market_id, SAVED_MARKETS_FILE)


def validate_trade_input(trade: Dict[str, Any]) -> None:
    errors: List[str] = []

    if not str(trade.get("asset", "")).strip():
        errors.append("Asset name/ticker is required.")
    if not str(trade.get("contract", "")).strip():
        errors.append("Polymarket contract name or URL is required.")

    try:
        model_probability = float(trade.get("model_probability", 0.0))
    except (TypeError, ValueError):
        model_probability = -1.0
        errors.append("Model probability must be numeric.")
    try:
        market_price = float(trade.get("market_price_entry", 0.0))
    except (TypeError, ValueError):
        market_price = -1.0
        errors.append("Polymarket entry price must be numeric.")
    try:
        bet_amount = float(trade.get("bet_amount", 0.0))
    except (TypeError, ValueError):
        bet_amount = -1.0
        errors.append("Bet amount must be numeric.")
    try:
        kelly_amount = float(trade.get("kelly_recommended_amount", 0.0))
    except (TypeError, ValueError):
        kelly_amount = -1.0
        errors.append("Kelly recommended amount must be numeric.")
    risk_free_rate_used = _optional_float_safe(trade.get("risk_free_rate_used"))
    if risk_free_rate_used is not None and risk_free_rate_used < 0.0:
        errors.append("risk_free_rate_used must be >= 0 when provided.")

    close_price: Optional[float] = None
    manual_profit: Optional[float] = None
    entry_price_mid: Optional[float] = None
    entry_price_actual: Optional[float] = None
    spread_at_entry: Optional[float] = None
    effective_edge: Optional[float] = None
    try:
        close_price = _optional_float(trade.get("close_price"))
    except (TypeError, ValueError):
        errors.append("Close price must be numeric when provided.")
    try:
        manual_profit = _optional_float(trade.get("profit_manual_input"))
    except (TypeError, ValueError):
        errors.append("Manual profit must be numeric when provided.")
    try:
        entry_price_mid = _optional_float(trade.get("entry_price_mid"))
    except (TypeError, ValueError):
        errors.append("entry_price_mid must be numeric when provided.")
    try:
        entry_price_actual = _optional_float(trade.get("entry_price_actual"))
    except (TypeError, ValueError):
        errors.append("entry_price_actual must be numeric when provided.")
    try:
        spread_at_entry = _optional_float(trade.get("spread_at_entry"))
    except (TypeError, ValueError):
        errors.append("spread_at_entry must be numeric when provided.")
    try:
        effective_edge = _optional_float(trade.get("effective_edge"))
    except (TypeError, ValueError):
        errors.append("effective_edge must be numeric when provided.")

    if not (0.0 <= model_probability <= 1.0):
        errors.append("Model probability must be in [0, 1].")
    if not (0.0 < market_price < 1.0):
        errors.append("Polymarket entry price must be between 0 and 1 (exclusive).")
    if bet_amount <= 0.0:
        errors.append("Bet amount must be greater than 0.")
    if kelly_amount < 0.0:
        errors.append("Kelly recommended amount must be >= 0.")
    if close_price is not None and not (0.0 <= close_price <= 1.0):
        errors.append("Close price must be in [0, 1].")
    if entry_price_mid is not None and not (0.0 <= entry_price_mid <= 1.0):
        errors.append("entry_price_mid must be in [0, 1] when provided.")
    if entry_price_actual is not None and not (0.0 < entry_price_actual < 1.0):
        errors.append("entry_price_actual must be in (0, 1) when provided.")
    if spread_at_entry is not None and spread_at_entry < 0.0:
        errors.append("spread_at_entry must be >= 0 when provided.")
    if effective_edge is not None and not (-1.0 <= effective_edge <= 1.0):
        errors.append("effective_edge must be in [-1, 1] when provided.")

    if str(trade.get("direction", "")).upper() not in TRADE_DIRECTIONS:
        errors.append("Direction must be YES or NO.")
    if str(trade.get("status", "")).upper() not in TRADE_STATUSES:
        errors.append("Status must be OPEN/WON/LOST/CANCELLED.")
    if normalize_contract_type(trade.get("contract_type"), default=NOT_AVAILABLE, allow_na=True) not in TRADE_CONTRACT_TYPE_OPTIONS:
        errors.append("contract_type must be FINISH_ABOVE, TOUCH_ANYTIME, or N/A.")
    if normalize_contract_direction(trade.get("contract_direction"), default=NOT_AVAILABLE, allow_na=True) not in (
        ABOVE_STRIKE,
        BELOW_STRIKE,
        NOT_AVAILABLE,
    ):
        errors.append("contract_direction must be ABOVE_STRIKE, BELOW_STRIKE, or N/A.")

    if errors:
        raise ValueError(" ".join(errors))

    trade["close_price"] = close_price
    trade["profit_manual_input"] = manual_profit
    trade["entry_price_mid"] = entry_price_mid if entry_price_mid is not None else float(market_price)
    trade["entry_price_actual"] = entry_price_actual if entry_price_actual is not None else float(market_price)
    trade["spread_at_entry"] = spread_at_entry
    trade["effective_edge"] = effective_edge
    trade.update(normalize_trade_contract_metadata(trade))


def compute_signed_edge(trade: Dict[str, Any]) -> float:
    p_model = float(trade["model_probability"])
    p_market = float(trade["market_price_entry"])
    direction = str(trade["direction"]).upper()

    if direction == "YES":
        return p_model - p_market
    return p_market - p_model


def compute_resolved_pnl(trade: Dict[str, Any]) -> float:
    status = str(trade["status"]).upper()
    direction = str(trade["direction"]).upper()
    market_price = float(trade["market_price_entry"])
    bet_amount = float(trade["bet_amount"])
    manual_profit = _optional_float_safe(trade.get("profit_manual_input"))

    if status in {"OPEN", "CANCELLED"}:
        return 0.0
    if manual_profit is not None and status in {"WON", "LOST"}:
        return manual_profit
    if status == "LOST":
        return -bet_amount

    if status == "WON":
        if direction == "YES":
            return (1.0 / market_price - 1.0) * bet_amount
        denominator = 1.0 - market_price
        if denominator <= 0.0:
            raise ValueError("Invalid NO-bet entry price; must be < 1.")
        return (1.0 / denominator - 1.0) * bet_amount

    return 0.0


def recompute_derived_fields(trade: Dict[str, Any]) -> Dict[str, Any]:
    trade["close_price"] = _optional_float_safe(trade.get("close_price"))
    trade["profit_manual_input"] = _optional_float_safe(trade.get("profit_manual_input"))
    trade["entry_price_mid"] = _optional_float_safe(trade.get("entry_price_mid"))
    trade["entry_price_actual"] = _optional_float_safe(trade.get("entry_price_actual"))
    trade["spread_at_entry"] = _optional_float_safe(trade.get("spread_at_entry"))
    trade["effective_edge"] = _optional_float_safe(trade.get("effective_edge"))
    if trade["entry_price_mid"] is None:
        trade["entry_price_mid"] = float(trade["market_price_entry"])
    if trade["entry_price_actual"] is None:
        trade["entry_price_actual"] = float(trade["market_price_entry"])
    trade["edge_entry"] = float(compute_signed_edge(trade))
    if trade["effective_edge"] is None:
        trade["effective_edge"] = float(trade["edge_entry"])
    trade["pnl_realized"] = float(compute_resolved_pnl(trade))

    status = str(trade["status"]).upper()
    if status in CLOSED_STATUSES and not trade.get("resolved_at"):
        trade["resolved_at"] = now_iso()
    if status == "OPEN":
        trade["resolved_at"] = None

    trade["updated_at"] = now_iso()
    return trade


def compute_summary_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(trades)
    open_count = sum(1 for t in trades if t["status"] == "OPEN")
    closed_count = sum(1 for t in trades if t["status"] in CLOSED_STATUSES)
    wins = sum(1 for t in trades if t["status"] == "WON")
    losses = sum(1 for t in trades if t["status"] == "LOST")

    win_rate = (wins / (wins + losses)) if (wins + losses) > 0 else 0.0
    total_pnl = float(sum(float(t.get("pnl_realized", 0.0)) for t in trades))

    if trades:
        best_trade = max(trades, key=lambda t: float(t.get("pnl_realized", 0.0)))
        worst_trade = min(trades, key=lambda t: float(t.get("pnl_realized", 0.0)))
        best_pnl = float(best_trade.get("pnl_realized", 0.0))
        worst_pnl = float(worst_trade.get("pnl_realized", 0.0))
        best_label = f"{best_trade.get('asset', 'N/A')} ({str(best_trade.get('id', ''))[:8]})"
        worst_label = f"{worst_trade.get('asset', 'N/A')} ({str(worst_trade.get('id', ''))[:8]})"
        avg_edge = float(np.mean([float(t.get("edge_entry", 0.0)) for t in trades]))
    else:
        best_pnl = 0.0
        worst_pnl = 0.0
        best_label = "n/a"
        worst_label = "n/a"
        avg_edge = 0.0

    closed_trades = [t for t in trades if t["status"] in CLOSED_STATUSES]

    def _resolution_sort_key(trade: Dict[str, Any]) -> str:
        return str(trade.get("resolved_at") or trade.get("date_placed") or "")

    closed_trades.sort(key=_resolution_sort_key)
    cumulative = 0.0
    peak = 0.0
    drawdown = 0.0

    for trade in closed_trades:
        cumulative += float(trade.get("pnl_realized", 0.0))
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)

    current_drawdown = max(peak - cumulative, 0.0) if closed_trades else 0.0

    return {
        "total": total,
        "open": open_count,
        "closed": closed_count,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "best_pnl": best_pnl,
        "worst_pnl": worst_pnl,
        "best_label": best_label,
        "worst_label": worst_label,
        "avg_edge": avg_edge,
        "max_drawdown": drawdown,
        "current_drawdown": current_drawdown,
    }


def find_significant_risk_free_changes(
    trades: List[Dict[str, Any]],
    threshold_decimal: float = 0.0025,
) -> List[str]:
    observations: List[Tuple[str, str, float]] = []

    for trade in trades:
        rate_val = _optional_float_safe(trade.get("risk_free_rate_used"))
        if rate_val is None:
            continue
        trade_date = str(trade.get("date_placed", ""))
        asset = str(trade.get("asset", ""))
        observations.append((trade_date, asset, float(rate_val)))

    observations.sort(key=lambda x: x[0])
    alerts: List[str] = []
    for prev, curr in zip(observations, observations[1:]):
        prev_date, prev_asset, prev_rate = prev
        curr_date, curr_asset, curr_rate = curr
        delta = abs(curr_rate - prev_rate)
        if delta >= threshold_decimal:
            alerts.append(
                f"Risk-free rate shifted by {delta:.2%} between {prev_date} ({prev_asset}, {prev_rate:.2%}) "
                f"and {curr_date} ({curr_asset}, {curr_rate:.2%})."
            )

    return alerts


def build_trades_dataframe(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=[
                "id",
                "date_placed",
                "asset",
                "contract",
                "contract_type",
                "contract_direction",
                "strike_price",
                "expiry_date",
                "model_probability",
                "market_price_entry",
                "entry_price_mid",
                "entry_price_actual",
                "spread_at_entry",
                "effective_edge",
                "direction",
                "bet_amount",
                "kelly_recommended_amount",
                "risk_free_rate_used",
                "risk_free_source",
                "risk_free_label",
                "risk_free_fetched_at",
                "status",
                "notes",
                "edge_entry",
                "pnl_realized",
                "close_price",
                "profit_manual_input",
                "confidence_score",
                "confidence_label",
                "confidence_breakdown",
                "confidence_warnings",
                "resolved_at",
                "created_at",
                "updated_at",
            ]
        )

    df = pd.DataFrame(trades)
    required_columns = [
        "confidence_score",
        "confidence_label",
        "confidence_breakdown",
        "confidence_warnings",
        "contract_type",
        "contract_direction",
        "entry_price_mid",
        "entry_price_actual",
        "spread_at_entry",
        "effective_edge",
    ]
    for column in required_columns:
        if column not in df.columns:
            if column == "contract_type":
                df[column] = NOT_AVAILABLE
            elif column == "contract_direction":
                df[column] = NOT_AVAILABLE
            else:
                df[column] = None
    df["contract_type"] = df["contract_type"].apply(
        lambda v: normalize_contract_type(v, default=NOT_AVAILABLE, allow_na=True)
    )
    df["contract_direction"] = df["contract_direction"].apply(
        lambda v: normalize_contract_direction(v, default=NOT_AVAILABLE, allow_na=True)
    )
    df = df.sort_values(by="date_placed", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def row_status_style(row: pd.Series) -> List[str]:
    status = str(row.get("status", "")).upper()
    if status == "OPEN":
        color = "#DBEAFE"
    elif status == "WON":
        color = "#DCFCE7"
    elif status == "LOST":
        color = "#FEE2E2"
    elif status == "CANCELLED":
        color = "#F3F4F6"
    else:
        color = "#FFFFFF"

    return [f"background-color: {color}"] * len(row)


def persist_trades_and_rerun(trades: List[Dict[str, Any]]) -> None:
    try:
        save_trades(trades)
    except OSError as exc:
        st.error(f"Failed to save trades: {exc}")
        return

    st.session_state["trades"] = trades
    st.rerun()


# -----------------------------------------------------------------------------
# 3. SESSION STATE INIT
# -----------------------------------------------------------------------------
if "trades" not in st.session_state:
    loaded_trades, load_error = load_trades()
    st.session_state["trades"] = loaded_trades
    st.session_state["trades_load_error"] = load_error
if "app_settings" not in st.session_state:
    settings, settings_error = load_app_settings()
    st.session_state["app_settings"] = settings
    st.session_state["app_settings_error"] = settings_error

if "latest_model_probability" not in st.session_state:
    st.session_state["latest_model_probability"] = None
if "latest_model_probability_source" not in st.session_state:
    st.session_state["latest_model_probability_source"] = None
if "latest_contract_type" not in st.session_state:
    st.session_state["latest_contract_type"] = FINISH_ABOVE
if "latest_contract_direction" not in st.session_state:
    st.session_state["latest_contract_direction"] = ABOVE_STRIKE
if "latest_confidence_score" not in st.session_state:
    st.session_state["latest_confidence_score"] = None
if "latest_confidence_payload" not in st.session_state:
    st.session_state["latest_confidence_payload"] = None
if "kelly_prefill_probability" not in st.session_state:
    initial_prefill = st.session_state.get("latest_model_probability")
    st.session_state["kelly_prefill_probability"] = float(initial_prefill) if initial_prefill is not None else 0.5
if "latest_kelly_recommendation" not in st.session_state:
    st.session_state["latest_kelly_recommendation"] = None
if "latest_kelly_source" not in st.session_state:
    st.session_state["latest_kelly_source"] = None

if "calc_symbol" not in st.session_state:
    st.session_state["calc_symbol"] = ""
if "calc_S0" not in st.session_state:
    st.session_state["calc_S0"] = 82.20
if "calc_K" not in st.session_state:
    st.session_state["calc_K"] = 0.0
if "calc_start_date" not in st.session_state:
    st.session_state["calc_start_date"] = date.today()
if "calc_expiry_date" not in st.session_state:
    st.session_state["calc_expiry_date"] = date.today()
if "calc_expiry_time" not in st.session_state:
    st.session_state["calc_expiry_time"] = time(hour=16, minute=0)
if "calc_mode" not in st.session_state:
    st.session_state["calc_mode"] = "REAL_WORLD (CAPM)"
if "calc_beta" not in st.session_state:
    st.session_state["calc_beta"] = 0.0
if "calc_market_return_pct" not in st.session_state:
    st.session_state["calc_market_return_pct"] = 9.0
if "calc_rf_pct" not in st.session_state:
    st.session_state["calc_rf_pct"] = 4.0
if "calc_iv_pct" not in st.session_state:
    st.session_state["calc_iv_pct"] = 0.0
if "calc_n_paths" not in st.session_state:
    st.session_state["calc_n_paths"] = 20000
if "calc_steps_per_day" not in st.session_state:
    st.session_state["calc_steps_per_day"] = 7
if "calc_seed" not in st.session_state:
    st.session_state["calc_seed"] = 42
if "contract_type" not in st.session_state:
    st.session_state["contract_type"] = FINISH_ABOVE
if "contract_direction" not in st.session_state:
    st.session_state["contract_direction"] = ABOVE_STRIKE
if "calc_price_fetch_status" not in st.session_state:
    st.session_state["calc_price_fetch_status"] = None
if "calc_last_fetched_symbol" not in st.session_state:
    st.session_state["calc_last_fetched_symbol"] = None
if "calc_last_beta_fetched_symbol" not in st.session_state:
    st.session_state["calc_last_beta_fetched_symbol"] = None
if "calc_beta_fetch_status" not in st.session_state:
    st.session_state["calc_beta_fetch_status"] = None
if "w_calc_symbol" not in st.session_state:
    st.session_state["w_calc_symbol"] = str(st.session_state["calc_symbol"])
if "w_calc_S0" not in st.session_state:
    st.session_state["w_calc_S0"] = float(st.session_state["calc_S0"])
if "w_calc_K_text" not in st.session_state:
    st.session_state["w_calc_K_text"] = ""
if "w_calc_beta_text" not in st.session_state:
    st.session_state["w_calc_beta_text"] = ""
if "w_calc_iv_pct_text" not in st.session_state:
    st.session_state["w_calc_iv_pct_text"] = ""
if "w_calc_market_prob_pct_text" not in st.session_state:
    st.session_state["w_calc_market_prob_pct_text"] = ""
if "w_calc_market_no_prob_pct_text" not in st.session_state:
    st.session_state["w_calc_market_no_prob_pct_text"] = ""
if "w_calc_iv_pct" not in st.session_state:
    st.session_state["w_calc_iv_pct"] = float(st.session_state["calc_iv_pct"])
if "calc_horizon_basis" not in st.session_state:
    st.session_state["calc_horizon_basis"] = "Market Open to Close (Hours)"
if "latest_risk_free_rate_decimal" not in st.session_state:
    st.session_state["latest_risk_free_rate_decimal"] = None
if "latest_risk_free_context" not in st.session_state:
    st.session_state["latest_risk_free_context"] = None
if "w_calc_manual_rf_pct" not in st.session_state:
    st.session_state["w_calc_manual_rf_pct"] = float(st.session_state["app_settings"].get("risk_free_manual_percent", 4.0))
if "w_calc_rf_pct" not in st.session_state:
    st.session_state["w_calc_rf_pct"] = float(st.session_state["calc_rf_pct"])
if "calc_last_rf_autofill_signature" not in st.session_state:
    st.session_state["calc_last_rf_autofill_signature"] = None
if "calc_last_iv_autofill_signature" not in st.session_state:
    st.session_state["calc_last_iv_autofill_signature"] = None
if "calc_iv_fetch_status" not in st.session_state:
    st.session_state["calc_iv_fetch_status"] = None
if "calc_last_iv_context" not in st.session_state:
    st.session_state["calc_last_iv_context"] = None
if "calculator_ticker" not in st.session_state:
    st.session_state["calculator_ticker"] = str(st.session_state.get("calc_symbol", ""))
if "iv_fetch_result" not in st.session_state:
    st.session_state["iv_fetch_result"] = None
if "iv_override_pending_apply" not in st.session_state:
    st.session_state["iv_override_pending_apply"] = False
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Live Market"
if "nav_selected_page" not in st.session_state:
    st.session_state["nav_selected_page"] = str(st.session_state.get("selected_page", "Live Market"))
if "pending_page_redirect" not in st.session_state:
    st.session_state["pending_page_redirect"] = None

if "scanner_refresh_nonce" not in st.session_state:
    st.session_state["scanner_refresh_nonce"] = 0
if "scanner_cached_markets" not in st.session_state:
    st.session_state["scanner_cached_markets"] = []
if "scanner_cached_event_url" not in st.session_state:
    st.session_state["scanner_cached_event_url"] = ""
if "scanner_last_refresh_iso" not in st.session_state:
    st.session_state["scanner_last_refresh_iso"] = None
if "scanner_api_status" not in st.session_state:
    st.session_state["scanner_api_status"] = "offline"
if "scanner_selected_market_id" not in st.session_state:
    st.session_state["scanner_selected_market_id"] = None
if "scanner_asset" not in st.session_state:
    st.session_state["scanner_asset"] = ""
if "scanner_strike" not in st.session_state:
    st.session_state["scanner_strike"] = None
if "scanner_expiry" not in st.session_state:
    st.session_state["scanner_expiry"] = None
if "scanner_market_price" not in st.session_state:
    st.session_state["scanner_market_price"] = None
if "scanner_contract_name" not in st.session_state:
    st.session_state["scanner_contract_name"] = ""
if "trade_prefill_pending" not in st.session_state:
    st.session_state["trade_prefill_pending"] = False
if "scanner_auto_refresh_enabled" not in st.session_state:
    st.session_state["scanner_auto_refresh_enabled"] = False
if "scanner_next_refresh_epoch" not in st.session_state:
    st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0
if "scanner_preset_name" not in st.session_state:
    st.session_state["scanner_preset_name"] = "Weekly Finance"
if "scanner_last_applied_preset" not in st.session_state:
    st.session_state["scanner_last_applied_preset"] = None
if "scanner_expiry_filter_label" not in st.session_state:
    st.session_state["scanner_expiry_filter_label"] = "This Week"
if "scanner_min_volume" not in st.session_state:
    st.session_state["scanner_min_volume"] = 0.0
if "scanner_min_liquidity" not in st.session_state:
    st.session_state["scanner_min_liquidity"] = 500.0
if "scanner_search_query_text" not in st.session_state:
    st.session_state["scanner_search_query_text"] = ""
if "scanner_event_url_text" not in st.session_state:
    st.session_state["scanner_event_url_text"] = ""
if "scanner_asset_keywords_text" not in st.session_state:
    st.session_state["scanner_asset_keywords_text"] = ""
if "scanner_show_quick_kelly_for" not in st.session_state:
    st.session_state["scanner_show_quick_kelly_for"] = None
if "scanner_only_edge" not in st.session_state:
    st.session_state["scanner_only_edge"] = False

if "live_url_text" not in st.session_state:
    st.session_state["live_url_text"] = ""
if "saved_market_select" not in st.session_state:
    st.session_state["saved_market_select"] = "-- New Market --"
if "live_event_data" not in st.session_state:
    st.session_state["live_event_data"] = None
if "live_cached_event_data" not in st.session_state:
    st.session_state["live_cached_event_data"] = None
if "live_last_fetch_iso" not in st.session_state:
    st.session_state["live_last_fetch_iso"] = None
if "live_api_status" not in st.session_state:
    st.session_state["live_api_status"] = "offline"
if "live_error_message" not in st.session_state:
    st.session_state["live_error_message"] = ""
if "live_ws_client" not in st.session_state:
    st.session_state["live_ws_client"] = None
if "live_ws_connected" not in st.session_state:
    st.session_state["live_ws_connected"] = False
if "live_auto_refresh_enabled" not in st.session_state:
    st.session_state["live_auto_refresh_enabled"] = False
if "auto_refresh_price" not in st.session_state:
    st.session_state["auto_refresh_price"] = True
if "live_range_slider_pct" not in st.session_state:
    st.session_state["live_range_slider_pct"] = 15
if "live_range_default_migrated" not in st.session_state:
    if int(_to_float_default(st.session_state.get("live_range_slider_pct"), default=15.0)) == 20:
        st.session_state["live_range_slider_pct"] = 15
    st.session_state["live_range_default_migrated"] = True
if "live_show_all_contracts" not in st.session_state:
    st.session_state["live_show_all_contracts"] = False
if "live_next_refresh_epoch" not in st.session_state:
    st.session_state["live_next_refresh_epoch"] = time_module.time() + 20.0
if "live_refresh_nonce" not in st.session_state:
    st.session_state["live_refresh_nonce"] = 0
if "live_manual_overrides" not in st.session_state:
    st.session_state["live_manual_overrides"] = {}
if "live_iv_by_strike" not in st.session_state:
    st.session_state["live_iv_by_strike"] = {}
if "live_pending_iv_inputs" not in st.session_state:
    st.session_state["live_pending_iv_inputs"] = {}
if "live_pending_iv_by_strike" not in st.session_state:
    st.session_state["live_pending_iv_by_strike"] = {}
if "live_prefill_sidebar_ivs_from_map" not in st.session_state:
    st.session_state["live_prefill_sidebar_ivs_from_map"] = False
if "live_preloaded_gamma_snapshot" not in st.session_state:
    st.session_state["live_preloaded_gamma_snapshot"] = None
if "live_use_preloaded_gamma_snapshot" not in st.session_state:
    st.session_state["live_use_preloaded_gamma_snapshot"] = False
if "live_preload_snapshot" not in st.session_state:
    st.session_state["live_preload_snapshot"] = {}
if "live_custom_strikes_text" not in st.session_state:
    st.session_state["live_custom_strikes_text"] = ""
if "live_custom_ivs_text" not in st.session_state:
    st.session_state["live_custom_ivs_text"] = ""
if "live_strike_probability_rows" not in st.session_state:
    st.session_state["live_strike_probability_rows"] = []
if "live_orderbook_cache" not in st.session_state:
    st.session_state["live_orderbook_cache"] = {}
if "live_orderbook_last_refresh_iso" not in st.session_state:
    st.session_state["live_orderbook_last_refresh_iso"] = None
if "live_last_orderbook_poll_ts" not in st.session_state:
    st.session_state["live_last_orderbook_poll_ts"] = 0.0
if "live_ws_fallback_notified" not in st.session_state:
    st.session_state["live_ws_fallback_notified"] = False
if "live_show_quick_kelly_for" not in st.session_state:
    st.session_state["live_show_quick_kelly_for"] = None
if "live_spot_symbol" not in st.session_state:
    st.session_state["live_spot_symbol"] = ""
if "live_spot_price" not in st.session_state:
    st.session_state["live_spot_price"] = None
if "live_spot_error" not in st.session_state:
    st.session_state["live_spot_error"] = ""
if "last_price_fetch" not in st.session_state:
    st.session_state["last_price_fetch"] = 0.0
if "live_last_price_update_label" not in st.session_state:
    st.session_state["live_last_price_update_label"] = ""
if "live_model_prob_by_strike" not in st.session_state:
    st.session_state["live_model_prob_by_strike"] = {}
if "live_model_prob_signature" not in st.session_state:
    st.session_state["live_model_prob_signature"] = ""
if "live_log_cache" not in st.session_state:
    st.session_state["live_log_cache"] = {}
if "live_last_batch_rows" not in st.session_state:
    st.session_state["live_last_batch_rows"] = []
if "live_compact_rows_html" not in st.session_state:
    st.session_state["live_compact_rows_html"] = ""
if "live_force_recompute" not in st.session_state:
    st.session_state["live_force_recompute"] = False
if "live_filter_signature" not in st.session_state:
    st.session_state["live_filter_signature"] = ""
if "live_spot_price_changed" not in st.session_state:
    st.session_state["live_spot_price_changed"] = False
if "live_trade_log_notice" not in st.session_state:
    st.session_state["live_trade_log_notice"] = ""
if "live_trade_log_error" not in st.session_state:
    st.session_state["live_trade_log_error"] = ""
if "live_last_selected_saved_market" not in st.session_state:
    st.session_state["live_last_selected_saved_market"] = "-- New Market --"
if "live_last_iv_mapping_signature" not in st.session_state:
    st.session_state["live_last_iv_mapping_signature"] = ""
if "live_ws_last_reconnect_attempt" not in st.session_state:
    st.session_state["live_ws_last_reconnect_attempt"] = 0.0
if "live_ws_disabled_reason" not in st.session_state:
    st.session_state["live_ws_disabled_reason"] = ""
if "live_ws_last_logged_state" not in st.session_state:
    st.session_state["live_ws_last_logged_state"] = ""
if "live_ws_last_logged_state_ts" not in st.session_state:
    st.session_state["live_ws_last_logged_state_ts"] = 0.0
if "ws_price_store" not in st.session_state:
    st.session_state["ws_price_store"] = {}
if "live_last_ws_prices" not in st.session_state:
    st.session_state["live_last_ws_prices"] = {}
if "ws_price_lock" not in st.session_state:
    st.session_state["ws_price_lock"] = threading.Lock()
if "ws_last_update" not in st.session_state:
    st.session_state["ws_last_update"] = {}
if "last_ws_counter" not in st.session_state:
    st.session_state["last_ws_counter"] = 0
if "last_ws_rerun_ts" not in st.session_state:
    st.session_state["last_ws_rerun_ts"] = 0.0
if "last_ui_refresh" not in st.session_state:
    st.session_state["last_ui_refresh"] = 0.0

if "trade_date_placed" not in st.session_state:
    st.session_state["trade_date_placed"] = date.today()
if "trade_asset_input" not in st.session_state:
    st.session_state["trade_asset_input"] = ""
if "trade_contract_input" not in st.session_state:
    st.session_state["trade_contract_input"] = ""
if "trade_strike_price_input" not in st.session_state:
    st.session_state["trade_strike_price_input"] = 0.0
if "trade_expiry_date" not in st.session_state:
    st.session_state["trade_expiry_date"] = date.today()
if "trade_model_probability_input" not in st.session_state:
    prefill_prob = st.session_state.get("latest_model_probability")
    st.session_state["trade_model_probability_input"] = float(prefill_prob) if prefill_prob is not None else 0.5
if "trade_market_price_entry_input" not in st.session_state:
    st.session_state["trade_market_price_entry_input"] = 0.5
if "trade_entry_price_mid_input" not in st.session_state:
    st.session_state["trade_entry_price_mid_input"] = 0.5
if "trade_entry_price_actual_input" not in st.session_state:
    st.session_state["trade_entry_price_actual_input"] = 0.5
if "trade_spread_at_entry_input" not in st.session_state:
    st.session_state["trade_spread_at_entry_input"] = None
if "trade_effective_edge_input" not in st.session_state:
    st.session_state["trade_effective_edge_input"] = None
if "trade_direction_input" not in st.session_state:
    st.session_state["trade_direction_input"] = "YES"
if "trade_contract_type_input" not in st.session_state:
    st.session_state["trade_contract_type_input"] = normalize_contract_type(
        st.session_state.get("latest_contract_type", FINISH_ABOVE),
        default=FINISH_ABOVE,
    )
if "trade_contract_direction_input" not in st.session_state:
    st.session_state["trade_contract_direction_input"] = normalize_contract_direction(
        st.session_state.get("latest_contract_direction", ABOVE_STRIKE),
        default=ABOVE_STRIKE,
    )
if "trade_bet_amount_input" not in st.session_state:
    st.session_state["trade_bet_amount_input"] = 0.0
if "trade_kelly_recommended_amount_input" not in st.session_state:
    latest_kelly = st.session_state.get("latest_kelly_recommendation") or {}
    st.session_state["trade_kelly_recommended_amount_input"] = float(latest_kelly.get("recommended_bet_dollars", 0.0) or 0.0)
if "trade_close_price_input" not in st.session_state:
    st.session_state["trade_close_price_input"] = ""
if "trade_profit_manual_input" not in st.session_state:
    st.session_state["trade_profit_manual_input"] = ""
if "trade_status_input" not in st.session_state:
    st.session_state["trade_status_input"] = "OPEN"
if "trade_notes_input" not in st.session_state:
    st.session_state["trade_notes_input"] = ""


# -----------------------------------------------------------------------------
# 4. CALCULATOR PAGE
# -----------------------------------------------------------------------------
def render_calculator_page() -> None:
    st.title("Probability Calculator")

    if not CALC_ENGINE_AVAILABLE:
        st.error(
            "Calculator engine is unavailable, but trade logging is still functional. "
            f"Import error: {CALC_ENGINE_ERROR}"
        )
        return

    def _parse_required_float(raw_value: str, label: str) -> Tuple[Optional[float], Optional[str]]:
        text = str(raw_value).strip()
        if not text:
            return None, f"{label} is required."
        try:
            return float(text), None
        except ValueError:
            return None, f"{label} must be numeric."

    def _parse_optional_ask_price(raw_value: str, label: str) -> Tuple[Optional[float], Optional[str], bool]:
        text = str(raw_value).strip()
        if not text:
            return None, None, False
        parsed, parse_error = _parse_required_float(text, label)
        if parse_error:
            return None, parse_error, False
        assert parsed is not None
        value = float(parsed)
        if 0.01 <= value <= 0.99:
            return float(value), None, False
        if 1.0 < value <= 99.99:
            return float(value / 100.0), None, True
        return None, f"{label} must be in [0.01, 0.99] as a price (or 1.01-99.99 as %).", False

    def _parse_required_ask_price(raw_value: str, label: str) -> Tuple[Optional[float], Optional[str], bool]:
        text = str(raw_value).strip()
        if not text:
            return None, f"{label} is required.", False
        return _parse_optional_ask_price(text, label)

    def _refresh_ticker_details(
        selected_symbol: str,
        *,
        force: bool = False,
        update_widget_state: bool = True,
    ) -> Tuple[Optional[float], Optional[float]]:
        normalized = str(selected_symbol or "").strip().upper()
        if not normalized:
            return None, None

        latest_price = _optional_float_safe(st.session_state.get("calc_S0"))
        latest_beta = _optional_float_safe(st.session_state.get("calc_beta"))

        last_price_symbol = str(st.session_state.get("calc_last_fetched_symbol") or "")
        if force or normalized != last_price_symbol:
            price, error = fetch_current_price_for_ticker(normalized)
            st.session_state["calc_last_fetched_symbol"] = normalized
            if error:
                st.session_state["calc_price_fetch_status"] = error
            else:
                latest_price = float(price)
                st.session_state["calc_S0"] = float(price)
                if update_widget_state:
                    st.session_state["w_calc_S0"] = float(price)
                st.session_state["calc_price_fetch_status"] = None

        last_beta_symbol = str(st.session_state.get("calc_last_beta_fetched_symbol") or "")
        if force or normalized != last_beta_symbol:
            beta, beta_error = fetch_beta_for_ticker(normalized)
            st.session_state["calc_last_beta_fetched_symbol"] = normalized
            if beta_error:
                st.session_state["calc_beta_fetch_status"] = beta_error
            else:
                latest_beta = float(beta)
                st.session_state["calc_beta"] = float(beta)
                if update_widget_state:
                    beta_text = f"{float(beta):.3f}".rstrip("0").rstrip(".")
                    st.session_state["w_calc_beta_text"] = beta_text
                st.session_state["calc_beta_fetch_status"] = None

        return latest_price, latest_beta

    with st.sidebar:
        st.header("⚙️ Configuration")

        symbol_raw = st.text_input(
            "Stock Symbol",
            key="w_calc_symbol",
        )
        symbol = symbol_raw.strip().upper()
        st.session_state["calc_symbol"] = symbol

        if not symbol:
            st.session_state["calc_price_fetch_status"] = None
            st.session_state["calc_last_fetched_symbol"] = ""
            st.session_state["calc_last_beta_fetched_symbol"] = ""
            st.session_state["calc_beta_fetch_status"] = None
            st.session_state["calc_last_iv_autofill_signature"] = None
            st.session_state["calc_iv_fetch_status"] = None
            st.session_state["calc_last_iv_context"] = None
            st.session_state["calculator_ticker"] = ""
            st.session_state["iv_fetch_result"] = None
            st.session_state.pop("iv_override", None)
        else:
            _refresh_ticker_details(symbol, force=False, update_widget_state=True)

        st.caption("CORE INPUTS")
        target_text = st.text_input(
            "Target ($)",
            value=str(st.session_state.get("w_calc_K_text", "")),
            key="w_calc_K_text",
            placeholder="e.g. 120.00",
        )
        K, k_error = _parse_required_float(target_text, "Target price")
        if K is not None:
            st.session_state["calc_K"] = float(K)

        horizon_options = ["Calendar Days", "Market Open to Close (Hours)"]
        default_horizon = "Market Open to Close (Hours)"
        saved_horizon = st.session_state.get("calc_horizon_basis", default_horizon)
        if saved_horizon not in horizon_options:
            saved_horizon = default_horizon
        horizon_index = horizon_options.index(saved_horizon)
        horizon_basis = st.selectbox(
            "Horizon Basis",
            options=horizon_options,
            index=horizon_index,
            key="w_calc_horizon_basis",
        )
        st.session_state["calc_horizon_basis"] = horizon_basis

        iv_text = st.text_input(
            "Implied Volatility (%)",
            value=str(st.session_state.get("w_calc_iv_pct_text", "")),
            key="w_calc_iv_pct_text",
            placeholder="e.g. 35.0",
        )
        iv_pct, iv_error = _parse_required_float(iv_text, "Implied volatility")
        if iv_pct is not None:
            st.session_state["calc_iv_pct"] = float(iv_pct)

        st.markdown("**Polymarket Implied Probabilities**")
        st.caption(
            "Enter YES and NO ask prices from Polymarket (what you would pay to enter). "
            "Do not use midpoint prices."
        )
        market_prob_text = st.text_input(
            "Polymarket YES Ask Price ($) [Required]",
            value=str(st.session_state.get("w_calc_market_prob_pct_text", "")),
            key="w_calc_market_prob_pct_text",
            placeholder="e.g. 0.57",
        )
        market_yes_ask, market_prob_error, market_yes_from_percent = _parse_required_ask_price(
            market_prob_text,
            "Polymarket YES ask price",
        )
        market_no_prob_text = st.text_input(
            "Polymarket NO Ask Price ($) [Optional]",
            value=str(st.session_state.get("w_calc_market_no_prob_pct_text", "")),
            key="w_calc_market_no_prob_pct_text",
            placeholder="e.g. 0.44",
        )
        market_no_ask, market_no_prob_error, market_no_from_percent = _parse_optional_ask_price(
            market_no_prob_text,
            "Polymarket NO ask price",
        )
        if market_yes_from_percent or market_no_from_percent:
            st.caption("Percent-format ask input detected and converted to price format.")
        if market_yes_ask is not None:
            preview_yes_ask = _clamp_probability(float(market_yes_ask))
            if market_no_ask is not None:
                preview_no_ask = _clamp_probability(float(market_no_ask))
            else:
                preview_no_ask = _clamp_probability(1.0 - float(preview_yes_ask))
                st.caption("NO ask derived as 1 - YES ask (assumes zero spread).")
            preview_context = _compute_spread_context(float(preview_yes_ask), float(preview_no_ask))
            st.caption(
                f"To profit buying YES: model must be > {float(preview_yes_ask) * 100.0:.1f}% | "
                f"To profit buying NO: model must be < {float(preview_context['buy_no_need_below']) * 100.0:.1f}% | "
                f"Dead zone width: {float(preview_context['dead_zone']) * 100.0:.1f}%"
            )
            if float(preview_context["dead_zone"]) > 0.10:
                st.warning("Wide spread detected. Edge must be larger to overcome execution costs.")

        today = date.today()
        d1 = today
        expiry_col_date, expiry_col_time = st.columns(2)
        with expiry_col_date:
            d2 = st.date_input("Expiry Date", value=st.session_state["calc_expiry_date"], key="w_calc_expiry_date")
        with expiry_col_time:
            expiry_time_input = st.time_input(
                "Expiry Time",
                value=st.session_state["calc_expiry_time"],
                key="w_calc_expiry_time",
                step=300,
            )
        st.session_state["calc_start_date"] = d1
        st.session_state["calc_expiry_date"] = d2
        st.session_state["calc_expiry_time"] = expiry_time_input

        preview_t, _, _, _ = compute_time_horizon(d1, d2, horizon_basis, expiry_time_input)

        auto_risk_free = True
        st.session_state["app_settings"]["risk_free_auto_fetch"] = True

        app_settings = st.session_state["app_settings"]
        if bool(app_settings.get("risk_free_auto_fetch", True)) is not True:
            app_settings["risk_free_auto_fetch"] = True
            try:
                save_app_settings(app_settings)
            except OSError as exc:
                st.error(f"Failed to save app settings: {exc}")

        current_rf_pct = float(st.session_state.get("w_calc_rf_pct", st.session_state.get("calc_rf_pct", 4.0)))
        rf_result = None
        rf_pct = float(current_rf_pct)
        autofill_signature = (
            f"{horizon_basis}|{d1.isoformat()}|{d2.isoformat()}|{expiry_time_input.isoformat()}|"
            f"{int(bool(auto_risk_free))}"
        )
        if preview_t is not None:
            try:
                rf_result = resolve_risk_free_rate(
                    t_years=float(preview_t),
                    auto_fetch=bool(auto_risk_free),
                    manual_rate_decimal=float(current_rf_pct) / 100.0,
                    cache_path=RISK_FREE_CACHE_FILE,
                    ttl_seconds=6 * 3600,
                )
                rf_pct = float(rf_result.rate_percent)
                st.session_state["latest_risk_free_rate_decimal"] = float(rf_result.rate_decimal)
                st.session_state["latest_risk_free_context"] = risk_free_result_to_dict(rf_result)
                if rf_result.warning:
                    st.warning("Could not fetch risk-free rate. Using manual input or last known value.")
                if bool(auto_risk_free) and st.session_state.get("calc_last_rf_autofill_signature") != autofill_signature:
                    st.session_state["calc_rf_pct"] = float(rf_pct)
                    st.session_state["w_calc_rf_pct"] = float(rf_pct)
                    st.session_state["calc_last_rf_autofill_signature"] = autofill_signature
            except (RiskFreeRateError, ValueError):
                st.warning("Could not fetch risk-free rate. Using manual input or last known value.")
                st.session_state["latest_risk_free_rate_decimal"] = float(current_rf_pct) / 100.0
                st.session_state["latest_risk_free_context"] = {
                    "rate_decimal": float(current_rf_pct) / 100.0,
                    "rate_percent": float(current_rf_pct),
                    "selected_symbol": "MANUAL",
                    "selected_label": "Manual fallback",
                    "selection_reason": "Using manual input due to risk-free fetch failure.",
                    "source": "manual_fallback",
                    "fetched_at": now_iso(),
                    "age_hours": 0.0,
                    "yields_percent": {},
                    "warning": "",
                }

        mode_options = ["REAL_WORLD (CAPM)", "RISK_NEUTRAL"]
        saved_mode = st.session_state["calc_mode"]
        mode_index = mode_options.index(saved_mode) if saved_mode in mode_options else 0
        mode = saved_mode
        beta_value: Optional[float] = None
        beta_error: Optional[str] = None
        mu_input: Optional[float] = None
        S0 = float(st.session_state["calc_S0"])
        n_paths = int(st.session_state["calc_n_paths"])
        steps_per_day = int(st.session_state["calc_steps_per_day"])
        seed = int(st.session_state["calc_seed"])

        with st.expander("Advanced Parameters", expanded=False):
            S0 = st.number_input(
                "Current Stock Price ($)",
                value=float(st.session_state["calc_S0"]),
                step=0.10,
                key="w_calc_S0",
            )
            st.session_state["calc_S0"] = float(S0)
            st.date_input("Start Date", value=today, disabled=True)

            st.caption("MODEL PARAMETERS")
            mode = st.selectbox("Drift Mode", mode_options, index=mode_index, key="w_calc_mode")
            st.session_state["calc_mode"] = mode

            if "REAL_WORLD" in mode:
                beta_status = str(st.session_state.get("calc_beta_fetch_status") or "").strip()
                if beta_status:
                    st.caption(f"Auto beta fetch unavailable: {beta_status}")
                beta_text = st.text_input(
                    "Beta",
                    value=str(st.session_state.get("w_calc_beta_text", "")),
                    key="w_calc_beta_text",
                    placeholder="e.g. 1.20",
                )
                mkt_ret_pct = st.number_input(
                    "Market Return (%)",
                    value=float(st.session_state["calc_market_return_pct"]),
                    step=0.1,
                    key="w_calc_market_return_pct",
                )
                rf_pct = st.number_input(
                    "Risk Free Rate (%)",
                    min_value=0.0,
                    value=float(st.session_state["calc_rf_pct"]),
                    step=0.01,
                    format="%.3f",
                    key="w_calc_rf_pct",
                )
                st.session_state["calc_market_return_pct"] = float(mkt_ret_pct)
                beta_value, beta_error = _parse_required_float(beta_text, "Beta")
                if beta_value is not None:
                    st.session_state["calc_beta"] = float(beta_value)

                if beta_value is not None:
                    mu_pct = rf_pct + beta_value * (mkt_ret_pct - rf_pct)
                    mu_input = mu_pct / 100.0
                else:
                    mu_input = None
            else:
                rf_pct = st.number_input(
                    "Risk Free Rate (%)",
                    min_value=0.0,
                    value=float(st.session_state["calc_rf_pct"]),
                    step=0.01,
                    format="%.3f",
                    key="w_calc_rf_pct",
                )
                mu_input = 0.0

            st.session_state["calc_rf_pct"] = float(rf_pct)
            st.session_state["w_calc_manual_rf_pct"] = float(rf_pct)
            if float(app_settings.get("risk_free_manual_percent", 4.0)) != float(rf_pct):
                app_settings["risk_free_manual_percent"] = float(rf_pct)
                try:
                    save_app_settings(app_settings)
                except OSError as exc:
                    st.error(f"Failed to save app settings: {exc}")

            st.caption("SIMULATION SETTINGS")
            n_paths = st.slider(
                "Sim Paths",
                1000,
                100000,
                int(st.session_state["calc_n_paths"]),
                key="w_calc_n_paths",
            )
            steps_per_day = st.number_input(
                "Steps / Day",
                min_value=1,
                value=int(st.session_state["calc_steps_per_day"]),
                step=1,
                key="w_calc_steps_per_day",
            )
            seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=2_147_483_647,
                value=int(st.session_state["calc_seed"]),
                step=1,
                key="w_calc_seed",
            )
            st.session_state["calc_n_paths"] = int(n_paths)
            st.session_state["calc_steps_per_day"] = int(steps_per_day)
            st.session_state["calc_seed"] = int(seed)

            st.caption("POLYMARKET CONTRACT SETTINGS")
            contract_type_labels = list(CONTRACT_TYPE_LABEL_TO_VALUE.keys())
            contract_type_value_to_label = {value: key for key, value in CONTRACT_TYPE_LABEL_TO_VALUE.items()}
            current_contract_type = normalize_contract_type(
                st.session_state.get("contract_type", FINISH_ABOVE),
                default=FINISH_ABOVE,
            )
            contract_type_label = st.selectbox(
                "Polymarket Contract Type",
                contract_type_labels,
                index=contract_type_labels.index(contract_type_value_to_label[current_contract_type]),
                key="w_contract_type_label",
            )
            contract_type = CONTRACT_TYPE_LABEL_TO_VALUE[contract_type_label]
            st.session_state["contract_type"] = contract_type
            st.caption(
                "Close At or Above: price must be at or above the strike price at the exact moment of expiry."
            )
            st.caption(
                "Hit Strike: price only needs to reach the strike once at any point before expiry. Does not need to stay above."
            )

            direction_labels = list(CONTRACT_DIRECTION_LABEL_TO_VALUE.keys())
            direction_value_to_label = {value: key for key, value in CONTRACT_DIRECTION_LABEL_TO_VALUE.items()}
            current_contract_direction = normalize_contract_direction(
                st.session_state.get("contract_direction", ABOVE_STRIKE),
                default=ABOVE_STRIKE,
            )
            direction_label = st.selectbox(
                "Direction",
                direction_labels,
                index=direction_labels.index(direction_value_to_label[current_contract_direction]),
                key="w_contract_direction_label",
            )
            contract_direction = CONTRACT_DIRECTION_LABEL_TO_VALUE[direction_label]
            st.session_state["contract_direction"] = contract_direction

            if contract_type == TOUCH_ANYTIME:
                st.info(
                    "Touch/hit probabilities require more simulation accuracy than finish-above. "
                    "For best results use at least 24 steps per day and 50,000+ paths."
                )
                if int(steps_per_day) < 24:
                    st.warning(
                        "Steps per day is below 24. Touch probability may be underestimated. "
                        "Consider increasing steps per day for better accuracy."
                    )
                if int(n_paths) < 50000:
                    st.warning(
                        "Path count is below 50,000. Touch probability confidence interval may be wide. "
                        "Consider increasing paths."
                    )

        run_btn = st.button("Calculate", type="primary", width="stretch")

    st.subheader(f"{symbol} Scenario")

    horizon_basis = st.session_state.get("calc_horizon_basis", "Calendar Days")
    T, horizon_days, horizon_primary, horizon_error = compute_time_horizon(
        d1,
        d2,
        horizon_basis,
        expiry_time_input,
    )
    if horizon_error or T is None or horizon_days is None or horizon_primary is None:
        st.error(f"⚠️ {horizon_error or 'Invalid time horizon.'}")
        return

    input_errors: List[str] = []
    if k_error:
        input_errors.append(k_error)
    if iv_error:
        input_errors.append(iv_error)
    if market_prob_error:
        input_errors.append(market_prob_error)
    if market_no_prob_error:
        input_errors.append(market_no_prob_error)
    if "REAL_WORLD" in mode and beta_error:
        input_errors.append(beta_error)

    if run_btn and symbol:
        refreshed_price, _ = _refresh_ticker_details(symbol, force=True, update_widget_state=False)
        if refreshed_price is not None:
            S0 = float(refreshed_price)

    rf = rf_pct / 100.0
    sigma = (iv_pct / 100.0) if iv_pct is not None else None
    calc_mode = "REAL_WORLD" if "REAL_WORLD" in mode else "RISK_NEUTRAL"
    sim_cfg = SimulationConfig(
        n_paths=int(n_paths),
        steps_per_day=int(steps_per_day),
        seed=int(seed),
        sample_paths=100,
    )

    drift_preview: Optional[float]
    if calc_mode == "REAL_WORLD":
        drift_preview = mu_input if mu_input is not None else None
    else:
        drift_preview = rf

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Time Horizon", horizon_primary, f"{T:.4f} Years")
    if K is not None and S0 > 0:
        m2_delta_pct = f"{(K / S0 - 1.0) * 100:.2f}%"
        m2.metric("Distance to Target", f"${K - S0:.2f}", m2_delta_pct)
    else:
        m2.metric("Distance to Target", "n/a", "Target required")
    if drift_preview is not None:
        m3.metric("Annualized Drift", f"{drift_preview:.2%}", calc_mode)
    else:
        m3.metric("Annualized Drift", "n/a", calc_mode)
    if iv_pct is not None:
        m4.metric("Implied Volatility", f"{iv_pct:.1f}%", "Input")
    else:
        m4.metric("Implied Volatility", "n/a", "Required")
    if T * 365.25 <= 1.0:
        st.caption(
            "For contracts expiring today the risk-free rate has negligible impact on probability. "
            "A change of 1% in rate changes probability by less than 0.01% for sub-24h contracts."
        )

    st.markdown("---")

    if not run_btn:
        st.info("👈 Enter your parameters in the sidebar and run a simulation.")
        return

    if input_errors:
        st.error(f"⚠️ {' '.join(input_errors)}")
        return

    params = MarketInputs(
        S0=S0,
        K=float(K),
        T=T,
        r=rf,
        mu=float(mu_input),
        sigma=float(sigma),
        mode=calc_mode,
    )

    try:
        validate_inputs(params, sim_cfg)
    except ValueError as exc:
        st.error(f"⚠️ Invalid configuration: {exc}")
        return

    an_res_above = analytical_gbm(params)
    sim_res_above = simulate_gbm(params, sim_cfg, use_bridge=True)

    directional_finish_prob, directional_finish_sim = select_directional_finish(
        an_res_above,
        sim_res_above,
        contract_direction,
    )

    if contract_direction == BELOW_STRIKE:
        mirrored_params = mirrored_inputs_for_below_touch(params)
        mirrored_analytical = analytical_gbm(mirrored_params)
        mirrored_simulation = simulate_gbm(mirrored_params, sim_cfg, use_bridge=True)
        directional_touch_prob, directional_touch_sim = select_directional_touch(
            an_res_above,
            sim_res_above,
            contract_direction,
            analytical_touch_below=mirrored_analytical.touch_anytime,
            simulation_touch_below=mirrored_simulation.touch,
        )
    else:
        directional_touch_prob, directional_touch_sim = select_directional_touch(
            an_res_above,
            sim_res_above,
            contract_direction,
        )

    primary_prob = float(
        select_primary_probability(
            contract_type,
            directional_finish_prob,
            directional_touch_prob,
        )
    )
    primary_sim = select_primary_estimate(
        contract_type,
        directional_finish_sim,
        directional_touch_sim,
    )

    reference_contract_type = TOUCH_ANYTIME if contract_type == FINISH_ABOVE else FINISH_ABOVE
    reference_prob = float(
        select_primary_probability(
            reference_contract_type,
            directional_finish_prob,
            directional_touch_prob,
        )
    )
    reference_sim = select_primary_estimate(
        reference_contract_type,
        directional_finish_sim,
        directional_touch_sim,
    )

    primary_contract_label = (
        "Finish Above Target At Expiry"
        if contract_type == FINISH_ABOVE and contract_direction == ABOVE_STRIKE
        else (
            "Finish Below Target At Expiry"
            if contract_type == FINISH_ABOVE and contract_direction == BELOW_STRIKE
            else (
                "Touch Above Target Before Expiry"
                if contract_direction == ABOVE_STRIKE
                else "Touch Below Target Before Expiry"
            )
        )
    )
    reference_contract_label = (
        "Touch Above Target Before Expiry"
        if contract_type == FINISH_ABOVE and contract_direction == ABOVE_STRIKE
        else (
            "Touch Below Target Before Expiry"
            if contract_type == FINISH_ABOVE and contract_direction == BELOW_STRIKE
            else (
                "Finish Above Target At Expiry"
                if contract_direction == ABOVE_STRIKE
                else "Finish Below Target At Expiry"
            )
        )
    )

    confidence: ConfidenceScore = compute_confidence(
        params,
        an_res_above,
        sim_res_above,
        primary_probability=primary_prob,
        primary_simulation_estimate=primary_sim,
    )

    session_probability_payload = build_session_probability_payload(
        contract_type,
        contract_direction,
        directional_finish_prob,
        directional_touch_prob,
    )
    st.session_state["latest_model_probability"] = float(session_probability_payload["latest_model_probability"])
    st.session_state["latest_model_probability_source"] = str(session_probability_payload["latest_model_probability_source"])
    st.session_state["latest_contract_type"] = str(session_probability_payload["latest_contract_type"])
    st.session_state["latest_contract_direction"] = str(session_probability_payload["latest_contract_direction"])
    st.session_state["kelly_prefill_probability"] = float(session_probability_payload["kelly_prefill_probability"])
    st.session_state["latest_confidence_score"] = int(confidence.total_score)
    st.session_state["latest_confidence_payload"] = asdict(confidence)
    st.session_state["contract_type"] = contract_type
    st.session_state["contract_direction"] = contract_direction

    def prob_color(p: float) -> str:
        if p > 0.50:
            return "#16a34a"
        if p > 0.15:
            return "#d97706"
        return "#dc2626"

    def _render_probability_card(
        label_text: str,
        contract_label_text: str,
        analytical_probability: float,
        sim_probability,
        border_color: str,
        background_color: str,
        value_size_px: int,
        card_padding_px: int,
        fixed_height_px: int,
    ) -> None:
        st.markdown(
            f"""
            <div style="background-color: {background_color}; padding: {card_padding_px}px; border-radius: 10px; border: 2px solid {border_color}; text-align: center; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08); height: {fixed_height_px}px; display: flex; flex-direction: column; justify-content: center;">
                <h3 style="color: #374151; margin:0; font-size: 16px;">{label_text}</h3>
                <p style="color: #4B5563; margin:4px 0 8px; font-size: 13px;">{contract_label_text}</p>
                <h1 style="color: {prob_color(sim_probability.value)}; font-size: {value_size_px}px; margin: 8px 0;">{sim_probability.value:.2%}</h1>
                <p style="color: #374151; margin:0; font-size: 14px;">Analytical: {analytical_probability:.2%}</p>
                <p style="color: #4B5563; margin:4px 0 0; font-size: 12px;">95% CI: [{sim_probability.ci_low:.2%}, {sim_probability.ci_high:.2%}]</p>
                <p style="color: #6B7280; margin:2px 0 0; font-size: 12px;">SE: {sim_probability.std_error:.4%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    calc_kelly_recommendation = None
    calc_kelly_error: Optional[str] = None
    calc_implied_yes_probability: Optional[float] = None
    calc_implied_no_probability: Optional[float] = None
    calc_dead_zone: Optional[float] = None
    calc_model_probability_for_kelly: Optional[float] = None
    calc_edge_threshold = float(KellyInputs.__dataclass_fields__["min_edge_threshold"].default)
    calc_no_assumed_zero_spread = False
    if market_yes_ask is not None:
        calc_implied_yes_probability = _clamp_probability(float(market_yes_ask))
    if market_no_ask is not None:
        calc_implied_no_probability = _clamp_probability(float(market_no_ask))
    if calc_implied_yes_probability is not None and calc_implied_no_probability is None:
        calc_implied_no_probability = _clamp_probability(1.0 - float(calc_implied_yes_probability))
        calc_no_assumed_zero_spread = True
    if calc_implied_yes_probability is None and calc_implied_no_probability is not None:
        calc_implied_yes_probability = _clamp_probability(1.0 - float(calc_implied_no_probability))

    calc_has_market_prob = (
        calc_implied_yes_probability is not None and calc_implied_no_probability is not None
    )
    if calc_has_market_prob:
        spread_context = _compute_spread_context(
            float(calc_implied_yes_probability),
            float(calc_implied_no_probability),
        )
        calc_dead_zone = float(spread_context["dead_zone"])
        model_prob_for_kelly = float(st.session_state.get("latest_model_probability", primary_prob))
        calc_model_probability_for_kelly = float(model_prob_for_kelly)
        market_prob_for_kelly = float(calc_implied_yes_probability)
        market_no_prob_for_kelly = float(calc_implied_no_probability)
        bankroll_for_kelly = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
        kelly_fraction_for_calc = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))

        try:
            calc_kelly_inputs = KellyInputs(
                your_probability=float(model_prob_for_kelly),
                market_probability=float(market_prob_for_kelly),
                no_market_probability=float(market_no_prob_for_kelly),
                bankroll=float(bankroll_for_kelly),
                kelly_fraction=float(kelly_fraction_for_calc),
            )
            calc_edge_threshold = float(calc_kelly_inputs.min_edge_threshold)
            calc_kelly_recommendation = compute_kelly_recommendation(calc_kelly_inputs)
        except ValueError as exc:
            calc_kelly_error = str(exc)
        else:
            st.session_state["latest_kelly_recommendation"] = asdict(calc_kelly_recommendation)
            st.session_state["latest_kelly_source"] = "calculator_yes_no_ask_probability"
            st.session_state["kelly_prefill_probability"] = float(model_prob_for_kelly)
            st.session_state["kelly_your_probability_pct"] = float(model_prob_for_kelly) * 100.0
            st.session_state["kelly_market_probability_pct"] = float(market_prob_for_kelly) * 100.0

    st.subheader("Prediction")
    if calc_has_market_prob:
        summary_left, summary_right = st.columns([1.1, 1.1])
        summary_left.metric(
            primary_contract_label,
            f"{primary_sim.value:.2%}",
            f"Analytical {primary_prob:.2%}",
        )
        summary_left.caption(f"Confidence: {confidence.total_score}/100")
        with summary_right:
            if calc_kelly_error:
                st.error(f"Kelly input error: {calc_kelly_error}")
            elif calc_kelly_recommendation is not None:
                _render_kelly_recommendation_panel(
                    calc_kelly_recommendation,
                    implied_yes_probability=calc_implied_yes_probability,
                    implied_no_probability=calc_implied_no_probability,
                    yes_ask_price=calc_implied_yes_probability,
                    no_ask_price=calc_implied_no_probability,
                    dead_zone=calc_dead_zone,
                    model_probability=calc_model_probability_for_kelly,
                    edge_threshold=calc_edge_threshold,
                    no_assumed_zero_spread=calc_no_assumed_zero_spread,
                )
            else:
                st.info("Kelly recommendation unavailable.")
    else:
        summary_left, summary_right = st.columns([1.2, 1.0])
        summary_left.metric(
            primary_contract_label,
            f"{primary_sim.value:.2%}",
            f"Analytical {primary_prob:.2%}",
        )
        summary_right.metric("Confidence", f"{confidence.total_score}/100")

    if calc_kelly_recommendation is not None:
        for kelly_warning in calc_kelly_recommendation.warnings:
            st.warning(kelly_warning)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    with st.expander("Prediction Details", expanded=False):
        col_primary, col_secondary = st.columns([1.45, 1.0])
        with col_primary:
            _render_probability_card(
                label_text="Primary Probability (matched to contract)",
                contract_label_text=primary_contract_label,
                analytical_probability=primary_prob,
                sim_probability=primary_sim,
                border_color="#16A34A",
                background_color="#ECFDF5",
                value_size_px=52,
                card_padding_px=22,
                fixed_height_px=300,
            )
        with col_secondary:
            _render_probability_card(
                label_text="Reference Only (other contract type)",
                contract_label_text=reference_contract_label,
                analytical_probability=reference_prob,
                sim_probability=reference_sim,
                border_color="#9CA3AF",
                background_color="#F3F4F6",
                value_size_px=36,
                card_padding_px=16,
                fixed_height_px=300,
            )

        st.subheader("Prediction Confidence")
        conf_cols = st.columns(5)
        overall_text = f"{confidence.total_score}/100"
        confidence_items = [
            ("Overall", overall_text, confidence.total_score),
            ("Time", str(confidence.time_score), confidence.time_score),
            ("Distance", str(confidence.distance_score), confidence.distance_score),
            ("Simulation", str(confidence.simulation_score), confidence.simulation_score),
            ("Model", str(confidence.model_score), confidence.model_score),
        ]
        for col, (label_text, value_text, score_val) in zip(conf_cols, confidence_items):
            header_color = _confidence_band_color(int(score_val))
            col.markdown(
                (
                    "<div style='background:#F9FAFB;border:1px solid #E5E7EB;border-radius:10px;padding:10px;"
                    "text-align:center;'>"
                    f"<div style='font-size:13px;font-weight:700;color:{header_color};'>{label_text}</div>"
                    f"<div style='font-size:24px;font-weight:700;color:#111827;'>{value_text}</div>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

        progress_color_map = {
            "green": "#16A34A",
            "yellow": "#CA8A04",
            "orange": "#EA580C",
            "red": "#DC2626",
        }
        progress_color = progress_color_map.get(confidence.color, "#16A34A")
        st.markdown(
            f"""
            <style>
                div[data-testid="stProgress"] div[role="progressbar"] > div {{
                    background-color: {progress_color};
                }}
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.progress(float(confidence.total_score) / 100.0)

        for explanation in confidence.explanations:
            st.markdown(f"- {explanation}")
        for warning_text in confidence.warnings:
            st.warning(warning_text)

        finish_diff = abs(directional_finish_sim.value - directional_finish_prob)
        finish_threshold = max(2.0 * directional_finish_sim.std_error, 0.02)
        if finish_diff > finish_threshold:
            st.warning(
                f"Finish probability discrepancy is large ({finish_diff:.2%} > threshold {finish_threshold:.2%})."
            )

        touch_diff = abs(directional_touch_sim.value - directional_touch_prob)
        touch_threshold = max(2.0 * directional_touch_sim.std_error, 0.02)
        if touch_diff > touch_threshold:
            st.warning(
                f"Touch probability discrepancy is large ({touch_diff:.2%} > threshold {touch_threshold:.2%})."
            )

        an_res = an_res_above
        sim_res = sim_res_above
        del an_res

        st.write("")
        st.subheader("📌 Diagnostics")
        d1_col, d2_col, d3_col, d4_col = st.columns(4)
        d1_col.metric("Seed", f"{sim_res.diagnostics['seed']}")
        d2_col.metric("Paths", f"{sim_res.diagnostics['n_paths']:,}")
        d3_col.metric("Total Steps", f"{sim_res.diagnostics['total_steps']:,}")
        d4_col.metric("Bridge Adjustment", f"{sim_res.diagnostics['touch_bias_adjustment']:.2%}")

        st.caption(
            "CI widths: finish "
            f"{sim_res.diagnostics['finish_ci_width']:.2%}, touch {sim_res.diagnostics['touch_ci_width']:.2%}."
        )
        st.caption(
            "Naive discrete-touch estimate: "
            f"{sim_res.diagnostics['touch_discrete']:.2%}; bridge-corrected estimate: {sim_res.touch.value:.2%}."
        )

        st.subheader("📉 Simulation Visualizer")
        if sim_res.plot_paths is None:
            st.info("No plot paths generated for this run.")
            return

        import plotly.graph_objects as go

        x_axis = np.linspace(0, horizon_days, sim_res.plot_paths.shape[0])
        fig = go.Figure()
        touched = sim_res.plot_touch_hits

        for i in range(sim_res.plot_paths.shape[1]):
            if contract_direction == BELOW_STRIKE:
                hit = bool(np.min(sim_res.plot_paths[:, i]) <= K)
            else:
                hit = bool(touched[i]) if touched is not None else bool(np.max(sim_res.plot_paths[:, i]) >= K)
            color = "rgba(22, 163, 74, 0.5)" if hit else "rgba(107, 114, 128, 0.1)"
            width = 1.5 if hit else 1

            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=sim_res.plot_paths[:, i],
                    mode="lines",
                    line=dict(color=color, width=width),
                    hoverinfo="skip",
                )
            )

        fig.add_hline(
            y=K,
            line_color="#DC2626",
            line_width=2,
            line_dash="dash",
            annotation_text=f"Target ${K}",
            annotation_position="top right",
        )
        fig.add_hline(
            y=S0,
            line_color="#2563EB",
            line_width=2,
            annotation_text=f"Start ${S0}",
            annotation_position="bottom right",
        )

        fig.update_layout(
            title=(
                "Projected Paths (Green = Below-Strike Hit / Grey = Miss)"
                if contract_direction == BELOW_STRIKE
                else "Projected Paths (Green = Bridge-Adjusted Hit / Grey = Miss)"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#111827"),
            xaxis=dict(title="Days", gridcolor="#E5E7EB"),
            yaxis=dict(title="Price ($)", gridcolor="#E5E7EB"),
            showlegend=False,
            height=500,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, width="stretch")


# -----------------------------------------------------------------------------
# 5. KELLY PAGE
# -----------------------------------------------------------------------------
def _render_kelly_recommendation_panel(
    kelly_recommendation,
    implied_yes_probability: Optional[float] = None,
    implied_no_probability: Optional[float] = None,
    yes_ask_price: Optional[float] = None,
    no_ask_price: Optional[float] = None,
    dead_zone: Optional[float] = None,
    model_probability: Optional[float] = None,
    edge_threshold: Optional[float] = None,
    no_assumed_zero_spread: bool = False,
) -> None:
    color_map = {"green": "#DCFCE7", "yellow": "#FEF9C3", "red": "#FEE2E2"}
    text_color_map = {"green": "#166534", "yellow": "#92400E", "red": "#991B1B"}
    card_bg = color_map.get(kelly_recommendation.risk_level_color, "#F3F4F6")
    card_fg = text_color_map.get(kelly_recommendation.risk_level_color, "#111827")

    yes_price = _optional_float_safe(yes_ask_price)
    no_price = _optional_float_safe(no_ask_price)
    if yes_price is None:
        yes_price = _optional_float_safe(implied_yes_probability)
    if no_price is None:
        no_price = _optional_float_safe(implied_no_probability)
    if yes_price is not None:
        yes_price = _clamp_probability(float(yes_price))
    if no_price is not None:
        no_price = _clamp_probability(float(no_price))

    if dead_zone is None and yes_price is not None and no_price is not None:
        dead_zone = float(_compute_spread_context(float(yes_price), float(no_price))["dead_zone"])
    if dead_zone is None:
        dead_zone = 0.0

    context_lines: List[str] = []
    if yes_price is not None:
        context_lines.append(
            f"YES ask: ${float(yes_price):.4f} (implied {float(yes_price) * 100.0:.1f}%)"
        )
    if no_price is not None:
        context_lines.append(
            f"NO ask: ${float(no_price):.4f} (implied {float(no_price) * 100.0:.1f}%)"
        )
    context_lines.append(f"Spread cost (dead zone): {float(dead_zone) * 100.0:.1f}%")
    if model_probability is not None:
        context_lines.append(f"Model probability: {float(model_probability) * 100.0:.1f}%")
    if no_assumed_zero_spread:
        context_lines.append("NO ask derived as 1 - YES ask (assumes zero spread).")

    recommendation_line = (
        f"Edge: {kelly_recommendation.edge_percentage:.2%} | EV/$: {kelly_recommendation.expected_value_per_dollar:.4f}"
    )
    direction = str(kelly_recommendation.recommended_direction).upper()
    threshold_pct = None if edge_threshold is None else f"{float(edge_threshold) * 100.0:.1f}%"
    if direction == "YES" and model_probability is not None and yes_price is not None:
        recommendation_line = (
            f"Kelly uses YES ask (${float(yes_price):.4f}) | "
            f"Effective edge: {(float(model_probability) - float(yes_price)) * 100.0:+.1f}%"
        )
    elif direction == "NO" and model_probability is not None and no_price is not None:
        recommendation_line = (
            f"Kelly uses NO ask (${float(no_price):.4f}) | "
            f"Effective edge: {((1.0 - float(model_probability)) - float(no_price)) * 100.0:+.1f}%"
        )
    elif direction == "NO BET":
        threshold_text = threshold_pct or "threshold"
        recommendation_line = (
            f"No side clears edge threshold ({threshold_text}) after spread "
            "or both sides are non-positive EV."
        )

    context_html = "".join(
        f"<div style='font-size:12px; color:#374151; line-height:1.25;'>{line}</div>"
        for line in context_lines
    )

    st.markdown(
        f"""
        <div style="background-color:{card_bg}; border:1px solid #E5E7EB; border-radius:10px; padding:12px;">
            <div style="font-size:13px; color:#6B7280; margin-bottom:6px;">Kelly Recommendation</div>
            <div style="font-size:24px; font-weight:700; color:{card_fg}; margin-bottom:6px;">{kelly_recommendation.recommended_direction}</div>
            <div style="font-size:14px; color:#111827;">Recommended Bet: ${kelly_recommendation.recommended_bet_dollars:,.2f}</div>
            <div style="margin-top:4px;">{context_html}</div>
            <div style="font-size:13px; color:#1F2937; margin-top:6px; font-weight:600;">{recommendation_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kelly_page() -> None:
    st.title("🧮 Kelly Sizing")

    latest_model_probability = st.session_state.get("latest_model_probability")
    latest_confidence_score = _optional_float_safe(st.session_state.get("latest_confidence_score"))
    if latest_model_probability is not None:
        st.session_state["kelly_prefill_probability"] = float(latest_model_probability)

    settings_error = st.session_state.get("app_settings_error")
    if settings_error:
        st.warning(settings_error)

    permanent_bankroll = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
    permanent_kelly_fraction = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))
    if "kelly_your_probability_pct" not in st.session_state:
        st.session_state["kelly_your_probability_pct"] = float(
            st.session_state.get("kelly_prefill_probability", 0.5)
        ) * 100.0
    if "kelly_market_probability_pct" not in st.session_state:
        st.session_state["kelly_market_probability_pct"] = 50.0
    if "kelly_bankroll" not in st.session_state:
        st.session_state["kelly_bankroll"] = permanent_bankroll
    if "kelly_fraction_input" not in st.session_state:
        st.session_state["kelly_fraction_input"] = permanent_kelly_fraction
    if "settings_permanent_bankroll_input" not in st.session_state:
        st.session_state["settings_permanent_bankroll_input"] = permanent_bankroll
    if "settings_permanent_kelly_fraction_input" not in st.session_state:
        st.session_state["settings_permanent_kelly_fraction_input"] = permanent_kelly_fraction

    if latest_model_probability is not None:
        st.caption(f"Latest model probability available: {float(latest_model_probability) * 100:.2f}%")
    if latest_confidence_score is not None:
        st.caption(f"Latest confidence score available: {int(latest_confidence_score)}/100")
        if latest_confidence_score < 25:
            st.error("Very low confidence. Strongly recommend skipping this trade.")
        elif latest_confidence_score < 50:
            st.warning("Low confidence prediction. Kelly recommendation may be unreliable. Consider reducing bet size or skipping.")

    with st.expander("Settings", expanded=False):
        st.number_input(
            "Permanent bankroll default ($)",
            min_value=0.01,
            step=100.0,
            format="%.2f",
            key="settings_permanent_bankroll_input",
        )
        st.slider(
            "Permanent Kelly fraction default",
            min_value=0.1,
            max_value=1.0,
            step=0.1,
            key="settings_permanent_kelly_fraction_input",
        )

        if st.button("Save Kelly Settings"):
            new_permanent_bankroll = float(st.session_state["settings_permanent_bankroll_input"])
            new_permanent_kelly_fraction = float(st.session_state["settings_permanent_kelly_fraction_input"])
            st.session_state["app_settings"]["permanent_bankroll"] = new_permanent_bankroll
            st.session_state["app_settings"]["permanent_kelly_fraction"] = new_permanent_kelly_fraction
            try:
                save_app_settings(st.session_state["app_settings"])
            except OSError as exc:
                st.error(f"Failed to save app settings: {exc}")
            else:
                st.session_state["kelly_bankroll"] = new_permanent_bankroll
                st.session_state["kelly_fraction_input"] = new_permanent_kelly_fraction

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        your_probability_pct = st.number_input(
            "Your probability (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            format="%.2f",
            key="kelly_your_probability_pct",
        )
        market_probability_pct = st.number_input(
            "Polymarket YES probability (%)",
            min_value=0.01,
            max_value=99.99,
            step=0.1,
            format="%.2f",
            key="kelly_market_probability_pct",
        )
        use_no_probability_override = st.checkbox(
            "Use explicit NO probability",
            key="kelly_use_no_probability_override",
        )
        no_probability_pct: Optional[float] = None
        if use_no_probability_override:
            no_probability_pct = st.number_input(
                "Polymarket NO probability (%)",
                min_value=0.01,
                max_value=99.99,
                step=0.1,
                format="%.2f",
                value=float(st.session_state.get("kelly_no_probability_pct", 50.0)),
                key="kelly_no_probability_pct",
            )
    with col_in2:
        bankroll = st.number_input(
            "Bankroll ($)",
            min_value=0.01,
            step=100.0,
            format="%.2f",
            key="kelly_bankroll",
        )
        kelly_fraction = st.slider(
            "Kelly fraction",
            min_value=0.1,
            max_value=1.0,
            step=0.1,
            key="kelly_fraction_input",
        )
        auto_adjust_confidence = st.checkbox("Auto-adjust Kelly by confidence", value=False)

    try:
        your_probability = float(your_probability_pct) / 100.0
        market_probability = float(market_probability_pct) / 100.0
        if use_no_probability_override and no_probability_pct is not None:
            no_market_probability = float(no_probability_pct) / 100.0
        else:
            no_market_probability = max(0.0001, min(0.9999, 1.0 - float(market_probability)))
        effective_kelly_fraction = float(kelly_fraction)
        raw_adjusted_fraction: Optional[float] = None
        if auto_adjust_confidence and latest_confidence_score is not None:
            raw_adjusted_fraction = effective_kelly_fraction * (float(latest_confidence_score) / 100.0)
            effective_kelly_fraction = max(0.1, raw_adjusted_fraction)

        kelly_inputs = KellyInputs(
            your_probability=your_probability,
            market_probability=market_probability,
            no_market_probability=no_market_probability,
            bankroll=float(bankroll),
            kelly_fraction=float(effective_kelly_fraction),
        )
        kelly_recommendation = compute_kelly_recommendation(kelly_inputs)
    except ValueError as exc:
        st.error(f"Kelly input error: {exc}")
        st.session_state["latest_kelly_recommendation"] = None
    else:
        st.session_state["latest_kelly_recommendation"] = asdict(kelly_recommendation)
        st.session_state["latest_kelly_source"] = "sidebar_manual_or_model_prefill"
        if auto_adjust_confidence and latest_confidence_score is not None and raw_adjusted_fraction is not None:
            st.info(
                "Kelly fraction adjusted from "
                f"{float(kelly_fraction):.2f} to {effective_kelly_fraction:.2f} "
                f"based on confidence score of {int(latest_confidence_score)}/100."
            )
            if raw_adjusted_fraction < 0.1:
                st.caption(
                    f"Raw adjusted Kelly fraction was {raw_adjusted_fraction:.2f}; minimum 0.10 floor applied."
                )
        _render_kelly_recommendation_panel(
            kelly_recommendation,
            implied_yes_probability=market_probability,
            implied_no_probability=no_market_probability,
            yes_ask_price=market_probability,
            no_ask_price=no_market_probability,
            dead_zone=max(0.0, float(market_probability) + float(no_market_probability) - 1.0),
            model_probability=your_probability,
            edge_threshold=float(kelly_inputs.min_edge_threshold),
            no_assumed_zero_spread=(not use_no_probability_override),
        )


# -----------------------------------------------------------------------------
# 6. TRADE LOG PAGE
# -----------------------------------------------------------------------------
def render_trade_log_page() -> None:
    st.title("🧾 Trade Log")

    load_error = st.session_state.get("trades_load_error")
    if load_error:
        st.error(load_error)
        if st.button("Initialize empty trade log", type="primary"):
            st.session_state["trades"] = []
            st.session_state["trades_load_error"] = None
            try:
                save_trades([])
            except OSError as exc:
                st.error(f"Failed to initialize empty log: {exc}")
                return
            st.rerun()
        return

    trades: List[Dict[str, Any]] = list(st.session_state.get("trades", []))

    latest_prob = st.session_state.get("latest_model_probability")
    latest_confidence_payload = st.session_state.get("latest_confidence_payload") or {}
    latest_confidence_score = _optional_float_safe(st.session_state.get("latest_confidence_score"))
    model_prob_default = 0.5 if latest_prob is None else float(latest_prob)
    latest_kelly = st.session_state.get("latest_kelly_recommendation") or {}
    recommended_direction = str(latest_kelly.get("recommended_direction", "YES")).upper()
    if recommended_direction not in TRADE_DIRECTIONS:
        recommended_direction = "YES"
    kelly_amount_default = float(latest_kelly.get("recommended_bet_dollars", 0.0) or 0.0)
    latest_rf_context = st.session_state.get("latest_risk_free_context") or {}
    latest_rf_rate_decimal = _optional_float_safe(latest_rf_context.get("rate_decimal"))
    latest_rf_source = str(latest_rf_context.get("source", ""))
    latest_rf_label = str(latest_rf_context.get("selected_label", ""))
    latest_rf_fetched_at = str(latest_rf_context.get("fetched_at", ""))
    latest_contract_type = normalize_contract_type(
        st.session_state.get("latest_contract_type", FINISH_ABOVE),
        default=FINISH_ABOVE,
    )
    latest_contract_direction = normalize_contract_direction(
        st.session_state.get("latest_contract_direction", ABOVE_STRIKE),
        default=ABOVE_STRIKE,
    )
    prefill_pending = bool(st.session_state.get("trade_prefill_pending", False))
    if st.session_state.get("trade_direction_input") not in TRADE_DIRECTIONS:
        st.session_state["trade_direction_input"] = recommended_direction
    if st.session_state.get("trade_status_input") not in TRADE_STATUSES:
        st.session_state["trade_status_input"] = "OPEN"
    st.session_state["trade_contract_type_input"] = normalize_contract_type(
        st.session_state.get("trade_contract_type_input", latest_contract_type),
        default=latest_contract_type,
    )
    st.session_state["trade_contract_direction_input"] = normalize_contract_direction(
        st.session_state.get("trade_contract_direction_input", latest_contract_direction),
        default=latest_contract_direction,
    )

    with st.expander("Log Trade", expanded=prefill_pending):
        with st.form("log_trade_form"):
            c1, c2 = st.columns(2)
            date_placed = c1.date_input(
                "Date placed",
                value=st.session_state.get("trade_date_placed", date.today()),
                key="trade_date_placed",
            )
            asset = c2.text_input(
                "Asset name/ticker",
                value=str(st.session_state.get("trade_asset_input", "")),
                key="trade_asset_input",
            )

            contract = st.text_input(
                "Polymarket contract name or URL",
                value=str(st.session_state.get("trade_contract_input", "")),
                key="trade_contract_input",
            )

            c3, c4 = st.columns(2)
            strike_price = c3.number_input(
                "Strike price",
                value=float(st.session_state.get("trade_strike_price_input", 0.0)),
                step=0.01,
                key="trade_strike_price_input",
            )
            expiry_date = c4.date_input(
                "Expiry date",
                value=st.session_state.get("trade_expiry_date", date.today()),
                key="trade_expiry_date",
            )

            c_contract1, c_contract2 = st.columns(2)
            contract_type_input = c_contract1.selectbox(
                "Contract type",
                CONTRACT_TYPE_VALUES,
                index=CONTRACT_TYPE_VALUES.index(
                    normalize_contract_type(
                        st.session_state.get("trade_contract_type_input", latest_contract_type),
                        default=latest_contract_type,
                    )
                ),
                key="trade_contract_type_input",
            )
            contract_direction_input = c_contract2.selectbox(
                "Contract direction",
                CONTRACT_DIRECTION_VALUES,
                index=CONTRACT_DIRECTION_VALUES.index(
                    normalize_contract_direction(
                        st.session_state.get("trade_contract_direction_input", latest_contract_direction),
                        default=latest_contract_direction,
                    )
                ),
                key="trade_contract_direction_input",
            )

            c5, c6 = st.columns(2)
            model_probability = c5.number_input(
                "Model probability",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get("trade_model_probability_input", model_prob_default)),
                step=0.01,
                format="%.4f",
                key="trade_model_probability_input",
            )
            market_price_entry = c6.number_input(
                "Polymarket price at entry",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get("trade_market_price_entry_input", 0.50)),
                step=0.01,
                format="%.4f",
                key="trade_market_price_entry_input",
            )

            c7, c8, c9 = st.columns(3)
            direction = c7.selectbox(
                "Bet direction",
                TRADE_DIRECTIONS,
                index=TRADE_DIRECTIONS.index(str(st.session_state.get("trade_direction_input", "YES"))),
                key="trade_direction_input",
            )
            bet_amount = c8.number_input(
                "Bet amount ($)",
                min_value=0.0,
                value=float(st.session_state.get("trade_bet_amount_input", 0.0)),
                step=1.0,
                key="trade_bet_amount_input",
            )
            kelly_amount = c9.number_input(
                "Kelly recommended amount ($)",
                min_value=0.0,
                value=float(st.session_state.get("trade_kelly_recommended_amount_input", kelly_amount_default)),
                step=1.0,
                key="trade_kelly_recommended_amount_input",
            )

            c10, c11 = st.columns(2)
            close_price_input = c10.text_input(
                "Close price (optional)",
                value=str(st.session_state.get("trade_close_price_input", "")),
                key="trade_close_price_input",
            )
            manual_profit_input = c11.text_input(
                "Profit ($) manual input (optional)",
                value=str(st.session_state.get("trade_profit_manual_input", "")),
                key="trade_profit_manual_input",
            )

            if latest_rf_rate_decimal is not None:
                st.caption(
                    f"Risk-free snapshot for this trade: {latest_rf_rate_decimal * 100.0:.2f}% "
                    f"({latest_rf_label or latest_rf_source})."
                )

            status = st.selectbox(
                "Status",
                TRADE_STATUSES,
                index=TRADE_STATUSES.index(str(st.session_state.get("trade_status_input", "OPEN"))),
                key="trade_status_input",
            )
            notes = st.text_area(
                "Notes",
                value=str(st.session_state.get("trade_notes_input", "")),
                key="trade_notes_input",
            )

            submit_trade = st.form_submit_button("Save Trade", type="primary")

        if submit_trade:
            entry_price_mid = _optional_float_safe(st.session_state.get("trade_entry_price_mid_input"))
            entry_price_actual = _optional_float_safe(st.session_state.get("trade_entry_price_actual_input"))
            spread_at_entry = _optional_float_safe(st.session_state.get("trade_spread_at_entry_input"))
            effective_edge = _optional_float_safe(st.session_state.get("trade_effective_edge_input"))
            trade = {
                "id": new_trade_id(),
                "date_placed": date_placed.isoformat(),
                "asset": asset.strip(),
                "contract": contract.strip(),
                "contract_type": normalize_contract_type(contract_type_input, default=FINISH_ABOVE),
                "contract_direction": normalize_contract_direction(contract_direction_input, default=ABOVE_STRIKE),
                "strike_price": float(strike_price),
                "expiry_date": expiry_date.isoformat(),
                "model_probability": float(model_probability),
                "market_price_entry": float(market_price_entry),
                "entry_price_mid": (
                    float(entry_price_mid)
                    if entry_price_mid is not None
                    else float(market_price_entry)
                ),
                "entry_price_actual": (
                    float(entry_price_actual)
                    if entry_price_actual is not None
                    else float(market_price_entry)
                ),
                "spread_at_entry": spread_at_entry,
                "effective_edge": effective_edge,
                "direction": str(direction).upper(),
                "bet_amount": float(bet_amount),
                "kelly_recommended_amount": float(kelly_amount),
                "risk_free_rate_used": latest_rf_rate_decimal,
                "risk_free_source": latest_rf_source,
                "risk_free_label": latest_rf_label,
                "risk_free_fetched_at": latest_rf_fetched_at,
                "status": str(status).upper(),
                "close_price": close_price_input,
                "profit_manual_input": manual_profit_input,
                "confidence_score": int(latest_confidence_score) if latest_confidence_score is not None else None,
                "confidence_label": str(latest_confidence_payload.get("label", "N/A")),
                "confidence_breakdown": {
                    "time_score": int(latest_confidence_payload.get("time_score", 0)),
                    "distance_score": int(latest_confidence_payload.get("distance_score", 0)),
                    "simulation_score": int(latest_confidence_payload.get("simulation_score", 0)),
                    "model_score": int(latest_confidence_payload.get("model_score", 0)),
                }
                if latest_confidence_payload
                else {},
                "confidence_warnings": list(latest_confidence_payload.get("warnings", []))
                if latest_confidence_payload
                else [],
                "notes": notes.strip(),
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "resolved_at": None,
            }

            try:
                validate_trade_input(trade)
                trade = recompute_derived_fields(trade)
            except ValueError as exc:
                st.error(f"Invalid trade input: {exc}")
            else:
                trades.append(trade)
                st.success("Trade logged successfully.")
                persist_trades_and_rerun(trades)
    if prefill_pending:
        st.session_state["trade_prefill_pending"] = False

    metrics = compute_summary_metrics(trades)
    r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
    r1c1.metric("Total Trades", f"{metrics['total']}")
    r1c2.metric("Open", f"{metrics['open']}")
    r1c3.metric("Closed", f"{metrics['closed']}")
    r1c4.metric("Win Rate", f"{metrics['win_rate']:.2%}")
    r1c5.metric("Total PnL", f"${metrics['total_pnl']:.2f}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Best Trade", f"${metrics['best_pnl']:.2f}", metrics["best_label"])
    r2c2.metric("Worst Trade", f"${metrics['worst_pnl']:.2f}", metrics["worst_label"])
    r2c3.metric("Average Edge", f"{metrics['avg_edge']:.2%}")
    r2c4.metric("Current Drawdown", f"${metrics['current_drawdown']:.2f}")

    risk_free_alerts = find_significant_risk_free_changes(trades, threshold_decimal=0.0025)
    for alert in risk_free_alerts[:3]:
        st.warning(alert)

    st.markdown("---")

    df = build_trades_dataframe(trades)
    if df.empty:
        st.info("No trades logged yet.")
        return

    st.subheader("Confidence Filters")
    min_confidence = st.slider("Show only trades with confidence >= X", 0, 100, 0)
    include_without_confidence = st.checkbox("Include trades without confidence data", value=True)
    selected_contract_types = st.multiselect(
        "Contract Type",
        TRADE_CONTRACT_TYPE_OPTIONS,
        default=TRADE_CONTRACT_TYPE_OPTIONS,
    )

    conf_scores = pd.to_numeric(df.get("confidence_score"), errors="coerce")
    if include_without_confidence:
        filtered_mask = conf_scores.isna() | (conf_scores >= float(min_confidence))
    else:
        filtered_mask = conf_scores.notna() & (conf_scores >= float(min_confidence))
    contract_type_mask = df["contract_type"].isin(selected_contract_types or TRADE_CONTRACT_TYPE_OPTIONS)
    filtered_df = df[filtered_mask & contract_type_mask].copy()

    display_df = filtered_df
    if len(filtered_df) > 50:
        page_size = 25
        total_pages = max(1, int(math.ceil(len(filtered_df) / page_size)))
        page = int(
            st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="trade_dashboard_page",
            )
        )
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        display_df = filtered_df.iloc[start_idx:end_idx].copy()
        st.caption(f"Showing page {page}/{total_pages} ({len(display_df)} of {len(filtered_df)} trades).")

    view_columns = [
        "date_placed",
        "asset",
        "contract",
        "contract_type",
        "contract_direction",
        "strike_price",
        "expiry_date",
        "model_probability",
        "market_price_entry",
        "entry_price_mid",
        "entry_price_actual",
        "spread_at_entry",
        "effective_edge",
        "direction",
        "bet_amount",
        "kelly_recommended_amount",
        "risk_free_rate_used",
        "risk_free_source",
        "risk_free_label",
        "risk_free_fetched_at",
        "status",
        "confidence_score",
        "confidence_label",
        "close_price",
        "profit_manual_input",
        "edge_entry",
        "pnl_realized",
        "notes",
        "id",
    ]
    view_df = display_df[view_columns].copy()
    view_df = view_df.rename(columns={"confidence_score": "Confidence", "confidence_label": "Confidence Label"})

    st.subheader("All Trades")
    st.dataframe(
        view_df.style.apply(row_status_style, axis=1).applymap(_confidence_cell_style, subset=["Confidence"]),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Update Status / Notes / Close")
    editor_columns = [
        "id",
        "date_placed",
        "asset",
        "status",
        "close_price",
        "profit_manual_input",
        "notes",
        "pnl_realized",
    ]
    editor_df = display_df[editor_columns].copy()

    edited_df = st.data_editor(
        editor_df,
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        key="trade_editor",
        column_config={
            "status": st.column_config.SelectboxColumn("status", options=TRADE_STATUSES, required=True),
            "close_price": st.column_config.NumberColumn("close_price", format="%.4f"),
            "profit_manual_input": st.column_config.NumberColumn("profit_manual_input", format="%.2f"),
            "notes": st.column_config.TextColumn("notes"),
            "pnl_realized": st.column_config.NumberColumn("pnl_realized", disabled=True, format="%.2f"),
        },
        disabled=[c for c in editor_columns if c not in {"status", "notes", "close_price", "profit_manual_input"}],
    )

    if st.button("Apply Trade Updates", type="primary"):
        trades_by_id = {t["id"]: t for t in trades}
        changed = False

        for row in edited_df.to_dict("records"):
            trade_id = str(row.get("id", ""))
            if trade_id not in trades_by_id:
                continue

            trade = trades_by_id[trade_id]
            new_status = str(row.get("status", trade["status"]))
            new_status = new_status.upper()
            if new_status not in TRADE_STATUSES:
                continue
            new_notes = str(row.get("notes", trade.get("notes", "")))
            try:
                new_close_price = _optional_float(row.get("close_price", trade.get("close_price")))
            except (TypeError, ValueError):
                st.error(f"Invalid close price for trade {trade_id[:8]}.")
                continue
            try:
                new_manual_profit = _optional_float(
                    row.get("profit_manual_input", trade.get("profit_manual_input"))
                )
            except (TypeError, ValueError):
                st.error(f"Invalid manual profit for trade {trade_id[:8]}.")
                continue

            status_changed = trade["status"] != new_status
            notes_changed = str(trade.get("notes", "")) != new_notes
            close_changed = _optional_float_safe(trade.get("close_price")) != new_close_price
            manual_profit_changed = (
                _optional_float_safe(trade.get("profit_manual_input")) != new_manual_profit
            )
            if not status_changed and not notes_changed and not close_changed and not manual_profit_changed:
                continue

            trade["status"] = new_status
            trade["notes"] = new_notes
            trade["close_price"] = new_close_price
            trade["profit_manual_input"] = new_manual_profit
            if status_changed and new_status == "OPEN":
                trade["resolved_at"] = None
            elif status_changed and new_status in CLOSED_STATUSES and not trade.get("resolved_at"):
                trade["resolved_at"] = now_iso()

            try:
                validate_trade_input(trade)
                recompute_derived_fields(trade)
            except ValueError as exc:
                st.error(f"Failed to recompute trade {trade_id[:8]}: {exc}")
                continue
            changed = True

        if changed:
            persist_trades_and_rerun(list(trades_by_id.values()))
        else:
            st.info("No changes detected.")

    st.subheader("Delete Trades")
    delete_labels = [
        f"{row['date_placed']} | {row['asset']} | {str(row['id'])[:8]}" for row in view_df.to_dict("records")
    ]
    label_to_id = {
        f"{row['date_placed']} | {row['asset']} | {str(row['id'])[:8]}": str(row["id"])
        for row in view_df.to_dict("records")
    }
    selected_labels = st.multiselect("Select trades to delete", options=delete_labels)

    if st.button("Delete Selected Trades"):
        if not selected_labels:
            st.warning("No trades selected.")
        else:
            delete_ids = {label_to_id[label] for label in selected_labels}
            kept = [t for t in trades if t["id"] not in delete_ids]
            persist_trades_and_rerun(kept)

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export to CSV",
        data=csv_data,
        file_name="trades_export.csv",
        mime="text/csv",
    )

    resolved_with_conf = df[
        (df["status"].isin(["WON", "LOST"])) & pd.to_numeric(df["confidence_score"], errors="coerce").notna()
    ].copy()
    st.subheader("Confidence vs Performance")
    if resolved_with_conf.empty:
        st.info("No resolved trades with confidence data yet.")
    else:
        resolved_with_conf["confidence_score"] = pd.to_numeric(resolved_with_conf["confidence_score"], errors="coerce")
        bucket_labels = ["0-24", "25-49", "50-74", "75-100"]
        resolved_with_conf["confidence_bucket"] = pd.cut(
            resolved_with_conf["confidence_score"],
            bins=[-0.1, 24, 49, 74, 100],
            labels=bucket_labels,
            include_lowest=True,
        )
        bucket_summary = (
            resolved_with_conf.groupby("confidence_bucket", observed=False)
            .apply(
                lambda g: pd.Series(
                    {
                        "Trades": int(len(g)),
                        "Win Rate": float((g["status"] == "WON").sum() / len(g)) if len(g) else 0.0,
                        "Avg PnL": float(pd.to_numeric(g["pnl_realized"], errors="coerce").fillna(0.0).mean())
                        if len(g)
                        else 0.0,
                    }
                )
            )
            .reset_index()
            .rename(columns={"confidence_bucket": "Bucket"})
        )
        st.dataframe(
            bucket_summary.style.format({"Win Rate": "{:.2%}", "Avg PnL": "${:.2f}"}),
            width="stretch",
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# 7. LIVE MARKET PAGE
# -----------------------------------------------------------------------------
def render_live_market_page() -> None:
    st.title("Live Market")

    if not LIVE_MARKET_AVAILABLE:
        st.error(f"Live Market page is unavailable: {LIVE_MARKET_ERROR}")
        return

    saved_markets = load_saved_markets()
    saved_market_options = ["-- New Market --"] + [str(market.get("id", "")).strip() for market in saved_markets]
    saved_market_options = [option for option in saved_market_options if option == "-- New Market --" or option]
    pending_saved_market_select = str(st.session_state.pop("saved_market_select_next", "")).strip()
    if pending_saved_market_select:
        if pending_saved_market_select in saved_market_options:
            st.session_state["saved_market_select"] = pending_saved_market_select
        else:
            st.session_state["saved_market_select"] = "-- New Market --"
    if str(st.session_state.get("saved_market_select", "-- New Market --")) not in saved_market_options:
        st.session_state["saved_market_select"] = "-- New Market --"
    saved_market_by_id: Dict[str, Dict[str, Any]] = {}
    for market in saved_markets:
        market_id = str(market.get("id", "")).strip()
        if market_id:
            saved_market_by_id[market_id] = market

    with st.container():
        try:
            select_col, save_col, delete_col = st.columns(
                [5.4, 1.15, 1.35],
                gap="small",
                vertical_alignment="bottom",
            )
        except TypeError:
            select_col, save_col, delete_col = st.columns(
                [5.4, 1.15, 1.35],
                gap="small",
            )
        with select_col:
            selected_saved_market_id = st.selectbox(
                "Saved Markets",
                saved_market_options,
                key="saved_market_select",
                format_func=lambda market_id: (
                    "-- New Market --"
                    if market_id == "-- New Market --"
                    else str(saved_market_by_id.get(str(market_id), {}).get("label", market_id))
                ),
            )
        with save_col:
            save_button = st.button("Save Current", key="save_market")
        with delete_col:
            delete_button = st.button("Delete Selected", key="delete_market")

    selected_saved_market_id = str(selected_saved_market_id)
    last_selected_saved_market_id = str(st.session_state.get("live_last_selected_saved_market", "-- New Market --"))
    if selected_saved_market_id != last_selected_saved_market_id:
        st.session_state["live_last_selected_saved_market"] = selected_saved_market_id
        if selected_saved_market_id != "-- New Market --" and selected_saved_market_id in saved_market_by_id:
            selected_market = saved_market_by_id[selected_saved_market_id]
            st.session_state["live_url_text"] = str(selected_market.get("url", "")).strip()
            saved_max_distance = int(_to_float_default(selected_market.get("max_distance_pct"), default=15.0))
            st.session_state["live_range_slider_pct"] = max(1, min(50, saved_max_distance))
            st.session_state["live_spot_symbol"] = str(selected_market.get("asset_ticker", "")).strip().upper()
            iv_inputs = selected_market.get("iv_inputs")
            iv_by_strike = selected_market.get("iv_by_strike")
            gamma_snapshot = selected_market.get("gamma_snapshot")
            restored_iv_count = 0
            if isinstance(iv_inputs, dict) or isinstance(iv_by_strike, dict):
                restored_iv_count = _apply_saved_market_iv_inputs(
                    iv_inputs if isinstance(iv_inputs, dict) else {},
                    iv_by_strike if isinstance(iv_by_strike, dict) else {},
                )
            if isinstance(gamma_snapshot, dict):
                st.session_state["live_preloaded_gamma_snapshot"] = dict(gamma_snapshot)
                st.session_state["live_use_preloaded_gamma_snapshot"] = True
            else:
                st.session_state["live_preloaded_gamma_snapshot"] = None
                st.session_state["live_use_preloaded_gamma_snapshot"] = False
            update_last_used(selected_saved_market_id)
            st.session_state["live_trigger_load"] = True
            label = str(selected_market.get("label", "Saved market"))
            logger.debug(
                "SAVED MARKET | loaded '%s' | IVs: %s | strike_ivs=%s | restored=%s | gamma_snapshot=%s",
                label,
                iv_inputs if isinstance(iv_inputs, dict) else {},
                iv_by_strike if isinstance(iv_by_strike, dict) else {},
                restored_iv_count,
                bool(isinstance(gamma_snapshot, dict)),
            )
            st.rerun()

    if save_button:
        raw_url = str(st.session_state.get("live_url_text", "")).strip()
        if not raw_url:
            st.warning("Enter or load a market URL before saving.")
        else:
            event_data = st.session_state.get("live_event_data")
            label = _derive_saved_market_label(raw_url, event_data if isinstance(event_data, dict) else None)
            iv_inputs = _collect_saved_market_iv_inputs(event_data if isinstance(event_data, dict) else None)
            iv_by_strike = _collect_live_iv_by_strike()
            gamma_snapshot = _build_saved_gamma_snapshot(event_data if isinstance(event_data, dict) else None)
            now_text = datetime.now().isoformat(timespec="seconds")
            market_payload = {
                "id": str(uuid.uuid4()),
                "label": label,
                "url": raw_url,
                "iv_inputs": iv_inputs,
                "iv_by_strike": iv_by_strike,
                "gamma_snapshot": gamma_snapshot if isinstance(gamma_snapshot, dict) else None,
                "asset_ticker": str(st.session_state.get("live_spot_symbol", "")).strip().upper(),
                "max_distance_pct": int(_to_float_default(st.session_state.get("live_range_slider_pct"), default=15.0)),
                "last_used": now_text,
                "created": now_text,
            }
            save_market(market_payload)
            logger.debug(
                "MARKET SAVED | '%s' | url=%s | iv_count=%s | strike_iv_count=%s",
                label,
                raw_url,
                len(iv_inputs),
                len(iv_by_strike),
            )
            st.success(f"Market saved | IVs saved: {max(len(iv_inputs), len(iv_by_strike))}")
            st.session_state["saved_market_select_next"] = str(market_payload["id"])
            st.session_state["live_last_selected_saved_market"] = str(market_payload["id"])
            st.rerun()

    if delete_button:
        if selected_saved_market_id == "-- New Market --":
            st.warning("Select a saved market to delete.")
        elif selected_saved_market_id in saved_market_by_id:
            delete_market(selected_saved_market_id)
            st.success("Deleted")
            st.session_state["saved_market_select_next"] = "-- New Market --"
            st.session_state["live_last_selected_saved_market"] = "-- New Market --"
            st.rerun()

    st.subheader("Paste Polymarket URL")
    st.text_input(
        "Market URL",
        key="live_url_text",
        placeholder="https://polymarket.com/event/...",
    )
    auto_refresh = st.checkbox(
        "Auto-refresh prices",
        value=bool(st.session_state.get("auto_refresh_price", True)),
        key="auto_refresh_price",
    )
    if auto_refresh:
        st.caption("Auto-refresh enabled: spot updates every 10s and orderbook updates stream via websocket.")
    else:
        st.caption("Auto-refresh disabled: use Refresh Prices to manually update spot/orderbook data.")

    load_col, refresh_col, clear_col = st.columns([1, 1, 1])
    load_clicked = load_col.button("Load Market", type="primary") or bool(st.session_state.pop("live_trigger_load", False))
    refresh_clicked = refresh_col.button("Refresh Prices")
    clear_clicked = clear_col.button("Clear", key="live_clear_market")

    if clear_clicked:
        _stop_live_ws_client()
        st.session_state["live_event_data"] = None
        st.session_state["live_error_message"] = ""
        st.session_state["live_api_status"] = "offline"
        st.session_state["live_orderbook_cache"] = {}
        st.session_state["live_iv_by_strike"] = {}
        st.session_state["live_pending_iv_inputs"] = {}
        st.session_state["live_pending_iv_by_strike"] = {}
        st.session_state["live_preloaded_gamma_snapshot"] = None
        st.session_state["live_use_preloaded_gamma_snapshot"] = False
        st.session_state["live_reset_sidebar_strikes_and_ivs"] = True
        st.session_state["live_strike_probability_rows"] = []
        st.session_state["live_model_prob_by_strike"] = {}
        st.session_state["live_model_prob_signature"] = ""
        st.session_state["live_last_batch_rows"] = []
        st.session_state["live_compact_rows_html"] = ""
        st.session_state["live_force_recompute"] = False
        st.session_state["live_last_ws_prices"] = {}
        st.session_state["live_filter_signature"] = ""
        st.session_state["live_preload_snapshot"] = {}
        st.rerun()

    if load_clicked:
        raw_url = str(st.session_state.get("live_url_text", "")).strip()
        live_debug_event("live_load_clicked", url=raw_url)
        if not raw_url:
            st.error("Could not parse URL. Please paste a valid Polymarket event or market URL.")
            st.caption("Examples: https://polymarket.com/event/some-slug or https://polymarket.com/markets/0x...")
        else:
            try:
                with st.spinner("Loading event and markets..."):
                    use_preloaded_snapshot = bool(st.session_state.pop("live_use_preloaded_gamma_snapshot", False))
                    preloaded_snapshot = st.session_state.pop("live_preloaded_gamma_snapshot", None)
                    if use_preloaded_snapshot and isinstance(preloaded_snapshot, dict):
                        snapshot_url = str(preloaded_snapshot.get("raw_url", "")).strip()
                        if snapshot_url and snapshot_url != raw_url:
                            event_data = _load_live_event_from_url(raw_url)
                        else:
                            event_data = _load_live_event_from_snapshot(preloaded_snapshot, raw_url)
                    else:
                        event_data = _load_live_event_from_url(raw_url)
                    _stop_live_ws_client()
                    ws_error = _start_live_ws_client(_collect_live_token_ids(event_data), force=True)
                    orderbook_cache, poll_errors = _poll_live_orderbooks(event_data, max_retries=2)
            except ValueError:
                st.error("Could not parse URL. Please paste a valid Polymarket event or market URL.")
                st.caption("Examples: https://polymarket.com/event/some-slug or https://polymarket.com/markets/0x...")
            except RuntimeError as exc:
                live_debug_event("live_load_runtime_error", error=str(exc))
                logger.error("FETCH FAILED | %s | %s", raw_url, str(exc))
                st.session_state["live_api_status"] = "offline"
                st.session_state["live_error_message"] = str(exc)
                cached = st.session_state.get("live_cached_event_data")
                if isinstance(cached, dict):
                    st.session_state["live_event_data"] = dict(cached)
                    st.warning("Polymarket API unreachable. Showing cached data snapshot.")
                else:
                    st.error(str(exc))
            else:
                event_data["orderbook_cache"] = orderbook_cache
                st.session_state["live_event_data"] = event_data
                st.session_state["live_cached_event_data"] = dict(event_data)
                st.session_state["live_last_fetch_iso"] = now_iso()
                st.session_state["live_orderbook_cache"] = dict(orderbook_cache)
                st.session_state["live_manual_overrides"] = {}
                st.session_state["live_reset_sidebar_ivs"] = True
                st.session_state["live_strike_probability_rows"] = []
                st.session_state["live_model_prob_by_strike"] = {}
                st.session_state["live_model_prob_signature"] = ""
                st.session_state["live_api_status"] = "connected" if not ws_error else "offline"
                st.session_state["live_error_message"] = ""
                st.session_state["live_refresh_nonce"] = int(st.session_state.get("live_refresh_nonce", 0)) + 1
                st.session_state["live_force_recompute"] = True
                _apply_pending_saved_ivs_to_live_map(event_data)
                try:
                    event_title = str(event_data.get("event_title") or "Polymarket Event")
                    first_question = _first_live_market_question(event_data)
                    detect_source = event_title if event_title.strip().lower() != "polymarket event" else first_question
                    detected_class = detect_asset_class(detect_source or first_question)
                    preload_symbol = _resolve_live_spot_symbol(
                        event_title,
                        event_data.get("markets") if isinstance(event_data.get("markets"), list) else [],
                        detected_class,
                    )
                    preload_t_years: Optional[float] = None
                    expiry_dt = _infer_live_event_expiry(event_data)
                    if expiry_dt is not None:
                        expiry_local = expiry_dt.astimezone()
                        expiry_time_local = expiry_local.time().replace(second=0, microsecond=0, tzinfo=None)
                        preload_t_years, _, _, _ = compute_time_horizon(
                            start_date=date.today(),
                            expiry_date=expiry_local.date(),
                            horizon_basis="Calendar Days",
                            expiry_time_value=expiry_time_local,
                        )
                    if preload_symbol:
                        preloaded = preload_market_data(preload_symbol, preload_t_years)
                        st.session_state["live_preload_snapshot"] = preloaded
                        preloaded_spot = _optional_float_safe(preloaded.get("spot"))
                        if preloaded_spot is not None:
                            st.session_state["live_spot_symbol"] = str(preload_symbol)
                            st.session_state["live_spot_price"] = float(preloaded_spot)
                            st.session_state["live_spot_price_changed"] = True
                            st.session_state["live_last_price_update_label"] = datetime.now().strftime("%H:%M:%S")
                except Exception:
                    st.session_state["live_preload_snapshot"] = {}
                ws_initial_refresh_seconds = max(
                    0.10,
                    _to_float_default(os.getenv("LIVE_WS_REFRESH_SECONDS"), 1.0),
                )
                st.session_state["live_next_refresh_epoch"] = time_module.time() + (20.0 if ws_error else ws_initial_refresh_seconds)
                if ws_error:
                    st.warning(f"Websocket unavailable. Falling back to REST polling. {ws_error}")
                    live_debug_event("live_ws_fallback_enabled", reason=str(ws_error))
                for warning_text in poll_errors[:2]:
                    st.warning(warning_text)
                    live_debug_event("live_poll_warning", warning=warning_text)
                st.rerun()

    event_data = st.session_state.get("live_event_data")
    if not isinstance(event_data, dict):
        st.info("Load a Polymarket event or market URL to begin.")
        return

    if st.session_state.get("live_error_message"):
        st.error(str(st.session_state["live_error_message"]))
        if st.button("Retry API", key="live_retry_api"):
            st.session_state["live_error_message"] = ""
            st.rerun()

    if refresh_clicked:
        live_debug_event("live_manual_refresh_clicked")
        orderbook_cache, poll_errors = _poll_live_orderbooks(event_data)
        st.session_state["live_orderbook_cache"] = orderbook_cache
        st.session_state["live_force_recompute"] = True
        for warning_text in poll_errors[:2]:
            st.warning(warning_text)
        st.session_state["live_next_refresh_epoch"] = time_module.time() + _live_ws_refresh_seconds()
        st.rerun()

    if _render_live_market_static_context(event_data):
        _render_live_market_prices_fragment()


# -----------------------------------------------------------------------------
# 8. MARKET SCANNER PAGE
# -----------------------------------------------------------------------------
def render_market_scanner_page() -> None:
    st.title("Market Scanner")

    if not POLYMARKET_AVAILABLE:
        st.error(f"Polymarket scanner is unavailable: {POLYMARKET_ERROR}")
        if st.button("Retry API"):
            st.session_state["scanner_refresh_nonce"] += 1
            st.rerun()
        return

    st.subheader("Paste Polymarket Event Link")
    st.caption("Paste an event URL like https://polymarket.com/event/... to load all contracts under that event.")
    st.text_input("Polymarket event link", key="scanner_event_url_text")

    action_col1, action_col2 = st.columns([1, 1])
    if action_col1.button("Load Event Contracts", type="primary"):
        if not str(st.session_state.get("scanner_event_url_text", "")).strip():
            st.warning("Paste a Polymarket event link first.")
        else:
            st.session_state["scanner_refresh_nonce"] += 1
            st.session_state["scanner_last_refresh_iso"] = now_iso()
            st.rerun()

    if action_col2.button("Clear", key="scanner_clear_event_link"):
        st.session_state["scanner_event_url_text"] = ""
        st.session_state["scanner_selected_market_id"] = None
        st.rerun()

    event_url_value = str(st.session_state.get("scanner_event_url_text", "")).strip()
    if not event_url_value:
        st.info("Paste an event link to load contracts and rates.")
        return

    with st.spinner("Loading event contracts and rates..."):
        fetch_started = time_module.perf_counter()
        markets, api_error = fetch_polymarket_markets_cached(
            refresh_nonce=int(st.session_state.get("scanner_refresh_nonce", 0)),
            limit=100,
            offset=0,
            active=True,
            closed=False,
            search_query="",
            event_url=event_url_value,
        )
    debug_event(
        "scanner_event_fetch_timing",
        event_url=event_url_value,
        elapsed_ms=round((time_module.perf_counter() - fetch_started) * 1000.0, 2),
        market_count=len(markets or []),
    )

    error_code = api_error.get("status_code") if isinstance(api_error, dict) else None
    error_message = str(api_error.get("message", "")) if isinstance(api_error, dict) else ""
    clob_ok = bool(api_error.get("clob_ok", True)) if isinstance(api_error, dict) else True
    cached_url = str(st.session_state.get("scanner_cached_event_url", "")).strip()
    cached_markets: List[Dict[str, Any]] = (
        list(st.session_state.get("scanner_cached_markets", []))
        if cached_url and cached_url == event_url_value
        else []
    )

    if markets and clob_ok:
        st.session_state["scanner_cached_markets"] = list(markets)
        st.session_state["scanner_cached_event_url"] = event_url_value
        st.session_state["scanner_api_status"] = "connected"
        st.session_state["scanner_last_refresh_iso"] = now_iso()
        debug_event("scanner_live_data", source="live", count=len(markets))
    elif markets and not clob_ok:
        st.session_state["scanner_cached_markets"] = list(markets)
        st.session_state["scanner_cached_event_url"] = event_url_value
        st.session_state["scanner_api_status"] = "offline"
        st.warning("CLOB health check failed. Showing latest available market snapshot.")
        debug_event("scanner_clob_health_failed", count=len(markets), error_code=error_code, error_message=error_message)
    elif cached_markets and (error_code is not None or error_message):
        markets = cached_markets
        st.session_state["scanner_api_status"] = "offline"
        if int(error_code or 0) == 429:
            st.warning("Polymarket API rate-limited (429). Showing cached data.")
        else:
            st.warning("Polymarket API unreachable. Showing cached data.")
        debug_event(
            "scanner_cached_on_error",
            count=len(cached_markets),
            error_code=error_code,
            error_message=error_message,
        )
    elif cached_markets:
        markets = cached_markets
        st.session_state["scanner_api_status"] = "offline"
        st.info("Using cached market snapshot.")
        debug_event("scanner_cached_snapshot", count=len(cached_markets))
    elif error_code is not None or error_message:
        st.session_state["scanner_api_status"] = "offline"
        if event_url_value and "Could not resolve an event slug/id" in error_message:
            st.warning("Could not resolve the pasted Polymarket link to an event. Check the URL and try again.")
        else:
            st.error(f"Polymarket API is unreachable. {error_message or 'Please try again.'}")
        debug_event("scanner_unreachable", error_code=error_code, error_message=error_message)
        if st.button("Retry API", key="scanner_retry_api"):
            st.session_state["scanner_refresh_nonce"] += 1
            st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0
            st.rerun()
        return
    else:
        st.session_state["scanner_api_status"] = "connected"

    filtered_markets = list(markets)
    filtered_markets.sort(key=lambda item: _to_float_default(item.get("volume"), default=0.0), reverse=True)

    table_rows: List[Dict[str, Any]] = []
    market_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, market in enumerate(filtered_markets):
        market_id = str(
            market.get("condition_id")
            or market.get("conditionId")
            or market.get("conditionID")
            or market.get("id")
            or market.get("market")
            or f"market-{idx}"
        )
        parsed_prices = parse_market_prices(market)
        end_dt = _parse_market_datetime(
            market.get("endDate")
            or market.get("end_date_iso")
            or market.get("endDateIso")
            or market.get("end_date")
        )
        days_left = _days_left(end_dt)

        row = {
            "Market ID": market_id,
            "Question": str(market.get("question", "")),
            "Yes Price": float(parsed_prices.get("yes_percentage", 0.0)),
            "No Price": float(parsed_prices.get("no_percentage", 0.0)),
            "Volume": _to_float_default(market.get("volume"), default=0.0),
            "Liquidity": _to_float_default(market.get("liquidity"), default=0.0),
            "Expiry": end_dt.isoformat() if end_dt is not None else "",
            "Days Left": float(days_left) if days_left is not None else 0.0,
        }
        table_rows.append(row)
        market_by_id[market_id] = market

    st.caption(f"Showing {len(table_rows)} contracts from this event")
    last_refresh = st.session_state.get("scanner_last_refresh_iso")
    if last_refresh:
        st.caption(f"Last refresh: {last_refresh}")

    if not table_rows:
        st.info("No contracts found for this event link.")
        return

    table_df = pd.DataFrame(table_rows)
    display_columns = ["Question", "Yes Price", "No Price", "Volume", "Liquidity", "Expiry", "Days Left"]
    display_df = table_df[display_columns].copy()

    styled = display_df.style.format(
        {
            "Yes Price": "{:.2f}%",
            "No Price": "{:.2f}%",
            "Volume": "${:,.0f}",
            "Liquidity": "${:,.0f}",
            "Days Left": "{:.2f}",
        }
    )
    styled = styled.applymap(lambda v: f"background-color: {_price_color(float(v) / 100.0)}", subset=["Yes Price", "No Price"])

    st.subheader("Contracts")
    table_state = st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        key="scanner_market_table",
        on_select="rerun",
        selection_mode="single-row",
    )

    selected_rows: List[int] = []
    try:
        selected_rows = list(table_state.selection.get("rows", []))
    except Exception:
        selected_rows = []
    if selected_rows:
        row_index = int(selected_rows[0])
        selected_market_id = str(table_df.iloc[row_index]["Market ID"])
        st.session_state["scanner_selected_market_id"] = selected_market_id

    selected_market = None
    selected_market_id = st.session_state.get("scanner_selected_market_id")
    if selected_market_id:
        selected_market = market_by_id.get(str(selected_market_id))

    if not selected_market:
        return

    market_question = str(selected_market.get("question", ""))
    market_description = str(selected_market.get("description", ""))
    market_prices = parse_market_prices(selected_market)
    market_yes = float(market_prices.get("yes_price", 0.0))
    market_no = float(market_prices.get("no_price", 1.0 - market_yes))
    market_volume = _to_float_default(selected_market.get("volume"), default=0.0)
    market_liquidity = _to_float_default(selected_market.get("liquidity"), default=0.0)
    market_end_dt = _parse_market_datetime(
        selected_market.get("endDate")
        or selected_market.get("end_date_iso")
        or selected_market.get("endDateIso")
        or selected_market.get("end_date")
    )

    st.subheader("Market Detail")
    st.write(market_question)
    if market_description:
        st.caption(market_description)

    md1, md2, md3, md4 = st.columns(4)
    md1.metric("Yes Price", f"{market_yes * 100.0:.2f}%")
    md2.metric("No Price", f"{market_no * 100.0:.2f}%")
    md3.metric("Volume", f"${market_volume:,.0f}")
    md4.metric("Liquidity", f"${market_liquidity:,.0f}")
    st.caption(
        f"Expiry: {market_end_dt.isoformat() if market_end_dt else 'Unknown'} | Time remaining: {_human_time_remaining(market_end_dt)}"
    )

    token_id = _extract_market_token_id(selected_market)
    if token_id:
        orderbook = get_orderbook(token_id)
        if orderbook:
            bids = orderbook.get("bids") if isinstance(orderbook.get("bids"), list) else []
            asks = orderbook.get("asks") if isinstance(orderbook.get("asks"), list) else []
            best_bid = max((_to_float_default(item.get("price"), 0.0) for item in bids), default=None)
            best_ask = min((_to_float_default(item.get("price"), 1.0) for item in asks), default=None)
            if best_bid is not None and best_ask is not None:
                ob1, ob2, ob3 = st.columns(3)
                ob1.metric("Best Bid", f"{best_bid * 100.0:.2f}%")
                ob2.metric("Best Ask", f"{best_ask * 100.0:.2f}%")
                ob3.metric("Orderbook Spread", f"{(best_ask - best_bid) * 100.0:.2f}%")
            else:
                st.info("Orderbook available, but no bid/ask levels were returned.")
        else:
            st.info("Orderbook is unavailable for this market.")
    else:
        st.info("Token id unavailable for this market; orderbook cannot be fetched.")
    with st.expander("Raw Contract Data"):
        st.json(selected_market)


# -----------------------------------------------------------------------------
# 9. PAGE ROUTING
# -----------------------------------------------------------------------------
pending_redirect = st.session_state.get("pending_page_redirect")
if pending_redirect in {"Calculator", "Kelly", "Trade Log", "Live Market", "Market Scanner"}:
    st.session_state["selected_page"] = str(pending_redirect)
    st.session_state["nav_selected_page"] = str(pending_redirect)
st.session_state["pending_page_redirect"] = None

nav_options = ["Calculator", "Kelly", "Trade Log", "Live Market", "Market Scanner"]
current_nav_page = str(st.session_state.get("nav_selected_page", st.session_state.get("selected_page", "Live Market")))
if current_nav_page not in nav_options:
    current_nav_page = "Calculator"

with st.sidebar:
    st.markdown("### Navigation")
    nav_page = st.radio(
        "Go to",
        nav_options,
        index=nav_options.index(current_nav_page),
        key="nav_selected_page",
    )
    if str(nav_page) == "Live Market":
        _render_live_market_sidebar_iv_inputs()

st.session_state["selected_page"] = str(nav_page)
selected_page = str(nav_page)
if selected_page != "Live Market":
    _stop_live_ws_client()
if selected_page == "Calculator":
    render_calculator_page()
elif selected_page == "Kelly":
    render_kelly_page()
elif selected_page == "Trade Log":
    render_trade_log_page()
elif selected_page == "Market Scanner":
    render_market_scanner_page()
else:
    render_live_market_page()
