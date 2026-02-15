from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

try:
    import requests
except Exception:  # pragma: no cover - import-path specific
    requests = None

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"
REQUEST_TIMEOUT_SECONDS = 10
ASSET_RANGES: Dict[str, Dict[str, Any]] = {
    "crypto": {
        "range_pct": 30,
        "assets": ["bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto"],
        "label": "Crypto (±30%)",
        "reason": "High volatility. Weekly moves of 10-20% are normal.",
    },
    "stock_individual": {
        "range_pct": 15,
        "assets": ["aapl", "tsla", "nvda", "msft", "meta", "amzn", "googl", "nflx", "amd"],
        "label": "Individual Stock (±15%)",
        "reason": "Moderate volatility. Earnings can cause 10%+ moves.",
    },
    "stock_index": {
        "range_pct": 10,
        "assets": ["spy", "qqq", "iwm", "dia", "s&p", "nasdaq", "dow", "index"],
        "label": "Stock Index (±10%)",
        "reason": "Lower volatility. Diversified basket dampens moves.",
    },
    "gold": {
        "range_pct": 10,
        "assets": ["gold", "xau", "gld", "xauusd"],
        "label": "Gold (±10%)",
        "reason": "Relatively stable. Big moves are 3-5% weekly.",
    },
    "oil": {
        "range_pct": 20,
        "assets": ["oil", "crude", "wti", "brent", "uso", "cl"],
        "label": "Oil (±20%)",
        "reason": "Volatile commodity. Geopolitics cause big swings.",
    },
    "forex": {
        "range_pct": 5,
        "assets": ["eur", "gbp", "jpy", "usd", "forex", "dollar", "eurusd", "gbpusd"],
        "label": "Forex (±5%)",
        "reason": "Low volatility. 1-2% weekly moves are significant.",
    },
}


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _parse_json_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return parsed
    return []


def _request_json(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    if requests is None:
        raise RuntimeError("requests package is unavailable.")

    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.Timeout as exc:
        raise RuntimeError(f"Request timed out while calling {url}.") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Request failed while calling {url}: {exc}") from exc

    if response.status_code == 429:
        raise RuntimeError("Rate limited by Polymarket API (429). Please retry shortly.")
    if response.status_code >= 400:
        raise RuntimeError(f"Polymarket API returned HTTP {response.status_code} for {url}.")

    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError(f"Polymarket API returned invalid JSON for {url}.") from exc


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _as_dict(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            return dumped
    if hasattr(value, "dict"):
        try:
            dumped = value.dict()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            return dumped
    if hasattr(value, "__dict__"):
        dumped = getattr(value, "__dict__", None)
        if isinstance(dumped, dict):
            return dumped
    return None


def _normalize_market_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in (_as_dict(v) for v in payload) if isinstance(item, dict)]
    as_dict = _as_dict(payload)
    if as_dict is None:
        return []
    for key in ("data", "markets", "results"):
        values = as_dict.get(key)
        if isinstance(values, list):
            return [item for item in (_as_dict(v) for v in values) if isinstance(item, dict)]
    return []


def _normalize_event_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in (_as_dict(v) for v in payload) if isinstance(item, dict)]
    as_dict = _as_dict(payload)
    if as_dict is None:
        return []
    for key in ("data", "events", "results"):
        values = as_dict.get(key)
        if isinstance(values, list):
            return [item for item in (_as_dict(v) for v in values) if isinstance(item, dict)]
    if as_dict.get("id") or as_dict.get("slug"):
        return [as_dict]
    return []


def _extract_event_slug_from_market(market: Dict[str, Any]) -> str:
    for key in ("eventSlug", "event_slug"):
        slug = _normalize_text(market.get(key)).lower()
        if slug:
            return slug

    event_obj = _as_dict(market.get("event"))
    if isinstance(event_obj, dict):
        slug = _normalize_text(event_obj.get("slug") or event_obj.get("eventSlug") or event_obj.get("event_slug")).lower()
        if slug:
            return slug

    for item in _as_list(market.get("events")):
        event_item = _as_dict(item)
        if not isinstance(event_item, dict):
            continue
        slug = _normalize_text(event_item.get("slug") or event_item.get("eventSlug") or event_item.get("event_slug")).lower()
        if slug:
            return slug
    return ""


def _extract_condition_id(market: Dict[str, Any]) -> str:
    for key in ("condition_id", "conditionId", "conditionID", "id", "market"):
        value = _normalize_text(market.get(key))
        if value:
            return value
    return ""


def _extract_tokens(market: Dict[str, Any], outcomes: List[str]) -> List[Dict[str, str]]:
    tokens: List[Dict[str, str]] = []

    raw_tokens = _as_list(market.get("tokens"))
    for idx, token in enumerate(raw_tokens):
        token_obj = _as_dict(token)
        if not isinstance(token_obj, dict):
            continue
        token_id = _normalize_text(
            token_obj.get("token_id")
            or token_obj.get("tokenId")
            or token_obj.get("asset_id")
            or token_obj.get("id")
        )
        if not token_id:
            continue
        outcome = _normalize_text(token_obj.get("outcome"))
        if not outcome and idx < len(outcomes):
            outcome = _normalize_text(outcomes[idx])
        tokens.append({"token_id": token_id, "outcome": outcome or f"Outcome {idx + 1}"})

    if tokens:
        return tokens

    clob_token_ids = market.get("clobTokenIds") or market.get("clob_token_ids")
    token_ids: List[str] = []
    if isinstance(clob_token_ids, list):
        token_ids = [_normalize_text(v) for v in clob_token_ids if _normalize_text(v)]
    elif isinstance(clob_token_ids, str):
        parsed_ids = _parse_json_list(clob_token_ids)
        if parsed_ids:
            token_ids = [_normalize_text(v) for v in parsed_ids if _normalize_text(v)]
        else:
            token_text = _normalize_text(clob_token_ids)
            if token_text:
                token_ids = [token_text]

    for idx, token_id in enumerate(token_ids):
        outcome = _normalize_text(outcomes[idx]) if idx < len(outcomes) else f"Outcome {idx + 1}"
        tokens.append({"token_id": token_id, "outcome": outcome})

    return tokens


def _extract_yes_no_prices(market: Dict[str, Any], outcomes: List[str], prices: List[Any], tokens: List[Dict[str, str]]) -> Tuple[float, float]:
    yes_price: Optional[float] = None
    no_price: Optional[float] = None

    max_len = max(len(outcomes), len(prices))
    for idx in range(max_len):
        outcome = _normalize_text(outcomes[idx]).lower() if idx < len(outcomes) else ""
        price = _to_float(prices[idx], default=-1.0) if idx < len(prices) else -1.0
        if price < 0:
            continue
        if outcome in {"yes", "y", "true"}:
            yes_price = price
        elif outcome in {"no", "n", "false"}:
            no_price = price

    if yes_price is None or no_price is None:
        for token in tokens:
            outcome = _normalize_text(token.get("outcome")).lower()
            price = _to_float(token.get("price"), default=-1.0)
            if price < 0:
                continue
            if outcome in {"yes", "y", "true"} and yes_price is None:
                yes_price = price
            if outcome in {"no", "n", "false"} and no_price is None:
                no_price = price

    if yes_price is None and prices:
        yes_candidate = _to_float(prices[0], default=-1.0)
        if yes_candidate >= 0:
            yes_price = yes_candidate
    if no_price is None and len(prices) > 1:
        no_candidate = _to_float(prices[1], default=-1.0)
        if no_candidate >= 0:
            no_price = no_candidate

    if yes_price is None and no_price is not None:
        yes_price = 1.0 - no_price
    if no_price is None and yes_price is not None:
        no_price = 1.0 - yes_price

    yes_value = max(0.0, min(1.0, _to_float(yes_price, default=0.0)))
    no_value = max(0.0, min(1.0, _to_float(no_price, default=max(0.0, 1.0 - yes_value))))
    return yes_value, no_value


def parse_polymarket_url(url: str) -> Dict[str, Optional[str]]:
    raw_url = _normalize_text(url)
    if not raw_url:
        raise ValueError("URL is empty.")

    candidate = raw_url if "://" in raw_url else f"https://{raw_url}"
    parsed = urlparse(candidate)
    host = _normalize_text(parsed.netloc).lower()
    if host not in {"polymarket.com", "www.polymarket.com"}:
        raise ValueError("URL is not a polymarket.com link.")

    path = unquote(_normalize_text(parsed.path))
    segments = [segment.strip() for segment in path.split("/") if segment.strip()]
    query = parse_qs(parsed.query)

    event_slug: Optional[str] = None
    market_slug: Optional[str] = None
    market_id: Optional[str] = None

    if len(segments) >= 2 and segments[0].lower() in {"event", "events"}:
        event_slug = _normalize_text(segments[1]).lower() or None
        if len(segments) >= 3:
            market_slug = _normalize_text(segments[2]).lower() or None
    elif len(segments) >= 2 and segments[0].lower() in {"market", "markets"}:
        token = _normalize_text(segments[1])
        if token:
            if token.startswith("0x"):
                market_id = token
            else:
                market_slug = token.lower()
    else:
        event_slug_query = _normalize_text((query.get("eventSlug") or query.get("event_slug") or [""])[0]).lower()
        market_slug_query = _normalize_text((query.get("marketSlug") or query.get("market_slug") or [""])[0]).lower()
        if event_slug_query:
            event_slug = event_slug_query
        if market_slug_query:
            market_slug = market_slug_query

    if not event_slug and not market_slug and not market_id:
        raise ValueError(
            "Could not parse URL. Expected /event/<slug>, /event/<slug>/<market>, or /markets/<id>."
        )

    return {
        "event_slug": event_slug,
        "market_slug": market_slug,
        "market_id": market_id,
        "raw_url": raw_url,
    }


def _fetch_event_by_slug(event_slug: str) -> Optional[Dict[str, Any]]:
    payload = _request_json(f"{GAMMA_BASE_URL}/events", params={"slug": event_slug})
    events = _normalize_event_list(payload)
    if not events:
        return None

    normalized_slug = _normalize_text(event_slug).lower()
    for event in events:
        event_candidate = _normalize_text(event.get("slug")).lower()
        if not normalized_slug or event_candidate == normalized_slug:
            return event
    return events[0]


def _resolve_event_slug_from_market_slug(market_slug_or_id: str) -> str:
    normalized = _normalize_text(market_slug_or_id)
    if not normalized:
        return ""

    variants: List[Dict[str, Any]] = [
        {"slug": normalized},
        {"market_slug": normalized},
        {"id": normalized},
        {"condition_id": normalized},
    ]

    for params in variants:
        payload = _request_json(f"{GAMMA_BASE_URL}/markets", params=params)
        markets = _normalize_market_list(payload)
        if not markets:
            continue
        for market in markets:
            event_slug = _extract_event_slug_from_market(market)
            if event_slug:
                return event_slug
    return ""


def fetch_event_markets(slug: str) -> Dict[str, Any]:
    normalized_slug = _normalize_text(slug)
    if not normalized_slug:
        raise RuntimeError("Event slug is empty.")

    event = _fetch_event_by_slug(normalized_slug.lower())
    if event is None:
        derived_event_slug = _resolve_event_slug_from_market_slug(normalized_slug)
        if not derived_event_slug:
            raise RuntimeError(
                "No event found for this slug. Paste a valid Polymarket event URL or market URL."
            )
        event = _fetch_event_by_slug(derived_event_slug)

    if not isinstance(event, dict):
        raise RuntimeError("Invalid event payload returned by Polymarket API.")

    event_title = _normalize_text(event.get("title") or event.get("name") or event.get("description"))
    event_slug = _normalize_text(event.get("slug")).lower()

    raw_markets = _as_list(event.get("markets"))
    if not raw_markets:
        raw_markets = _as_list(event.get("market") or event.get("contracts"))

    markets: List[Dict[str, Any]] = []
    for raw_market in raw_markets:
        market = _as_dict(raw_market)
        if not isinstance(market, dict):
            continue

        outcomes = _parse_json_list(market.get("outcomes"))
        outcome_prices = _parse_json_list(market.get("outcomePrices") or market.get("outcome_prices"))
        tokens = _extract_tokens(market, [str(v) for v in outcomes])
        yes_price, no_price = _extract_yes_no_prices(market, [str(v) for v in outcomes], outcome_prices, tokens)

        markets.append(
            {
                "question": _normalize_text(market.get("question") or market.get("title") or market.get("name")),
                "condition_id": _extract_condition_id(market),
                "tokens": [
                    {
                        "token_id": _normalize_text(token.get("token_id")),
                        "outcome": _normalize_text(token.get("outcome")),
                    }
                    for token in tokens
                    if _normalize_text(token.get("token_id"))
                ],
                "yes_price": yes_price,
                "no_price": no_price,
                "end_date": _normalize_text(
                    market.get("endDate")
                    or market.get("end_date")
                    or market.get("end_date_iso")
                    or market.get("endDateIso")
                ),
                "volume": _to_float(market.get("volume"), default=0.0),
                "liquidity": _to_float(market.get("liquidity"), default=0.0),
                "active": bool(market.get("active", True)),
            }
        )

    return {
        "event_title": event_title or "Polymarket Event",
        "event_slug": event_slug or normalized_slug.lower(),
        "markets": markets,
    }


def _parse_price_token(token_text: str) -> Optional[float]:
    text = _normalize_text(token_text).lower().replace("$", "").replace(",", "").replace(" ", "")
    if not text:
        return None

    multiplier = 1.0
    if text.endswith("k"):
        multiplier = 1_000.0
        text = text[:-1]
    elif text.endswith("m"):
        multiplier = 1_000_000.0
        text = text[:-1]

    try:
        return float(text) * multiplier
    except ValueError:
        return None


def _find_asset(question: str) -> Optional[str]:
    patterns = [
        (r"\bbitcoin\b|\bbtc\b|\bxbt\b", "BTC"),
        (r"\bethereum\b|\beth\b", "ETH"),
        (r"\bsolana\b|\bsol\b", "SOL"),
        (r"\bgold\b", "Gold"),
        (r"\bsilver\b", "Silver"),
        (r"\bspy\b|\bs&p\s*500\b|\bsp500\b|\bspx\b", "SPY"),
        (r"\bnvda\b|\bnvidia\b", "NVDA"),
        (r"\betsla\b|\btesla\b", "TSLA"),
    ]
    lowered = question.lower()
    for pattern, asset in patterns:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            return asset
    return None


def _contains_keyword(text: str, keyword: str) -> bool:
    lowered = text.lower()
    target = keyword.lower().strip()
    if not target:
        return False
    if re.fullmatch(r"[a-z0-9]+", target):
        escaped = re.escape(target)
        return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", lowered) is not None
    return target in lowered


def detect_asset_class(question: str) -> Dict[str, Any]:
    text = _normalize_text(question)
    lowered = text.lower()
    for asset_class, metadata in ASSET_RANGES.items():
        keywords = metadata.get("assets")
        if not isinstance(keywords, list):
            continue
        for keyword in keywords:
            keyword_text = _normalize_text(keyword)
            if not keyword_text:
                continue
            if _contains_keyword(lowered, keyword_text):
                return {
                    "asset_class": asset_class,
                    "range_pct": int(metadata.get("range_pct", 20)),
                    "label": _normalize_text(metadata.get("label")) or "Unknown Asset (±20%)",
                    "reason": _normalize_text(metadata.get("reason"))
                    or "Could not detect asset type. Using default range.",
                    "detected_from": keyword_text,
                }

    return {
        "asset_class": "unknown",
        "range_pct": 20,
        "label": "Unknown Asset (±20%)",
        "reason": "Could not detect asset type. Using default range.",
        "detected_from": None,
    }


def extract_target_price(question: str) -> Dict[str, Any]:
    raw_question = _normalize_text(question)
    asset = _find_asset(raw_question)

    result: Dict[str, Any] = {
        "asset": asset,
        "target_price": None,
        "target_upper": None,
        "direction": None,
        "raw_question": raw_question,
        "parse_success": False,
    }

    if not raw_question:
        return result

    range_match = re.search(
        r"(?:between|from)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)\s*(?:and|to|-)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)",
        raw_question,
        flags=re.IGNORECASE,
    )
    if range_match:
        lower = _parse_price_token(range_match.group(1))
        upper = _parse_price_token(range_match.group(2))
        if lower is not None and upper is not None:
            lo, hi = sorted([lower, upper])
            result["target_price"] = lo
            result["target_upper"] = hi
            result["direction"] = "range"
            result["parse_success"] = True
            return result

    direction_patterns = [
        (
            "above",
            r"(?:at\s+or\s+above|above|over|higher\s+than)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)",
        ),
        (
            "below",
            r"(?:at\s+or\s+below|below|under|lower\s+than)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)",
        ),
        (
            "touch",
            r"(?:hit|reach|touch)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)",
        ),
    ]

    for direction, pattern in direction_patterns:
        match = re.search(pattern, raw_question, flags=re.IGNORECASE)
        if not match:
            continue
        target = _parse_price_token(match.group(1))
        if target is None:
            continue
        result["target_price"] = target
        result["direction"] = direction
        result["parse_success"] = True
        return result

    fallback_match = re.search(
        r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?\s*[kKmM]?)",
        raw_question,
        flags=re.IGNORECASE,
    )
    if fallback_match:
        fallback_price = _parse_price_token(fallback_match.group(1))
        if fallback_price is not None:
            result["target_price"] = fallback_price

    return result


def _clamp_probability(value: Any) -> Optional[float]:
    parsed = _to_float(value, default=-1.0)
    if parsed < 0.0:
        return None
    return max(0.0, min(1.0, float(parsed)))


def _risk_reward_from_price(price: float) -> float:
    if price <= 0.0:
        return float("inf")
    if price >= 1.0:
        return 0.0
    return (1.0 - price) / price


@dataclass
class EffectiveProbability:
    mid_price: float
    yes_ask: float
    yes_bid: float
    no_ask: float
    no_bid: float
    spread_yes: float
    spread_no: float
    effective_prob_buy_yes: float
    effective_cost_yes: float
    effective_payout_yes: float
    effective_rr_yes: float
    breakeven_prob_yes: float
    effective_prob_buy_no: float
    effective_cost_no: float
    effective_payout_no: float
    effective_rr_no: float
    breakeven_prob_no: float
    model_probability: Optional[float]
    edge_if_buy_yes: Optional[float]
    edge_if_buy_no: Optional[float]
    recommended_action: Optional[str]


def calculate_effective_probability(
    yes_bid: float,
    yes_ask: float,
    no_bid: float,
    no_ask: float,
    model_probability: Optional[float] = None,
) -> EffectiveProbability:
    yes_bid_clamped = _clamp_probability(yes_bid)
    yes_ask_clamped = _clamp_probability(yes_ask)
    no_bid_clamped = _clamp_probability(no_bid)
    no_ask_clamped = _clamp_probability(no_ask)

    if yes_bid_clamped is not None and yes_ask_clamped is not None:
        mid_price = (yes_bid_clamped + yes_ask_clamped) / 2.0
    elif no_bid_clamped is not None and no_ask_clamped is not None:
        mid_price = 1.0 - ((no_bid_clamped + no_ask_clamped) / 2.0)
    elif yes_ask_clamped is not None:
        mid_price = yes_ask_clamped
    elif yes_bid_clamped is not None:
        mid_price = yes_bid_clamped
    elif no_ask_clamped is not None:
        mid_price = max(0.0, min(1.0, 1.0 - no_ask_clamped))
    else:
        mid_price = 0.5

    yes_ask_value = yes_ask_clamped if yes_ask_clamped is not None else mid_price
    yes_bid_value = yes_bid_clamped if yes_bid_clamped is not None else mid_price
    no_ask_value = no_ask_clamped if no_ask_clamped is not None else max(0.0, min(1.0, 1.0 - mid_price))
    no_bid_value = no_bid_clamped if no_bid_clamped is not None else max(0.0, min(1.0, 1.0 - mid_price))

    spread_yes = max(0.0, yes_ask_value - yes_bid_value)
    spread_no = max(0.0, no_ask_value - no_bid_value)

    effective_prob_buy_yes = yes_ask_value
    effective_cost_yes = yes_ask_value
    effective_payout_yes = 1.0
    effective_rr_yes = _risk_reward_from_price(effective_cost_yes)
    breakeven_prob_yes = effective_cost_yes

    effective_prob_buy_no = no_ask_value
    effective_cost_no = no_ask_value
    effective_payout_no = 1.0
    effective_rr_no = _risk_reward_from_price(effective_cost_no)
    breakeven_prob_no = effective_cost_no

    model_prob = _clamp_probability(model_probability) if model_probability is not None else None
    edge_if_buy_yes: Optional[float] = None
    edge_if_buy_no: Optional[float] = None
    recommended_action: Optional[str] = None
    if model_prob is not None:
        edge_if_buy_yes = model_prob - breakeven_prob_yes
        edge_if_buy_no = (1.0 - model_prob) - breakeven_prob_no
        if edge_if_buy_yes > edge_if_buy_no and edge_if_buy_yes > 0.08:
            recommended_action = "BUY YES"
        elif edge_if_buy_no > edge_if_buy_yes and edge_if_buy_no > 0.08:
            recommended_action = "BUY NO"
        else:
            recommended_action = "NO EDGE after spread"

    return EffectiveProbability(
        mid_price=float(mid_price),
        yes_ask=float(yes_ask_value),
        yes_bid=float(yes_bid_value),
        no_ask=float(no_ask_value),
        no_bid=float(no_bid_value),
        spread_yes=float(spread_yes),
        spread_no=float(spread_no),
        effective_prob_buy_yes=float(effective_prob_buy_yes),
        effective_cost_yes=float(effective_cost_yes),
        effective_payout_yes=float(effective_payout_yes),
        effective_rr_yes=float(effective_rr_yes),
        breakeven_prob_yes=float(breakeven_prob_yes),
        effective_prob_buy_no=float(effective_prob_buy_no),
        effective_cost_no=float(effective_cost_no),
        effective_payout_no=float(effective_payout_no),
        effective_rr_no=float(effective_rr_no),
        breakeven_prob_no=float(breakeven_prob_no),
        model_probability=model_prob,
        edge_if_buy_yes=edge_if_buy_yes,
        edge_if_buy_no=edge_if_buy_no,
        recommended_action=recommended_action,
    )


def calculate_spread_impact_pct(
    yes_bid: float,
    yes_ask: float,
    mid_price: Optional[float] = None,
) -> float:
    yes_bid_clamped = _clamp_probability(yes_bid)
    yes_ask_clamped = _clamp_probability(yes_ask)
    if yes_bid_clamped is None or yes_ask_clamped is None:
        return 0.0

    reference_mid = _clamp_probability(mid_price) if mid_price is not None else None
    if reference_mid is None:
        reference_mid = (yes_bid_clamped + yes_ask_clamped) / 2.0
    if reference_mid <= 0.0:
        return 0.0

    return abs(yes_ask_clamped - yes_bid_clamped) / reference_mid * 100.0


def _normalize_orderbook_levels(levels: Any) -> List[Dict[str, float]]:
    normalized: List[Dict[str, float]] = []
    if not isinstance(levels, list):
        return normalized

    for level in levels:
        if isinstance(level, dict):
            price = _to_float(level.get("price"), default=-1.0)
            size = _to_float(level.get("size"), default=0.0)
        elif isinstance(level, (list, tuple)) and len(level) >= 2:
            price = _to_float(level[0], default=-1.0)
            size = _to_float(level[1], default=0.0)
        else:
            continue

        if price < 0:
            continue
        normalized.append({"price": price, "size": max(0.0, size)})

    return normalized


def fetch_orderbook(token_id: str) -> Dict[str, Any]:
    token_text = _normalize_text(token_id)
    if not token_text:
        raise RuntimeError("token_id is empty.")

    payload = _request_json(f"{CLOB_BASE_URL}/book", params={"token_id": token_text})
    payload_dict = _as_dict(payload)
    if not isinstance(payload_dict, dict):
        raise RuntimeError("Invalid orderbook payload returned by Polymarket CLOB.")

    bids = _normalize_orderbook_levels(payload_dict.get("bids") or payload_dict.get("buys"))
    asks = _normalize_orderbook_levels(payload_dict.get("asks") or payload_dict.get("sells"))
    bids.sort(key=lambda item: item["price"], reverse=True)
    asks.sort(key=lambda item: item["price"])

    best_bid = bids[0]["price"] if bids else None
    best_ask = asks[0]["price"] if asks else None
    spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
    mid_price = ((best_bid + best_ask) / 2.0) if (best_bid is not None and best_ask is not None) else None

    return {
        "token_id": token_text,
        "bids": bids,
        "asks": asks,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": spread,
        "mid_price": mid_price,
        "bid_depth": sum(item["size"] for item in bids),
        "ask_depth": sum(item["size"] for item in asks),
        "bid_levels": len(bids),
        "ask_levels": len(asks),
        "top_bids": bids[:5],
        "top_asks": asks[:5],
        "best_bid_size": bids[0]["size"] if bids else None,
        "best_ask_size": asks[0]["size"] if asks else None,
    }
