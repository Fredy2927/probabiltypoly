from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

try:
    import requests
except Exception:  # pragma: no cover - import-path specific
    requests = None

try:
    from py_clob_client.client import ClobClient
except Exception as exc:  # pragma: no cover - optional dependency
    ClobClient = None
    _CLOB_CLIENT_IMPORT_ERROR = str(exc)
else:
    _CLOB_CLIENT_IMPORT_ERROR = ""

CLOB_HOST = "https://clob.polymarket.com"
CLOB_BASE_URL = CLOB_HOST
CLOB_CHAIN_ID = 137
GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
REQUEST_TIMEOUT_SECONDS = 10

LOGGER = logging.getLogger(__name__)
DEBUG_LOG_ENABLED = os.getenv("APP_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}

_PUBLIC_CLOB_CLIENT = None
_LOGGED_CLOB_CLIENT_MISSING = False
_LAST_API_ERROR: Dict[str, Any] = {
    "status_code": None,
    "message": "",
    "url": "",
    "source": "",
}
_TOKEN_PRICE_CACHE: Dict[str, float] = {}
_ASSET_ALIAS_GROUPS = [
    ("nvda", "nvidia", "nvidia corp", "nvidia corporation"),
    ("aapl", "apple"),
    ("msft", "microsoft"),
    ("googl", "google", "alphabet"),
    ("amzn", "amazon"),
    ("meta", "facebook", "meta platforms"),
    ("tsla", "tesla"),
    ("spy", "s&p 500", "sp500", "s and p 500"),
    ("qqq", "nasdaq 100", "nasdaq"),
    ("btc", "bitcoin", "xbt"),
    ("eth", "ethereum"),
    ("sol", "solana"),
]
_ASSET_ALIAS_MAP: Dict[str, set[str]] = {}
for _group in _ASSET_ALIAS_GROUPS:
    normalized_group = {str(term).strip().lower() for term in _group if str(term).strip()}
    for _term in normalized_group:
        _ASSET_ALIAS_MAP[_term] = normalized_group


def _set_last_error(
    status_code: Optional[int],
    message: str,
    url: str,
    source: str,
) -> None:
    _LAST_API_ERROR["status_code"] = status_code
    _LAST_API_ERROR["message"] = str(message)
    _LAST_API_ERROR["url"] = str(url)
    _LAST_API_ERROR["source"] = str(source)


def _debug_log(message: str, **fields: Any) -> None:
    if not DEBUG_LOG_ENABLED:
        return
    if fields:
        try:
            serialized = json.dumps(fields, default=str, sort_keys=True)
        except Exception:
            serialized = str(fields)
        LOGGER.info("[debug] %s | %s", str(message), serialized)
    else:
        LOGGER.info("[debug] %s", str(message))


def get_last_api_error() -> Dict[str, Any]:
    return dict(_LAST_API_ERROR)


def clear_last_api_error() -> None:
    _set_last_error(None, "", "", "")


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_search_term(value: Any) -> str:
    normalized = _normalize_text(value).lower()
    if not normalized:
        return ""
    normalized = normalized.replace("&", " and ")
    normalized = " ".join(normalized.split())
    return normalized


def _expand_search_terms(value: Any) -> List[str]:
    base = _normalize_search_term(value)
    if not base:
        return []
    expanded = {base}
    alias_group = _ASSET_ALIAS_MAP.get(base)
    if alias_group:
        expanded.update(alias_group)
    # Help match variants like "sp500" vs "sp 500".
    if " " in base:
        expanded.add(base.replace(" ", ""))
    return sorted(term for term in expanded if term)


def _market_search_haystack(market: Dict[str, Any]) -> str:
    question = _normalize_text(market.get("question"))
    description = _normalize_text(market.get("description"))
    category = _normalize_text(market.get("category"))
    tags_blob = " ".join(_normalize_text(tag) for tag in _as_list(market.get("tags")))
    outcomes_blob = " ".join(_normalize_text(outcome) for outcome in _parse_json_list(market.get("outcomes")))
    return _normalize_search_term(f"{question} {description} {category} {tags_blob} {outcomes_blob}")


def _matches_any_term(haystack: str, terms: List[str]) -> bool:
    if not terms:
        return True
    return any(term in haystack for term in terms if term)


def _as_dict(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            dumped = value.dict()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        dumped = getattr(value, "__dict__", None)
        if isinstance(dumped, dict):
            return dumped
    return None


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _parse_json_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            return []
    return []


def _parse_iso_datetime(value: Any) -> Optional[datetime]:
    text = _normalize_text(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _extract_status_code(exc: Exception) -> Optional[int]:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        candidate = getattr(response, "status_code", None)
        if isinstance(candidate, int):
            return candidate
    text = str(exc).lower()
    if "429" in text or "rate limit" in text:
        return 429
    return None


def _get_public_clob_client(*, record_error: bool = True):
    global _PUBLIC_CLOB_CLIENT
    global _LOGGED_CLOB_CLIENT_MISSING
    if _PUBLIC_CLOB_CLIENT is not None:
        return _PUBLIC_CLOB_CLIENT
    if ClobClient is None:
        if record_error:
            message = "py-clob-client is unavailable."
            if _CLOB_CLIENT_IMPORT_ERROR:
                message = f"{message} {_CLOB_CLIENT_IMPORT_ERROR}"
            _set_last_error(None, message, "py_clob_client", "clob")
        if not _LOGGED_CLOB_CLIENT_MISSING:
            if _CLOB_CLIENT_IMPORT_ERROR:
                LOGGER.info(
                    "py-clob-client is unavailable (%s); using public REST/Gamma fallbacks.",
                    _CLOB_CLIENT_IMPORT_ERROR,
                )
            else:
                LOGGER.info("py-clob-client is unavailable; using public REST/Gamma fallbacks.")
            _LOGGED_CLOB_CLIENT_MISSING = True
        return None

    try:
        _PUBLIC_CLOB_CLIENT = ClobClient(host=CLOB_HOST, chain_id=CLOB_CHAIN_ID)
    except TypeError:
        _PUBLIC_CLOB_CLIENT = ClobClient(CLOB_HOST, CLOB_CHAIN_ID)
    except Exception as exc:
        status = _extract_status_code(exc)
        if record_error:
            _set_last_error(status, f"Failed to initialize CLOB client: {exc}", CLOB_HOST, "clob")
        LOGGER.warning("Failed to initialize CLOB client: %s", exc)
        return None
    return _PUBLIC_CLOB_CLIENT


def _call_clob_public(
    method_names: Iterable[str],
    *args,
    record_error: bool = True,
    **kwargs,
) -> Optional[Any]:
    if record_error:
        clear_last_api_error()
    client = _get_public_clob_client(record_error=record_error)
    if client is None:
        return None

    methods = list(method_names)
    for method_name in methods:
        method = getattr(client, method_name, None)
        if not callable(method):
            continue
        try:
            return method(*args, **kwargs)
        except TypeError:
            if kwargs:
                try:
                    return method(*args)
                except TypeError:
                    continue
        except Exception as exc:
            status = _extract_status_code(exc)
            if record_error:
                _set_last_error(status, f"CLOB {method_name} failed: {exc}", f"{CLOB_HOST}::{method_name}", "clob")
            if status == 429:
                LOGGER.warning("CLOB rate limited on %s", method_name)
            else:
                LOGGER.warning("CLOB call failed on %s: %s", method_name, exc)
            return None

    if record_error:
        _set_last_error(
            None,
            f"CLOB method unavailable: {', '.join(methods)}",
            CLOB_HOST,
            "clob",
        )
    LOGGER.warning("CLOB methods unavailable: %s", ", ".join(methods))
    return None


def _request_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    source: str,
    record_error: bool,
) -> Optional[Any]:
    if record_error:
        clear_last_api_error()
    if requests is None:
        if record_error:
            _set_last_error(None, "requests package is unavailable.", url, source)
        LOGGER.warning("requests package is unavailable.")
        return None

    started = time.perf_counter()
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.Timeout:
        if record_error:
            _set_last_error(None, f"Request timed out for {url}", url, source)
        LOGGER.warning("Request timed out for %s", url)
        return None
    except requests.RequestException as exc:
        if record_error:
            _set_last_error(None, f"Request failed for {url}: {exc}", url, source)
        LOGGER.warning("Request failed for %s: %s", url, exc)
        return None

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    _debug_log(
        "polymarket_http_response",
        source=source,
        url=url,
        status_code=response.status_code,
        elapsed_ms=elapsed_ms,
        params=params or {},
    )

    if response.status_code == 429:
        if record_error:
            _set_last_error(429, f"Rate limited at {url} (429).", url, source)
        LOGGER.warning("Rate limited at %s", url)
        return None
    if response.status_code >= 400:
        if record_error:
            _set_last_error(
                response.status_code,
                f"HTTP {response.status_code} from {url}: {response.text[:200]}",
                url,
                source,
            )
        LOGGER.warning("HTTP %s from %s", response.status_code, url)
        return None

    try:
        return response.json()
    except ValueError as exc:
        if record_error:
            _set_last_error(response.status_code, f"Invalid JSON response from {url}: {exc}", url, source)
        LOGGER.warning("Invalid JSON response from %s: %s", url, exc)
        return None


def get_ok() -> bool:
    payload = _call_clob_public(["get_ok", "getOk"], record_error=False)
    if payload is None:
        rest_payload = _request_json(
            f"{CLOB_BASE_URL}/ok",
            source="clob_rest",
            record_error=False,
        )
        payload = rest_payload

    if payload is not None:
        if isinstance(payload, bool):
            return payload
        if isinstance(payload, str):
            return payload.strip().lower() in {"ok", "true", "healthy"}
        obj = _as_dict(payload)
        if obj is None:
            return True
        if "ok" in obj:
            return bool(obj.get("ok"))
        if "healthy" in obj:
            return bool(obj.get("healthy"))
        if "status" in obj:
            return _normalize_text(obj.get("status")).lower() in {"ok", "healthy", "up"}
        return True
    return False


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
        nested = _as_dict(values)
        if nested is None:
            continue
        for nested_key in ("data", "markets", "results"):
            nested_values = nested.get(nested_key)
            if isinstance(nested_values, list):
                return [item for item in (_as_dict(v) for v in nested_values) if isinstance(item, dict)]
    return []


def _extract_condition_id(market: Dict[str, Any]) -> str:
    for key in ("condition_id", "conditionId", "conditionID", "market"):
        value = _normalize_text(market.get(key))
        if value:
            return value
    return ""


def _extract_market_slug(market: Dict[str, Any]) -> str:
    for key in ("market_slug", "slug", "marketSlug"):
        value = _normalize_text(market.get(key))
        if value:
            return value
    return ""


def _extract_event_keys(market: Dict[str, Any]) -> Dict[str, set[str]]:
    slugs: set[str] = set()
    ids: set[str] = set()

    for key in ("eventSlug", "event_slug", "eventslug"):
        slug_value = _normalize_text(market.get(key)).lower()
        if slug_value:
            slugs.add(slug_value)

    for key in ("eventId", "event_id", "eventID"):
        id_value = _normalize_text(market.get(key))
        if id_value:
            ids.add(id_value)

    raw_event = market.get("event")
    event_obj = _as_dict(raw_event)
    if isinstance(event_obj, dict):
        for key in ("slug", "eventSlug", "event_slug"):
            slug_value = _normalize_text(event_obj.get(key)).lower()
            if slug_value:
                slugs.add(slug_value)
        for key in ("id", "eventId", "event_id"):
            id_value = _normalize_text(event_obj.get(key))
            if id_value:
                ids.add(id_value)
    elif isinstance(raw_event, str):
        text = _normalize_text(raw_event)
        if text:
            ids.add(text)

    events = market.get("events")
    event_list = _as_list(events)
    if isinstance(events, dict):
        event_list = [events]
    for item in event_list:
        event_item = _as_dict(item)
        if not isinstance(event_item, dict):
            continue
        for key in ("slug", "eventSlug", "event_slug"):
            slug_value = _normalize_text(event_item.get(key)).lower()
            if slug_value:
                slugs.add(slug_value)
        for key in ("id", "eventId", "event_id"):
            id_value = _normalize_text(event_item.get(key))
            if id_value:
                ids.add(id_value)

    return {"slugs": slugs, "ids": ids}


def _matches_event_scope(
    market: Dict[str, Any],
    event_slug: str,
    event_id: str,
) -> bool:
    keys = _extract_event_keys(market)
    if event_slug and event_slug in keys["slugs"]:
        return True
    if event_id and event_id in keys["ids"]:
        return True
    if event_slug:
        market_slug = _extract_market_slug(market).lower()
        if market_slug and (market_slug == event_slug or market_slug.startswith(f"{event_slug}-")):
            return True
    return False


def _extract_token_ids(market: Dict[str, Any]) -> List[str]:
    token_ids: List[str] = []
    tokens = market.get("tokens")
    if isinstance(tokens, list):
        for token in tokens:
            if not isinstance(token, dict):
                continue
            token_id = _normalize_text(
                token.get("token_id") or token.get("tokenId") or token.get("asset_id") or token.get("id")
            )
            if token_id:
                token_ids.append(token_id)

    clob_token_ids = market.get("clobTokenIds") or market.get("clob_token_ids")
    if isinstance(clob_token_ids, list):
        token_ids.extend(_normalize_text(v) for v in clob_token_ids if _normalize_text(v))
    elif isinstance(clob_token_ids, str):
        parsed = _parse_json_list(clob_token_ids)
        if parsed:
            token_ids.extend(_normalize_text(v) for v in parsed if _normalize_text(v))
        elif clob_token_ids.strip():
            token_ids.append(clob_token_ids.strip())

    deduped: List[str] = []
    seen = set()
    for token_id in token_ids:
        if token_id in seen:
            continue
        seen.add(token_id)
        deduped.append(token_id)
    return deduped


def _normalize_clob_market(market: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(market)

    condition_id = _extract_condition_id(normalized)
    if condition_id:
        normalized.setdefault("condition_id", condition_id)
        normalized.setdefault("conditionId", condition_id)

    if "endDate" not in normalized:
        for key in ("end_date_iso", "endDateIso", "end_date"):
            value = normalized.get(key)
            if value:
                normalized["endDate"] = value
                break

    if "question" not in normalized:
        for key in ("title", "name"):
            value = _normalize_text(normalized.get(key))
            if value:
                normalized["question"] = value
                break

    if "description" not in normalized and normalized.get("description") is None:
        normalized["description"] = ""

    tokens = normalized.get("tokens")
    if isinstance(tokens, list):
        outcomes: List[str] = []
        outcome_prices: List[str] = []
        token_ids: List[str] = []
        for token in tokens:
            token_obj = _as_dict(token)
            if not isinstance(token_obj, dict):
                continue
            outcome = _normalize_text(token_obj.get("outcome"))
            if outcome:
                outcomes.append(outcome)
            price = token_obj.get("price")
            if price is not None and _normalize_text(price):
                outcome_prices.append(str(price))
            token_id = _normalize_text(
                token_obj.get("token_id") or token_obj.get("tokenId") or token_obj.get("asset_id") or token_obj.get("id")
            )
            if token_id:
                token_ids.append(token_id)

        if outcomes and not normalized.get("outcomes"):
            normalized["outcomes"] = outcomes
        if outcome_prices and not normalized.get("outcomePrices"):
            normalized["outcomePrices"] = outcome_prices
        if token_ids and not normalized.get("clobTokenIds"):
            normalized["clobTokenIds"] = token_ids

    return normalized


def _fetch_gamma_markets(
    *,
    limit: int,
    offset: int,
    active: Optional[bool],
    closed: Optional[bool],
    record_error: bool,
) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {
        "limit": int(limit),
        "offset": int(offset),
    }
    if active is not None:
        params["active"] = "true" if bool(active) else "false"
    if closed is not None:
        params["closed"] = "true" if bool(closed) else "false"

    payload = _request_json(
        f"{GAMMA_BASE_URL}/markets",
        params=params,
        source="gamma",
        record_error=record_error,
    )
    return _normalize_market_list(payload)


def _market_identity_key(market: Dict[str, Any]) -> str:
    key = _extract_condition_id(market) or _normalize_text(market.get("id"))
    if key:
        return key
    # Last-resort deterministic key when API ids are missing.
    return _normalize_search_term(
        f"{market.get('question')}|{market.get('endDate') or market.get('end_date_iso') or market.get('end_date')}"
    )


def _fetch_all_gamma_markets(
    *,
    active: Optional[bool],
    closed: Optional[bool],
    page_size: int = 500,
) -> List[Dict[str, Any]]:
    started = time.perf_counter()
    all_markets: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    offset = 0

    while True:
        page_started = time.perf_counter()
        batch = _fetch_gamma_markets(
            limit=int(page_size),
            offset=int(offset),
            active=active,
            closed=closed,
            record_error=False,
        )
        if not batch:
            _debug_log(
                "gamma_fetch_all_page_empty",
                offset=offset,
                page_size=int(page_size),
                elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
            )
            break

        new_items = 0
        for market in batch:
            if not isinstance(market, dict):
                continue
            key = _market_identity_key(market)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            all_markets.append(market)
            new_items += 1

        # Stop if server stopped paginating or keeps repeating rows.
        if len(batch) < int(page_size) or new_items == 0:
            _debug_log(
                "gamma_fetch_all_page_terminal",
                offset=offset,
                page_size=int(page_size),
                batch_count=len(batch),
                new_items=new_items,
                total=len(all_markets),
                elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
            )
            break
        _debug_log(
            "gamma_fetch_all_page",
            offset=offset,
            page_size=int(page_size),
            batch_count=len(batch),
            new_items=new_items,
            running_total=len(all_markets),
            elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
        )
        offset += int(page_size)

    _debug_log(
        "gamma_fetch_all_complete",
        total=len(all_markets),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
        active=active,
        closed=closed,
    )
    return all_markets


def _fetch_gamma_markets_with_params(
    *,
    params: Dict[str, Any],
    page_size: int = 500,
    max_pages: int = 50,
) -> List[Dict[str, Any]]:
    started = time.perf_counter()
    all_markets: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    offset = 0

    for page_index in range(max_pages):
        page_started = time.perf_counter()
        request_params = dict(params)
        request_params["limit"] = int(page_size)
        request_params["offset"] = int(offset)
        payload = _request_json(
            f"{GAMMA_BASE_URL}/markets",
            params=request_params,
            source="gamma",
            record_error=False,
        )
        batch = _normalize_market_list(payload)
        if not batch:
            _debug_log(
                "gamma_fetch_params_page_empty",
                page_index=page_index,
                offset=offset,
                page_size=int(page_size),
                elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
                params=params,
            )
            break

        added = 0
        for market in batch:
            key = _market_identity_key(market)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            all_markets.append(market)
            added += 1

        if len(batch) < int(page_size) or added == 0:
            _debug_log(
                "gamma_fetch_params_page_terminal",
                page_index=page_index,
                offset=offset,
                page_size=int(page_size),
                batch_count=len(batch),
                added=added,
                total=len(all_markets),
                elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
                params=params,
            )
            break
        _debug_log(
            "gamma_fetch_params_page",
            page_index=page_index,
            offset=offset,
            page_size=int(page_size),
            batch_count=len(batch),
            added=added,
            running_total=len(all_markets),
            elapsed_ms=round((time.perf_counter() - page_started) * 1000.0, 2),
            params=params,
        )
        offset += int(page_size)

    _debug_log(
        "gamma_fetch_params_complete",
        total=len(all_markets),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
        params=params,
    )
    return all_markets


def _parse_polymarket_url_parts(url: str) -> Dict[str, str]:
    raw = _normalize_text(url)
    if not raw:
        return {"event_slug": "", "market_slug": "", "event_id": "", "condition_id": ""}

    candidate = raw
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    path = unquote(_normalize_text(parsed.path))
    segments = [segment.strip() for segment in path.split("/") if segment.strip()]

    event_slug = ""
    market_slug = ""
    condition_id = ""
    event_id = ""

    for idx, segment in enumerate(segments):
        lower_segment = segment.lower()
        if lower_segment in {"event", "events"} and idx + 1 < len(segments):
            event_slug = _normalize_text(segments[idx + 1]).lower()
        elif lower_segment == "market" and idx + 1 < len(segments):
            market_slug = _normalize_text(segments[idx + 1]).lower()
        elif lower_segment in {"condition", "conditions"} and idx + 1 < len(segments):
            condition_id = _normalize_text(segments[idx + 1])

    query = parse_qs(parsed.query)

    def _read_query(*keys: str, lower: bool = False) -> str:
        for key in keys:
            values = query.get(key)
            if values and values[0]:
                value = _normalize_text(values[0])
                if value:
                    return value.lower() if lower else value
        return ""

    if not event_slug:
        event_slug = _read_query("eventSlug", "event_slug", "event", "slug", lower=True)
    if not market_slug:
        market_slug = _read_query("marketSlug", "market_slug", "market", lower=True)
    if not event_id:
        event_id = _read_query("eventId", "event_id")
    if not condition_id:
        condition_id = _read_query("condition_id", "conditionId", "market_id", "id")

    parsed_parts = {
        "event_slug": event_slug,
        "market_slug": market_slug,
        "event_id": event_id,
        "condition_id": condition_id,
    }
    _debug_log("polymarket_url_parsed", raw_url=raw, parsed=parsed_parts)
    return parsed_parts


def _dedupe_markets(markets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    for market in markets:
        key = _market_identity_key(market)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(market)
    return deduped


def fetch_markets_for_event(
    event_slug: str = "",
    event_id: str = "",
    *,
    active: bool = True,
    closed: bool = False,
    limit: int = 0,
) -> List[Dict]:
    started = time.perf_counter()
    normalized_event_slug = _normalize_text(event_slug).lower()
    normalized_event_id = _normalize_text(event_id)
    _debug_log(
        "event_fetch_start",
        event_slug=normalized_event_slug,
        event_id=normalized_event_id,
        active=active,
        closed=closed,
        limit=limit,
    )
    if not normalized_event_slug and not normalized_event_id:
        return []

    base_params: Dict[str, Any] = {}
    if active is not None:
        base_params["active"] = "true" if bool(active) else "false"
    if closed is not None:
        base_params["closed"] = "true" if bool(closed) else "false"

    candidates: List[Dict[str, Any]] = []

    param_variants: List[Dict[str, Any]] = []
    if normalized_event_slug:
        for key in ("eventSlug", "event_slug", "slug", "event"):
            variant = dict(base_params)
            variant[key] = normalized_event_slug
            param_variants.append(variant)
    if normalized_event_id:
        for key in ("eventId", "event_id", "event"):
            variant = dict(base_params)
            variant[key] = normalized_event_id
            param_variants.append(variant)

    for params in param_variants:
        _debug_log("event_fetch_variant_start", params=params)
        batch = _fetch_gamma_markets_with_params(params=params, page_size=500, max_pages=20)
        _debug_log("event_fetch_variant_complete", params=params, batch_count=len(batch))
        for market in batch:
            if _matches_event_scope(market, normalized_event_slug, normalized_event_id):
                candidates.append(market)

    if not candidates:
        _debug_log("event_fetch_fallback_scan_start", reason="no_candidates_from_variants")
        all_markets = _fetch_all_gamma_markets(active=active, closed=closed, page_size=500)
        for market in all_markets:
            if _matches_event_scope(market, normalized_event_slug, normalized_event_id):
                candidates.append(market)
        _debug_log("event_fetch_fallback_scan_complete", candidate_count=len(candidates), scanned_total=len(all_markets))

    deduped = _dedupe_markets(candidates)
    deduped.sort(key=lambda item: _to_float(item.get("volume"), default=0.0), reverse=True)
    if deduped:
        clear_last_api_error()

    requested_limit = int(limit)
    if requested_limit > 0:
        result = deduped[:requested_limit]
    else:
        result = deduped
    _debug_log(
        "event_fetch_complete",
        event_slug=normalized_event_slug,
        event_id=normalized_event_id,
        candidates=len(candidates),
        deduped=len(deduped),
        returned=len(result),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
    )
    return result


def fetch_markets_for_event_url(
    url: str,
    *,
    active: bool = True,
    closed: bool = False,
    limit: int = 0,
) -> List[Dict]:
    started = time.perf_counter()
    parts = _parse_polymarket_url_parts(url)
    event_slug = parts.get("event_slug", "")
    event_id = parts.get("event_id", "")
    condition_id = parts.get("condition_id", "")
    market_slug = parts.get("market_slug", "")

    # If an event slug is already present in the URL, fetch directly.
    if event_slug or event_id:
        result = fetch_markets_for_event(
            event_slug=event_slug,
            event_id=event_id,
            active=active,
            closed=closed,
            limit=limit,
        )
        _debug_log(
            "event_url_fetch_complete_direct",
            url=_normalize_text(url),
            event_slug=event_slug,
            event_id=event_id,
            returned=len(result),
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return result

    # If URL is market-scoped, first resolve market metadata then derive event scope.
    derived_slug = ""
    derived_event_id = ""
    if market_slug:
        for key in ("slug", "market_slug", "marketSlug"):
            batch = _fetch_gamma_markets_with_params(
                params={
                    key: market_slug,
                    "active": "true" if bool(active) else "false",
                    "closed": "true" if bool(closed) else "false",
                },
                page_size=200,
                max_pages=2,
            )
            if not batch:
                continue
            first = batch[0]
            event_keys = _extract_event_keys(first)
            if event_keys["slugs"]:
                derived_slug = sorted(event_keys["slugs"])[0]
            if event_keys["ids"]:
                derived_event_id = sorted(event_keys["ids"])[0]
            if derived_slug or derived_event_id:
                break

    if (not derived_slug and not derived_event_id) and condition_id:
        market = fetch_market_by_id(condition_id)
        if isinstance(market, dict):
            event_keys = _extract_event_keys(market)
            if event_keys["slugs"]:
                derived_slug = sorted(event_keys["slugs"])[0]
            if event_keys["ids"]:
                derived_event_id = sorted(event_keys["ids"])[0]

    if not derived_slug and not derived_event_id:
        _set_last_error(
            None,
            "Could not resolve an event slug/id from the provided Polymarket URL.",
            _normalize_text(url),
            "gamma",
        )
        return []

    result = fetch_markets_for_event(
        event_slug=derived_slug,
        event_id=derived_event_id,
        active=active,
        closed=closed,
        limit=limit,
    )
    _debug_log(
        "event_url_fetch_complete_derived",
        url=_normalize_text(url),
        derived_event_slug=derived_slug,
        derived_event_id=derived_event_id,
        returned=len(result),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
    )
    return result


def _index_gamma_markets(markets: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    by_condition: Dict[str, Dict[str, Any]] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    by_slug: Dict[str, Dict[str, Any]] = {}

    for market in markets:
        condition_id = _extract_condition_id(market)
        if condition_id and condition_id not in by_condition:
            by_condition[condition_id] = market

        market_id = _normalize_text(market.get("id"))
        if market_id and market_id not in by_id:
            by_id[market_id] = market

        slug = _extract_market_slug(market)
        if slug and slug not in by_slug:
            by_slug[slug] = market

    return {"condition": by_condition, "id": by_id, "slug": by_slug}


def _coalesce_market_by_index(
    clob_market: Dict[str, Any],
    gamma_index: Dict[str, Dict[str, Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    condition_id = _extract_condition_id(clob_market)
    if condition_id:
        found = gamma_index["condition"].get(condition_id)
        if found is not None:
            return found

    market_id = _normalize_text(clob_market.get("id"))
    if market_id:
        found = gamma_index["id"].get(market_id)
        if found is not None:
            return found

    slug = _extract_market_slug(clob_market)
    if slug:
        found = gamma_index["slug"].get(slug)
        if found is not None:
            return found
    return None


def _enrich_market(clob_market: Dict[str, Any], gamma_market: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = _normalize_clob_market(clob_market)
    if not isinstance(gamma_market, dict):
        return merged

    # Gamma metadata that scanner depends on.
    for key in ("volume", "liquidity", "category", "tags", "description", "endDate", "outcomes", "outcomePrices", "clobTokenIds"):
        gamma_value = gamma_market.get(key)
        current_value = merged.get(key)
        if current_value in (None, "", [], {}) and gamma_value not in (None, "", [], {}):
            merged[key] = gamma_value

    condition_id = _extract_condition_id(merged) or _extract_condition_id(gamma_market)
    if condition_id:
        merged.setdefault("condition_id", condition_id)
        merged.setdefault("conditionId", condition_id)

    if merged.get("id") in (None, "") and gamma_market.get("id") not in (None, ""):
        merged["id"] = gamma_market.get("id")

    if merged.get("question") in (None, "") and gamma_market.get("question") not in (None, ""):
        merged["question"] = gamma_market.get("question")
    if merged.get("description") in (None, "") and gamma_market.get("description") not in (None, ""):
        merged["description"] = gamma_market.get("description")

    return merged


def _is_truthy(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return bool(value)


def fetch_markets(
    limit: int = 100,
    offset: int = 0,
    active: bool = True,
    closed: bool = False,
) -> List[Dict]:
    clob_payload = _call_clob_public(
        [
            "get_simplified_markets",
            "getSimplifiedMarkets",
            "get_markets",
            "getMarkets",
        ],
        record_error=True,
    )
    clob_markets = _normalize_market_list(clob_payload)
    if not clob_markets:
        clob_rest_payload = _request_json(
            f"{CLOB_BASE_URL}/markets",
            params={},
            source="clob_rest",
            record_error=False,
        )
        clob_markets = _normalize_market_list(clob_rest_payload)

    gamma_fetch_limit = max(200, int(limit) + int(offset) + 200)

    if not clob_markets:
        gamma_fallback_markets = _fetch_gamma_markets(
            limit=gamma_fetch_limit,
            offset=0,
            active=active,
            closed=closed,
            record_error=True,
        )
        # Fallback retry without active/closed params in case upstream semantics differ.
        if not gamma_fallback_markets:
            gamma_fallback_markets = _fetch_gamma_markets(
                limit=gamma_fetch_limit,
                offset=0,
                active=None,
                closed=None,
                record_error=False,
            )
        if gamma_fallback_markets:
            clear_last_api_error()
            start = max(0, int(offset))
            end = start + max(0, int(limit))
            return gamma_fallback_markets[start:end]

        if not get_last_api_error().get("message"):
            _set_last_error(
                None,
                "No market data available from CLOB or Gamma.",
                CLOB_BASE_URL,
                "clob",
            )
        return []

    normalized_clob_markets = [_normalize_clob_market(market) for market in clob_markets]
    filtered_clob_markets: List[Dict[str, Any]] = []
    for market in normalized_clob_markets:
        market_active = _is_truthy(market.get("active"), default=True)
        market_closed = _is_truthy(market.get("closed"), default=False)
        if active and not market_active:
            continue
        if not closed and market_closed:
            continue
        filtered_clob_markets.append(market)

    # If CLOB returns a shape we can parse but no active rows match local filters,
    # fall back to Gamma listing before returning an empty scanner.
    if not filtered_clob_markets:
        gamma_fallback_markets = _fetch_gamma_markets(
            limit=gamma_fetch_limit,
            offset=0,
            active=active,
            closed=closed,
            record_error=False,
        )
        if not gamma_fallback_markets:
            gamma_fallback_markets = _fetch_gamma_markets(
                limit=gamma_fetch_limit,
                offset=0,
                active=None,
                closed=None,
                record_error=False,
            )
        if gamma_fallback_markets:
            clear_last_api_error()
            start = max(0, int(offset))
            end = start + max(0, int(limit))
            return gamma_fallback_markets[start:end]

    gamma_markets = _fetch_gamma_markets(
        limit=gamma_fetch_limit,
        offset=0,
        active=active,
        closed=closed,
        record_error=False,
    )
    if not gamma_markets:
        gamma_markets = _fetch_gamma_markets(
            limit=gamma_fetch_limit,
            offset=0,
            active=None,
            closed=None,
            record_error=False,
        )
    gamma_index = _index_gamma_markets(gamma_markets)

    enriched: List[Dict[str, Any]] = []
    for market in filtered_clob_markets:
        gamma_match = _coalesce_market_by_index(market, gamma_index)
        enriched.append(_enrich_market(market, gamma_match))

    clear_last_api_error()
    start = max(0, int(offset))
    end = start + max(0, int(limit))
    return enriched[start:end]


def fetch_market_by_id(market_id: str) -> Dict:
    condition_id = _normalize_text(market_id)
    if not condition_id:
        return None

    payload = _call_clob_public(
        ["get_market", "getMarket"],
        condition_id,
        record_error=True,
    )
    market = _as_dict(payload)
    if isinstance(market, dict):
        normalized_market = _normalize_clob_market(market)
        gamma_markets = _fetch_gamma_markets(
            limit=300,
            offset=0,
            active=True,
            closed=True,
            record_error=False,
        )
        if not gamma_markets:
            gamma_markets = _fetch_gamma_markets(
                limit=300,
                offset=0,
                active=None,
                closed=None,
                record_error=False,
            )
        gamma_index = _index_gamma_markets(gamma_markets)
        gamma_match = (
            gamma_index["condition"].get(condition_id)
            or gamma_index["id"].get(condition_id)
        )
        clear_last_api_error()
        return _enrich_market(normalized_market, gamma_match)

    gamma_markets = _fetch_gamma_markets(
        limit=1000,
        offset=0,
        active=True,
        closed=True,
        record_error=True,
    )
    if not gamma_markets:
        gamma_markets = _fetch_gamma_markets(
            limit=1000,
            offset=0,
            active=None,
            closed=None,
            record_error=False,
        )
    gamma_index = _index_gamma_markets(gamma_markets)
    gamma_match = (
        gamma_index["condition"].get(condition_id)
        or gamma_index["id"].get(condition_id)
    )
    if gamma_match:
        clear_last_api_error()
    return gamma_match


def search_markets(query: str, limit: int = 50) -> List[Dict]:
    text = _normalize_search_term(query)
    if not text:
        return []
    terms = _expand_search_terms(text)
    requested_limit = int(limit)
    limit_unbounded = requested_limit <= 0
    target_limit = requested_limit if requested_limit > 0 else 0

    seen_keys: set[str] = set()
    if limit_unbounded:
        pool = _fetch_all_gamma_markets(active=True, closed=False, page_size=500)
        if not pool:
            pool = fetch_markets(limit=5000, offset=0, active=True, closed=False)
    else:
        base_scan_limit = max(target_limit * 6, 300)
        base_scan_limit = min(base_scan_limit, 5000)
        pool = fetch_markets(limit=base_scan_limit, offset=0, active=True, closed=False)
    matches: List[Dict[str, Any]] = []
    for market in pool:
        haystack = _market_search_haystack(market)
        if _matches_any_term(haystack, terms):
            key = _market_identity_key(market)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            matches.append(market)
            if not limit_unbounded and len(matches) >= target_limit:
                return matches[:target_limit]

    if limit_unbounded:
        return matches

    gamma_page_size = 500
    gamma_offset = 0
    gamma_pages_fetched = 0
    gamma_max_pages = max(5, min(50, (target_limit // gamma_page_size) + 5))

    while gamma_pages_fetched < gamma_max_pages:
        gamma_payload = _request_json(
            f"{GAMMA_BASE_URL}/markets",
            params={
                "search": text,
                "limit": gamma_page_size,
                "offset": gamma_offset,
                "active": "true",
                "closed": "false",
            },
            source="gamma",
            record_error=False,
        )
        gamma_candidates = _normalize_market_list(gamma_payload)
        if not gamma_candidates:
            break

        for market in gamma_candidates:
            haystack = _market_search_haystack(market)
            if not _matches_any_term(haystack, terms):
                continue
            key = _market_identity_key(market)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            matches.append(market)
            if not limit_unbounded and len(matches) >= target_limit:
                return matches[:target_limit]

        gamma_pages_fetched += 1
        if len(gamma_candidates) < gamma_page_size:
            break
        gamma_offset += gamma_page_size

    return matches[:target_limit]


def _extract_yes_no_from_tokens(market: Dict[str, Any]) -> Dict[str, Optional[float]]:
    yes_price = None
    no_price = None
    tokens = market.get("tokens")
    if not isinstance(tokens, list):
        return {"yes": None, "no": None}

    for token in tokens:
        token_obj = _as_dict(token)
        if not isinstance(token_obj, dict):
            continue
        outcome = _normalize_text(token_obj.get("outcome")).lower()
        price = _to_float(token_obj.get("price"), default=-1.0)
        if price < 0:
            continue
        if outcome == "yes" and yes_price is None:
            yes_price = price
        elif outcome == "no" and no_price is None:
            no_price = price
    return {"yes": yes_price, "no": no_price}


def _fetch_token_probability(token_id: str) -> Optional[float]:
    token_text = _normalize_text(token_id)
    if not token_text:
        return None
    if token_text in _TOKEN_PRICE_CACHE:
        return _TOKEN_PRICE_CACHE[token_text]

    midpoint_payload = _call_clob_public(
        ["get_midpoint", "getMidpoint"],
        token_text,
        record_error=False,
    )
    midpoint_obj = _as_dict(midpoint_payload)
    midpoint_value = None
    if isinstance(midpoint_obj, dict):
        midpoint_value = midpoint_obj.get("mid")
        if midpoint_value is None:
            midpoint_value = midpoint_obj.get("midpoint")
    midpoint = _to_float(midpoint_value, default=-1.0)
    if 0.0 <= midpoint <= 1.0:
        _TOKEN_PRICE_CACHE[token_text] = midpoint
        return midpoint

    midpoint_rest = _request_json(
        f"{CLOB_BASE_URL}/midpoint",
        params={"token_id": token_text},
        source="clob_rest",
        record_error=False,
    )
    midpoint_rest_obj = _as_dict(midpoint_rest)
    midpoint_rest_value = _to_float(
        midpoint_rest_obj.get("mid") if isinstance(midpoint_rest_obj, dict) else None,
        default=-1.0,
    )
    if 0.0 <= midpoint_rest_value <= 1.0:
        _TOKEN_PRICE_CACHE[token_text] = midpoint_rest_value
        return midpoint_rest_value

    price_payload = _call_clob_public(
        ["get_price", "getPrice"],
        token_text,
        "BUY",
        record_error=False,
    )
    price_obj = _as_dict(price_payload)
    price = _to_float(price_obj.get("price") if isinstance(price_obj, dict) else None, default=-1.0)
    if 0.0 <= price <= 1.0:
        _TOKEN_PRICE_CACHE[token_text] = price
        return price

    price_rest = _request_json(
        f"{CLOB_BASE_URL}/price",
        params={"token_id": token_text, "side": "BUY"},
        source="clob_rest",
        record_error=False,
    )
    price_rest_obj = _as_dict(price_rest)
    rest_price_value = _to_float(
        price_rest_obj.get("price") if isinstance(price_rest_obj, dict) else None,
        default=-1.0,
    )
    if 0.0 <= rest_price_value <= 1.0:
        _TOKEN_PRICE_CACHE[token_text] = rest_price_value
        return rest_price_value
    return None


def parse_market_prices(market: Dict) -> Dict:
    token_prices = _extract_yes_no_from_tokens(market)
    yes_price = token_prices["yes"]
    no_price = token_prices["no"]

    outcomes = _parse_json_list(market.get("outcomes"))
    outcome_prices = _parse_json_list(market.get("outcomePrices"))
    if outcomes or outcome_prices:
        outcome_pairs: List[tuple[str, float]] = []
        max_len = max(len(outcomes), len(outcome_prices))
        for idx in range(max_len):
            label = _normalize_text(outcomes[idx]) if idx < len(outcomes) else ""
            price = _to_float(outcome_prices[idx], default=-1.0) if idx < len(outcome_prices) else -1.0
            outcome_pairs.append((label, price))

        for label, price in outcome_pairs:
            if price < 0:
                continue
            normalized = label.lower()
            if yes_price is None and normalized in {"yes", "y", "true"}:
                yes_price = price
            if no_price is None and normalized in {"no", "n", "false"}:
                no_price = price

        if yes_price is None and outcome_pairs and outcome_pairs[0][1] >= 0:
            yes_price = outcome_pairs[0][1]
        if no_price is None and len(outcome_pairs) > 1 and outcome_pairs[1][1] >= 0:
            no_price = outcome_pairs[1][1]

    token_ids = _extract_token_ids(market)
    if yes_price is None and token_ids:
        yes_price = _fetch_token_probability(token_ids[0])

    if yes_price is not None and no_price is None:
        no_price = 1.0 - yes_price
    if no_price is not None and yes_price is None:
        yes_price = 1.0 - no_price
    if yes_price is None:
        yes_price = 0.0
    if no_price is None:
        no_price = max(0.0, 1.0 - yes_price)

    yes_value = max(0.0, min(1.0, _to_float(yes_price, default=0.0)))
    no_value = max(0.0, min(1.0, _to_float(no_price, default=max(0.0, 1.0 - yes_value))))
    spread = abs(yes_value + no_value - 1.0)

    return {
        "yes_price": yes_value,
        "no_price": no_value,
        "yes_percentage": yes_value * 100.0,
        "no_percentage": no_value * 100.0,
        "spread": spread,
    }


def get_orderbook(token_id: str) -> Dict:
    token_text = _normalize_text(token_id)
    if not token_text:
        return None

    payload = _call_clob_public(["get_order_book", "getOrderBook"], token_text, record_error=False)
    payload_dict = _as_dict(payload)
    if isinstance(payload_dict, dict):
        clear_last_api_error()
        return payload_dict

    rest_payload = _request_json(
        f"{CLOB_BASE_URL}/book",
        params={"token_id": token_text},
        source="clob_rest",
        record_error=True,
    )
    if isinstance(rest_payload, dict):
        clear_last_api_error()
        return rest_payload
    return None


@dataclass
class MarketFilter:
    category: Optional[str] = None
    min_volume: float = 0
    min_liquidity: float = 0
    expiry_type: Optional[str] = None
    search_query: Optional[str] = None
    asset_keywords: List[str] = field(default_factory=list)


def _market_end_datetime(market: Dict[str, Any]) -> Optional[datetime]:
    return _parse_iso_datetime(
        market.get("endDate")
        or market.get("end_date_iso")
        or market.get("endDateIso")
        or market.get("end_date")
    )


def _matches_expiry(end_date: Optional[datetime], expiry_type: Optional[str], now_utc: datetime) -> bool:
    if not expiry_type or expiry_type == "all":
        return True
    if end_date is None:
        return False

    delta_days = (end_date - now_utc).total_seconds() / 86400.0
    if expiry_type == "today":
        return end_date.date() == now_utc.date()
    if expiry_type == "this_week":
        return 0.0 <= delta_days <= 7.0
    if expiry_type == "next_week":
        return 7.0 < delta_days <= 14.0
    if expiry_type == "this_month":
        return 0.0 <= delta_days <= 30.0
    return True


def filter_markets(
    markets: List[Dict],
    filters: MarketFilter,
) -> List[Dict]:
    if not markets:
        return []

    normalized_category = _normalize_text(filters.category).lower()
    normalized_query = _normalize_search_term(filters.search_query)
    query_terms = _expand_search_terms(normalized_query)
    keyword_groups = [_expand_search_terms(keyword) for keyword in filters.asset_keywords if _normalize_text(keyword)]
    expiry = _normalize_text(filters.expiry_type or "all").lower()
    now_utc = _utc_now()

    filtered: List[Dict] = []
    for market in markets:
        if not isinstance(market, dict):
            continue

        category = _normalize_text(market.get("category")).lower()
        if normalized_category and category != normalized_category:
            continue

        volume = _to_float(market.get("volume"), default=0.0)
        liquidity = _to_float(market.get("liquidity"), default=0.0)
        if volume < float(filters.min_volume):
            continue
        if liquidity < float(filters.min_liquidity):
            continue

        if not _matches_expiry(_market_end_datetime(market), expiry, now_utc):
            continue

        haystack = _market_search_haystack(market)
        if query_terms and not _matches_any_term(haystack, query_terms):
            continue
        if keyword_groups and not any(_matches_any_term(haystack, keyword_terms) for keyword_terms in keyword_groups):
            continue

        filtered.append(market)

    filtered.sort(key=lambda item: _to_float(item.get("volume"), default=0.0), reverse=True)
    return filtered


FILTER_PRESETS = {
    "Weekly Finance": MarketFilter(
        expiry_type="this_week",
        asset_keywords=[
            "bitcoin",
            "btc",
            "ethereum",
            "eth",
            "stock",
            "spy",
            "s&p",
            "nasdaq",
            "gold",
            "oil",
            "forex",
            "dollar",
            "eur",
            "gbp",
            "price",
            "above",
            "below",
            "market",
        ],
        min_liquidity=500,
    ),
    "Weekly Crypto": MarketFilter(
        expiry_type="this_week",
        asset_keywords=["bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto", "coin"],
        min_liquidity=500,
    ),
    "High Volume Finance": MarketFilter(
        asset_keywords=["bitcoin", "btc", "ethereum", "eth", "stock", "spy", "gold", "oil", "price", "above", "below"],
        min_volume=10000,
        min_liquidity=1000,
    ),
    "Weekly Close Above": MarketFilter(
        expiry_type="this_week",
        search_query="week",
        asset_keywords=["close", "above", "end", "finish", "week", "weekly"],
        min_liquidity=200,
    ),
    "All Active": MarketFilter(),
}
