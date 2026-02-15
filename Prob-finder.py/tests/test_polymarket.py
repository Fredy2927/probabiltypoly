from __future__ import annotations

from datetime import datetime, timezone

import pytest
import requests

import src.prob_engine.polymarket as pm
from src.prob_engine.polymarket import FILTER_PRESETS, MarketFilter


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _reset_polymarket_state(monkeypatch) -> None:
    monkeypatch.setattr(pm, "_PUBLIC_CLOB_CLIENT", None)
    pm.clear_last_api_error()
    pm._TOKEN_PRICE_CACHE.clear()


def test_get_ok_uses_clob_public_method(monkeypatch) -> None:
    class _Client:
        def get_ok(self):
            return {"ok": True}

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    assert pm.get_ok() is True


def test_fetch_markets_enriches_with_gamma_metadata(monkeypatch) -> None:
    class _Client:
        def get_simplified_markets(self):
            return [
                {
                    "condition_id": "cond-1",
                    "question": "Will BTC be above $100,000?",
                    "tokens": [
                        {"outcome": "Yes", "price": "0.61", "token_id": "yes-1"},
                        {"outcome": "No", "price": "0.39", "token_id": "no-1"},
                    ],
                    "active": True,
                    "closed": False,
                    "end_date_iso": "2026-02-20T00:00:00Z",
                }
            ]

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    monkeypatch.setattr(
        pm,
        "_fetch_gamma_markets",
        lambda **kwargs: [
            {
                "conditionId": "cond-1",
                "id": "gamma-1",
                "volume": 25000,
                "liquidity": 1200,
                "category": "Finance",
                "description": "Gamma metadata",
                "endDate": "2026-02-20T00:00:00Z",
                "tags": ["crypto"],
            }
        ],
    )

    markets = pm.fetch_markets(limit=50, offset=0, active=True, closed=False)
    assert len(markets) == 1
    market = markets[0]
    assert market["condition_id"] == "cond-1"
    assert market["volume"] == 25000
    assert market["liquidity"] == 1200
    assert market["category"] == "Finance"
    assert market["id"] == "gamma-1"


def test_fetch_markets_survives_missing_gamma_metadata(monkeypatch) -> None:
    class _Client:
        def get_simplified_markets(self):
            return [{"condition_id": "cond-2", "question": "Will ETH rally?", "active": True, "closed": False}]

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    monkeypatch.setattr(pm, "_fetch_gamma_markets", lambda **kwargs: [])

    markets = pm.fetch_markets(limit=10, offset=0, active=True, closed=False)
    assert len(markets) == 1
    assert markets[0]["condition_id"] == "cond-2"
    assert pm.get_last_api_error()["status_code"] is None


def test_fetch_market_by_id_uses_condition_id(monkeypatch) -> None:
    class _Client:
        def get_market(self, condition_id):
            assert condition_id == "cond-abc"
            return {"condition_id": "cond-abc", "question": "Will SPY close above 500?"}

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    monkeypatch.setattr(
        pm,
        "_fetch_gamma_markets",
        lambda **kwargs: [{"conditionId": "cond-abc", "volume": 999, "liquidity": 555}],
    )

    market = pm.fetch_market_by_id("cond-abc")
    assert market["condition_id"] == "cond-abc"
    assert market["volume"] == 999
    assert market["liquidity"] == 555


def test_search_markets_case_insensitive(monkeypatch) -> None:
    monkeypatch.setattr(
        pm,
        "fetch_markets",
        lambda **kwargs: [
            {"question": "Will BITCOIN hit 120k?", "description": "crypto", "volume": 1},
            {"question": "Will gold rise?", "description": "metals", "volume": 2},
        ],
    )
    result = pm.search_markets("bitcoin", limit=10)
    assert len(result) == 1
    assert "BITCOIN" in result[0]["question"]


def test_search_markets_matches_ticker_alias(monkeypatch) -> None:
    monkeypatch.setattr(
        pm,
        "fetch_markets",
        lambda **kwargs: [
            {"question": "Will NVIDIA close above $150?", "description": "US equities weekly", "volume": 12},
            {"question": "Will gold rise?", "description": "metals", "volume": 2},
        ],
    )
    monkeypatch.setattr(pm, "_request_json", lambda *args, **kwargs: None)
    result = pm.search_markets("nvda", limit=10)
    assert len(result) == 1
    assert "NVIDIA" in result[0]["question"]


def test_search_markets_limit_zero_returns_all_matches(monkeypatch) -> None:
    monkeypatch.setattr(pm, "fetch_markets", lambda **kwargs: [])

    def _fake_request_json(url, params=None, source=None, record_error=False):
        if source != "gamma":
            return None
        if int((params or {}).get("offset", 0)) > 0:
            return {"data": []}
        return {
            "data": [
                {"id": "g1", "question": "Will NVIDIA close above $150?", "description": "tech"},
                {"id": "g2", "question": "Will NVDA beat earnings?", "description": "equities"},
                {"id": "g3", "question": "Will gold rise?", "description": "metals"},
            ]
        }

    monkeypatch.setattr(pm, "_request_json", _fake_request_json)

    result = pm.search_markets("nvda", limit=0)
    assert [m["id"] for m in result] == ["g1", "g2"]


def test_fetch_markets_for_event_url_from_event_link(monkeypatch) -> None:
    def _fake_fetch_gamma_markets_with_params(params, page_size=500, max_pages=50):
        del page_size, max_pages
        if params.get("eventSlug") == "btc-weekly":
            return [
                {"id": "m1", "conditionId": "c1", "question": "Will BTC close above $100k?", "eventSlug": "btc-weekly", "volume": 20},
                {"id": "m2", "conditionId": "c2", "question": "Will BTC close below $95k?", "eventSlug": "btc-weekly", "volume": 10},
            ]
        return []

    monkeypatch.setattr(pm, "_fetch_gamma_markets_with_params", _fake_fetch_gamma_markets_with_params)
    monkeypatch.setattr(pm, "_fetch_all_gamma_markets", lambda **kwargs: [])
    result = pm.fetch_markets_for_event_url("https://polymarket.com/event/btc-weekly")
    assert [market["id"] for market in result] == ["m1", "m2"]


def test_fetch_markets_for_event_url_from_market_link_derives_event(monkeypatch) -> None:
    market_seed = {
        "id": "seed",
        "conditionId": "seed-c",
        "slug": "btc-above-100k-on-friday",
        "eventSlug": "btc-weekly",
        "volume": 5,
    }

    sibling_markets = [
        {"id": "m1", "conditionId": "c1", "question": "Will BTC close above $100k?", "eventSlug": "btc-weekly", "volume": 20},
        {"id": "m2", "conditionId": "c2", "question": "Will BTC close above $102k?", "eventSlug": "btc-weekly", "volume": 18},
    ]

    def _fake_fetch_gamma_markets_with_params(params, page_size=500, max_pages=50):
        del page_size, max_pages
        if params.get("slug") == "btc-above-100k-on-friday":
            return [market_seed]
        if params.get("eventSlug") == "btc-weekly":
            return sibling_markets
        return []

    monkeypatch.setattr(pm, "_fetch_gamma_markets_with_params", _fake_fetch_gamma_markets_with_params)
    monkeypatch.setattr(pm, "_fetch_all_gamma_markets", lambda **kwargs: [])
    result = pm.fetch_markets_for_event_url("https://polymarket.com/market/btc-above-100k-on-friday")
    assert [market["id"] for market in result] == ["m1", "m2"]


def test_fetch_markets_for_event_url_invalid_sets_error() -> None:
    result = pm.fetch_markets_for_event_url("not-a-polymarket-link")
    assert result == []
    assert "Could not resolve an event slug/id" in pm.get_last_api_error()["message"]


def test_parse_market_prices_with_clob_tokens() -> None:
    market = {
        "tokens": [
            {"outcome": "Yes", "price": "0.55", "token_id": "yes-token"},
            {"outcome": "No", "price": "0.45", "token_id": "no-token"},
        ]
    }
    parsed = pm.parse_market_prices(market)
    assert parsed["yes_price"] == pytest.approx(0.55)
    assert parsed["no_price"] == pytest.approx(0.45)
    assert parsed["spread"] == pytest.approx(0.0)


def test_parse_market_prices_uses_midpoint_fallback(monkeypatch) -> None:
    monkeypatch.setattr(pm, "_fetch_token_probability", lambda token_id: 0.44)
    market = {"clobTokenIds": ["token-x"]}
    parsed = pm.parse_market_prices(market)
    assert parsed["yes_price"] == pytest.approx(0.44)
    assert parsed["no_price"] == pytest.approx(0.56)


def test_get_orderbook_uses_clob_client_first(monkeypatch) -> None:
    class _Client:
        def get_order_book(self, token_id):
            assert token_id == "token-1"
            return {"bids": [{"price": "0.49"}], "asks": [{"price": "0.51"}]}

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    orderbook = pm.get_orderbook("token-1")
    assert isinstance(orderbook, dict)
    assert len(orderbook["bids"]) == 1


def test_get_orderbook_rest_fallback_when_client_missing(monkeypatch) -> None:
    monkeypatch.setattr(pm, "ClobClient", None)

    def _fake_get(url, params=None, timeout=None):
        assert url.endswith("/book")
        assert params == {"token_id": "token-2"}
        assert timeout == pm.REQUEST_TIMEOUT_SECONDS
        return _FakeResponse(200, payload={"bids": [], "asks": []})

    monkeypatch.setattr(pm.requests, "get", _fake_get)
    orderbook = pm.get_orderbook("token-2")
    assert orderbook == {"bids": [], "asks": []}


def test_fetch_markets_rate_limit_sets_error(monkeypatch) -> None:
    class _Client:
        def get_simplified_markets(self):
            raise RuntimeError("429 rate limit")

    monkeypatch.setattr(pm, "ClobClient", lambda host, chain_id: _Client())
    monkeypatch.setattr(pm, "_request_json", lambda *args, **kwargs: None)
    monkeypatch.setattr(pm, "_fetch_gamma_markets", lambda **kwargs: [])
    markets = pm.fetch_markets()
    assert markets == []
    assert pm.get_last_api_error()["status_code"] == 429


def test_fetch_markets_falls_back_to_gamma_when_client_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(pm, "ClobClient", None)
    monkeypatch.setattr(pm, "_request_json", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pm,
        "_fetch_gamma_markets",
        lambda **kwargs: [{"id": "g1", "conditionId": "cg1", "question": "Will BTC rise?", "volume": 5000}],
    )

    markets = pm.fetch_markets(limit=10, offset=0, active=True, closed=False)
    assert len(markets) == 1
    assert markets[0]["id"] == "g1"
    assert pm.get_last_api_error()["message"] == ""


def test_filter_markets_empty_input_returns_empty() -> None:
    assert pm.filter_markets([], MarketFilter()) == []


def test_filter_markets_alias_expiry_and_keyword_matching(monkeypatch) -> None:
    fixed_now = datetime(2026, 2, 11, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pm, "_utc_now", lambda: fixed_now)

    markets = [
        {
            "condition_id": "c1",
            "question": "Will BITCOIN be above $100,000?",
            "description": "Crypto weekly market",
            "category": "Finance",
            "volume": 20000,
            "liquidity": 1500,
            "end_date_iso": "2026-02-12T12:00:00Z",
        },
        {
            "condition_id": "c2",
            "question": "Will ETH be above $4,000?",
            "description": "Alt market",
            "category": "Finance",
            "volume": 5000,
            "liquidity": 800,
            "endDate": "2026-02-20T12:00:00Z",
        },
    ]
    filters = MarketFilter(
        category="finance",
        search_query="bitcoin",
        asset_keywords=["bitcoin", "gold"],
        min_volume=1000,
        min_liquidity=500,
        expiry_type="this_week",
    )
    filtered = pm.filter_markets(markets, filters)
    assert [m["condition_id"] for m in filtered] == ["c1"]


def test_filter_markets_query_matches_ticker_alias(monkeypatch) -> None:
    fixed_now = datetime(2026, 2, 11, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pm, "_utc_now", lambda: fixed_now)
    markets = [
        {
            "condition_id": "c1",
            "question": "Will NVIDIA finish above $150 this week?",
            "description": "Tech stock weekly",
            "volume": 1000,
            "liquidity": 500,
            "endDate": "2026-02-12T12:00:00Z",
        }
    ]
    filtered = pm.filter_markets(
        markets,
        MarketFilter(search_query="nvda", expiry_type="this_week"),
    )
    assert [m["condition_id"] for m in filtered] == ["c1"]


def test_filter_presets_are_market_filters() -> None:
    assert set(FILTER_PRESETS.keys()) == {
        "Weekly Finance",
        "Weekly Crypto",
        "High Volume Finance",
        "Weekly Close Above",
        "All Active",
    }
    close_above = FILTER_PRESETS["Weekly Close Above"]
    assert close_above.expiry_type == "this_week"
    assert close_above.search_query == "week"
    assert all(keyword in close_above.asset_keywords for keyword in ["close", "above", "end", "finish", "week"])
    for preset in FILTER_PRESETS.values():
        assert isinstance(preset, MarketFilter)
