from __future__ import annotations

import pytest

import src.prob_engine.polymarket_live as pml


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


def test_parse_polymarket_url_event_only() -> None:
    parsed = pml.parse_polymarket_url("https://polymarket.com/event/btc-weekly")
    assert parsed["event_slug"] == "btc-weekly"
    assert parsed["market_slug"] is None
    assert parsed["market_id"] is None


def test_parse_polymarket_url_event_and_market() -> None:
    parsed = pml.parse_polymarket_url("https://polymarket.com/event/btc-weekly/btc-above-100k")
    assert parsed["event_slug"] == "btc-weekly"
    assert parsed["market_slug"] == "btc-above-100k"
    assert parsed["market_id"] is None


def test_parse_polymarket_url_markets_id() -> None:
    parsed = pml.parse_polymarket_url("https://polymarket.com/markets/0xabc123")
    assert parsed["event_slug"] is None
    assert parsed["market_slug"] is None
    assert parsed["market_id"] == "0xabc123"


def test_parse_polymarket_url_invalid_raises() -> None:
    with pytest.raises(ValueError):
        pml.parse_polymarket_url("https://example.com/event/abc")


@pytest.mark.parametrize(
    "question,expected_target,expected_direction",
    [
        ("Bitcoin above $100,000", 100000.0, "above"),
        ("Will BTC hit $105k", 105000.0, "touch"),
        ("ETH above $4,000", 4000.0, "above"),
        ("Gold above $3,000", 3000.0, "above"),
        ("SPY above 600", 600.0, "above"),
    ],
)
def test_extract_target_price_examples(question: str, expected_target: float, expected_direction: str) -> None:
    parsed = pml.extract_target_price(question)
    assert parsed["parse_success"] is True
    assert parsed["target_price"] == pytest.approx(expected_target)
    assert parsed["direction"] == expected_direction


def test_extract_target_price_unparseable() -> None:
    parsed = pml.extract_target_price("Who wins the election?")
    assert parsed["parse_success"] is False
    assert parsed["target_price"] is None
    assert parsed["direction"] is None


def test_fetch_orderbook_parses_and_sorts(monkeypatch) -> None:
    def _fake_get(url, params=None, timeout=None):
        assert url.endswith("/book")
        assert params == {"token_id": "token-1"}
        assert timeout == pml.REQUEST_TIMEOUT_SECONDS
        return _FakeResponse(
            200,
            {
                "bids": [
                    {"price": "0.58", "size": "1100"},
                    {"price": "0.59", "size": "950"},
                    {"price": "0.57", "size": "400"},
                ],
                "asks": [
                    {"price": "0.61", "size": "1200"},
                    {"price": "0.62", "size": "500"},
                    {"price": "0.60", "size": "800"},
                ],
            },
        )

    monkeypatch.setattr(pml.requests, "get", _fake_get)
    orderbook = pml.fetch_orderbook("token-1")

    assert orderbook["best_bid"] == pytest.approx(0.59)
    assert orderbook["best_ask"] == pytest.approx(0.60)
    assert orderbook["spread"] == pytest.approx(0.01)
    assert orderbook["mid_price"] == pytest.approx(0.595)
    assert orderbook["bids"][0]["price"] == pytest.approx(0.59)
    assert orderbook["asks"][0]["price"] == pytest.approx(0.60)


def test_fetch_orderbook_missing_side_returns_none_fields(monkeypatch) -> None:
    def _fake_get(url, params=None, timeout=None):
        del url, params, timeout
        return _FakeResponse(200, {"bids": [{"price": "0.40", "size": "50"}], "asks": []})

    monkeypatch.setattr(pml.requests, "get", _fake_get)
    orderbook = pml.fetch_orderbook("token-2")

    assert orderbook["best_bid"] == pytest.approx(0.40)
    assert orderbook["best_ask"] is None
    assert orderbook["spread"] is None
    assert orderbook["mid_price"] is None


def test_fetch_event_markets_normalizes_nested_markets(monkeypatch) -> None:
    def _fake_get(url, params=None, timeout=None):
        del timeout
        if url.endswith("/events"):
            assert params == {"slug": "btc-weekly"}
            return _FakeResponse(
                200,
                [
                    {
                        "title": "BTC Weekly",
                        "slug": "btc-weekly",
                        "markets": [
                            {
                                "question": "Will BTC be above $100,000?",
                                "conditionId": "cond-1",
                                "outcomes": ["Yes", "No"],
                                "outcomePrices": ["0.61", "0.39"],
                                "tokens": [
                                    {"token_id": "yes-1", "outcome": "Yes"},
                                    {"token_id": "no-1", "outcome": "No"},
                                ],
                                "endDate": "2026-02-20T00:00:00Z",
                                "active": True,
                                "volume": "12345",
                                "liquidity": "456",
                            }
                        ],
                    }
                ],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(pml.requests, "get", _fake_get)
    data = pml.fetch_event_markets("btc-weekly")

    assert data["event_title"] == "BTC Weekly"
    assert data["event_slug"] == "btc-weekly"
    assert len(data["markets"]) == 1
    market = data["markets"][0]
    assert market["condition_id"] == "cond-1"
    assert market["yes_price"] == pytest.approx(0.61)
    assert market["no_price"] == pytest.approx(0.39)
    assert market["tokens"][0]["token_id"] == "yes-1"


def test_fetch_event_markets_fallback_resolves_market_slug(monkeypatch) -> None:
    def _fake_get(url, params=None, timeout=None):
        del timeout
        if url.endswith("/events") and params == {"slug": "btc-above-100k"}:
            return _FakeResponse(200, [])
        if url.endswith("/markets") and params == {"slug": "btc-above-100k"}:
            return _FakeResponse(200, [{"slug": "btc-above-100k", "eventSlug": "btc-weekly"}])
        if url.endswith("/events") and params == {"slug": "btc-weekly"}:
            return _FakeResponse(200, [{"title": "BTC Weekly", "slug": "btc-weekly", "markets": []}])
        return _FakeResponse(200, [])

    monkeypatch.setattr(pml.requests, "get", _fake_get)
    data = pml.fetch_event_markets("btc-above-100k")

    assert data["event_slug"] == "btc-weekly"
    assert data["markets"] == []
