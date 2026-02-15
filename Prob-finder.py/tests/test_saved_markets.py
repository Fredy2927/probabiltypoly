from __future__ import annotations

import json
from pathlib import Path

from src.prob_engine.saved_markets import delete_market, load_saved_markets, save_market


def _market(
    *,
    market_id: str,
    label: str,
    url: str,
    last_used: str,
    created: str,
) -> dict:
    return {
        "id": market_id,
        "label": label,
        "url": url,
        "iv_inputs": {"c1": 35.0},
        "asset_ticker": "GLD",
        "max_distance_pct": 15,
        "last_used": last_used,
        "created": created,
    }


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "saved_markets.json"
    market = _market(
        market_id="m1",
        label="Gold weekly above $3000",
        url="https://polymarket.com/event/gold-weekly",
        last_used="2025-02-16T14:30:00",
        created="2025-02-16T10:00:00",
    )
    save_market(market, path)

    loaded = load_saved_markets(path)
    assert len(loaded) == 1
    assert loaded[0]["id"] == "m1"
    assert loaded[0]["label"] == "Gold weekly above $3000"
    assert loaded[0]["iv_inputs"]["c1"] == 35.0


def test_delete_removes_correct_market(tmp_path: Path) -> None:
    path = tmp_path / "saved_markets.json"
    save_market(
        _market(
            market_id="keep",
            label="Keep",
            url="https://polymarket.com/event/keep",
            last_used="2025-02-16T14:30:00",
            created="2025-02-16T10:00:00",
        ),
        path,
    )
    save_market(
        _market(
            market_id="delete",
            label="Delete",
            url="https://polymarket.com/event/delete",
            last_used="2025-02-16T14:40:00",
            created="2025-02-16T10:05:00",
        ),
        path,
    )

    delete_market("delete", path)
    loaded = load_saved_markets(path)
    assert [row["id"] for row in loaded] == ["keep"]


def test_sort_by_last_used_descending(tmp_path: Path) -> None:
    path = tmp_path / "saved_markets.json"
    payload = [
        _market(
            market_id="older",
            label="Older",
            url="https://polymarket.com/event/older",
            last_used="2025-02-16T08:00:00",
            created="2025-02-16T07:00:00",
        ),
        _market(
            market_id="newer",
            label="Newer",
            url="https://polymarket.com/event/newer",
            last_used="2025-02-16T12:00:00",
            created="2025-02-16T11:00:00",
        ),
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_saved_markets(path)
    assert [row["id"] for row in loaded] == ["newer", "older"]


def test_empty_file_handling(tmp_path: Path) -> None:
    path = tmp_path / "saved_markets.json"
    path.write_text("", encoding="utf-8")
    assert load_saved_markets(path) == []


def test_duplicate_save_handling_updates_existing_market(tmp_path: Path) -> None:
    path = tmp_path / "saved_markets.json"
    save_market(
        _market(
            market_id="dup",
            label="Gold",
            url="https://polymarket.com/event/gold",
            last_used="2025-02-16T10:00:00",
            created="2025-02-16T09:00:00",
        ),
        path,
    )
    save_market(
        {
            **_market(
                market_id="dup",
                label="Gold Updated",
                url="https://polymarket.com/event/gold",
                last_used="2025-02-16T11:00:00",
                created="2025-02-16T09:00:00",
            ),
            "iv_inputs": {"c1": 42.0},
        },
        path,
    )

    loaded = load_saved_markets(path)
    assert len(loaded) == 1
    assert loaded[0]["id"] == "dup"
    assert loaded[0]["label"] == "Gold Updated"
    assert loaded[0]["iv_inputs"]["c1"] == 42.0

