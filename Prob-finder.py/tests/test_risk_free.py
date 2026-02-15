import json

import pytest

from src.prob_engine import resolve_risk_free_rate, select_rate_from_yields
import src.prob_engine.risk_free as rf_module


def _sample_yields_decimal():
    return {
        "^IRX": 0.045,
        "^FVX": 0.041,
        "^TNX": 0.043,
        "^TYX": 0.044,
    }


def _sample_yields_percent():
    return {k: v * 100.0 for k, v in _sample_yields_decimal().items()}


def test_select_rate_uses_irx_for_short_horizon() -> None:
    rate, symbol, _, _ = select_rate_from_yields(1.0 / 365.25, _sample_yields_decimal())
    assert symbol == "^IRX"
    assert rate == pytest.approx(0.045)


def test_select_rate_interpolates_for_one_year_bucket() -> None:
    rate, symbol, _, _ = select_rate_from_yields(0.75, _sample_yields_decimal())
    assert symbol == "^IRX->^FVX"
    assert 0.041 < rate < 0.045


def test_select_rate_interpolates_between_five_and_ten_year() -> None:
    rate, symbol, _, _ = select_rate_from_yields(7.0, _sample_yields_decimal())
    assert symbol == "^FVX->^TNX"
    assert 0.041 < rate < 0.043


def test_manual_mode_returns_manual_rate() -> None:
    result = resolve_risk_free_rate(t_years=0.25, auto_fetch=False, manual_rate_decimal=0.0375)
    assert result.source == "manual"
    assert result.rate_decimal == pytest.approx(0.0375)


def test_auto_mode_uses_fetch_and_populates_cache(monkeypatch, tmp_path) -> None:
    rf_module._MEMORY_CACHE.clear()
    monkeypatch.setattr(rf_module, "fetch_treasury_yields_percent", lambda: _sample_yields_percent())
    cache_path = tmp_path / "risk_free_cache.json"

    result = resolve_risk_free_rate(
        t_years=0.1,
        auto_fetch=True,
        manual_rate_decimal=0.03,
        cache_path=cache_path,
        ttl_seconds=6 * 3600,
    )

    assert result.source == "live"
    assert result.rate_decimal == pytest.approx(0.045)
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert "fetched_at" in payload
    assert payload["yields_percent"]["^IRX"] == pytest.approx(4.5)


def test_auto_mode_falls_back_to_cache_file(monkeypatch, tmp_path) -> None:
    rf_module._MEMORY_CACHE.clear()
    cache_path = tmp_path / "risk_free_cache.json"
    cache_payload = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "yields_percent": _sample_yields_percent(),
    }
    cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")

    def _raise_fetch():
        raise RuntimeError("network down")

    monkeypatch.setattr(rf_module, "fetch_treasury_yields_percent", _raise_fetch)

    result = resolve_risk_free_rate(
        t_years=0.1,
        auto_fetch=True,
        manual_rate_decimal=0.03,
        cache_path=cache_path,
        ttl_seconds=6 * 3600,
    )

    assert result.source == "file_cache"
    assert result.rate_decimal == pytest.approx(0.045)
    assert "Could not fetch risk-free rate" in result.warning
