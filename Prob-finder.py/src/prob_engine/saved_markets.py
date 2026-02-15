from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

PathLike = Union[str, Path]
DEFAULT_SAVED_MARKETS_FILE = Path("saved_markets.json")


def _parse_iso(value: Any) -> datetime:
    text = str(value or "").strip()
    if not text:
        return datetime.min
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min


def sort_saved_markets(markets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        [dict(item) for item in markets if isinstance(item, dict)],
        key=lambda item: (
            _parse_iso(item.get("last_used")),
            _parse_iso(item.get("created")),
        ),
        reverse=True,
    )


def _write_saved_markets(markets: List[Dict[str, Any]], path: Path) -> None:
    ordered = sort_saved_markets(markets)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(ordered, handle, indent=2)
    os.replace(tmp_path, path)


def load_saved_markets(path: PathLike = DEFAULT_SAVED_MARKETS_FILE) -> List[Dict[str, Any]]:
    path_obj = Path(path)
    if not path_obj.exists():
        return []
    try:
        raw_text = path_obj.read_text(encoding="utf-8")
    except OSError:
        return []
    if not raw_text.strip():
        return []
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return sort_saved_markets([item for item in data if isinstance(item, dict)])


def save_market(market: Dict[str, Any], path: PathLike = DEFAULT_SAVED_MARKETS_FILE) -> None:
    path_obj = Path(path)
    markets = load_saved_markets(path_obj)
    candidate = dict(market)
    candidate_id = str(candidate.get("id", "")).strip()
    candidate_label = str(candidate.get("label", "")).strip()
    candidate_url = str(candidate.get("url", "")).strip()

    updated: List[Dict[str, Any]] = []
    replaced = False
    for existing in markets:
        existing_id = str(existing.get("id", "")).strip()
        existing_label = str(existing.get("label", "")).strip()
        existing_url = str(existing.get("url", "")).strip()
        same_id = bool(candidate_id and existing_id and candidate_id == existing_id)
        same_label_url = bool(candidate_label and candidate_url and existing_label == candidate_label and existing_url == candidate_url)
        if same_id or same_label_url:
            merged = dict(existing)
            merged.update(candidate)
            if not str(merged.get("id", "")).strip() and existing_id:
                merged["id"] = existing_id
            if not str(merged.get("created", "")).strip() and str(existing.get("created", "")).strip():
                merged["created"] = existing.get("created")
            updated.append(merged)
            replaced = True
        else:
            updated.append(existing)

    if not replaced:
        updated.append(candidate)

    _write_saved_markets(updated, path_obj)


def delete_market(market_id: str, path: PathLike = DEFAULT_SAVED_MARKETS_FILE) -> None:
    path_obj = Path(path)
    target_id = str(market_id or "").strip()
    markets = load_saved_markets(path_obj)
    updated = [market for market in markets if str(market.get("id", "")).strip() != target_id]
    _write_saved_markets(updated, path_obj)


def update_last_used(
    market_id: str,
    path: PathLike = DEFAULT_SAVED_MARKETS_FILE,
    *,
    timestamp: Optional[str] = None,
) -> None:
    path_obj = Path(path)
    target_id = str(market_id or "").strip()
    next_last_used = str(timestamp or datetime.now().isoformat(timespec="seconds"))
    markets = load_saved_markets(path_obj)
    updated: List[Dict[str, Any]] = []
    for market in markets:
        market_copy = dict(market)
        if str(market_copy.get("id", "")).strip() == target_id:
            market_copy["last_used"] = next_last_used
        updated.append(market_copy)
    _write_saved_markets(updated, path_obj)

