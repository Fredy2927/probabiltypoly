from __future__ import annotations

import copy
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from .polymarket_ws import PolymarketWebSocket

LOGGER = logging.getLogger("prob_finder")


class WebSocketManager:
    """Singleton websocket manager that survives Streamlit reruns."""

    _instance: Optional["WebSocketManager"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "WebSocketManager":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def _reset_instance_for_tests(cls) -> None:
        with cls._instance_lock:
            instance = cls._instance
            cls._instance = None
        if instance is not None:
            instance.disconnect()

    def __init__(self) -> None:
        self.ws: Optional[PolymarketWebSocket] = None
        self.prices: Dict[str, Dict[str, Any]] = {}
        self.price_lock = threading.Lock()
        self.connected = False
        self.subscribed_tokens: List[str] = []
        self.last_update_time: Dict[str, float] = {}
        self.update_counter = 0
        self._manager_lock = threading.Lock()

    def connect_and_subscribe(self, token_ids: List[str]) -> Optional[str]:
        normalized: List[str] = []
        seen = set()
        for token_id in token_ids:
            value = str(token_id or "").strip()
            if not value or value in seen:
                continue
            seen.add(value)
            normalized.append(value)
        if not normalized:
            return "No market tokens were found to subscribe."

        normalized_set = set(normalized)
        with self._manager_lock:
            same_tokens = normalized_set == set(self.subscribed_tokens)
            if same_tokens and self.connected and self.ws is not None:
                return None
            existing_ws = self.ws

        if existing_ws is not None:
            try:
                existing_ws.stop()
            except Exception:
                pass

        try:
            ws = PolymarketWebSocket()
            ws.on_price_update = self._handle_price_update
            ws.start()
            ws.subscribe(normalized)
        except Exception as exc:
            self.connected = False
            return f"Failed to start websocket connection: {exc}"

        for _ in range(5):
            if bool(getattr(ws, "connected", False)):
                break
            time.sleep(0.2)

        with self._manager_lock:
            self.ws = ws
            self.subscribed_tokens = list(normalized)
            self.connected = bool(getattr(ws, "connected", False))

        LOGGER.debug(
            "WS CONNECT | subscribing to %s tokens",
            len(normalized),
        )
        if self.connected:
            preview_ids = [token_id[:8] for token_id in normalized[:10]]
            LOGGER.debug("WS CONNECTED | tokens=%s | ids=%s", len(normalized), preview_ids)
        return None

    def _handle_price_update(self, token_id: str, price_data: Dict[str, Any]) -> None:
        token = str(token_id or "").strip()
        if not token:
            return
        now_ts = time.time()
        with self.price_lock:
            previous = dict(self.prices.get(token, {}))
            prev_price = self._pick_price(previous)
            new_payload = dict(price_data or {})
            new_payload["received_at"] = now_ts
            self.prices[token] = new_payload
            self.last_update_time[token] = now_ts
            self.update_counter += 1

        best_bid = self._to_float(price_data.get("best_bid")) if isinstance(price_data, dict) else None
        best_ask = self._to_float(price_data.get("best_ask")) if isinstance(price_data, dict) else None
        spread = None
        if best_bid is not None and best_ask is not None:
            spread = best_ask - best_bid
        LOGGER.debug(
            "WS PRICE | %s | bid=%s ask=%s | spread=%s",
            token[:8],
            f"{best_bid:.4f}" if best_bid is not None else "n/a",
            f"{best_ask:.4f}" if best_ask is not None else "n/a",
            f"{spread:.4f}" if spread is not None else "n/a",
        )

        new_price = self._pick_price(price_data if isinstance(price_data, dict) else {})
        if prev_price is not None and new_price is not None and abs(new_price - prev_price) > 0.01:
            LOGGER.debug(
                "WS MOVE | %s | $%.4f -> $%.4f | change=%+.4f",
                token[:8],
                prev_price,
                new_price,
                new_price - prev_price,
            )

    def get_latest_prices(self) -> Dict[str, Dict[str, Any]]:
        with self.price_lock:
            prices = copy.deepcopy(self.prices)
        if prices:
            return prices
        ws = self.ws
        if ws is not None and hasattr(ws, "get_latest_prices"):
            try:
                ws_prices = ws.get_latest_prices()
                if isinstance(ws_prices, dict):
                    return ws_prices
            except Exception:
                pass
        return {}

    def get_price(self, token_id: str) -> Optional[Dict[str, Any]]:
        token = str(token_id or "").strip()
        if not token:
            return None
        with self.price_lock:
            payload = self.prices.get(token)
            return dict(payload) if isinstance(payload, dict) else None

    def get_update_counter(self) -> int:
        with self.price_lock:
            return int(self.update_counter)

    def get_status(self) -> Dict[str, Any]:
        ws = self.ws
        ws_status: Dict[str, Any] = {}
        if ws is not None and hasattr(ws, "get_status"):
            try:
                raw = ws.get_status()
                if isinstance(raw, dict):
                    ws_status = dict(raw)
            except Exception:
                ws_status = {}
        with self.price_lock:
            price_count = len(self.prices)
            update_counter = int(self.update_counter)
        status: Dict[str, Any] = {
            "connected": bool(self.connected),
            "subscription_count": len(self.subscribed_tokens),
            "subscriptions": list(self.subscribed_tokens),
            "price_count": int(price_count),
            "update_counter": int(update_counter),
        }
        status.update(ws_status)
        return status

    def disconnect(self) -> None:
        ws = self.ws
        if ws is not None:
            try:
                ws.stop()
            except Exception:
                pass
        with self._manager_lock:
            self.connected = False
            self.ws = None
            self.subscribed_tokens = []
        with self.price_lock:
            self.prices = {}
            self.last_update_time = {}
            self.update_counter = 0
        LOGGER.debug("WS DISCONNECTED")

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _pick_price(self, payload: Dict[str, Any]) -> Optional[float]:
        if not isinstance(payload, dict):
            return None
        for key in ("last_trade_price", "price", "mid_price", "best_ask", "best_bid"):
            value = self._to_float(payload.get(key))
            if value is not None:
                return value
        return None
