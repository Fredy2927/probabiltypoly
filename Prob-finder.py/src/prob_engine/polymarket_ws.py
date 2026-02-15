from __future__ import annotations

import copy
import json
import logging
import os
import random
import ssl
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

try:
    import websocket
except Exception as exc:  # pragma: no cover - optional dependency
    websocket = None
    _WEBSOCKET_IMPORT_ERROR = str(exc)
else:
    _WEBSOCKET_IMPORT_ERROR = ""

try:
    import certifi
except Exception:  # pragma: no cover - optional dependency
    certifi = None

LOGGER = logging.getLogger(__name__)
WS_VERBOSE_LOG_ENABLED = (
    os.getenv("LIVE_WS_VERBOSE_LOG", "").strip().lower() in {"1", "true", "yes", "on"}
    or os.getenv("LIVE_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
)
if not WS_VERBOSE_LOG_ENABLED:
    LOGGER.setLevel(logging.WARNING)
WS_MARKET_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
WS_TICK_LOG_ENABLED = (
    os.getenv("POLYMARKET_WS_TICK_LOG", "").strip().lower() in {"1", "true", "yes", "on"}
    or os.getenv("LIVE_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
)
try:
    WS_TICK_LOG_INTERVAL_SECONDS = max(
        0.0,
        float(os.getenv("POLYMARKET_WS_TICK_LOG_INTERVAL_SECONDS", "0.25") or 0.25),
    )
except Exception:
    WS_TICK_LOG_INTERVAL_SECONDS = 0.25


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _safe_json_loads(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload
    if not isinstance(payload, str):
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _ws_debug(message: str, **fields: Any) -> None:
    del message, fields
    return


def _build_ssl_options() -> Dict[str, Any]:
    insecure = os.getenv("POLYMARKET_WS_INSECURE", "").strip().lower() in {"1", "true", "yes", "on"}
    if insecure:
        return {
            "cert_reqs": ssl.CERT_NONE,
            "check_hostname": False,
        }

    ca_bundle = os.getenv("POLYMARKET_WS_CA_BUNDLE", "").strip()
    if not ca_bundle and certifi is not None:
        try:
            ca_bundle = certifi.where()
        except Exception:
            ca_bundle = ""

    if ca_bundle:
        return {
            "cert_reqs": ssl.CERT_REQUIRED,
            "check_hostname": True,
            "ca_certs": ca_bundle,
        }
    return {}


class PolymarketWebSocket:
    """Polymarket CLOB market-channel websocket client with reconnect support."""

    def __init__(self) -> None:
        if websocket is None:
            message = "websocket-client package is unavailable. Install websocket-client to enable live updates."
            if _WEBSOCKET_IMPORT_ERROR:
                message = f"{message} ({_WEBSOCKET_IMPORT_ERROR})"
            raise ImportError(message)

        self.prices: Dict[str, Dict[str, Any]] = {}
        self.connected = False
        self.subscriptions: Set[str] = set()
        self._ws = None
        self._thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._retry_count = 0
        self._base_retry_delay = 5
        self._max_retries = 10
        self._max_retry_delay = 60
        self._ping_interval_seconds = int(os.getenv("POLYMARKET_WS_PING_SECONDS", "10") or 10)
        self._stale_timeout_seconds = int(os.getenv("POLYMARKET_WS_STALE_SECONDS", "45") or 45)
        self._sslopt = _build_ssl_options()
        self._insecure_tls = bool(self._sslopt.get("cert_reqs") == ssl.CERT_NONE)
        self._ca_bundle_path = str(self._sslopt.get("ca_certs", ""))
        self.last_error = ""
        self.last_close_status: Optional[int] = None
        self.last_close_msg = ""
        self.last_open_iso: Optional[str] = None
        self.last_event_iso: Optional[str] = None
        self._last_message_epoch = 0.0
        self.connection_attempts = 0
        self.message_counters: Dict[str, int] = {}
        self._subscription_sent = False
        self._last_subscribed_count = 0
        self._last_tick_log_ts_by_token: Dict[str, float] = {}
        self.on_price_update = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_forever_loop, daemon=True, name="polymarket-ws")
        self._thread.start()
        if self._keepalive_thread is None or not self._keepalive_thread.is_alive():
            self._keepalive_thread = threading.Thread(
                target=self._keepalive_loop,
                daemon=True,
                name="polymarket-ws-keepalive",
            )
            self._keepalive_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.connected = False
        self.last_event_iso = datetime.now(timezone.utc).isoformat()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        keepalive_thread = self._keepalive_thread
        if keepalive_thread is not None and keepalive_thread.is_alive():
            keepalive_thread.join(timeout=2.0)
        self._keepalive_thread = None

    def subscribe(self, token_ids: List[str]) -> None:
        normalized = {_normalize_text(token_id) for token_id in token_ids if _normalize_text(token_id)}
        if not normalized:
            return
        with self._lock:
            self.subscriptions.update(normalized)
            subscribed = sorted(self.subscriptions)
        _ws_debug("subscribe", requested=len(normalized), total=len(subscribed))

        if self.connected:
            self._send_subscribe_payloads(sorted(normalized), initial=False)
        else:
            self.start()
            # Allow on_open to send the full initial subscription payload.
            if self.connected:
                self._send_subscribe_payloads(subscribed, initial=False)

    def unsubscribe(self, token_ids: List[str]) -> None:
        normalized = {_normalize_text(token_id) for token_id in token_ids if _normalize_text(token_id)}
        if not normalized:
            return

        with self._lock:
            for token_id in normalized:
                self.subscriptions.discard(token_id)
            remaining = len(self.subscriptions)
        _ws_debug("unsubscribe", requested=len(normalized), remaining=remaining)

        if self.connected:
            payload = {"operation": "unsubscribe", "assets_ids": sorted(normalized)}
            self._send_json(payload)
            self._send_json({"type": "unsubscribe", "channel": "market", "assets_ids": sorted(normalized)})

    def get_latest_prices(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self.prices)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            subscriptions = sorted(self.subscriptions)
            price_count = len(self.prices)
            counters = dict(self.message_counters)
        now_ts = time.time()
        last_message_age_seconds = (
            (now_ts - float(self._last_message_epoch))
            if float(self._last_message_epoch) > 0
            else None
        )
        thread_alive = bool(self._thread is not None and self._thread.is_alive())
        keepalive_alive = bool(self._keepalive_thread is not None and self._keepalive_thread.is_alive())
        return {
            "connected": bool(self.connected),
            "thread_alive": thread_alive,
            "keepalive_thread_alive": keepalive_alive,
            "retry_count": int(self._retry_count),
            "max_retries": int(self._max_retries),
            "base_retry_delay": int(self._base_retry_delay),
            "max_retry_delay": int(self._max_retry_delay),
            "ping_interval_seconds": int(self._ping_interval_seconds),
            "stale_timeout_seconds": int(self._stale_timeout_seconds),
            "insecure_tls": bool(self._insecure_tls),
            "ca_bundle_path": self._ca_bundle_path,
            "last_message_age_seconds": last_message_age_seconds,
            "subscriptions": subscriptions,
            "subscription_count": len(subscriptions),
            "subscription_sent": bool(self._subscription_sent),
            "last_subscribed_count": int(self._last_subscribed_count),
            "price_count": price_count,
            "last_error": str(self.last_error or ""),
            "last_close_status": self.last_close_status,
            "last_close_msg": str(self.last_close_msg or ""),
            "last_open_iso": self.last_open_iso,
            "last_event_iso": self.last_event_iso,
            "connection_attempts": int(self.connection_attempts),
            "message_counters": counters,
        }

    def _run_forever_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._retry_count > self._max_retries:
                LOGGER.error("Polymarket websocket max reconnect retries reached (%s).", self._max_retries)
                self.connected = False
                self.last_event_iso = datetime.now(timezone.utc).isoformat()
                return

            self.connection_attempts += 1
            LOGGER.debug("Connecting to Polymarket websocket (attempt=%s).", self._retry_count + 1)
            self.last_event_iso = datetime.now(timezone.utc).isoformat()
            self._ws = websocket.WebSocketApp(
                WS_MARKET_URL,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
            )

            try:
                if self._sslopt:
                    self._ws.run_forever(ping_interval=20, ping_timeout=10, sslopt=self._sslopt)
                else:
                    self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                LOGGER.debug("Polymarket websocket run_forever failed: %s", exc)
                self.connected = False

            if self._stop_event.is_set():
                break

            self._retry_count += 1
            delay_seconds = min(
                float(self._base_retry_delay) * (2 ** max(0, self._retry_count - 1)),
                float(self._max_retry_delay),
            )
            jitter = random.uniform(0.0, 1.5)
            sleep_seconds = delay_seconds + jitter
            LOGGER.debug("WS DROPPED | reconnecting in %.2fs...", sleep_seconds)
            self.last_event_iso = datetime.now(timezone.utc).isoformat()
            time.sleep(sleep_seconds)

    def _keepalive_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.connected:
                ws = self._ws
                if ws is not None:
                    try:
                        ws.send("PING")
                        _ws_debug("ping_sent")
                    except Exception as exc:
                        self.last_error = str(exc)
                        _ws_debug("ping_failed", error=str(exc))
                if self._last_message_epoch > 0:
                    idle_seconds = time.time() - float(self._last_message_epoch)
                    if idle_seconds > float(self._stale_timeout_seconds):
                        LOGGER.debug(
                            "Polymarket websocket stale for %.2fs (threshold=%ss). Reconnecting.",
                            idle_seconds,
                            self._stale_timeout_seconds,
                        )
                        self.last_error = f"stale_connection_{idle_seconds:.2f}s"
                        stale_ws = self._ws
                        if stale_ws is not None:
                            try:
                                stale_ws.close()
                            except Exception:
                                pass
                        self.connected = False
            time.sleep(max(1, int(self._ping_interval_seconds)))

    def _send_subscribe_payloads(self, token_ids: List[str], *, initial: bool) -> None:
        if not token_ids:
            return
        self._subscription_sent = True
        self._last_subscribed_count = len(token_ids)
        LOGGER.debug(
            "Polymarket websocket subscription sent: subscribed=%s count=%s",
            "yes",
            len(token_ids),
        )
        # Try multiple documented/subtle variants to maximize compatibility.
        if initial:
            self._send_json({"type": "market", "assets_ids": token_ids})
        self._send_json({"operation": "subscribe", "assets_ids": token_ids})
        self._send_json({"type": "subscribe", "channel": "market", "assets_ids": token_ids})
        # Some deployments accept single-asset market payloads.
        for token_id in token_ids[:20]:
            self._send_json({"type": "market", "assets_id": token_id})

    def _send_json(self, payload: Dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            _ws_debug("send", payload=payload)
            ws.send(json.dumps(payload))
        except Exception as exc:
            LOGGER.debug("Failed to send websocket payload: %s", exc)

    def _upsert_price_record(
        self,
        token_id: str,
        *,
        best_bid: Optional[float] = None,
        best_ask: Optional[float] = None,
        mid_price: Optional[float] = None,
        last_trade_price: Optional[float] = None,
        timestamp: Optional[Any] = None,
    ) -> None:
        token = _normalize_text(token_id)
        if not token:
            return

        now_iso = datetime.now(timezone.utc).isoformat()
        now_ts = time.time()
        callback_payload: Optional[Dict[str, Any]] = None
        with self._lock:
            current = dict(self.prices.get(token, {}))
            previous = dict(current)

            if best_bid is not None:
                current["best_bid"] = best_bid
            if best_ask is not None:
                current["best_ask"] = best_ask
            if mid_price is not None:
                current["mid_price"] = mid_price
            if last_trade_price is not None:
                current["last_trade_price"] = last_trade_price

            effective_bid = _to_float(current.get("best_bid"))
            effective_ask = _to_float(current.get("best_ask"))
            if effective_bid is not None and effective_ask is not None:
                current["spread"] = effective_ask - effective_bid
                current["mid_price"] = (effective_bid + effective_ask) / 2.0
            else:
                current.setdefault("spread", None)
                current.setdefault("mid_price", current.get("mid_price"))

            current["timestamp"] = timestamp if timestamp is not None else current.get("timestamp")
            current["last_update"] = now_iso
            self.prices[token] = current
            self.last_event_iso = now_iso
            callback_payload = dict(current)

            if WS_TICK_LOG_ENABLED:
                last_tick_log_ts = float(self._last_tick_log_ts_by_token.get(token, 0.0))
                should_log_tick = (now_ts - last_tick_log_ts) >= float(WS_TICK_LOG_INTERVAL_SECONDS)
                if should_log_tick:
                    changed = any(
                        _to_float(previous.get(key)) != _to_float(current.get(key))
                        for key in ("best_bid", "best_ask", "mid_price", "last_trade_price", "spread")
                    )
                    if changed:
                        self._last_tick_log_ts_by_token[token] = now_ts
                        LOGGER.debug(
                            "WS tick token=%s bid=%s ask=%s spread=%s last=%s",
                            token[:12],
                            (
                                f"{float(_to_float(current.get('best_bid'))):.4f}"
                                if _to_float(current.get("best_bid")) is not None
                                else "n/a"
                            ),
                            (
                                f"{float(_to_float(current.get('best_ask'))):.4f}"
                                if _to_float(current.get("best_ask")) is not None
                                else "n/a"
                            ),
                            (
                                f"{float(_to_float(current.get('spread'))):.4f}"
                                if _to_float(current.get("spread")) is not None
                                else "n/a"
                            ),
                            (
                                f"{float(_to_float(current.get('last_trade_price'))):.4f}"
                                if _to_float(current.get("last_trade_price")) is not None
                                else "n/a"
                            ),
                        )
            prev_price = _to_float(previous.get("last_trade_price")) or _to_float(previous.get("mid_price"))
            new_price = _to_float(current.get("last_trade_price")) or _to_float(current.get("mid_price"))
            if prev_price is not None and new_price is not None and abs(float(new_price) - float(prev_price)) > 0.01:
                LOGGER.debug(
                    "WS MOVE | %s | $%.4f -> $%.4f | change=%+.4f",
                    token[:8],
                    float(prev_price),
                    float(new_price),
                    float(new_price) - float(prev_price),
                )
        _ws_debug(
            "price_update",
            token_id=token,
            best_bid=current.get("best_bid"),
            best_ask=current.get("best_ask"),
            spread=current.get("spread"),
            mid=current.get("mid_price"),
            last_trade=current.get("last_trade_price"),
        )
        LOGGER.debug(
            "WS PRICE | %s | bid=%s ask=%s | spread=%s",
            token[:8],
            (
                f"{float(_to_float(current.get('best_bid'))):.4f}"
                if _to_float(current.get("best_bid")) is not None
                else "n/a"
            ),
            (
                f"{float(_to_float(current.get('best_ask'))):.4f}"
                if _to_float(current.get("best_ask")) is not None
                else "n/a"
            ),
            (
                f"{float(_to_float(current.get('spread'))):.4f}"
                if _to_float(current.get("spread")) is not None
                else "n/a"
            ),
        )
        callback = self.on_price_update
        if callable(callback) and callback_payload is not None:
            try:
                callback(token, callback_payload)
            except Exception as exc:
                LOGGER.debug("Websocket price callback failed: %s", exc)

    def _extract_best_levels(self, payload: Dict[str, Any]) -> Dict[str, Optional[float]]:
        bids = payload.get("bids") if isinstance(payload.get("bids"), list) else payload.get("buys")
        asks = payload.get("asks") if isinstance(payload.get("asks"), list) else payload.get("sells")

        best_bid: Optional[float] = None
        best_ask: Optional[float] = None

        if isinstance(bids, list):
            for level in bids:
                if isinstance(level, dict):
                    candidate = _to_float(level.get("price"))
                elif isinstance(level, (list, tuple)) and level:
                    candidate = _to_float(level[0])
                else:
                    candidate = None
                if candidate is None:
                    continue
                if best_bid is None or candidate > best_bid:
                    best_bid = candidate

        if isinstance(asks, list):
            for level in asks:
                if isinstance(level, dict):
                    candidate = _to_float(level.get("price"))
                elif isinstance(level, (list, tuple)) and level:
                    candidate = _to_float(level[0])
                else:
                    candidate = None
                if candidate is None:
                    continue
                if best_ask is None or candidate < best_ask:
                    best_ask = candidate

        return {"best_bid": best_bid, "best_ask": best_ask}

    def _handle_payload_item(self, payload: Dict[str, Any]) -> None:
        event_type = _normalize_text(payload.get("event_type") or payload.get("type") or payload.get("event")).lower()
        token_id = _normalize_text(payload.get("asset_id") or payload.get("token_id") or payload.get("market"))
        timestamp = payload.get("timestamp")
        _ws_debug("message_item", event_type=event_type, token_id=token_id)
        with self._lock:
            key = event_type or "unknown"
            self.message_counters[key] = int(self.message_counters.get(key, 0)) + 1

        if event_type == "book":
            best = self._extract_best_levels(payload)
            self._upsert_price_record(token_id, best_bid=best.get("best_bid"), best_ask=best.get("best_ask"), timestamp=timestamp)
            return

        if event_type == "best_bid_ask":
            self._upsert_price_record(
                token_id,
                best_bid=_to_float(payload.get("best_bid") or payload.get("bid")),
                best_ask=_to_float(payload.get("best_ask") or payload.get("ask")),
                timestamp=timestamp,
            )
            return

        if event_type == "last_trade_price":
            self._upsert_price_record(
                token_id,
                last_trade_price=_to_float(payload.get("price") or payload.get("last_trade_price") or payload.get("last")),
                timestamp=timestamp,
            )
            return

        if event_type == "price_change":
            changes = payload.get("price_changes")
            if isinstance(changes, list):
                for change in changes:
                    if not isinstance(change, dict):
                        continue
                    change_token = _normalize_text(
                        change.get("asset_id") or change.get("token_id") or token_id
                    )
                    self._upsert_price_record(
                        change_token,
                        best_bid=_to_float(change.get("best_bid") or change.get("bid")),
                        best_ask=_to_float(change.get("best_ask") or change.get("ask")),
                        last_trade_price=_to_float(change.get("price") or change.get("last_trade_price")),
                        timestamp=change.get("timestamp") or timestamp,
                    )
                return

            # Legacy fallback shape where the payload itself carries the updates.
            self._upsert_price_record(
                token_id,
                best_bid=_to_float(payload.get("best_bid") or payload.get("bid")),
                best_ask=_to_float(payload.get("best_ask") or payload.get("ask")),
                last_trade_price=_to_float(payload.get("price") or payload.get("last_trade_price")),
                timestamp=timestamp,
            )
            return

        # Generic fallback handling for uncommon payload shapes.
        if token_id:
            self._upsert_price_record(
                token_id,
                best_bid=_to_float(payload.get("best_bid") or payload.get("bid")),
                best_ask=_to_float(payload.get("best_ask") or payload.get("ask")),
                last_trade_price=_to_float(payload.get("price") or payload.get("last_trade_price")),
                timestamp=timestamp,
            )

    def _on_message(self, ws, message) -> None:  # noqa: ANN001
        del ws
        self._last_message_epoch = time.time()
        if isinstance(message, str):
            upper = message.strip().upper()
            if upper == "PONG":
                _ws_debug("pong_received")
                return
            if upper == "PING":
                _ws_debug("ping_received")
                sender = self._ws
                if sender is not None:
                    try:
                        sender.send("PONG")
                    except Exception:
                        pass
                return
        payload = _safe_json_loads(message)
        if payload is None:
            return
        _ws_debug("message_received", payload_type=type(payload).__name__)
        self.last_event_iso = datetime.now(timezone.utc).isoformat()

        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, list):
                for item in data:
                    item_dict = item if isinstance(item, dict) else None
                    if item_dict is not None:
                        self._handle_payload_item(item_dict)
                return
            self._handle_payload_item(payload)
            return

        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    self._handle_payload_item(item)

    def _on_error(self, ws, error) -> None:  # noqa: ANN001
        del ws
        LOGGER.debug("Polymarket websocket error: %s", error)
        self.connected = False
        self.last_error = str(error)
        self.last_event_iso = datetime.now(timezone.utc).isoformat()

    def _on_close(self, ws, close_status, close_msg) -> None:  # noqa: ANN001
        del ws
        LOGGER.debug("Polymarket websocket closed (status=%s, msg=%s).", close_status, close_msg)
        self.connected = False
        self.last_close_status = close_status if isinstance(close_status, int) else None
        self.last_close_msg = str(close_msg or "")
        self.last_event_iso = datetime.now(timezone.utc).isoformat()

    def _on_open(self, ws) -> None:  # noqa: ANN001
        del ws
        was_reconnecting = self._retry_count > 0
        self.connected = True
        self._retry_count = 0
        self.last_error = ""
        self.last_open_iso = datetime.now(timezone.utc).isoformat()
        self.last_event_iso = self.last_open_iso
        self._last_message_epoch = time.time()
        LOGGER.debug("Polymarket websocket connected.")
        if was_reconnecting:
            LOGGER.debug("WS RECONNECTED | tokens=%s", len(self.subscriptions))
        with self._lock:
            token_ids = sorted(self.subscriptions)
        if token_ids:
            self._send_subscribe_payloads(token_ids, initial=True)
        else:
            LOGGER.debug("Polymarket websocket subscription sent: subscribed=%s count=0", "no")
