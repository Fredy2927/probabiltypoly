from __future__ import annotations

import threading

import src.prob_engine.ws_manager as ws_manager_module


class _FakeWebSocket:
    instances = []

    def __init__(self) -> None:
        self.connected = True
        self.started = False
        self.stopped = False
        self.subscriptions = []
        self.on_price_update = None
        _FakeWebSocket.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True
        self.connected = False

    def subscribe(self, token_ids):
        self.subscriptions.append(list(token_ids))

    def get_status(self):
        return {
            "connected": self.connected,
            "subscription_count": len(self.subscriptions[-1]) if self.subscriptions else 0,
        }

    def get_latest_prices(self):
        return {}


def _reset_manager(monkeypatch) -> ws_manager_module.WebSocketManager:
    monkeypatch.setattr(ws_manager_module, "PolymarketWebSocket", _FakeWebSocket)
    _FakeWebSocket.instances = []
    ws_manager_module.WebSocketManager._reset_instance_for_tests()
    return ws_manager_module.WebSocketManager.get_instance()


def test_singleton_behavior(monkeypatch) -> None:
    manager_a = _reset_manager(monkeypatch)
    manager_b = ws_manager_module.WebSocketManager.get_instance()
    assert manager_a is manager_b


def test_connect_and_subscribe_idempotency(monkeypatch) -> None:
    manager = _reset_manager(monkeypatch)

    assert manager.connect_and_subscribe(["a", "b"]) is None
    assert len(_FakeWebSocket.instances) == 1
    first = _FakeWebSocket.instances[0]
    assert first.started is True
    assert first.subscriptions[-1] == ["a", "b"]

    assert manager.connect_and_subscribe(["b", "a"]) is None
    assert len(_FakeWebSocket.instances) == 1
    assert first.stopped is False

    assert manager.connect_and_subscribe(["a", "c"]) is None
    assert len(_FakeWebSocket.instances) == 2
    assert first.stopped is True


def test_price_store_thread_safety(monkeypatch) -> None:
    manager = _reset_manager(monkeypatch)
    manager.connect_and_subscribe(["token-1"])

    def _worker(start: int) -> None:
        for offset in range(200):
            value = float(start + offset) / 1000.0
            manager._handle_price_update(
                "token-1",
                {
                    "best_bid": value,
                    "best_ask": value + 0.01,
                    "mid_price": value + 0.005,
                    "last_trade_price": value + 0.004,
                },
            )

    threads = [threading.Thread(target=_worker, args=(idx * 10,)) for idx in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    latest = manager.get_latest_prices()
    assert "token-1" in latest
    assert "received_at" in latest["token-1"]
    assert manager.get_update_counter() == 1000


def test_get_latest_prices_returns_expected_format(monkeypatch) -> None:
    manager = _reset_manager(monkeypatch)
    manager.connect_and_subscribe(["token-2"])
    manager._handle_price_update(
        "token-2",
        {
            "best_bid": 0.41,
            "best_ask": 0.43,
            "mid_price": 0.42,
            "last_trade_price": 0.425,
        },
    )

    latest = manager.get_latest_prices()
    assert isinstance(latest, dict)
    assert isinstance(latest["token-2"], dict)
    assert latest["token-2"]["best_bid"] == 0.41
    assert latest["token-2"]["best_ask"] == 0.43


def test_disconnect_cleanup(monkeypatch) -> None:
    manager = _reset_manager(monkeypatch)
    manager.connect_and_subscribe(["token-3"])
    manager._handle_price_update("token-3", {"best_bid": 0.5, "best_ask": 0.52, "mid_price": 0.51})
    assert manager.connected is True
    assert manager.get_latest_prices()

    manager.disconnect()

    assert manager.connected is False
    assert manager.subscribed_tokens == []
    assert manager.get_latest_prices() == {}

