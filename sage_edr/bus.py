"""Thread-safe endpoint event bus. Sensors emit canonical EndpointEvents here; the monitoring
step drains them. Mirrors the LabSensor collector in SAGE-IDS."""
from __future__ import annotations

import threading
import time
from typing import Any

from .schemas import EndpointEvent


class EventBus:
    def __init__(self) -> None:
        self._events: list[EndpointEvent] = []
        self._lock = threading.Lock()

    def emit(self, kind: str, actor: str, *, ts: float | None = None, sensor: str = "",
             data_origin: str = "live_host", **fields: Any) -> None:
        ev = EndpointEvent(ts=ts if ts is not None else time.time(), kind=kind, actor=actor,
                           sensor=sensor, data_origin=data_origin, **fields)
        with self._lock:
            self._events.append(ev)

    def emit_event(self, ev: EndpointEvent) -> None:
        with self._lock:
            self._events.append(ev)

    def drain(self) -> list[EndpointEvent]:
        with self._lock:
            out, self._events = self._events, []
        return out

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
