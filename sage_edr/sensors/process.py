"""Polling process sensor (psutil): detects child processes spawned during a trial. Real EDRs get
process-creation events from the kernel; here we poll the descendants of the experiment process,
which is exactly the set the simulators spawn."""
from __future__ import annotations

import os
import threading
import time

import psutil

from ..bus import EventBus


class ProcessSensor:
    def __init__(self, bus: EventBus, actor: str, poll_s: float = 0.03):
        self.bus = bus
        self.actor = actor
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen: set[int] = set()
        self._root = psutil.Process(os.getpid())

    def _scan(self) -> None:
        try:
            children = self._root.children(recursive=True)
        except psutil.Error:
            return
        for c in children:
            if c.pid in self._seen:
                continue
            self._seen.add(c.pid)
            try:
                name, ppid = c.name(), c.ppid()
            except psutil.Error:
                name, ppid = "", 0
            self.bus.emit("child_spawn", self.actor, sensor="proc", pid=c.pid, ppid=ppid,
                          pname=name, detail={"reason": "descendant process created"})

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._scan()
            time.sleep(self.poll_s)

    def start(self) -> "ProcessSensor":
        self._seen = {c.pid for c in self._root.children(recursive=True)}   # ignore pre-existing
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._scan()
