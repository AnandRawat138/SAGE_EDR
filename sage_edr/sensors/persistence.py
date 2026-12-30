"""Persistence sensor: detects new autorun entries -- files dropped into the sandbox 'startup'
folder and values written under the removable HKCU lab key. Both are classic persistence tells
(ATT&CK T1547). Registry polling is skipped gracefully where winreg is unavailable."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from ..bus import EventBus
from ..security import LAB_REG_SUBKEY


class PersistenceSensor:
    def __init__(self, sandbox_root: Path, bus: EventBus, actor: str, poll_s: float = 0.05):
        self.startup = Path(sandbox_root) / "startup"
        self.bus = bus
        self.actor = actor
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen_files: set[str] = set()
        self._seen_reg: set[str] = set()

    def _scan_startup(self) -> None:
        if not self.startup.exists():
            return
        for p in self.startup.iterdir():
            if p.is_file() and str(p) not in self._seen_files:
                self._seen_files.add(str(p))
                self.bus.emit("startup_write", self.actor, sensor="persist", path=str(p))

    def _scan_registry(self) -> None:
        try:
            import winreg
        except ImportError:
            return
        try:
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, LAB_REG_SUBKEY + r"\Run")
        except OSError:
            return
        try:
            i = 0
            while True:
                try:
                    name, _val, _t = winreg.EnumValue(key, i)
                except OSError:
                    break
                full = rf"HKCU\{LAB_REG_SUBKEY}\Run\{name}"
                if full not in self._seen_reg:
                    self._seen_reg.add(full)
                    self.bus.emit("reg_write", self.actor, sensor="persist", path=full)
                i += 1
        finally:
            winreg.CloseKey(key)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._scan_startup()
            self._scan_registry()
            time.sleep(self.poll_s)

    def start(self) -> "PersistenceSensor":
        # baseline existing entries so only NEW ones are reported
        if self.startup.exists():
            self._seen_files = {str(p) for p in self.startup.iterdir() if p.is_file()}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._scan_startup()
        self._scan_registry()
