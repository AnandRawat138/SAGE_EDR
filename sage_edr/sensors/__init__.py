"""Passive endpoint sensors. Each runs in a thread during a trial and emits canonical events to the
shared bus. File reads and HID keystrokes cannot be obtained by polling and are instrumented at the
lab boundary instead (see lab/simulators.py)."""
from .filesystem import FileSystemScanner
from .persistence import PersistenceSensor
from .process import ProcessSensor

__all__ = ["FileSystemScanner", "ProcessSensor", "PersistenceSensor"]
