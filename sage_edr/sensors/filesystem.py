"""Polling file-system sensor: snapshots the sandbox and emits create/modify/rename/delete events
with the Shannon entropy of written content (the key ransomware signal). A production EDR obtains
the same events from the kernel (ETW / FS minifilter / eBPF) with the responsible PID attached; in
the single-tenant lab sandbox we attribute them to the active trial actor.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

from ..bus import EventBus
from ..lab.simulators import shannon_entropy

HEAD = 65536


class FileSystemScanner:
    def __init__(self, root: Path, bus: EventBus, actor: str, poll_s: float = 0.04,
                 exclude_dirs: set[str] | None = None):
        self.root = Path(root)
        self.bus = bus
        self.actor = actor
        self.poll_s = poll_s
        self.exclude = exclude_dirs or {"startup"}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev: dict[str, tuple] = {}

    def _snapshot(self) -> dict[str, tuple]:
        snap: dict[str, tuple] = {}
        for p in self.root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root)
            if rel.parts and rel.parts[0] in self.exclude:
                continue
            try:
                st = p.stat()
                head = p.read_bytes()[:HEAD]
            except OSError:
                continue
            snap[str(p)] = (st.st_mtime, st.st_size, hashlib.sha1(head).hexdigest(), head)
        return snap

    def _diff(self, prev: dict, cur: dict, ts: float) -> None:
        created = [k for k in cur if k not in prev]
        deleted = [k for k in prev if k not in cur]
        # rename: a created file whose content hash matches a deleted file
        by_hash_deleted = {prev[d][2]: d for d in deleted}
        for c in list(created):
            h = cur[c][2]
            if h in by_hash_deleted:
                d = by_hash_deleted.pop(h)
                deleted.remove(d)
                created.remove(c)
                self.bus.emit("file_rename", self.actor, ts=ts, sensor="fs", path=c,
                              nbytes=cur[c][1], detail={"from": d, "ext": Path(c).suffix})
        for c in created:
            mt, sz, _, head = cur[c]
            self.bus.emit("file_create", self.actor, ts=ts, sensor="fs", path=c, nbytes=sz,
                          entropy=shannon_entropy(head), detail={"ext": Path(c).suffix})
        for d in deleted:
            self.bus.emit("file_delete", self.actor, ts=ts, sensor="fs", path=d)
        for k in cur:
            if k in prev and cur[k][:3] != prev[k][:3]:   # mtime/size/hash changed
                mt, sz, _, head = cur[k]
                self.bus.emit("file_modify", self.actor, ts=ts, sensor="fs", path=k, nbytes=sz,
                              entropy=shannon_entropy(head), detail={"ext": Path(k).suffix})

    def _loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self.poll_s)
            cur = self._snapshot()
            self._diff(self._prev, cur, time.time())
            self._prev = cur

    def start(self) -> "FileSystemScanner":
        self._prev = self._snapshot()           # baseline seeded files BEFORE the sim runs
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._diff(self._prev, self._snapshot(), time.time())   # final catch-up scan
