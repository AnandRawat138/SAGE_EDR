"""Hash-chained, append-only audit ledger. Each entry stores sha256(prev_hash + canonical(entry)),
so editing any past entry breaks the chain at exactly that entry. Tamper-evident, not tamper-proof
(the same honest framing as SAGE-IDS)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field


def _hash(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + json.dumps(entry, sort_keys=True, default=str)).encode()).hexdigest()


@dataclass
class Ledger:
    entries: list[dict] = field(default_factory=list)

    def append(self, kind: str, role: str, payload: dict) -> str:
        prev = self.entries[-1]["hash"] if self.entries else ""
        entry = {"seq": len(self.entries), "kind": kind, "role": role, "payload": payload,
                 "ts": time.time()}
        entry["hash"] = _hash(prev, {k: v for k, v in entry.items() if k != "hash"})
        self.entries.append(entry)
        return entry["hash"]

    def verify(self) -> dict:
        prev = ""
        for e in self.entries:
            want = _hash(prev, {k: v for k, v in e.items() if k != "hash"})
            if want != e["hash"]:
                return {"valid": False, "broken_at": e["seq"], "entries_checked": len(self.entries)}
            prev = e["hash"]
        return {"valid": True, "entries_checked": len(self.entries),
                "head": self.entries[-1]["hash"] if self.entries else ""}

    def tamper_test(self) -> dict:
        """Copy the ledger, modify one middle entry, confirm verification fails there."""
        import copy
        if len(self.entries) < 2:
            return {"performed": False}
        clone = Ledger(copy.deepcopy(self.entries))
        mid = len(clone.entries) // 2
        clone.entries[mid]["payload"] = {**clone.entries[mid]["payload"], "tampered": 1}
        res = clone.verify()
        return {"performed": True, "modified_entry": mid, "detected": not res["valid"],
                "broken_at": res.get("broken_at")}
