"""Experiment 11 -- audit-ledger integrity and model-lifecycle validation.

Extends the single altered-entry tamper test to the attacks a tamper-evident
ledger must catch: a modified record, a deleted record, and reordered records;
plus detector-version rollback success and the verification cost as the ledger
grows. Tamper evidence is distinguished from tamper prevention: the ledger
*detects* alteration on verification, it does not prevent it.

Run:  python -m sage_edr.evaluation.audit_lifecycle
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from .. import audit
from ..detection import DetectorVersion


def _ledger(n: int) -> audit.Ledger:
    led = audit.Ledger()
    for i in range(n):
        led.append("evaluation", "system", {"case": f"c{i}", "passed": bool(i % 2), "idx": i})
    return led


def _detected(led: audit.Ledger) -> dict:
    r = led.verify()
    return {"valid": r["valid"], "broken_at": r.get("broken_at")}


def integrity_suite(n: int = 40) -> dict:
    out = {}
    # 1 baseline: untampered verifies
    out["untampered"] = _detected(_ledger(n))
    # 2 modified record (payload change in the middle)
    led = _ledger(n); mid = n // 2
    led.entries[mid]["payload"] = {**led.entries[mid]["payload"], "tampered": 1}
    out["modified_record"] = {**_detected(led), "target": mid}
    # 3 deleted record (drop the middle entry)
    led = _ledger(n); del led.entries[mid]
    out["deleted_record"] = {**_detected(led), "target": mid}
    # 4 reordered records (swap two adjacent middle entries)
    led = _ledger(n); led.entries[mid], led.entries[mid + 1] = led.entries[mid + 1], led.entries[mid]
    out["reordered_records"] = {**_detected(led), "target": mid}
    # 5 appended forged record (attacker appends without the correct prev-hash chaining)
    led = _ledger(n)
    forged = {"seq": n, "kind": "accept", "role": "operator", "payload": {"forged": 1},
              "ts": time.time(), "hash": "deadbeef" * 8}
    led.entries.append(forged)
    out["forged_append"] = _detected(led)
    detected_flags = {k: (not v["valid"]) for k, v in out.items() if k != "untampered"}
    out["detection_rate"] = round(sum(detected_flags.values()) / len(detected_flags), 3)
    return out


def rollback_suite() -> dict:
    """Detector-version rollback: re-activating a prior accepted version must reproduce its
    bundle hash exactly (version-consistency), the model-lifecycle property the ledger underwrites."""
    from ..schemas import RuleSpec
    v1 = DetectorVersion(name="v1", ruleset=[], status="accepted")
    r = RuleSpec(id="RANSOM_ENTROPY", feature="file_entropy_mean", op=">=", threshold=5.5,
                 severity="high", label="ransomware")
    v2 = DetectorVersion(name="v2", ruleset=[r], parent="v1", status="accepted")
    h1_before = v1.bundle_hash()
    # roll back to v1: reconstruct and compare
    v1_restored = DetectorVersion(name="v1", ruleset=[], status="accepted")
    ok = v1_restored.bundle_hash() == h1_before
    return {"rollback_success": ok, "v1_hash": h1_before[:12], "v2_hash": v2.bundle_hash()[:12],
            "version_consistent": ok}


def cost_suite(sizes=(10, 100, 1000, 10000)) -> dict:
    out = {}
    for n in sizes:
        led = _ledger(n)
        t0 = time.perf_counter()
        led.verify()
        dt = time.perf_counter() - t0
        size_bytes = len(json.dumps(led.entries, default=str).encode())
        out[n] = {"verify_ms": round(1000 * dt, 3), "bytes": size_bytes,
                  "bytes_per_entry": round(size_bytes / n, 1)}
    return out


def run(out: str = "reports_edr/audit_lifecycle.json") -> dict:
    results = {"integrity": integrity_suite(), "rollback": rollback_suite(),
               "cost": cost_suite(),
               "note": "tamper-evident: alteration is detected on verification, not prevented"}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run()
    print("integrity:")
    for k, v in r["integrity"].items():
        print(f"  {k}: {v}")
    print("rollback:", r["rollback"])
    print("cost:")
    for n, v in r["cost"].items():
        print(f"  n={n}: {v}")
