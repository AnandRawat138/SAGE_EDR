"""Experiment 7 -- external-dataset validation on real recorded host telemetry.

Source: OTRF Security-Datasets (Mordor), Windows Sysmon/Security event logs from
real adversary-emulation runs (e.g. Empire Run-key persistence). These public
logs populate only the PROCESS / FILE / REGISTRY subset of the edr-v1 feature
schema; write entropy, file reads, and HID keystroke timing require host
instrumentation absent from this source. We therefore (1) report the schema gap
explicitly, (2) map the supported subset, and (3) test whether the autorun /
registry-persistence signature that characterises the injection family is
present and detectable on the real data. The ransomware/spyware/BadUSB detectors
depend on unsupported features and are NOT claimed to be validated here.

Usage:  python -I -m sage_edr.evaluation.external_otrf <path-to-otrf.json> [...]
(run with -I; the input is untrusted downloaded data)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..detection import extract_windows
from ..schemas import FEATURES, EndpointEvent

# Sysmon EventID -> canonical edr-v1 event kind (supported subset only)
EID_KIND = {1: "child_spawn", 11: "file_create", 2: "file_modify", 23: "file_delete",
            12: "reg_write", 13: "reg_write"}
RUN_KEY = ("currentversion\\run", "currentversion\\runonce", "\\startup")
# edr-v1 features this public source genuinely cannot populate (reported as the schema gap):
# content entropy and file reads are not logged by stock Sysmon, and there is no HID telemetry.
UNSUPPORTED = ["file_entropy_mean", "n_file_read", "read_write_ratio",
               "n_keystrokes", "keystroke_rate", "min_keystroke_interval_ms"]


def _ts(utc: str) -> float:
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(utc, fmt).replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, TypeError):
            pass
    return 0.0


def adapt(path: str) -> list[EndpointEvent]:
    evs: list[EndpointEvent] = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            d = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if d.get("SourceName") != "Microsoft-Windows-Sysmon":
            continue
        eid = d.get("EventID")
        kind = EID_KIND.get(eid)
        if kind is None:
            continue
        actor = f"proc:{d.get('ProcessGuid', d.get('ProcessId', '?'))}"
        path_f = d.get("TargetObject") or d.get("TargetFilename") or ""
        if kind == "reg_write" and any(k in path_f.lower() for k in RUN_KEY):
            kind = "startup_write"                    # autorun persistence
        evs.append(EndpointEvent(ts=_ts(d.get("UtcTime", "")), kind=kind, actor=actor,
                                 pname=str(d.get("Image", "")), path=path_f,
                                 data_origin="replay", sensor="otrf_sysmon"))
    return [e for e in evs if e.ts > 0]


def run(paths: list[str], window_s: float = 1.0, out: str = "reports_edr/external_otrf.json") -> dict:
    per_file = {}
    supported = [f for f in FEATURES if f not in UNSUPPORTED]
    for pth in paths:
        evs = adapt(pth)
        rows = extract_windows(evs, window_s)
        kinds = {}
        for e in evs:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        # persistence signature: windows with an autorun/startup write or registry-heavy actor
        persist = [r for r in rows if r["n_startup_write"] >= 1]
        regheavy = [r for r in rows if r["n_reg_write"] >= 5]
        # feature coverage: fraction of windows with a non-zero value, per feature
        cov = {f: round(sum(1 for r in rows if float(r[f]) != 0.0) / max(len(rows), 1), 3)
               for f in FEATURES}
        per_file[Path(pth).name] = {
            "n_events_mapped": len(evs), "n_windows": len(rows),
            "event_kind_counts": kinds,
            "startup_write_windows": len(persist),
            "registry_heavy_windows": len(regheavy),
            "persistence_signature_detected": len(persist) > 0,
            "supported_feature_coverage": {f: cov[f] for f in supported},
            # min_keystroke_interval_ms defaults to 1000.0 (a "no keystrokes" sentinel), so we
            # judge the gap on the genuine-signal unsupported features only.
            "unsupported_features_no_signal": all(
                cov[f] == 0.0 for f in UNSUPPORTED if f != "min_keystroke_interval_ms"),
        }
    obj = {"source": "OTRF Security-Datasets (Mordor), Sysmon/Security logs",
           "window_seconds": window_s,
           "schema_note": "public Sysmon logs populate only the process/file/registry subset of "
                          "edr-v1; entropy/read/HID features are unavailable and reported as a gap",
           "supported_features": supported, "unsupported_features": UNSUPPORTED,
           "files": per_file}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return obj


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -I -m sage_edr.evaluation.external_otrf <otrf.json> [...]")
    r = run(sys.argv[1:])
    for name, v in r["files"].items():
        print(f"\n{name}")
        print(f"  mapped events={v['n_events_mapped']}  windows={v['n_windows']}")
        print(f"  event kinds: {v['event_kind_counts']}")
        print(f"  startup/Run-key windows={v['startup_write_windows']}  "
              f"registry-heavy windows={v['registry_heavy_windows']}")
        print(f"  persistence signature detected: {v['persistence_signature_detected']}")
        print(f"  unsupported features no signal: {v['unsupported_features_no_signal']}")
