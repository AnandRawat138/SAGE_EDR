"""Experiment 9 -- computational overhead and scalability.

Measures the processing pipeline (feature extraction + detector inference) over
synthetic endpoint-event streams of increasing size: throughput (events/s),
per-window inference latency percentiles (P50/P95/P99), feature-extraction
latency, and peak resident memory versus event volume. Synthetic events are
drawn from the edr-v1 event vocabulary; no lab is required.

Run:  python -m sage_edr.evaluation.overhead
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import psutil

from ..detection import DetectorRuntime, DetectorVersion, extract_windows, train_rf
from ..schemas import EndpointEvent, RuleSpec

KINDS = ["proc_start", "child_spawn", "file_create", "file_modify", "file_read", "file_rename",
         "keystroke", "reg_write", "startup_write"]


def _stream(n_events: int, rng: random.Random) -> list[EndpointEvent]:
    evs = []
    t = 1000.0
    for i in range(n_events):
        t += rng.expovariate(50.0)                 # ~50 events/s nominal
        k = rng.choice(KINDS)
        evs.append(EndpointEvent(ts=t, kind=k, actor=f"proc:{rng.randint(1, 50)}:p.exe",
                                 pname="p.exe", pid=rng.randint(1, 5000),
                                 path=f"C:/s/f{rng.randint(1, 500)}.dat" if "file" in k else "",
                                 nbytes=rng.randint(0, 4096),
                                 entropy=rng.uniform(3.5, 7.9) if k in ("file_create", "file_modify") else 0.0))
    return evs


def _detector():
    rng = random.Random(0)
    boot = []
    for r in [dict(n_events=5, event_rate=5, distinct_paths=3, n_file_create=1, n_file_modify=1,
                   n_file_rename=0, n_file_delete=0, n_file_change=2, file_entropy_mean=4.0,
                   distinct_ext_written=1, n_file_read=1, read_write_ratio=0.5, n_child_proc=0,
                   n_keystrokes=0, keystroke_rate=0.0, min_keystroke_interval_ms=1000.0,
                   n_reg_write=0, n_startup_write=0) for _ in range(40)]:
        boot.append(r)
    bundle = train_rf(boot, ["benign"] * len(boot), seed=0)
    rule = RuleSpec(id="RANSOM_ENTROPY", feature="file_entropy_mean", op=">=", threshold=5.5,
                    severity="high", label="ransomware")
    return DetectorVersion(name="v-evolved", ruleset=[rule], rf_bundle=bundle, status="active")


def run(sizes=(1000, 5000, 20000, 50000, 100000), window_s: float = 1.0,
        out: str = "reports_edr/overhead.json") -> dict:
    rng = random.Random(20261218)
    det = DetectorRuntime(_detector())
    proc = psutil.Process()
    results = {}
    for n in sizes:
        evs = _stream(n, rng)
        t0 = time.perf_counter()
        rows = extract_windows(evs, window_s)
        t_extract = time.perf_counter() - t0
        # per-window inference latency distribution (batch once for throughput, loop for percentiles)
        t1 = time.perf_counter()
        det.evaluate(rows)
        t_infer = time.perf_counter() - t1
        per_window = []
        for r in rows[: min(len(rows), 500)]:
            s = time.perf_counter()
            det.evaluate([r])
            per_window.append(1000 * (time.perf_counter() - s))
        rss = proc.memory_info().rss / 2**20
        total = t_extract + t_infer
        results[n] = {
            "n_events": n, "n_windows": len(rows),
            "extract_ms": round(1000 * t_extract, 2),
            "infer_ms_total": round(1000 * t_infer, 2),
            "throughput_events_per_s": round(n / total, 0) if total else None,
            "infer_p50_ms": round(float(np.percentile(per_window, 50)), 4),
            "infer_p95_ms": round(float(np.percentile(per_window, 95)), 4),
            "infer_p99_ms": round(float(np.percentile(per_window, 99)), 4),
            "extract_ms_per_window": round(1000 * t_extract / max(len(rows), 1), 4),
            "rss_mb": round(rss, 1),
        }
    obj = {"window_seconds": window_s, "cpu_count": psutil.cpu_count(), "sizes": list(sizes),
           "scalability": results}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return obj


if __name__ == "__main__":
    r = run()
    print(f"{'events':>8} {'windows':>8} {'thru/s':>10} {'extract_ms/w':>13} "
          f"{'p50':>7} {'p95':>7} {'p99':>7} {'rss_mb':>8}")
    for n, v in r["scalability"].items():
        print(f"{v['n_events']:8d} {v['n_windows']:8d} {v['throughput_events_per_s']:10.0f} "
              f"{v['extract_ms_per_window']:13.4f} {v['infer_p50_ms']:7.3f} {v['infer_p95_ms']:7.3f} "
              f"{v['infer_p99_ms']:7.3f} {v['rss_mb']:8.1f}")
