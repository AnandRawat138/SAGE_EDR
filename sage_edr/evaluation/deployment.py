"""Extended benign-workload and cross-host deployment evaluation.

False-positive control is central to the paper, so we characterise it under
diverse benign activity rather than one idealised workload:

  * per-workload benign false-positive rate with Wilson 95% CIs
    (the ten BENIGN_CATEGORIES in the dataset);
  * projected false alerts per hour and per endpoint-day under continuous
    window_s-cadence monitoring;
  * CPU utilisation (inference time as a fraction of wall-clock) and resident
    memory during normal operation;
  * end-to-end alert latency (window close + inference);
  * a leave-one-host-out cross-host check: train on two synthetic hosts, report
    detection and benign FPR on the held-out host.

Runs on the shared dataset (no new lab run). The deployed detector is the
SAGE-EDR configuration: benign-only RF plus the gate-accepted threshold rules.

Run:  python -m sage_edr.evaluation.deployment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sage_edr.evaluation.stats import wilson

from ..detection import DetectorRuntime
from .baselines import _sage_edr_detector
from .dataset import load


def _fpr(det: DetectorRuntime, rows: list[dict]) -> tuple[float, float, float, int, int]:
    if not rows:
        return 0.0, 0.0, 0.0, 0, 0
    res = det.evaluate(rows)
    k = sum(1 for o in res if o["is_alert"])
    rate, lo, hi = wilson(k, len(rows))
    return rate, lo, hi, k, len(rows)


def run(dataset: str = "reports_edr/dataset.json", out: str = "reports_edr/deployment.json") -> dict:
    data = load(dataset)
    train, test = data["train"], data["test"]
    window_s = data.get("window_seconds", 1.0)
    det = DetectorRuntime(_sage_edr_detector(train))
    benign_test = [r for r in test if not r["is_attack"]]

    # per-workload benign FPR
    cats = sorted({r["workload"] for r in benign_test})
    per_workload = {}
    windows_per_hour = 3600.0 / window_s
    for c in cats:
        rows = [r for r in benign_test if r["workload"] == c]
        rate, lo, hi, k, n = _fpr(det, rows)
        per_workload[c] = {"fpr": round(rate, 4), "ci95": [round(lo, 4), round(hi, 4)],
                           "alerts": k, "windows": n,
                           "false_alerts_per_hour": round(rate * windows_per_hour, 3),
                           "false_alerts_per_endpoint_day": round(rate * windows_per_hour * 24, 2)}
    # overall benign FPR with CI; project burden from BOTH the point estimate and the
    # Wilson 95% upper bound (the honest "at most" figure when zero alerts are observed)
    o_rate, o_lo, o_hi, o_k, o_n = _fpr(det, benign_test)

    # CPU / memory / latency during normal operation
    import psutil
    proc = psutil.Process()
    t0 = time.perf_counter()
    det.evaluate(benign_test)
    infer_s = time.perf_counter() - t0
    ms_per_window = 1000 * infer_s / max(len(benign_test), 1)
    cpu_frac = (infer_s / len(benign_test)) / window_s if benign_test else 0.0  # busy fraction
    rss_mb = proc.memory_info().rss / 2**20
    alert_latency_s = window_s + infer_s / max(len(benign_test), 1)  # window close + inference

    # leave-one-host-out cross-host check
    from ..detection import DetectorVersion, train_rf
    hosts = sorted({r["host"] for r in train})
    crosshost = {}
    for h in hosts:
        tr = [r for r in train if r["host"] != h]           # train on the other hosts
        te = [r for r in test if r["host"] == h]            # test on the held-out host
        if not te:
            continue
        bundle = train_rf(tr, [r["label"] for r in tr], seed=0)
        d2 = DetectorRuntime(DetectorVersion(name=f"xhost-{h}", rf_bundle=bundle))
        res = d2.evaluate(te)
        y = np.array([0 if r["label"] == "benign" else 1 for r in te])
        yp = np.array([1 if o["is_alert"] else 0 for o in res])
        tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
        fn = int(((yp == 0) & (y == 1)).sum()); tn = int(((yp == 0) & (y == 0)).sum())
        recall = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
        crosshost[h] = {"held_out_recall": round(recall, 4), "held_out_benign_fpr": round(fpr, 4),
                        "n_test": len(te)}

    obj = {"dataset": dataset, "window_seconds": window_s,
           "overall_benign": {"fpr": round(o_rate, 4), "ci95": [round(o_lo, 4), round(o_hi, 4)],
                              "alerts": o_k, "windows": o_n,
                              "false_alerts_per_hour": round(o_rate * windows_per_hour, 3),
                              "false_alerts_per_endpoint_day": round(o_rate * windows_per_hour * 24, 2),
                              "false_alerts_per_day_ub95": round(o_hi * windows_per_hour * 24, 2),
                              "false_alerts_per_hour_ub95": round(o_hi * windows_per_hour, 3)},
           "per_workload": per_workload,
           "resource": {"ms_per_window": round(ms_per_window, 4), "cpu_busy_fraction": round(cpu_frac, 6),
                        "rss_mb": round(rss_mb, 1), "alert_latency_s": round(alert_latency_s, 4)},
           "cross_host": crosshost}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return obj


if __name__ == "__main__":
    r = run()
    o = r["overall_benign"]
    print(f"overall benign FPR {o['fpr']} CI{o['ci95']}  "
          f"{o['false_alerts_per_hour']}/h  {o['false_alerts_per_endpoint_day']}/endpoint-day")
    print(f"\n{'workload':16s} {'FPR':>7} {'CI95':>16} {'alerts/h':>9} {'alerts/day':>11}")
    for c, v in r["per_workload"].items():
        print(f"{c:16s} {v['fpr']:7.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] "
              f"{v['false_alerts_per_hour']:9.2f} {v['false_alerts_per_endpoint_day']:11.1f}")
    rr = r["resource"]
    print(f"\nresource: {rr['ms_per_window']} ms/window, CPU busy {rr['cpu_busy_fraction']*100:.4f}%, "
          f"{rr['rss_mb']} MB, alert latency {rr['alert_latency_s']} s")
    print("cross-host (leave-one-out):")
    for h, v in r["cross_host"].items():
        print(f"  host {h}: recall {v['held_out_recall']}, benign FPR {v['held_out_benign_fpr']}")
