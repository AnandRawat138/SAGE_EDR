"""Tri-outcome quantitative analysis: executed vs. effect vs. detected.

A core claim of the paper is that detection must not be conflated with
prevention. This experiment makes that quantitative. For each family we run
bounded simulator trials and record three outcomes SEPARATELY per trial:

  executed  -- the simulator ran and produced telemetry
  effect    -- the simulated malicious effect was achieved (encryption, staging,
               injection, persistence) -- SAGE-EDR observes, it does not prevent
  detected  -- the deployed detector raised an alert on the trial's windows

The gap between effect and detected is exactly the quantity a detection system
is accountable for; reporting effect=100% alongside detection makes clear that
SAGE-EDR is a detector, not a preventer. End-to-end detection latency (first
alert minus trial start) is reported per family.

Requires the sandbox (SAGE_EDR_ENABLE_ACTIVE=1) -- do not run concurrently with
dataset generation (shared sandbox).

Run:  SAGE_EDR_ENABLE_ACTIVE=1 python -m sage_edr.evaluation.tri_outcome
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from ..config import load_settings
from ..detection import DetectorRuntime, extract_windows
from ..lab import load_catalogue
from ..lab.runtime import AdversaryRuntime, sample_params
from .baselines import _sage_edr_detector
from .dataset import load as load_dataset


def run(trials: int = 40, dataset: str = "reports_edr/dataset.json",
        out: str = "reports_edr/tri_outcome.json") -> dict:
    settings = load_settings()
    ws = settings.experiment.window_seconds
    rt = AdversaryRuntime(settings)
    det = DetectorRuntime(_sage_edr_detector(load_dataset(dataset)["train"]))
    cat = load_catalogue()
    rows = {}
    base = settings.experiment.base_seed + 123_000
    for si, (sid, spec) in enumerate(cat.items()):
        executed = effect = detected = 0
        lats = []
        for i in range(trials):
            tseed = base + 1009 * si + i
            params = sample_params(spec, random.Random(tseed))
            o, events = rt.run_trial(spec, params, tseed, i)
            executed += int(o.executed)
            effect += int(bool(o.effect_occurred))
            wins = extract_windows(events, ws)
            res = det.evaluate(wins) if wins else []
            alerts = [a for a in res if a["is_alert"]]
            if alerts:
                detected += 1
                lats.append(max(0.0, min(w["first_ts"] for w, a in zip(wins, res) if a["is_alert"])
                                - o.started_at))
        rows[sid] = {"family": spec.label, "technique": getattr(spec, "technique", ""),
                     "trials": trials, "executed": executed, "effect": effect, "detected": detected,
                     "effect_rate": round(effect / trials, 3), "detect_rate": round(detected / trials, 3),
                     "latency_median_s": round(float(np.median(lats)), 3) if lats else None}
    rt.sandbox.clean()
    obj = {"trials_per_family": trials,
           "note": "effect is achieved by the simulator in all cases (no prevention); the "
                   "detector is accountable for the detect column, not the effect column",
           "by_scenario": rows}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return obj


if __name__ == "__main__":
    r = run()
    print(f"{'family':12s} {'exec':>5} {'effect':>7} {'detect':>7} {'det.rate':>9} {'lat.s':>7}")
    for sid, v in r["by_scenario"].items():
        lat = v["latency_median_s"]
        print(f"{v['family']:12s} {v['executed']:5d} {v['effect']:7d} {v['detected']:7d} "
              f"{v['detect_rate']:9.3f} {('%.3f' % lat) if lat is not None else ' n/a':>7}")
