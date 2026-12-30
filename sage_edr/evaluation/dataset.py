"""Reusable labelled edr-v1 window dataset for the extended evaluation.

Generates a THREE-way split on DISJOINT seed ranges so there is no leakage
between model development, gate acceptance, and final reporting (addressing the
train / gate-validation / final-test separation):

    train      -- candidate model development
    gateval    -- statistical acceptance / rejection, version freezing
    test       -- unbiased final performance reporting

Benign rounds cycle through ten workload categories (BENIGN_CATEGORIES) so the
measured false-positive rate reflects diverse normal activity, and each benign
round is tagged with a synthetic ``host`` id so a cross-host split can be formed.
Nothing is fabricated: every row is measured by the passive sensors over a real
(benign, sandbox-bounded) trial. Attack trials require SAGE_EDR_ENABLE_ACTIVE=1.

Run:  SAGE_EDR_ENABLE_ACTIVE=1 python -m sage_edr.evaluation.dataset
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from ..config import load_settings
from ..detection import extract_windows
from ..lab import load_catalogue
from ..lab.runtime import AdversaryRuntime, sample_params
from ..lab.simulators import BENIGN_CATEGORIES

N_HOSTS = 3  # synthetic host ids assigned round-robin to benign rounds for the cross-host split


def _phase(rt: AdversaryRuntime, seed: int, trials: int, benign_rounds: int,
           window_s: float, split: str) -> list[dict]:
    cat = load_catalogue()
    rows: list[dict] = []
    for si, (sid, spec) in enumerate(cat.items()):
        for i in range(trials):
            tseed = seed + 1009 * si + i
            params = sample_params(spec, random.Random(tseed))
            _, events = rt.run_trial(spec, params, tseed, i)
            for r in extract_windows(events, window_s):
                r.update(label=spec.label, run_key=f"{sid}:{seed}:{i}", is_attack=True,
                         workload=spec.label, host=f"h{(i % N_HOSTS)}", split=split)
                rows.append(r)
    for j in range(benign_rounds):
        category = BENIGN_CATEGORIES[j % len(BENIGN_CATEGORIES)]
        chosen, events = rt.run_benign(seed + 90000 + j, j, category)
        for r in extract_windows(events, window_s):
            r.update(label="benign", run_key=f"benign:{seed}:{j}", is_attack=False,
                     workload=chosen, host=f"h{(j % N_HOSTS)}", split=split)
            rows.append(r)
    return rows


# default scaled sizes: ~10k windows total at ~1.7 windows/trial, split 45/25/30
SPLITS = {
    "train":   dict(trials=360, benign_rounds=700, seed_off=10_000),
    "gateval": dict(trials=220, benign_rounds=440, seed_off=4_000_000),
    "test":    dict(trials=280, benign_rounds=560, seed_off=7_000_000),
}


def build(out: str = "reports_edr/dataset.json", splits: dict | None = None) -> dict:
    settings = load_settings()
    ws = settings.experiment.window_seconds
    rt = AdversaryRuntime(settings)
    base = settings.experiment.base_seed
    splits = splits or SPLITS
    data = {"window_seconds": ws, "n_hosts": N_HOSTS, "benign_categories": BENIGN_CATEGORIES,
            "config": {k: v for k, v in splits.items()}}
    from ..schemas import FEATURES
    data["features"] = FEATURES
    counts = {}
    for name, cfg in splits.items():
        rows = _phase(rt, base + cfg["seed_off"], cfg["trials"], cfg["benign_rounds"], ws, name)
        data[name] = rows
        counts[name] = _counts(rows)
        _flush(out, data, counts)  # checkpoint after each split so a long run is resumable to read
    rt.sandbox.clean()
    data["counts"] = counts
    _flush(out, data, counts)
    return {"out": out, "counts": counts,
            "windows": {k: len(data[k]) for k in splits}}


def _flush(out: str, data: dict, counts: dict) -> None:
    data["counts"] = counts
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, default=str), encoding="utf-8")


def _counts(rows: list[dict]) -> dict:
    labs = [r["label"] for r in rows]
    by_wl = {}
    for r in rows:
        if not r["is_attack"]:
            by_wl[r["workload"]] = by_wl.get(r["workload"], 0) + 1
    return {"by_label": {c: labs.count(c) for c in sorted(set(labs))},
            "benign_by_workload": by_wl, "total": len(rows)}


def load(path: str = "reports_edr/dataset.json") -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    # backward compat: older datasets had only train/test
    d.setdefault("gateval", [])
    return d


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    sp = None
    if quick:  # small smoke test
        sp = {"train": dict(trials=3, benign_rounds=10, seed_off=10_000),
              "gateval": dict(trials=2, benign_rounds=10, seed_off=4_000_000),
              "test": dict(trials=3, benign_rounds=10, seed_off=7_000_000)}
    print(json.dumps(build(splits=sp), indent=2))
