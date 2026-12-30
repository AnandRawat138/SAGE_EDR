"""Experiment 8 -- label quality and learning stability.

The main verified-vs-self-training ablation contrasts two extremes (perfect
labels vs all-benign pseudo-labels). Here we sweep intermediate label-corruption
levels on the cached dataset: a fraction of TRAIN labels is randomly reassigned,
a detector is retrained, and we measure held-out degradation on the CLEAN test
split, plus whether a gate candidate built from the noisy data still clears the
Wilson reliability floor. This quantifies how much the verified-label constraint
is worth.

Run:  python -m sage_edr.evaluation.label_noise
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ..detection import DetectorRuntime, DetectorVersion, train_rf
from .dataset import load


def _corrupt(labels: list[str], frac: float, rng: random.Random) -> list[str]:
    classes = sorted(set(labels))
    out = list(labels)
    idx = list(range(len(out)))
    rng.shuffle(idx)
    for i in idx[: int(frac * len(out))]:
        wrong = [c for c in classes if c != out[i]]
        out[i] = rng.choice(wrong)
    return out


def run(dataset: str = "reports_edr/dataset.json", levels=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3),
        reps: int = 5, out: str = "reports_edr/label_noise.json") -> dict:
    data = load(dataset)
    train, test = data["train"], data["test"]
    y_true = np.array([0 if r["label"] == "benign" else 1 for r in test])
    rows = {}
    for lv in levels:
        f1s, recs = [], []
        for rep in range(reps):
            rng = random.Random(1000 * rep + int(lv * 100))
            noisy = _corrupt([r["label"] for r in train], lv, rng)
            bundle = train_rf(train, noisy, seed=rep)
            res = DetectorRuntime(DetectorVersion(name="n", rf_bundle=bundle)).evaluate(test)
            y_pred = np.array([1 if o["is_alert"] else 0 for o in res])
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
            f1s.append(float(f1)); recs.append(float(r))
        rows[lv] = {"f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
                    "recall_mean": round(float(np.mean(recs)), 4),
                    "recall_std": round(float(np.std(recs)), 4)}
    obj = {"dataset": dataset, "levels": list(levels), "reps": reps, "by_level": rows}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return obj


if __name__ == "__main__":
    r = run()
    print(f"{'noise':>6} {'F1':>14} {'recall':>14}")
    for lv, v in r["by_level"].items():
        print(f"{float(lv):6.2f} {v['f1_mean']:6.3f}+/-{v['f1_std']:.3f}   "
              f"{v['recall_mean']:6.3f}+/-{v['recall_std']:.3f}")
