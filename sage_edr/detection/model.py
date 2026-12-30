"""RandomForest detector over edr-v1 features, plus versioned detector bundles and a runtime that
combines the (data-only) rule engine with the model. A version bundles its ruleset, model and policy
under one hash, mirroring SAGE-IDS detector versions."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ..schemas import FEATURES, SCHEMA_HASH, RuleSpec
from .features import feature_matrix
from .rules import evaluate_rules


def train_rf(rows: list[dict], labels: list[str], seed: int) -> dict:
    X = feature_matrix(rows)
    y = np.array(labels)
    clf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=seed,
                                 class_weight="balanced", n_jobs=1)
    clf.fit(X, y)
    counts = {c: int((y == c).sum()) for c in sorted(set(labels))}
    return {"model": clf, "features": list(FEATURES), "schema_hash": SCHEMA_HASH,
            "label_counts": counts, "classes": list(clf.classes_), "seed": seed}


SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}


@dataclass
class DetectorVersion:
    name: str
    ruleset: list[RuleSpec] = field(default_factory=list)
    rf_bundle: dict | None = None
    policy: dict = field(default_factory=lambda: {"rules": True, "rf": True})
    status: str = "candidate"
    parent: str | None = None
    notes: str = ""

    def bundle_hash(self) -> str:
        payload = {
            "rules": sorted([r.model_dump() for r in self.ruleset], key=lambda d: d["id"]),
            "rf": (self.rf_bundle["label_counts"] if self.rf_bundle else None),
            "schema": SCHEMA_HASH, "policy": self.policy,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class DetectorRuntime:
    def __init__(self, version: DetectorVersion):
        self.v = version

    def evaluate(self, rows: list[dict]) -> list[dict]:
        out = []
        use_rf = self.v.policy.get("rf", True) and self.v.rf_bundle is not None
        if use_rf and rows:
            X = feature_matrix(rows)
            clf = self.v.rf_bundle["model"]
            rf_pred = clf.predict(X)
        else:
            rf_pred = ["benign"] * len(rows)
        use_rules = self.v.policy.get("rules", True)
        for r, rfp in zip(rows, rf_pred):
            fired = evaluate_rules(self.v.ruleset, r) if use_rules else []
            label, is_alert = "benign", False
            if fired:
                best = max(fired, key=lambda rr: SEVERITY_RANK[rr.severity])
                label, is_alert = best.label, True
            elif use_rf and rfp != "benign":
                label, is_alert = str(rfp), True
            out.append({"actor": r["actor"], "window_start": r["window_start"],
                        "first_ts": r.get("first_ts", r["window_start"]),
                        "is_alert": is_alert, "predicted_label": label,
                        "fired_rules": [rr.id for rr in fired]})
        return out
