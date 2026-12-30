"""Threshold rule engine over edr-v1 window features. Rules are validated data (RuleSpec), never
code. A rule fires when its feature crosses the threshold; the earliest firing window gives latency."""
from __future__ import annotations

import operator

from ..schemas import RuleSpec

OPS = {">=": operator.ge, ">": operator.gt}


def rule_fires(rule: RuleSpec, feats: dict) -> bool:
    return OPS[rule.op](float(feats[rule.feature]), rule.threshold)


def evaluate_rules(rules: list[RuleSpec], feats: dict) -> list[RuleSpec]:
    return [r for r in rules if rule_fires(r, feats)]


def calibrate_threshold(feature: str, benign_rows: list[dict], margin: float = 1.25,
                        floor: float = 0.0) -> float:
    """Pick a threshold above the benign maximum (times a margin) so benign activity stays silent.
    This is how the remediation agent derives a candidate rule from measured benign traffic."""
    bmax = max((float(r[feature]) for r in benign_rows), default=0.0)
    return max(floor, round(bmax * margin + 1e-9, 4))
