"""Endpoint detection: edr-v1 features, threshold rules, RandomForest model, versioned detectors."""
from .features import extract_windows, feature_matrix, schema_info
from .model import DetectorRuntime, DetectorVersion, train_rf
from .rules import calibrate_threshold, evaluate_rules, rule_fires

__all__ = ["extract_windows", "feature_matrix", "schema_info", "DetectorRuntime", "DetectorVersion",
           "train_rf", "calibrate_threshold", "evaluate_rules", "rule_fires"]
