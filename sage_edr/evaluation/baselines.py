"""Experiment 2 -- comparative baseline evaluation.

Every model is trained and evaluated on the SAME cached edr-v1 window dataset
(sage_edr.evaluation.dataset) so differences are attributable to the method, not
the data. We report precision, recall, F1, MCC, balanced accuracy, benign FPR
and inference latency for a binary attack/benign decision on the held-out split.

The point is not that SAGE-EDR has the highest raw F1 -- a fully supervised model
trained on verified labels will -- but that SAGE-EDR is the only configuration
whose deployed detector was admitted through a statistical reliability gate at
zero false positives. The table lets a reader see that trade-off directly.

Run:  python -m sage_edr.evaluation.baselines
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support)
from sklearn.svm import OneClassSVM

from ..detection import DetectorRuntime, DetectorVersion, train_rf
from ..detection.rules import calibrate_threshold
from ..schemas import FEATURES, RuleSpec
from .dataset import load
from .experiment import FAMILY_FEATURE, FAMILY_FLOOR, RULE_ID

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:  # noqa: BLE001
    HAVE_XGB = False


def _xy(rows: list[dict]):
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y = np.array([0 if r["label"] == "benign" else 1 for r in rows])
    return X, y


def _metrics(y_true, y_pred, dt: float, n: int) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4),
            "mcc": round(float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0, 4),
            "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
            "fpr": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
            "tp_fp_tn_fn": [int(tp), int(fp), int(tn), int(fn)],
            "latency_ms_per_window": round(1000 * dt / max(n, 1), 4)}


def _rules_predict(rules: list[RuleSpec], rows: list[dict]) -> np.ndarray:
    det = DetectorRuntime(DetectorVersion(name="rules", ruleset=rules, rf_bundle=None))
    res = det.evaluate(rows)
    return np.array([1 if o["is_alert"] else 0 for o in res])


def _sage_edr_detector(train_rows: list[dict]):
    """Deployed SAGE-EDR detector: benign-only RF + the gate-accepted threshold rules
    (ransomware entropy, spyware reads -- the two that cleared the reliability floor)."""
    benign = [r for r in train_rows if not r["is_attack"]]
    v1 = train_rf([r for r in benign], [r["label"] for r in benign], seed=0)
    rules = []
    for fam in ("ransomware", "spyware"):              # the accepted families
        feat = FAMILY_FEATURE[fam]
        thr = max(calibrate_threshold(feat, benign, margin=1.25), FAMILY_FLOOR[fam])
        rules.append(RuleSpec(id=RULE_ID[fam], feature=feat, op=">=", threshold=thr,
                              severity="high", label=fam))
    return DetectorVersion(name="SAGE-EDR", ruleset=rules, rf_bundle=v1)


def run(dataset: str = "reports_edr/dataset.json", out: str = "reports_edr/baselines.json") -> dict:
    data = load(dataset)
    train, test = data["train"], data["test"]
    Xtr, ytr = _xy(train)
    Xte, yte = _xy(test)
    benign_train = [r for r in train if not r["is_attack"]]
    results = {}

    def timed(fit_pred):
        t0 = time.perf_counter()
        yp = fit_pred()
        return yp, time.perf_counter() - t0

    # 1 static expert rules (fixed family-floor thresholds, not loop-calibrated)
    static = [RuleSpec(id=RULE_ID[f], feature=FAMILY_FEATURE[f], op=">=", threshold=FAMILY_FLOOR[f],
                       severity="high", label=f) for f in FAMILY_FEATURE]
    yp, dt = timed(lambda: _rules_predict(static, test))
    results["static-rules"] = _metrics(yte, yp, dt, len(test))

    # 2 logistic regression
    def _lr():
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        return m.predict(Xte)
    yp, dt = timed(_lr); results["logreg"] = _metrics(yte, yp, dt, len(test))

    # 3 random forest (supervised, all verified labels)
    def _rf():
        m = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced").fit(Xtr, ytr)
        return m.predict(Xte)
    yp, dt = timed(_rf); results["random-forest"] = _metrics(yte, yp, dt, len(test))

    # 4 xgboost
    if HAVE_XGB:
        def _xgb():
            m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, eval_metric="logloss",
                              random_state=0).fit(Xtr, ytr)
            return m.predict(Xte)
        yp, dt = timed(_xgb); results["xgboost"] = _metrics(yte, yp, dt, len(test))

    # 5 isolation forest (unsupervised; fit on benign only)
    Xb = np.array([[float(r[f]) for f in FEATURES] for r in benign_train])
    def _if():
        m = IsolationForest(n_estimators=200, contamination=0.02, random_state=0).fit(Xb)
        return (m.predict(Xte) == -1).astype(int)
    yp, dt = timed(_if); results["isolation-forest"] = _metrics(yte, yp, dt, len(test))

    # 6 one-class SVM (benign only)
    def _ocsvm():
        m = OneClassSVM(nu=0.05, gamma="scale").fit(Xb)
        return (m.predict(Xte) == -1).astype(int)
    yp, dt = timed(_ocsvm); results["ocsvm"] = _metrics(yte, yp, dt, len(test))

    # 7 naive self-training (pseudo-labels from a benign-only model)
    def _selftrain():
        v1 = DetectorVersion(name="v1", rf_bundle=train_rf(benign_train,
                             [r["label"] for r in benign_train], seed=0))
        pseudo = [o["predicted_label"] if o["is_alert"] else "benign"
                  for o in DetectorRuntime(v1).evaluate(train)]
        if len(set(pseudo)) < 2:                       # degenerate: only benign pseudo-labels
            return np.zeros(len(test), dtype=int)
        m = DetectorVersion(name="st", rf_bundle=train_rf(train, pseudo, seed=0))
        return np.array([1 if o["is_alert"] else 0 for o in DetectorRuntime(m).evaluate(test)])
    yp, dt = timed(_selftrain); results["naive-self-training"] = _metrics(yte, yp, dt, len(test))

    # 8 verified-label retraining (RF on verified labels, no gate)
    def _verified():
        m = DetectorVersion(name="ver", rf_bundle=train_rf(train, [r["label"] for r in train], seed=0))
        return np.array([1 if o["is_alert"] else 0 for o in DetectorRuntime(m).evaluate(test)])
    yp, dt = timed(_verified); results["verified-retrain"] = _metrics(yte, yp, dt, len(test))

    # 9 SAGE-EDR deployed detector (benign RF + gate-accepted rules)
    def _sage():
        det = DetectorRuntime(_sage_edr_detector(train))
        return np.array([1 if o["is_alert"] else 0 for o in det.evaluate(test)])
    yp, dt = timed(_sage); results["SAGE-EDR"] = _metrics(yte, yp, dt, len(test))

    out_obj = {"dataset": dataset, "counts": data["counts"], "have_xgboost": HAVE_XGB,
               "n_test": len(test), "models": results}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out_obj, indent=2, default=str), encoding="utf-8")
    return out_obj


if __name__ == "__main__":
    r = run()
    order = ["static-rules", "logreg", "random-forest", "xgboost", "isolation-forest",
             "ocsvm", "naive-self-training", "verified-retrain", "SAGE-EDR"]
    print(f"{'model':20s} {'prec':>6} {'rec':>6} {'F1':>6} {'MCC':>6} {'bACC':>6} {'FPR':>6} {'ms/w':>7}")
    for m in order:
        if m not in r["models"]:
            continue
        x = r["models"][m]
        print(f"{m:20s} {x['precision']:6.3f} {x['recall']:6.3f} {x['f1']:6.3f} {x['mcc']:6.3f} "
              f"{x['balanced_acc']:6.3f} {x['fpr']:6.3f} {x['latency_ms_per_window']:7.3f}")
