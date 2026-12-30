"""End-to-end measured experiment for SAGE-EDR.

Protocol (scripted operator decisions, fixed in advance and labelled as such):
  1. Bootstrap v1 from benign-only calibration (an anomaly-free baseline with no attack coverage).
  2. For each novel endpoint threat (ransomware, spyware, badusb, injection): measure the baseline
     detection gap; derive + hash-commit acceptance criteria; the remediation agent proposes a
     calibrated threshold rule (threshold set above measured benign activity); re-test on fresh
     trials; accept via the evidence gate + scripted operator, else reject.
  3. Ablations on the SAME observed telemetry: naive self-training (v1 pseudo-labels) vs
     verified-label retraining -- the feedback-poisoning control.
  4. Held-out final test (fresh seeds): per-threat detection, window metrics, benign FPR, latency,
     cost, for v1, the evolved detector and both ablations.
Every number is measured from the runs performed in this process; nothing is hard-coded.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import sklearn
from sklearn.metrics import precision_recall_fscore_support

from sage_edr.evaluation.stats import mcnemar_exact, wilson

from .. import audit
from ..config import Settings
from ..detection import DetectorRuntime, DetectorVersion, extract_windows, schema_info, train_rf
from ..detection.rules import calibrate_threshold
from ..lab import load_catalogue
from ..lab.runtime import AdversaryRuntime, sample_params
from ..schemas import FEATURES, RuleSpec
from .acceptance import derive_criteria, evaluate_candidate

OPERATOR = "operator:edr-demo-script"
# Which feature the remediation agent calibrates a rule on, per novel family (domain prior).
FAMILY_FEATURE = {"ransomware": "file_entropy_mean", "spyware": "n_file_read",
                  "badusb": "keystroke_rate", "injection": "n_child_proc"}
FAMILY_FLOOR = {"ransomware": 5.5, "spyware": 3.0, "badusb": 50.0, "injection": 2.0}
RULE_ID = {"ransomware": "RANSOM_ENTROPY", "spyware": "SPYWARE_READS",
           "badusb": "BADUSB_KEYRATE", "injection": "INJECT_CHILDREN"}


# ----------------------------------------------------------------------------- data generation
def generate_phase(rt: AdversaryRuntime, settings: Settings, seed: int, phase: str,
                   trials: int, benign_rounds: int) -> tuple[list[dict], list[dict]]:
    """Run attack + benign trials; return (window rows with labels, run records)."""
    import random
    rng = random.Random(seed)
    cat = load_catalogue()
    rows: list[dict] = []
    runs: list[dict] = []
    ws = settings.experiment.window_seconds
    for si, (sid, spec) in enumerate(cat.items()):
        for i in range(trials):
            tseed = seed + 1009 * si + i
            params = sample_params(spec, random.Random(tseed))
            out, events = rt.run_trial(spec, params, tseed, i)
            rk = f"{phase}:{sid}:{i}"
            for r in extract_windows(events, ws):
                r.update(label=spec.label, run_key=rk, is_attack=True)
                rows.append(r)
            runs.append({"run_key": rk, "scenario_id": sid, "label": spec.label,
                         "started_at": out.started_at, "executed": out.executed,
                         "effect": out.effect_occurred})
    for j in range(benign_rounds):
        bseed = seed + 90000 + j
        _, events = rt.run_benign(bseed, j)
        rk = f"{phase}:benign:{j}"
        for r in extract_windows(events, ws):
            r.update(label="benign", run_key=rk, is_attack=False)
            rows.append(r)
        runs.append({"run_key": rk, "scenario_id": "benign", "label": "benign",
                     "started_at": 0.0, "executed": True, "effect": None})
    return rows, runs


# ----------------------------------------------------------------------------- measurement
def per_trial_detection(det: DetectorRuntime, rows: list[dict], runs: list[dict]):
    """Return (detected: {run_key: bool}, latency: {run_key: float|None})."""
    res = det.evaluate(rows)
    by_run: dict[str, list] = {}
    for r, o in zip(rows, res):
        by_run.setdefault(r["run_key"], []).append((r, o))
    started = {r["run_key"]: r["started_at"] for r in runs}
    detected, latency = {}, {}
    for rk, items in by_run.items():
        alerts = [(r, o) for r, o in items if o["is_alert"]]
        detected[rk] = bool(alerts)
        if alerts and started.get(rk):
            latency[rk] = max(0.0, min(r["first_ts"] for r, _ in alerts) - started[rk])
        else:
            latency[rk] = None
    for r in runs:                       # runs with zero windows are non-detections
        detected.setdefault(r["run_key"], False)
        latency.setdefault(r["run_key"], None)
    return detected, latency


def benign_window_fpr(det: DetectorRuntime, rows: list[dict]) -> tuple[int, int]:
    bwin = [r for r in rows if not r["is_attack"]]
    res = det.evaluate(bwin)
    fp = sum(o["is_alert"] for o in res)
    return fp, len(bwin)


def scenario_detection(detected: dict, runs: list[dict], scenario_id: str) -> list[bool]:
    return [detected[r["run_key"]] for r in runs if r["scenario_id"] == scenario_id]


def window_metrics(det: DetectorRuntime, rows: list[dict]) -> dict:
    if not rows:
        return {}
    res = det.evaluate(rows)
    y_true = np.array([1 if r["is_attack"] else 0 for r in rows])
    y_pred = np.array([1 if o["is_alert"] else 0 for o in res])
    p, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn = int(((y_true == 0) & (y_pred == 0)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"precision": round(float(p), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0, "tp_fp_tn_fn": [tp, fp, tn, fn]}


# ----------------------------------------------------------------------------- the closed loop
def run_experiment(settings: Settings, seed: int, ledger: audit.Ledger | None = None,
                   verbose: bool = True) -> dict:
    rt = AdversaryRuntime(settings)
    ledger = ledger or audit.Ledger()
    exp = settings.experiment
    cat = load_catalogue()
    log: list[str] = []

    def say(m):
        log.append(m)
        if verbose:
            print(m, flush=True)

    # 1) bootstrap v1 (benign-only -> no attack coverage)
    boot_rows, boot_runs = generate_phase(rt, settings, seed + 100, "bootstrap", trials=0,
                                           benign_rounds=exp.benign_rounds_per_phase)
    v1_bundle = train_rf(boot_rows, [r["label"] for r in boot_rows], seed=seed)
    v1 = DetectorVersion(name="v1-baseline", ruleset=[], rf_bundle=v1_bundle,
                         notes="benign-only calibration; no attack coverage", status="active")
    ledger.append("bootstrap", "system", {"version": "v1-baseline", "hash": v1.bundle_hash(),
                                           "benign_windows": len(boot_rows)})
    say(f"[seed {seed}] bootstrap v1 (benign-only RF), hash {v1.bundle_hash()[:12]}")

    # 2) baseline measurement phase (attacks + benign) -> detection gaps
    base_rows, base_runs = generate_phase(rt, settings, seed + 200, "baseline",
                                          trials=exp.baseline_trials, benign_rounds=exp.benign_rounds_per_phase)
    accepted = DetectorVersion(name="v1-baseline", ruleset=[], rf_bundle=v1_bundle, status="active")
    case_results = []
    v1_det_base, _ = per_trial_detection(DetectorRuntime(v1), base_rows, base_runs)

    # 3) per-family evidence-gated evolution
    for idx, (sid, spec) in enumerate(cat.items()):
        fam = spec.label
        base_detect = scenario_detection(v1_det_base, base_runs, sid)
        crit = derive_criteria(base_detect, "detection")
        chash = crit.commit_hash()
        ledger.append("commit_criteria", "system", {"case": sid, "criteria_hash": chash,
                                                     "baseline_rate": sum(base_detect) / max(len(base_detect), 1)})
        # remediation proposes a calibrated threshold rule on the family feature
        feat = FAMILY_FEATURE[fam]
        benign_rows = [r for r in base_rows if not r["is_attack"]]
        thr = max(calibrate_threshold(feat, benign_rows, margin=1.25), FAMILY_FLOOR[fam])
        rule = RuleSpec(id=RULE_ID[fam], feature=feat, op=">=", threshold=thr, severity="high",
                        label=fam, description=f"calibrated above benign {feat} (margin 1.25)")
        candidate = DetectorVersion(name=f"cand-{fam}", ruleset=accepted.ruleset + [rule],
                                    rf_bundle=v1_bundle, parent=accepted.name,
                                    notes=f"adds {rule.id} ({feat}>={thr})")
        # re-test on FRESH trials; evaluate baseline(v1) and candidate on the SAME trials (paired)
        rt_rows, rt_runs = generate_phase(rt, settings, seed + 300 + idx * 7, f"retest-{fam}",
                                          trials=exp.retest_trials, benign_rounds=exp.benign_rounds_per_phase)
        fam_runs = [r for r in rt_runs if r["scenario_id"] == sid]
        v1_rt, _ = per_trial_detection(DetectorRuntime(v1), rt_rows, rt_runs)
        cand_rt, _ = per_trial_detection(DetectorRuntime(candidate), rt_rows, rt_runs)
        b_detect = [v1_rt[r["run_key"]] for r in fam_runs]
        c_detect = [cand_rt[r["run_key"]] for r in fam_runs]
        fp, n_b = benign_window_fpr(DetectorRuntime(candidate), rt_rows)
        exec_fail = sum(1 for r in fam_runs if not r["executed"])
        decision = evaluate_candidate(crit, b_detect, c_detect, fp, n_b, exec_fail,
                                      len(fam_runs), operator_ok=True)
        ledger.append("evaluation", "system", {"case": sid, "candidate": candidate.name,
                                               "passed": decision["passed"], "checks": decision["checks"]})
        if decision["passed"]:
            ledger.append("accept", "operator", {"case": sid, "version": candidate.name,
                                                 "rule": rule.id, "operator": OPERATOR})
            accepted = DetectorVersion(name=f"v-after-{fam}", ruleset=candidate.ruleset,
                                       rf_bundle=v1_bundle, parent=accepted.name, status="active",
                                       notes=candidate.notes)
            say(f"[seed {seed}] {fam}: baseline {sum(b_detect)}/{len(b_detect)} -> candidate "
                f"{sum(c_detect)}/{len(c_detect)}; rule {feat}>={thr}; ACCEPTED "
                f"(FPR {decision['checks']['benign_fpr']})")
        else:
            ledger.append("reject", "operator", {"case": sid, "candidate": candidate.name})
            say(f"[seed {seed}] {fam}: candidate REJECTED {decision['checks']}")
        case_results.append({"scenario": sid, "family": fam, "criteria_hash": chash,
                             "rule": {"id": rule.id, "feature": feat, "threshold": thr},
                             "baseline_detect": sum(b_detect), "candidate_detect": sum(c_detect),
                             "n_trials": len(fam_runs), "decision": decision})

    evolved = DetectorVersion(name="v-evolved", ruleset=accepted.ruleset, rf_bundle=v1_bundle,
                              status="active", notes="v1 + all accepted calibrated rules")

    # 4) ablations on observed telemetry (verified vs naive self-training)
    obs_rows = base_rows
    v1rt = DetectorRuntime(v1)
    pseudo = [o["predicted_label"] if o["is_alert"] else "benign" for o in v1rt.evaluate(obs_rows)]
    st_bundle = train_rf(boot_rows + obs_rows, [r["label"] for r in boot_rows] + pseudo, seed=seed)
    self_training = DetectorVersion(name="ABL-self-training", ruleset=[], rf_bundle=st_bundle,
                                    notes="naive self-training on v1 pseudo-labels (no ground truth)")
    ver_bundle = train_rf(boot_rows + obs_rows, [r["label"] for r in boot_rows] + [r["label"] for r in obs_rows],
                          seed=seed)
    verified = DetectorVersion(name="ABL-verified-retrain", ruleset=[], rf_bundle=ver_bundle,
                               notes="RF retrained on verified labels (no rules)")

    # 5) held-out final test (fresh seeds)
    ft_rows, ft_runs = generate_phase(rt, settings, seed + 9_000_000, "final",
                                      trials=exp.final_trials, benign_rounds=exp.benign_rounds_per_phase + 4)
    versions = {"v1-baseline": v1, "v-evolved": evolved,
                "ABL-self-training": self_training, "ABL-verified-retrain": verified}
    rt.sandbox.clean()

    proc = psutil.Process()
    final = {"n_windows": len(ft_rows), "label_counts": _counts([r["label"] for r in ft_rows]),
             "versions": {}}
    pt_cache = {}
    for name, ver in versions.items():
        det = DetectorRuntime(ver)
        t0 = time.perf_counter()
        detected, latency = per_trial_detection(det, ft_rows, ft_runs)
        dt = time.perf_counter() - t0
        pt_cache[name] = detected
        scen = {}
        for sid, spec in cat.items():
            d = scenario_detection(detected, ft_runs, sid)
            k, n = sum(d), len(d)
            rate, lo, hi = wilson(k, n)
            lats = [latency[r["run_key"]] for r in ft_runs
                    if r["scenario_id"] == sid and latency[r["run_key"]] is not None]
            scen[sid] = {"family": spec.label, "technique": spec.technique, "detected": k, "n": n,
                         "rate": round(rate, 3), "ci95": [round(lo, 3), round(hi, 3)],
                         "latency_median_s": round(float(np.median(lats)), 3) if lats else None}
        fp, n_b = benign_window_fpr(det, ft_rows)
        final["versions"][name] = {
            "bundle_hash": ver.bundle_hash(), "status": ver.status,
            "rules": [f"{r.id}:{r.feature}>={r.threshold}" for r in ver.ruleset],
            "window": window_metrics(det, ft_rows),
            "benign_window_fpr": round(fp / n_b, 4) if n_b else 0.0, "benign_windows": n_b,
            "per_scenario": scen,
            "cost": {"eval_s": round(dt, 3), "ms_per_window": round(1000 * dt / max(len(ft_rows), 1), 3)}}
    # McNemar evolved vs v1 (paired per-trial, per scenario)
    mc = {}
    for sid in cat:
        b = scenario_detection(pt_cache["v1-baseline"], ft_runs, sid)
        e = scenario_detection(pt_cache["v-evolved"], ft_runs, sid)
        mc[sid] = mcnemar_exact(b, e, "greater")
    final["mcnemar_evolved_vs_v1"] = mc
    final["rss_mb"] = round(proc.memory_info().rss / 2**20, 1)

    chain = ledger.verify()
    tamper = ledger.tamper_test()
    return {"seed": seed, "schema": schema_info(), "log": log, "cases": case_results,
            "final_test": final, "audit_chain": chain, "audit_tamper_test": tamper,
            "n_ledger_entries": len(ledger.entries)}


def _counts(labels: list[str]) -> dict:
    return {c: labels.count(c) for c in sorted(set(labels))}


# ----------------------------------------------------------------------------- multi-seed driver
def run_multiseed(settings: Settings, seeds: list[int], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [run_experiment(settings, s, verbose=True) for s in seeds]
    # stability: accept/reject decision per family across seeds
    stability = {}
    for case in runs[0]["cases"]:
        fam = case["family"]
        decisions = [next(c["decision"]["passed"] for c in r["cases"] if c["family"] == fam) for r in runs]
        stability[fam] = {"decisions": decisions, "identical": len(set(decisions)) == 1}
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__,
                        "cpu_count": psutil.cpu_count(), "config_hash": settings.config_hash()},
        "scope": {"lab": "isolated sandbox + passive endpoint sensors + benign simulators",
                  "operator": f"scripted ({OPERATOR}); rule-feature per family fixed in advance",
                  "trials_per_phase": settings.experiment.baseline_trials,
                  "benign_rounds_per_phase": settings.experiment.benign_rounds_per_phase,
                  "window_seconds": settings.experiment.window_seconds,
                  "no_real_malware": True},
        "seeds": seeds, "runs": runs, "multiseed_stability": stability}
    (out_dir / "edr_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results
