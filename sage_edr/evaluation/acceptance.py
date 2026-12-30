"""Evidence-gated acceptance. A candidate detector is accepted for a case only if, against criteria
hash-committed BEFORE it was evaluated: (1) it beats the baseline on a paired exact McNemar test;
(2) the Wilson lower bound of its per-trial detection clears the floor; (3) its benign false-positive
rate stays under the frozen bound; (4) execution-failure budget is respected -- and the operator
approves. Reuses the validated statistics from the SAGE-IDS codebase."""
from __future__ import annotations

from sage_edr.evaluation.stats import mcnemar_exact, wilson

from ..schemas import AcceptanceCriteria


def derive_criteria(baseline_detect: list[bool], objective: str = "detection") -> AcceptanceCriteria:
    return AcceptanceCriteria(
        objective=objective,
        trigger_min_detection_gain=0.3,
        trigger_mcnemar_alpha=0.05,
        trigger_min_detection_rate_lcb=0.7,
        regression_noninferiority_margin=0.1,
        benign_fpr_max=0.02,
        require_benign_health=True,
        max_execution_failure_rate=0.1,
        derived_from={"baseline_detection_rate": round(sum(baseline_detect) / max(len(baseline_detect), 1), 3),
                      "n_trials": len(baseline_detect)},
    )


def evaluate_candidate(criteria: AcceptanceCriteria, baseline_detect: list[bool],
                       candidate_detect: list[bool], benign_fp: int, benign_n: int,
                       exec_failures: int, n_trials: int, operator_ok: bool) -> dict:
    mc = mcnemar_exact(baseline_detect, candidate_detect, "greater")
    k = sum(candidate_detect)
    rate, lcb, ucb = wilson(k, len(candidate_detect))
    fpr = benign_fp / benign_n if benign_n else 0.0
    gain = rate - (sum(baseline_detect) / max(len(baseline_detect), 1))
    checks = {
        "mcnemar_p": mc["p_value"], "mcnemar_pass": mc["p_value"] < criteria.trigger_mcnemar_alpha,
        "detection_gain": round(gain, 3), "gain_pass": gain >= criteria.trigger_min_detection_gain,
        "detection_rate": round(rate, 3), "detection_lcb": round(lcb, 3),
        "lcb_pass": lcb >= criteria.trigger_min_detection_rate_lcb,
        "benign_fpr": round(fpr, 4), "fpr_pass": fpr <= criteria.benign_fpr_max,
        "exec_fail_rate": round(exec_failures / max(n_trials, 1), 3),
        "exec_pass": exec_failures / max(n_trials, 1) <= criteria.max_execution_failure_rate,
        "operator_ok": operator_ok,
    }
    passed = all([checks["mcnemar_pass"], checks["gain_pass"], checks["lcb_pass"], checks["fpr_pass"],
                  checks["exec_pass"], operator_ok])
    return {"passed": passed, "checks": checks,
            "criteria_hash": criteria.commit_hash()}
