"""Experiment 7 -- component value under a STRONG incumbent.

In the weak-incumbent ablation (gate_validation) the Wilson floor dominates and
the paired McNemar test and minimum-gain requirement add nothing, because any
candidate that clears the floor is already a large improvement over a near-zero
incumbent. That does not show those components are useless -- it shows they are
not exercised in that regime. This experiment exercises them.

Setup. The incumbent already detects the family well (true rate P0 = 0.80). A new
candidate arrives with true rate p_cand. "Worth deploying" is defined as a
MATERIAL improvement over the incumbent: p_cand - P0 >= GAMMA_TRUE. A candidate
that merely matches the incumbent (p_cand ~ P0) still clears the 0.70 reliability
floor, so a floor-only policy will wrongly deploy it -- churning the detector for
no gain, and spending risk on an unvalidated change. The paired test and the
minimum-gain requirement are exactly what reject such non-improvements.

Policies compared (all require the Wilson LCB >= FLOOR; they differ in what else):
  floor_only     : LCB >= FLOOR                              (no paired, no gain)
  +paired        : LCB >= FLOOR and McNemar p < ALPHA        (no gain)
  +gain          : LCB >= FLOOR and (rate - P0) >= GAMMA     (no paired)
  full_gate      : LCB >= FLOOR and McNemar and gain         (complete)

We report, per policy: false-accept (deploying a non-improvement) and false-reject
(declining a true improvement), with Wilson 95% CIs. The paired test and min-gain
show their independent value here precisely because the incumbent is strong.

Run:  python -m sage_edr.evaluation.strong_incumbent
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from sage_edr.evaluation.stats import mcnemar_exact, wilson

P0 = 0.80          # strong incumbent true detection rate
FLOOR = 0.70       # Wilson reliability floor
ALPHA = 0.05       # paired McNemar level
GAMMA = 0.10       # required observed gain over the incumbent
GAMMA_TRUE = 0.10  # true improvement that defines "worth deploying"


def _paired(p_cand: float, p0: float, n: int, rng: random.Random):
    inc = [rng.random() < p0 for _ in range(n)]
    cand = [rng.random() < p_cand for _ in range(n)]
    return inc, cand


def _decide(inc, cand):
    n = len(cand)
    rate_c = sum(cand) / n
    rate_i = sum(inc) / n
    _, lcb, _ = wilson(sum(cand), n)
    mc = mcnemar_exact(inc, cand, "greater")["p_value"]
    gain = rate_c - rate_i
    floor_ok = lcb >= FLOOR
    paired_ok = mc < ALPHA
    gain_ok = gain >= GAMMA
    return {
        "floor_only": floor_ok,
        "+paired": floor_ok and paired_ok,
        "+gain": floor_ok and gain_ok,
        "full_gate": floor_ok and paired_ok and gain_ok,
    }


def run(n: int = 60, reps: int = 3000, out: str = "reports_edr/strong_incumbent.json") -> dict:
    # candidate true rates around and above the incumbent
    p_grid = [round(x, 2) for x in np.arange(0.70, 1.001, 0.02)]
    policies = ["floor_only", "+paired", "+gain", "full_gate"]
    rng = random.Random(20261226)
    # a candidate is a true improvement iff p_cand - P0 >= GAMMA_TRUE
    improve = [p for p in p_grid if (p - P0) >= GAMMA_TRUE]
    nonimprove = [p for p in p_grid if (p - P0) < GAMMA_TRUE]
    n_imp, n_non = len(improve) * reps, len(nonimprove) * reps
    fa = {pol: 0 for pol in policies}   # deploy a non-improvement
    fr = {pol: 0 for pol in policies}   # decline a true improvement
    for p in p_grid:
        is_improvement = (p - P0) >= GAMMA_TRUE
        for _ in range(reps):
            inc, cand = _paired(p, P0, n, rng)
            d = _decide(inc, cand)
            for pol in policies:
                if is_improvement and not d[pol]:
                    fr[pol] += 1
                if (not is_improvement) and d[pol]:
                    fa[pol] += 1
    summary = {}
    for pol in policies:
        a, alo, ahi = wilson(fa[pol], n_non)
        r, rlo, rhi = wilson(fr[pol], n_imp)
        summary[pol] = {"false_accept_rate": round(a, 4), "false_accept_ci95": [round(alo, 4), round(ahi, 4)],
                        "false_reject_rate": round(r, 4), "false_reject_ci95": [round(rlo, 4), round(rhi, 4)],
                        "balanced_error": round((a + r) / 2, 4)}
    results = {"params": {"incumbent_rate": P0, "floor": FLOOR, "alpha": ALPHA,
                          "gain": GAMMA, "gamma_true": GAMMA_TRUE, "n": n, "reps": reps,
                          "p_grid": p_grid},
               "n_draws": {"improvement": n_imp, "non_improvement": n_non},
               "summary": summary}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, default=str), encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run()
    print(f"strong incumbent P0={P0}, floor={FLOOR}, true-improvement gap>={GAMMA_TRUE} (n={r['params']['n']}, reps={r['params']['reps']})")
    print(f"{'policy':>12} {'false-accept':>13} {'false-reject':>13} {'bal-err':>8}")
    for pol, s in r["summary"].items():
        print(f"{pol:>12} {s['false_accept_rate']:>13.3f} {s['false_reject_rate']:>13.3f} {s['balanced_error']:>8.3f}")
