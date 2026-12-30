"""Experiment 4 -- statistical reliability of the evidence gate.

The gate's job is to accept a candidate detector only when the evidence that it
is genuinely reliable is strong enough, and to reject it otherwise. We quantify
how well four acceptance policies do that job on *synthetic candidate-performance
records with known ground truth*, so the decision quality can be measured
against truth rather than described.

Setup. A candidate has an unknown true per-trial detection probability p_cand
against a weak baseline with true rate p_base. "Genuinely deployable" is defined
as p_cand >= FLOOR (the same 0.70 reliability floor the system commits to). For
each (p_cand, n) we draw R independent paired trial sets (candidate and baseline
Bernoulli per trial) and apply each policy:

  point   : accept if observed candidate_rate - baseline_rate >= MIN_GAIN
  ci      : accept if Wilson 95% lower bound of candidate_rate >= FLOOR
  paired  : accept if paired exact McNemar p < ALPHA (candidate > baseline)
  gate    : accept if McNemar p < ALPHA AND Wilson LCB >= FLOOR AND gain >= MIN_GAIN
            (the complete pre-committed gate used by SAGE-EDR)

We report, per policy: false-accept rate (accepting a candidate whose true rate
is below the floor), false-reject rate (rejecting a genuinely deployable one),
overall decision error, decision consistency, Wilson interval coverage, and the
effect of sample size.

Run:  python -m sage_edr.evaluation.gate_validation
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from sage_edr.evaluation.stats import mcnemar_exact, wilson

FLOOR = 0.70
ALPHA = 0.05
MIN_GAIN = 0.30


def _draw(p_cand: float, p_base: float, n: int, rng: random.Random) -> tuple[list[bool], list[bool]]:
    b = [rng.random() < p_base for _ in range(n)]
    c = [rng.random() < p_cand for _ in range(n)]
    return b, c


def _decisions(b: list[bool], c: list[bool]) -> dict:
    n = len(c)
    rate_c = sum(c) / n
    rate_b = sum(b) / n
    _, lcb, _ = wilson(sum(c), n)
    mc = mcnemar_exact(b, c, "greater")["p_value"]
    gain = rate_c - rate_b
    point = gain >= MIN_GAIN
    # FAIR point policy (Issue 3): same operational adequacy requirement as the gate
    # (observed rate must meet the floor), but on the point estimate, not the Wilson bound.
    # The gap between point_floor and ci isolates the contribution of the confidence bound.
    point_floor = rate_c >= FLOOR
    ci = lcb >= FLOOR
    paired = mc < ALPHA
    gate = (mc < ALPHA) and (lcb >= FLOOR) and (gain >= MIN_GAIN)
    # component ablations of the full gate (remove exactly one check)
    abl_no_wilson = (mc < ALPHA) and (gain >= MIN_GAIN)                 # A4: drop Wilson floor
    abl_no_paired = (lcb >= FLOOR) and (gain >= MIN_GAIN)              # A3: drop paired McNemar
    abl_no_gain = (mc < ALPHA) and (lcb >= FLOOR)                      # drop min-gain
    # A2: no pre-commitment -> criteria chosen after seeing data (accept if ANY single
    # plausible criterion passes, i.e. the most permissive post-hoc choice)
    abl_no_precommit = point or paired or ci
    return {"point": point, "point_floor": point_floor, "ci": ci, "paired": paired,
            "gate": gate, "lcb": lcb,
            "abl_no_wilson": abl_no_wilson, "abl_no_paired": abl_no_paired,
            "abl_no_gain": abl_no_gain, "abl_no_precommit": abl_no_precommit}


def run(seeds_grid=None, n_grid=(10, 30, 100, 200), reps: int = 2000,
        p_base: float = 0.05, out: str = "reports_edr/gate_validation.json") -> dict:
    p_grid = [round(x, 2) for x in np.arange(0.40, 1.001, 0.05)]
    policies = ["point", "point_floor", "ci", "paired", "gate", "abl_no_wilson", "abl_no_paired",
                "abl_no_gain", "abl_no_precommit"]
    rng = random.Random(20261218)
    # per (n, p_cand, policy): P(accept); plus Wilson coverage per (n, p_cand)
    accept = {n: {p: {pol: 0 for pol in policies} for p in p_grid} for n in n_grid}
    coverage = {n: {p: 0 for p in p_grid} for n in n_grid}
    for n in n_grid:
        for p in p_grid:
            cov = 0
            for _ in range(reps):
                b, c = _draw(p, p_base, n, rng)
                d = _decisions(b, c)
                for pol in policies:
                    accept[n][p][pol] += int(d[pol])
                # Wilson coverage: does the 95% interval of candidate contain p?
                _, lo, hi = wilson(sum(c), n)
                cov += int(lo <= p <= hi)
            coverage[n][p] = cov / reps
            for pol in policies:
                accept[n][p][pol] /= reps

    # aggregate decision-error rates over the p grid, split by truth vs the floor.
    # Pool the Bernoulli accept/reject events so false-accept / false-reject carry a
    # Wilson 95% CI over all (below-/above-floor candidate x repetition) draws.
    summary = {}
    for n in n_grid:
        below = [p for p in p_grid if p < FLOOR]
        above = [p for p in p_grid if p >= FLOOR]
        n_below, n_above = len(below) * reps, len(above) * reps
        summary[n] = {}
        for pol in policies:
            fa_k = int(round(sum(accept[n][p][pol] for p in below) * reps))  # false accepts
            fr_k = int(round(sum(1 - accept[n][p][pol] for p in above) * reps))  # false rejects
            fa, fa_lo, fa_hi = wilson(fa_k, n_below)
            fr, fr_lo, fr_hi = wilson(fr_k, n_above)
            summary[n][pol] = {"false_accept_rate": round(fa, 4),
                               "false_accept_ci95": [round(fa_lo, 4), round(fa_hi, 4)],
                               "false_reject_rate": round(fr, 4),
                               "false_reject_ci95": [round(fr_lo, 4), round(fr_hi, 4)],
                               "balanced_error": round((fa + fr) / 2, 4)}
        summary[n]["wilson_coverage_mean"] = round(float(np.mean(list(coverage[n].values()))), 4)
        summary[n]["n_draws"] = {"below_floor": n_below, "above_floor": n_above}

    results = {"params": {"floor": FLOOR, "alpha": ALPHA, "min_gain": MIN_GAIN,
                          "p_base": p_base, "reps": reps, "n_grid": list(n_grid),
                          "p_grid": p_grid},
               "accept_prob": accept, "wilson_coverage": coverage, "summary": summary}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, default=str), encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run()
    print("FLOOR", FLOOR, "ALPHA", ALPHA, "MIN_GAIN", MIN_GAIN)
    for n, s in r["summary"].items():
        print(f"\n n={n}  (Wilson coverage {s['wilson_coverage_mean']})")
        for pol in ["point", "point_floor", "ci", "paired", "gate"]:
            fa = s[pol]["false_accept_ci95"]; fr = s[pol]["false_reject_ci95"]
            print(f"   {pol:11s} FA={s[pol]['false_accept_rate']:.3f} [{fa[0]:.3f},{fa[1]:.3f}]  "
                  f"FR={s[pol]['false_reject_rate']:.3f} [{fr[0]:.3f},{fr[1]:.3f}]")
