"""Issue-1 experiment -- gated vs. ungated deployment of IDENTICAL candidates.

The comparison with XGBoost conflates two things: the quality of a *classifier*
and the quality of a *deployment decision*. This experiment isolates the second.
A stream of candidate detectors arrives over time; each has a fixed TRUE detection
rate and TRUE benign FPR (unknown to the system) and is accompanied by a finite,
noisy offline evaluation record (paired per-trial outcomes against the current
incumbent, plus a benign sample). Three governance policies decide, from the SAME
records, whether to replace the incumbent:

  ungated-point        deploy if the sample detection rate beats the incumbent
  ungated-point-floor  deploy if the sample detection rate meets the floor
                       (a FAIR point policy with the same adequacy requirement)
  gated (SAGE-EDR)     deploy only on paired-McNemar significance AND Wilson
                       lower bound >= floor AND min-gain AND benign-FPR bound

The underlying classifier quality is identical across policies; only the decision
rule differs. We report the TRUE quality of what each policy actually deploys.

Run:  python -m sage_edr.evaluation.gated_vs_ungated
"""
from __future__ import annotations

import json
import random
import statistics as st
from pathlib import Path

from sage_edr.evaluation.stats import mcnemar_exact, wilson

FLOOR = 0.70
ALPHA = 0.05
MIN_GAIN = 0.05        # a deployment must show at least this sample gain to be considered
FPR_BOUND = 0.05
N_EVAL = 40            # offline evaluation trials per candidate (paired) + equal benign trials
K_CANDIDATES = 40      # candidates arriving over the deployment timeline
REPS = 400


def _sample(rate: float, n: int, rng: random.Random) -> list[bool]:
    return [rng.random() < rate for _ in range(n)]


def _candidate_stream(rng: random.Random):
    """Half the candidates are genuinely adequate (true rate well above the floor at low FPR);
    half are inadequate -- importantly including ones that still *look* better than a weak
    incumbent (true rate between the incumbent and the floor) or carry an elevated FPR."""
    stream = []
    for _ in range(K_CANDIDATES):
        if rng.random() < 0.5:
            true_rate = rng.uniform(0.80, 0.99)       # adequate
            true_fpr = rng.uniform(0.0, 0.03)
        else:
            true_rate = rng.uniform(0.40, 0.69)       # inadequate (below floor)
            true_fpr = rng.uniform(0.0, 0.12)
        stream.append((true_rate, true_fpr))
    return stream


def _decide(policy: str, b: list[bool], c: list[bool], benign: list[bool]):
    n = len(c)
    rate_c = sum(c) / n
    rate_b = sum(b) / n
    fpr = sum(benign) / len(benign)
    gain = rate_c - rate_b
    if policy == "ungated-point":
        return gain > 0
    if policy == "ungated-point-floor":
        return (rate_c >= FLOOR) and (gain > 0)
    if policy == "gated":
        _, lcb, _ = wilson(sum(c), n)
        p = mcnemar_exact(b, c, "greater")["p_value"]
        return (p < ALPHA) and (lcb >= FLOOR) and (gain >= MIN_GAIN) and (fpr <= FPR_BOUND)
    raise ValueError(policy)


def _run_timeline(policy: str, stream, rng: random.Random) -> dict:
    inc_rate, inc_fpr = 0.30, 0.0       # weak benign-only incumbent, as at bootstrap
    deployed_rates, regressions, inadequate_deploys, fpr_violations = [], 0, 0, 0
    worst_fpr = inc_fpr
    for true_rate, true_fpr in stream:
        b = _sample(inc_rate, N_EVAL, rng)
        c = _sample(true_rate, N_EVAL, rng)
        benign = _sample(true_fpr, N_EVAL, rng)
        if _decide(policy, b, c, benign):
            if true_rate < inc_rate - 1e-9:
                regressions += 1
            if true_rate < FLOOR:
                inadequate_deploys += 1
            if true_fpr > FPR_BOUND:
                fpr_violations += 1
            inc_rate, inc_fpr = true_rate, true_fpr     # the deployed detector really changes
            worst_fpr = max(worst_fpr, true_fpr)
        deployed_rates.append(inc_rate)
    return {"final_true_rate": inc_rate, "final_true_fpr": inc_fpr,
            "time_avg_true_rate": st.mean(deployed_rates),
            "regressions_deployed": regressions, "inadequate_deployed": inadequate_deploys,
            "fpr_violations": fpr_violations, "worst_deployed_fpr": worst_fpr}


def run(out: str = "reports_edr/gated_vs_ungated.json") -> dict:
    policies = ["ungated-point", "ungated-point-floor", "gated"]
    agg = {p: {k: [] for k in ("final_true_rate", "time_avg_true_rate", "regressions_deployed",
                               "inadequate_deployed", "fpr_violations", "worst_deployed_fpr",
                               "final_true_fpr")} for p in policies}
    for rep in range(REPS):
        rng = random.Random(20261218 + rep)
        stream = _candidate_stream(random.Random(7_000 + rep))   # identical stream across policies
        for p in policies:
            r = _run_timeline(p, stream, random.Random(99_000 + rep))
            for k in agg[p]:
                agg[p][k].append(r[k])

    def ci(xs):
        m = st.mean(xs)
        half = 1.96 * (st.pstdev(xs) / (len(xs) ** 0.5)) if len(xs) > 1 else 0.0
        return round(m, 4), round(half, 4)

    summary = {}
    for p in policies:
        summary[p] = {k: {"mean": ci(agg[p][k])[0], "ci95": ci(agg[p][k])[1]} for k in agg[p]}
    obj = {"params": {"floor": FLOOR, "alpha": ALPHA, "min_gain": MIN_GAIN, "fpr_bound": FPR_BOUND,
                      "n_eval": N_EVAL, "k_candidates": K_CANDIDATES, "reps": REPS,
                      "candidate_mix": "50% adequate (rate 0.80-0.99), 50% inadequate (0.40-0.69)"},
           "summary": summary}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return obj


if __name__ == "__main__":
    r = run()
    hdr = ("policy", "final rate", "time-avg", "regress", "inadeq", "fpr-viol", "worst FPR")
    print(f"{hdr[0]:20s} {hdr[1]:>10} {hdr[2]:>9} {hdr[3]:>8} {hdr[4]:>7} {hdr[5]:>9} {hdr[6]:>10}")
    for p, s in r["summary"].items():
        print(f"{p:20s} {s['final_true_rate']['mean']:10.3f} {s['time_avg_true_rate']['mean']:9.3f} "
              f"{s['regressions_deployed']['mean']:8.2f} {s['inadequate_deployed']['mean']:7.2f} "
              f"{s['fpr_violations']['mean']:9.2f} {s['worst_deployed_fpr']['mean']:10.3f}")
