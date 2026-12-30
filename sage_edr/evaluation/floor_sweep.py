"""Experiment 10 -- sensitivity of the evidence gate to its reliability floor.

A reviewer may ask whether the 0.70 Wilson floor is arbitrary. This experiment
sweeps the floor tau over a grid and, on the same synthetic candidate-quality
population used in gate_validation (true per-trial detection probability drawn
uniformly over a grid, weak baseline), measures how the full pre-committed gate's
decision quality moves with tau:

  - false-accept rate : P(accept | candidate truly below the OPERATIONAL bar)
  - false-reject rate : P(reject  | candidate truly at/above the OPERATIONAL bar)
  - balanced error    : (false-accept + false-reject) / 2
  - admitted fraction : P(accept) over the whole population

The operational bar (what counts as "genuinely deployable") is held FIXED at
OP_BAR; only the gate's floor tau varies. This isolates the floor as an operating
point: a low tau admits under-powered detectors (false accepts rise), a high tau
rejects good ones (false rejects rise), and the balanced error is minimised near
the committed 0.70. Every number is measured by simulation against known truth.

Run:  python -m sage_edr.evaluation.floor_sweep
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from sage_edr.evaluation.stats import mcnemar_exact, wilson

OP_BAR = 0.70     # operational definition of "genuinely deployable" (fixed)
ALPHA = 0.05
MIN_GAIN = 0.30


def _draw(p_cand: float, p_base: float, n: int, rng: random.Random):
    b = [rng.random() < p_base for _ in range(n)]
    c = [rng.random() < p_cand for _ in range(n)]
    return b, c


def run(tau_grid=None, n: int = 30, reps: int = 2000, p_base: float = 0.05,
        out: str = "reports_edr/floor_sweep.json") -> dict:
    if tau_grid is None:
        tau_grid = [round(x, 2) for x in np.arange(0.50, 0.951, 0.05)]
    p_grid = [round(x, 2) for x in np.arange(0.40, 1.001, 0.05)]
    rng = random.Random(20261226)

    # Pre-draw decisions once per (p_cand, rep); reuse across tau so the only thing
    # that changes across the sweep is the floor, not the sampling noise.
    draws = {p: [] for p in p_grid}
    for p in p_grid:
        for _ in range(reps):
            b, c = _draw(p, p_base, n, rng)
            rate_c = sum(c) / n
            rate_b = sum(b) / n
            _, lcb, _ = wilson(sum(c), n)
            mc = mcnemar_exact(b, c, "greater")["p_value"]
            draws[p].append((lcb, mc < ALPHA, (rate_c - rate_b) >= MIN_GAIN))

    below = [p for p in p_grid if p < OP_BAR]
    above = [p for p in p_grid if p >= OP_BAR]
    nb, na = len(below) * reps, len(above) * reps
    npop = len(p_grid) * reps

    rows = []
    for tau in tau_grid:
        fa_k = fr_k = adm_k = 0
        for p in p_grid:
            for lcb, paired_ok, gain_ok in draws[p]:
                accept = paired_ok and gain_ok and (lcb >= tau)
                adm_k += int(accept)
                if p < OP_BAR:
                    fa_k += int(accept)
                else:
                    fr_k += int(not accept)
        fa, fa_lo, fa_hi = wilson(fa_k, nb)
        fr, fr_lo, fr_hi = wilson(fr_k, na)
        adm = adm_k / npop
        rows.append({"tau": tau,
                     "false_accept_rate": round(fa, 4), "false_accept_ci95": [round(fa_lo, 4), round(fa_hi, 4)],
                     "false_reject_rate": round(fr, 4), "false_reject_ci95": [round(fr_lo, 4), round(fr_hi, 4)],
                     "balanced_error": round((fa + fr) / 2, 4),
                     "admitted_fraction": round(adm, 4)})

    best = min(rows, key=lambda r: r["balanced_error"])
    results = {"params": {"op_bar": OP_BAR, "alpha": ALPHA, "min_gain": MIN_GAIN,
                          "n": n, "reps": reps, "p_base": p_base,
                          "tau_grid": tau_grid, "p_grid": p_grid},
               "rows": rows, "argmin_balanced_error": best["tau"],
               "committed_floor": 0.70}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, default=str), encoding="utf-8")
    return results


if __name__ == "__main__":
    r = run()
    print(f"floor sweep (n={r['params']['n']}, reps={r['params']['reps']}, op-bar={OP_BAR}):")
    print(f"{'tau':>5} {'false-acc':>10} {'false-rej':>10} {'bal-err':>8} {'admitted':>9}")
    for row in r["rows"]:
        print(f"{row['tau']:>5.2f} {row['false_accept_rate']:>10.3f} "
              f"{row['false_reject_rate']:>10.3f} {row['balanced_error']:>8.3f} "
              f"{row['admitted_fraction']:>9.3f}")
    print(f"balanced-error minimised at tau={r['argmin_balanced_error']} "
          f"(committed floor {r['committed_floor']})")
