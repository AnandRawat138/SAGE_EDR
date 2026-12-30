# SAGE-EDR

**Statistically governed detector evolution for Endpoint Detection and Response.**

SAGE-EDR is a research prototype of an endpoint detection system whose detectors
are allowed to *self-evolve* — but only through a pre-committed, statistically
grounded **evidence gate**. A candidate detector (a calibrated threshold rule or a
verified-label retrained model) is promoted to replace the running incumbent *only*
when it clears every hash-committed acceptance criterion and a scripted operator
approves. Every decision is written to a tamper-evident, hash-chained audit ledger.

This repository contains the complete source code and the measured result JSON
(including the audit ledger) behind the accompanying paper. All numbers in the
paper are produced programmatically by the scripts here — nothing is hand-entered.

> **No real malware.** All offensive behaviour is produced by bounded, benign
> simulators confined to an allowlisted sandbox (plus one removable `HKCU` lab
> registry key). Active simulation is **opt-in** and disabled by default.

## The evidence gate

A candidate is accepted only if **all** of the following hold:

| Criterion | Meaning |
|---|---|
| Paired McNemar `p < α` | Candidate detects significantly more than the incumbent on the *same* trials |
| Wilson LCB `≥ φ` | Lower confidence bound on the detection rate clears a reliability floor |
| Gain `≥ γ` | Minimum absolute improvement over the incumbent |
| Benign FPR UCB `≤ ε` | *Upper* confidence bound on the benign false-positive rate stays bounded |
| No regression | No earlier accepted family degrades |
| Execution validity | The candidate actually ran on the evaluation windows |
| Operator approval | A scripted operator gate signs off |

Accepted versions are frozen, hash-logged, and become the next incumbent;
rejected ones leave the incumbent in place.

## Simulated behaviours (benign)

| Label | ATT&CK | Behaviour reproduced |
|---|---|---|
| `ransomware` | T1486 | High-entropy file-churn and rename burst from one actor |
| `spyware` | T1005 | Staged collection / read activity over local data |
| `badusb` | T1200 | HID-style injected input / device-driven actions |
| `injection` | T1547 | Persistence via startup/registry autostart |

## Layout

```
sage_edr/
  sensors/        passive sensors: filesystem, process, persistence
  detection/      features, rule detectors, model detector
  lab/            the bounded, allowlisted sandbox + simulators
  evaluation/     experiments (each runnable as `python -m ...`)
    stats.py      vendored interval estimates + exact McNemar (numpy/scipy only)
  audit.py        hash-chained tamper-evident ledger
  security.py     sandbox allowlist + opt-in active-sim guard
  config.py, schemas.py, bus.py
  configs/scenarios.yaml   the approved simulator catalogue
reports_edr/      measured result JSON for every experiment (+ audit ledger)
```

## Running

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The passive, benign experiments (acceptance gate, baselines, ablations,
sensitivity sweeps) run with no special flags, e.g.:

```bash
python -m sage_edr.evaluation.strong_incumbent    # strong-incumbent ablation
python -m sage_edr.evaluation.gate_validation      # gate vs point / significance-only
python -m sage_edr.evaluation.floor_sweep          # Wilson-floor sensitivity
python -m sage_edr.evaluation.baselines            # 10 detectors on one dataset
python -m sage_edr.evaluation.multigen             # multi-generation acceptance record
```

Experiments that exercise the **active** simulators require explicit opt-in and
should not run concurrently with other work on the same machine:

```bash
SAGE_EDR_ENABLE_ACTIVE=1 python -m sage_edr.evaluation.dataset
SAGE_EDR_ENABLE_ACTIVE=1 python -m sage_edr.evaluation.tri_outcome
```

Pre-computed outputs for all experiments are committed under `reports_edr/`, so
the paper's tables and figures can be reproduced without re-running the sandbox.

## License

No license is set yet. Until one is added, treat the contents as
all-rights-reserved and contact the authors for any reuse beyond review.
