"""Validated schemas for SAGE-EDR (Pydantic v2).

Endpoint telemetry is heterogeneous (process / file / HID / registry). It is normalised into one
canonical `EndpointEvent`. Per-(actor, window) aggregates form the `edr-v1` feature schema used by
both the rule engine and the RandomForest detector. The three trial outcomes -- executed, security
effect, detected -- are recorded separately and never conflated, exactly as in SAGE-IDS.
"""
from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DataOrigin = Literal["live_host", "synthetic_fixture", "replay"]
EventKind = Literal[
    "proc_start", "proc_stop", "child_spawn",
    "file_create", "file_modify", "file_rename", "file_delete", "file_read",
    "hid_connect", "keystroke",
    "reg_write", "startup_write",
]
AttackLabel = Literal["benign", "ransomware", "spyware", "badusb", "injection"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- canonical event
class EndpointEvent(Strict):
    ts: float
    kind: EventKind
    actor: str                      # stable identity, e.g. "proc:<pid>:<name>" or "hid:<device>"
    pname: str = ""                 # process image name
    pid: int = 0
    ppid: int = 0
    path: str = ""                  # file / registry path (if any)
    nbytes: int = 0                 # size of the content read/written (if any)
    entropy: float = 0.0            # Shannon entropy (bits/byte) of written content, if measured
    detail: dict[str, Any] = {}
    data_origin: DataOrigin = "live_host"
    sensor: str = ""


# --------------------------------------------------------------------------- feature schema
SCHEMA_VERSION = "edr-v1"
FEATURES = [
    "n_events", "event_rate", "distinct_paths",
    "n_file_create", "n_file_modify", "n_file_rename", "n_file_delete", "n_file_change",
    "file_entropy_mean", "distinct_ext_written", "n_file_read", "read_write_ratio",
    "n_child_proc", "n_keystrokes", "keystroke_rate", "min_keystroke_interval_ms",
    "n_reg_write", "n_startup_write",
]
SCHEMA_HASH = hashlib.sha256((SCHEMA_VERSION + "|" + ",".join(FEATURES)).encode()).hexdigest()

# Features the remediation agent may build threshold rules on (monotone-suspicious when larger,
# except min_keystroke_interval_ms which is handled by keystroke_rate instead).
RuleFeature = Literal[
    "n_file_change", "file_entropy_mean", "distinct_ext_written", "n_file_read",
    "n_child_proc", "keystroke_rate", "n_reg_write", "n_startup_write", "event_rate",
]


class RuleSpec(Strict):
    id: str = Field(pattern=r"^[A-Z0-9_\-]{3,48}$")
    template: Literal["threshold"] = "threshold"
    feature: RuleFeature
    op: Literal[">=", ">"] = ">="
    threshold: float = Field(ge=0)
    severity: Literal["low", "medium", "high"] = "medium"
    label: AttackLabel
    description: str = ""


# --------------------------------------------------------------------------- scenarios
class ParamSpec(Strict):
    name: str
    type: Literal["int", "float"]
    default: float
    min: float
    max: float


class ScenarioSpec(Strict):
    id: str = Field(pattern=r"^[a-z0-9_\-]{2,64}$")
    name: str
    technique: str                  # MITRE ATT&CK id
    label: AttackLabel
    simulator: Literal["ransomware_sim", "spyware_sim", "ducky_sim", "injection_sim"]
    description: str
    preconditions: list[str]
    params: list[ParamSpec] = []
    limits: dict[str, float]
    expected_observations: list[str]
    effect_criterion: str
    cleanup: list[str]
    stop_conditions: list[str]
    reviewed_by: str
    reviewed_on: str


class TrialOutcome(Strict):
    """Executed / security-effect / detected are separate. This object carries the first two;
    detection is decided later by the detector over the recorded telemetry."""
    scenario_id: str
    label: AttackLabel
    trial_index: int
    seed: int
    actor: str
    started_at: float
    ended_at: float
    executed: bool
    execution_error: str = ""
    effect_occurred: bool | None = None
    effect_evidence: dict[str, Any] = {}
    stop_reason: str = ""
    n_events: int = 0


# --------------------------------------------------------------------------- acceptance
class AcceptanceCriteria(Strict):
    """Frozen after the baseline measurement and hash-committed before any candidate is evaluated."""
    objective: Literal["detection", "prevention"]
    trigger_min_detection_gain: float
    trigger_mcnemar_alpha: float
    trigger_min_detection_rate_lcb: float
    regression_noninferiority_margin: float
    benign_fpr_max: float
    require_benign_health: bool
    max_execution_failure_rate: float
    derived_from: dict[str, Any]

    def commit_hash(self) -> str:
        import json
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()
