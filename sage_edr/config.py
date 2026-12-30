"""Configuration for SAGE-EDR. Paths are repo-relative; the sandbox lives under the system temp dir
so simulated file activity never touches the project tree."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


@dataclass
class ExperimentCfg:
    base_seed: int = 20261218
    baseline_trials: int = 30
    retest_trials: int = 30
    final_trials: int = 30
    benign_rounds_per_phase: int = 24
    window_seconds: float = 1.0
    poll_interval_ms: int = 40


@dataclass
class LabCfg:
    sandbox_dir: str = field(default_factory=lambda: str(Path(tempfile.gettempdir()) / "sage_edr_lab" / "sandbox"))
    active_enabled: bool = field(default_factory=lambda: os.environ.get("SAGE_EDR_ENABLE_ACTIVE") == "1")
    seed_files: int = 40                 # documents seeded into the sandbox before each trial
    max_sim_seconds: float = 8.0


@dataclass
class Settings:
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    lab: LabCfg = field(default_factory=LabCfg)
    artifacts_dir: str = "artifacts_edr"
    data_dir: str = "data_edr"
    reports_dir: str = "reports_edr"

    def path(self, rel: str) -> Path:
        p = REPO / rel
        p.mkdir(parents=True, exist_ok=True)
        return p

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()


def load_settings() -> Settings:
    return Settings()
