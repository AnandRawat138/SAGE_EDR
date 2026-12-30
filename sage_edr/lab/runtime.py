"""Trial runtime: seed the sandbox, start the passive sensors, run one bounded simulator (or benign
activity), stop the sensors and return the recorded telemetry. Executed/effect are decided here;
detection is decided later over the telemetry. Mirrors the adversarial agent in SAGE-IDS."""
from __future__ import annotations

import random
import time

from ..bus import EventBus
from ..config import Settings
from ..schemas import EndpointEvent, ScenarioSpec, TrialOutcome
from ..security import Sandbox
from ..sensors import FileSystemScanner, PersistenceSensor, ProcessSensor
from .simulators import SIMULATORS, benign_activity, clean_lab_persistence, seed_documents


def clamp_params(spec: ScenarioSpec, requested: dict | None = None) -> dict:
    requested = requested or {}
    out = {}
    for p in spec.params:
        v = float(requested.get(p.name, p.default))
        v = min(max(v, p.min), p.max)
        out[p.name] = int(round(v)) if p.type == "int" else v
    return out


def sample_params(spec: ScenarioSpec, rng: random.Random) -> dict:
    return clamp_params(spec, {p.name: (rng.randint(int(p.min), int(p.max)) if p.type == "int"
                                        else rng.uniform(p.min, p.max)) for p in spec.params})


class AdversaryRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.sandbox = Sandbox(settings.lab.sandbox_dir, settings.lab.active_enabled)
        clean_lab_persistence()                 # start from a clean registry state

    def _sensors(self, bus: EventBus, actor: str):
        return [FileSystemScanner(self.sandbox.root, bus, actor,
                                  poll_s=self.settings.experiment.poll_interval_ms / 1000),
                ProcessSensor(bus, actor),
                PersistenceSensor(self.sandbox.root, bus, actor)]

    def _run(self, actor: str, body, seed: int) -> list[EndpointEvent]:
        rng = random.Random(seed)
        self.sandbox.clean()
        seed_documents(self.sandbox, self.settings.lab.seed_files, rng)
        bus = EventBus()
        sensors = self._sensors(bus, actor)
        for s in sensors:
            s.start()
        time.sleep(0.05)                        # let sensors establish their baseline
        try:
            body(bus, actor, rng)
        finally:
            for s in sensors:
                s.stop()
        return bus.drain()

    def run_trial(self, spec: ScenarioSpec, params: dict, seed: int,
                  trial_index: int) -> tuple[TrialOutcome, list[EndpointEvent]]:
        self.sandbox.require_active()
        params = clamp_params(spec, params)
        actor = f"trial-{spec.id}-{trial_index}"
        out = TrialOutcome(scenario_id=spec.id, label=spec.label, trial_index=trial_index, seed=seed,
                           actor=actor, started_at=time.time(), ended_at=0.0, executed=False)
        deadline = out.started_at + self.settings.lab.max_sim_seconds

        def body(bus, actor, rng):
            SIMULATORS[spec.simulator](self.sandbox, bus, actor, params, rng, out, deadline)

        events = self._run(actor, body, seed)
        clean_lab_persistence()                 # remove any lab autorun entry the sim wrote
        out.executed = out.effect_occurred is not None or bool(events)
        if not events and out.execution_error == "":
            out.execution_error = "no telemetry generated"
        out.ended_at = time.time()
        out.n_events = len(events)
        out.effect_evidence["params"] = params
        return out, events

    def run_benign(self, seed: int, round_index: int,
                   category: str | None = None) -> tuple[str, list[EndpointEvent]]:
        self.sandbox.require_active()
        actor = f"benign-{round_index}"
        deadline = time.time() + self.settings.lab.max_sim_seconds
        chosen = {}

        def body(bus, actor, rng):
            chosen["cat"] = benign_activity(self.sandbox, bus, actor, rng, deadline, category)

        events = self._run(actor, body, seed)
        return chosen.get("cat", "benign"), events
