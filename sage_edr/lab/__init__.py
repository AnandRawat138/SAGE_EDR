"""Isolated endpoint simulation lab."""
from __future__ import annotations

from pathlib import Path

import yaml

from ..schemas import ScenarioSpec

CATALOGUE = Path(__file__).resolve().parent.parent / "configs" / "scenarios.yaml"


def load_catalogue() -> dict[str, ScenarioSpec]:
    with open(CATALOGUE, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {d["id"]: ScenarioSpec.model_validate(d) for d in raw}
