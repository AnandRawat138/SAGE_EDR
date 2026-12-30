"""edr-v1 feature schema: per-(actor, tumbling-window) aggregates of canonical endpoint events.
The same extractor runs at train and inference time, so the schema hash pins the feature contract."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schemas import FEATURES, SCHEMA_HASH, SCHEMA_VERSION, EndpointEvent

FILE_CHANGE = {"file_create", "file_modify", "file_rename", "file_delete"}
WRITE_KINDS = {"file_create", "file_modify"}


def _ext(ev: EndpointEvent) -> str:
    return ev.detail.get("ext") or Path(ev.path).suffix if ev.path else ""


def _aggregate(evs: list[EndpointEvent]) -> dict:
    ts = [e.ts for e in evs]
    span = (max(ts) - min(ts)) if len(ts) > 1 else 0.0
    kinds = [e.kind for e in evs]
    n_create = kinds.count("file_create")
    n_modify = kinds.count("file_modify")
    n_rename = kinds.count("file_rename")
    n_delete = kinds.count("file_delete")
    n_change = n_create + n_modify + n_rename + n_delete
    n_read = kinds.count("file_read")
    write_ents = [e.entropy for e in evs if e.kind in WRITE_KINDS and e.entropy > 0]
    exts_written = {_ext(e) for e in evs if e.kind in ("file_create", "file_modify", "file_rename") and _ext(e)}
    ks = sorted(e.ts for e in evs if e.kind == "keystroke")
    gaps_ms = [1000 * (b - a) for a, b in zip(ks, ks[1:])] if len(ks) > 1 else []
    ks_span = (ks[-1] - ks[0]) if len(ks) > 1 else 0.0
    paths = {e.path for e in evs if e.path}
    return {
        "n_events": len(evs),
        "event_rate": len(evs) / max(span, 1.0),
        "distinct_paths": len(paths),
        "n_file_create": n_create, "n_file_modify": n_modify, "n_file_rename": n_rename,
        "n_file_delete": n_delete, "n_file_change": n_change,
        "file_entropy_mean": float(np.mean(write_ents)) if write_ents else 0.0,
        "distinct_ext_written": len(exts_written),
        "n_file_read": n_read,
        "read_write_ratio": n_read / max(n_change, 1),
        "n_child_proc": kinds.count("child_spawn"),
        "n_keystrokes": len(ks),
        "keystroke_rate": len(ks) / max(ks_span, 1.0) if len(ks) > 1 else 0.0,
        "min_keystroke_interval_ms": float(min(gaps_ms)) if gaps_ms else 1000.0,
        "n_reg_write": kinds.count("reg_write"),
        "n_startup_write": kinds.count("startup_write"),
    }


def extract_windows(events: list[EndpointEvent], window_s: float) -> list[dict]:
    """Return one row per (actor, window) with FEATURES plus actor/window_start/first_ts."""
    buckets: dict[tuple, list[EndpointEvent]] = {}
    for e in events:
        ws = (e.ts // window_s) * window_s
        buckets.setdefault((e.actor, ws), []).append(e)
    rows = []
    for (actor, ws), evs in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        r = _aggregate(evs)
        r.update(actor=actor, window_start=float(ws), window_end=float(ws) + window_s,
                 first_ts=min(e.ts for e in evs))
        rows.append(r)
    return rows


def feature_matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[float(r[f]) for f in FEATURES] for r in rows], dtype=float) if rows \
        else np.empty((0, len(FEATURES)))


def schema_info() -> dict:
    return {"schema_version": SCHEMA_VERSION, "schema_hash": SCHEMA_HASH, "features": list(FEATURES)}
