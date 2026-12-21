"""Standalone offline replay verifier for Day 5 sanitized ablation traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REQUIRED_REPLAY_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "total_tasks",
        "gpu_batches",
        "gpu_seconds_total",
        "arms",
        "paired",
        "scoreboard",
        "tasks",
    }
)
_FORBIDDEN_SUBSTRINGS = (
    "BACKBOARD_API_KEY",
    "KAGGLE_KEY",
    "sk-",
    "KGAT_",
    "Bearer ",
    '"prompt":',
    "candidate_source",
    "reference_source",
)


def verify_replay_bundle(replay_path: Path) -> dict[str, Any]:
    """Validate a sanitized Day 5 replay.json completely offline."""
    raw = replay_path.read_text(encoding="utf-8")
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in raw:
            raise ValueError(f"Forbidden token {token!r} found in replay bundle {replay_path}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Replay bundle root must be a JSON object")
    missing = sorted(_REQUIRED_REPLAY_KEYS - set(data.keys()))
    if missing:
        raise ValueError(f"Replay bundle missing required keys: {missing}")
    if data.get("total_tasks") != len(data.get("tasks", [])):
        raise ValueError("Replay bundle total_tasks does not match len(tasks)")
    return {
        "ok": True,
        "run_id": data["run_id"],
        "total_tasks": data["total_tasks"],
        "gpu_batches": data["gpu_batches"],
        "scoreboard": data["scoreboard"],
    }
