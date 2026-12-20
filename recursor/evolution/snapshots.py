"""Immutable content-addressed generation snapshots for RECURSOR evolution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

from recursor.storage import _canonical_json, _validate_no_secrets

SCHEMA_VERSION = 1

_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "generation",
        "run_id",
        "created_at",
        "parent_snapshot_sha256",
        "config",
        "skill_registry_hashes",
        "validated_skill_ids",
        "rejected_skill_ids",
        "proposed_skill_ids",
        "metrics",
        "tasks_summary",
        "snapshot_sha256",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _validate_sha256_or_none(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a hex SHA-256 string or None")
    cleaned = value.strip().lower()
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256 string")
    return cleaned


def _validate_str_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of strings")
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a non-empty string")
        result.append(item)
    return result


def _validate_hash_map(value: Any, field_name: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a dict mapping skill_id to sha256")
    out: dict[str, str] = {}
    for key, val in sorted(value.items()):
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{field_name}[{key!r}] must be a non-empty string")
        out[key] = val.strip()
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _snapshot_body_from_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": data["schema_version"],
        "generation": data["generation"],
        "run_id": data["run_id"],
        "created_at": data["created_at"],
        "parent_snapshot_sha256": data["parent_snapshot_sha256"],
        "config": data["config"],
        "skill_registry_hashes": data["skill_registry_hashes"],
        "validated_skill_ids": data["validated_skill_ids"],
        "rejected_skill_ids": data["rejected_skill_ids"],
        "proposed_skill_ids": data["proposed_skill_ids"],
        "metrics": data["metrics"],
        "tasks_summary": data["tasks_summary"],
    }


@dataclass(frozen=True, kw_only=True)
class GenerationSnapshot:
    """Immutable, content-addressed record of one evolution generation."""

    schema_version: int = SCHEMA_VERSION
    generation: int
    run_id: str
    created_at: str
    parent_snapshot_sha256: str | None
    config: dict[str, Any]
    skill_registry_hashes: dict[str, str]
    validated_skill_ids: list[str]
    rejected_skill_ids: list[str]
    proposed_skill_ids: list[str]
    metrics: dict[str, Any]
    tasks_summary: list[dict[str, Any]]
    snapshot_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this snapshot to a JSON-compatible dict."""
        return {
            "schema_version": self.schema_version,
            "generation": self.generation,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "parent_snapshot_sha256": self.parent_snapshot_sha256,
            "config": json.loads(_canonical_json(self.config)),
            "skill_registry_hashes": dict(sorted(self.skill_registry_hashes.items())),
            "validated_skill_ids": list(self.validated_skill_ids),
            "rejected_skill_ids": list(self.rejected_skill_ids),
            "proposed_skill_ids": list(self.proposed_skill_ids),
            "metrics": json.loads(_canonical_json(self.metrics)),
            "tasks_summary": json.loads(_canonical_json(self.tasks_summary)),
            "snapshot_sha256": self.snapshot_sha256,
        }


def build_snapshot(
    *,
    generation: int,
    run_id: str,
    config: dict[str, Any],
    skill_registry_hashes: dict[str, str] | None = None,
    validated_skill_ids: list[str] | tuple[str, ...] | None = None,
    rejected_skill_ids: list[str] | tuple[str, ...] | None = None,
    proposed_skill_ids: list[str] | tuple[str, ...] | None = None,
    metrics: dict[str, Any] | None = None,
    tasks_summary: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    parent_snapshot_sha256: str | None = None,
    created_at: str | None = None,
    schema_version: int = SCHEMA_VERSION,
) -> GenerationSnapshot:
    """Build and hash a validated GenerationSnapshot."""
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError(f"schema_version must be a positive int, got {schema_version!r}")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"generation must be a non-negative int, got {generation!r}")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    ts = created_at if isinstance(created_at, str) and created_at.strip() else _utc_now_iso()
    parent_sha = _validate_sha256_or_none(parent_snapshot_sha256, "parent_snapshot_sha256")

    if not isinstance(config, dict):
        raise ValueError("config must be a dict")
    _validate_no_secrets(config, path="config")

    hashes = _validate_hash_map(skill_registry_hashes, "skill_registry_hashes")
    _validate_no_secrets(hashes, path="skill_registry_hashes")

    validated_ids = _validate_str_list(validated_skill_ids, "validated_skill_ids")
    rejected_ids = _validate_str_list(rejected_skill_ids, "rejected_skill_ids")
    proposed_ids = _validate_str_list(proposed_skill_ids, "proposed_skill_ids")

    metrics_dict = {} if metrics is None else metrics
    if not isinstance(metrics_dict, dict):
        raise ValueError("metrics must be a dict")
    _validate_no_secrets(metrics_dict, path="metrics")

    tasks_list = [] if tasks_summary is None else list(tasks_summary)
    for idx, item in enumerate(tasks_list):
        if not isinstance(item, dict):
            raise ValueError(f"tasks_summary[{idx}] must be a dict")
    _validate_no_secrets(tasks_list, path="tasks_summary")

    # Round-trip through canonical JSON to guarantee normalized copies and serializability.
    norm_config = json.loads(_canonical_json(config))
    norm_metrics = json.loads(_canonical_json(metrics_dict))
    norm_tasks = json.loads(_canonical_json(tasks_list))

    body = {
        "schema_version": schema_version,
        "generation": generation,
        "run_id": run_id.strip(),
        "created_at": ts.strip(),
        "parent_snapshot_sha256": parent_sha,
        "config": norm_config,
        "skill_registry_hashes": hashes,
        "validated_skill_ids": validated_ids,
        "rejected_skill_ids": rejected_ids,
        "proposed_skill_ids": proposed_ids,
        "metrics": norm_metrics,
        "tasks_summary": norm_tasks,
    }
    digest = _canonical_sha256(body)
    return GenerationSnapshot(
        schema_version=body["schema_version"],
        generation=body["generation"],
        run_id=body["run_id"],
        created_at=body["created_at"],
        parent_snapshot_sha256=body["parent_snapshot_sha256"],
        config=body["config"],
        skill_registry_hashes=body["skill_registry_hashes"],
        validated_skill_ids=body["validated_skill_ids"],
        rejected_skill_ids=body["rejected_skill_ids"],
        proposed_skill_ids=body["proposed_skill_ids"],
        metrics=body["metrics"],
        tasks_summary=body["tasks_summary"],
        snapshot_sha256=digest,
    )


def write_snapshot(path: Path, snapshot: GenerationSnapshot) -> Path:
    """Write snapshot atomically with immutable write-once semantics."""
    target = Path(path)
    payload = snapshot.to_dict()

    # Re-verify before writing.
    _validate_no_secrets(payload["config"], path="config")
    _validate_no_secrets(payload["skill_registry_hashes"], path="skill_registry_hashes")
    _validate_no_secrets(payload["metrics"], path="metrics")
    _validate_no_secrets(payload["tasks_summary"], path="tasks_summary")
    expected_sha = _canonical_sha256(_snapshot_body_from_dict(payload))
    if payload["snapshot_sha256"] != expected_sha:
        raise ValueError(
            f"Snapshot digest mismatch before write: expected {expected_sha}, "
            f"got {payload['snapshot_sha256']}"
        )

    canonical_text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if target.exists():
        existing_text = target.read_text(encoding="utf-8")
        try:
            existing_obj = json.loads(existing_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Existing snapshot at {target} is not valid JSON: {exc}") from exc
        if not isinstance(existing_obj, dict):
            raise ValueError(f"Existing snapshot at {target} must be a JSON object")
        if _canonical_json(existing_obj) != _canonical_json(payload):
            raise ValueError(
                f"Immutable snapshot conflict at {target}: existing snapshot differs from new snapshot"
            )
        return target

    _atomic_write_text(target, canonical_text)
    return target


def verify_snapshot(path: Path) -> GenerationSnapshot:
    """Load and verify a GenerationSnapshot from disk, rejecting tampering or secrets."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read snapshot {target}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Snapshot {target} must contain a JSON object")

    missing = _REQUIRED_FIELDS - set(data.keys())
    if missing:
        raise ValueError(f"Snapshot {target} missing required fields: {sorted(missing)}")

    extra = set(data.keys()) - _REQUIRED_FIELDS
    if extra:
        raise ValueError(f"Snapshot {target} contains unexpected fields: {sorted(extra)}")

    recorded_sha = _validate_sha256_or_none(data.get("snapshot_sha256"), "snapshot_sha256")
    if recorded_sha is None:
        raise ValueError(f"Snapshot {target} missing snapshot_sha256")

    _validate_no_secrets(data["config"], path="config")
    _validate_no_secrets(data["skill_registry_hashes"], path="skill_registry_hashes")
    _validate_no_secrets(data["metrics"], path="metrics")
    _validate_no_secrets(data["tasks_summary"], path="tasks_summary")

    snapshot = build_snapshot(
        schema_version=data["schema_version"],
        generation=data["generation"],
        run_id=data["run_id"],
        created_at=data["created_at"],
        parent_snapshot_sha256=data["parent_snapshot_sha256"],
        config=data["config"],
        skill_registry_hashes=data["skill_registry_hashes"],
        validated_skill_ids=data["validated_skill_ids"],
        rejected_skill_ids=data["rejected_skill_ids"],
        proposed_skill_ids=data["proposed_skill_ids"],
        metrics=data["metrics"],
        tasks_summary=data["tasks_summary"],
    )

    if snapshot.snapshot_sha256 != recorded_sha:
        raise ValueError(
            f"Snapshot integrity check failed for {target}: "
            f"recorded {recorded_sha}, computed {snapshot.snapshot_sha256}"
        )
    return snapshot
