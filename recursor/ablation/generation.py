"""Resumable, instrumented inference generation for the Day 5 3-way ablation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

from recursor import benchmarks
from recursor.ablation.prompts import (
    ARMS,
    STRATEGIES,
    build_arm_prompt,
    load_heldout_tasks,
    load_sealed_heldout_prompt,
    make_ablation_case_id,
    verify_frozen_gen5,
)
from recursor.evolution.skills import SkillRegistry
from recursor.inference import BackboardClient
from recursor.observability.ledger import inference_context

PINNED_PROVIDER = "anthropic"
PINNED_MODEL = "claude-haiku-5-5"
RUN_ID = "day5-ablation"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _redact(text: str, client: Any) -> str:
    out = text
    for secret in (getattr(client, "_api_key", None), os.environ.get("BACKBOARD_API_KEY")):
        if isinstance(secret, str) and secret:
            out = out.replace(secret, "[REDACTED]")
    return out


def _validate_checkpoint(path: Path, *, case_id: str, prompt_sha256: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        isinstance(data, dict)
        and data.get("case_id") == case_id
        and data.get("prompt_sha256") == prompt_sha256
        and data.get("status") == "generated"
        and isinstance(data.get("source"), str)
        and data["source"].strip()
    ):
        return data
    return None


def _run_one(
    client: BackboardClient,
    spec: dict[str, Any],
    checkpoint_path: Path,
) -> dict[str, Any]:
    case_id = spec["case_id"]
    ctx = {
        "run_id": RUN_ID,
        "stage": spec["arm"],
        "generation": 5,
        "task_id": spec["task_id"],
        "strategy": spec["strategy"],
        "attempt_id": case_id,
    }
    start = time.monotonic()
    try:
        with inference_context(**ctx):
            result = client.generate(spec["prompt"])
        elapsed = time.monotonic() - start
        record = {
            "case_id": case_id,
            "task_id": spec["task_id"],
            "arm": spec["arm"],
            "strategy": spec["strategy"],
            "status": "generated",
            "prompt_sha256": spec["prompt_sha256"],
            "skill_ids": spec["skill_ids"],
            "retrieved_skills": spec["retrieved_skills"],
            "source": result["source"],
            "provider": result.get("provider", PINNED_PROVIDER),
            "model": result.get("model", PINNED_MODEL),
            "message_id": result.get("message_id"),
            "thread_id": result.get("thread_id"),
            "usage": result.get("usage") if isinstance(result.get("usage"), dict) else {},
            "elapsed_seconds": round(elapsed, 4),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        elapsed = time.monotonic() - start
        record = {
            "case_id": case_id,
            "task_id": spec["task_id"],
            "arm": spec["arm"],
            "strategy": spec["strategy"],
            "status": "inference_error",
            "prompt_sha256": spec["prompt_sha256"],
            "skill_ids": spec["skill_ids"],
            "retrieved_skills": spec["retrieved_skills"],
            "source": None,
            "provider": getattr(client, "provider", PINNED_PROVIDER),
            "model": getattr(client, "model", PINNED_MODEL),
            "message_id": None,
            "thread_id": None,
            "usage": {},
            "elapsed_seconds": round(elapsed, 4),
            "error": _redact(f"{type(exc).__name__}: {exc}", client),
        }
    # Never write raw prompt text to disk.
    _atomic_write_json(checkpoint_path, record)
    return record


def generate_ablation_candidates(
    client: BackboardClient,
    *,
    root: Path = benchmarks.ROOT,
    out_dir: Path | None = None,
    parallel: int = 3,
    arms: tuple[str, ...] = ARMS,
    strategies: tuple[str, ...] = STRATEGIES,
    tasks: list[dict[str, Any]] | None = None,
    frozen_manifest: dict[str, Any] | None = None,
    skills_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate (or reuse checkpointed) candidates for all (task, arm, strategy) cells."""
    if getattr(client, "provider", None) != PINNED_PROVIDER or getattr(client, "model", None) != PINNED_MODEL:
        raise ValueError(
            f"Ablation requires pinned {PINNED_PROVIDER}/{PINNED_MODEL}, "
            f"got {getattr(client, 'provider', None)!r}/{getattr(client, 'model', None)!r}"
        )
    if parallel < 1 or parallel > 6:
        raise ValueError(f"parallel must be between 1 and 6, got {parallel}")

    frozen = frozen_manifest if frozen_manifest is not None else verify_frozen_gen5(root)
    frozen_validated_ids = set(frozen.get("validated_skill_ids", []))
    target_tasks = tasks if tasks is not None else load_heldout_tasks(root)
    resolved_skills_dir = skills_dir or (root / "runs" / "day3" / "skills")
    registry = SkillRegistry(resolved_skills_dir) if resolved_skills_dir.is_dir() else None

    target_out = out_dir or (root / "runs" / "day5")
    gen_dir = target_out / "generation"
    gen_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    cached: dict[str, dict[str, Any]] = {}
    to_run: list[tuple[dict[str, Any], Path]] = []

    for task in target_tasks:
        base_prompt = load_sealed_heldout_prompt(task["task_id"], root=root, frozen_manifest=frozen)
        for arm in arms:
            for strategy in strategies:
                case_id = make_ablation_case_id(task["task_id"], arm, strategy)
                composed = build_arm_prompt(
                    task,
                    arm,
                    strategy,
                    base_prompt,
                    registry=registry,
                    frozen_validated_ids=frozen_validated_ids,
                )
                ckpt_path = gen_dir / f"{case_id}.json"
                reused = _validate_checkpoint(ckpt_path, case_id=case_id, prompt_sha256=composed["prompt_sha256"])
                spec = {
                    "case_id": case_id,
                    "task_id": task["task_id"],
                    "arm": arm,
                    "strategy": strategy,
                    "prompt": composed["prompt"],
                    "prompt_sha256": composed["prompt_sha256"],
                    "skill_ids": composed["skill_ids"],
                    "retrieved_skills": composed["retrieved_skills"],
                }
                specs.append(spec)
                if reused is not None:
                    cached[case_id] = reused
                else:
                    to_run.append((spec, ckpt_path))

    results_by_id = dict(cached)
    if to_run:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = {pool.submit(_run_one, client, spec, path): spec["case_id"] for spec, path in to_run}
            for fut in as_completed(futures):
                rec = fut.result()
                results_by_id[rec["case_id"]] = rec

    ordered = [results_by_id[s["case_id"]] for s in specs]
    # Write sanitized attempts index (no raw prompts).
    _atomic_write_json(target_out / "attempts.json", ordered)
    return ordered
