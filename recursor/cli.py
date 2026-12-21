"""Command-line interface for RECURSOR experiments and observability."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import sys
import time
from typing import Any, Callable, Sequence
import uuid

from recursor import benchmarks, kaggle_worker
from recursor.inference import BackboardClient, BackboardError
from recursor.kaggle_worker import KaggleTimeoutError, KaggleWorkerError
from recursor.storage import (
    DEFAULT_GPU_LIMIT_SECONDS,
    BudgetExceededError,
    SourceIntegrityError,
    Store,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CHECK_FAILED = 2
EXIT_BUDGET_EXCEEDED = 3
EXIT_INFERENCE_ERROR = 4
EXIT_KAGGLE_TIMEOUT = 5
EXIT_KAGGLE_ERROR = 6

_SECRET_ENV_KEYS = (
    "BACKBOARD_API_KEY",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
)


class CLIError(RuntimeError):
    """Structured CLI error with an explicit process exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_ERROR, error_type: str = "CLIError") -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.error_type = error_type


def _utc_compact_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _new_slug(prefix: str) -> str:
    clean = kaggle_worker.slugify(prefix)
    return f"{clean}-{_utc_compact_stamp()}-{uuid.uuid4().hex[:6]}"


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _redact_secrets(text: str) -> str:
    redacted = text
    for key in _SECRET_ENV_KEYS:
        secret = os.environ.get(key, "")
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def _load_local_env(root: Path) -> None:
    """Read recognized settings from the project .env without evaluating shell code."""
    path = root / ".env"
    if not path.is_file():
        return
    allowed = {"BACKBOARD_API_KEY", "BACKBOARD_PROVIDER", "BACKBOARD_MODEL", "BACKBOARD_TIMEOUT",
               "KAGGLE_CONFIG_DIR", "KAGGLE_USERNAME", "KAGGLE_KERNEL_ID", "RECURSOR_DB"}
    for line in path.read_text().splitlines():
        name, sep, value = line.partition("=")
        name = name.strip()
        if not sep or name not in allowed or name in os.environ:
            continue
        try:
            words = shlex.split(value, comments=True, posix=True)
        except ValueError:
            raise CLIError(f"Invalid local setting: {name}", error_type="ConfigError") from None
        if len(words) > 1:
            raise CLIError(f"Invalid local setting: {name}", error_type="ConfigError")
        if words:
            os.environ[name] = words[0]


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, float]:
    root = Path(getattr(args, "root", None) or benchmarks.ROOT).resolve()
    db_raw = getattr(args, "db", None) or os.environ.get("RECURSOR_DB")
    default_db = root / "runs" / "recursor.sqlite"
    legacy_db = root / "runs" / "recursor.db"
    if not default_db.exists() and legacy_db.is_file():
        default_db = legacy_db
    db_path = Path(db_raw).resolve() if db_raw else default_db
    runs_raw = getattr(args, "runs_dir", None)
    runs_dir = Path(runs_raw).resolve() if runs_raw else db_path.parent
    budget_raw = getattr(args, "budget_limit", None)
    budget_limit = DEFAULT_GPU_LIMIT_SECONDS if budget_raw is None else float(budget_raw)
    return root, db_path, runs_dir, budget_limit


def _resolve_kaggle_owner_from_env() -> tuple[str | None, bool]:
    """Return (owner, kernel_id_valid) from KAGGLE_KERNEL_ID or KAGGLE_USERNAME."""
    raw_kid = os.environ.get("KAGGLE_KERNEL_ID", "").strip()
    if raw_kid:
        try:
            owner, _ = kaggle_worker.validate_kernel_id(raw_kid)
            return owner, True
        except ValueError:
            return None, False
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    if username and "/" not in username and not any(ch.isspace() for ch in username):
        return username, True
    return None, False


def _resolve_kernel_id(explicit_kernel_id: str | None, batch_id: str) -> str:
    if explicit_kernel_id:
        kaggle_worker.validate_kernel_id(explicit_kernel_id)
        return explicit_kernel_id
    owner, valid = _resolve_kaggle_owner_from_env()
    if not owner or not valid:
        raise CLIError(
            "Valid KAGGLE_KERNEL_ID (owner/slug), KAGGLE_USERNAME, or --kernel-id is required.",
            exit_code=EXIT_ERROR,
            error_type="ConfigError",
        )
    return kaggle_worker.make_batch_kernel_id(owner, batch_id)


def _require_backboard_config() -> tuple[str, str, str, float]:
    api_key = os.environ.get("BACKBOARD_API_KEY", "").strip()
    provider = os.environ.get("BACKBOARD_PROVIDER", "").strip()
    model = os.environ.get("BACKBOARD_MODEL", "").strip()
    missing = [
        name
        for name, val in (
            ("BACKBOARD_API_KEY", api_key),
            ("BACKBOARD_PROVIDER", provider),
            ("BACKBOARD_MODEL", model),
        )
        if not val
    ]
    if missing:
        raise CLIError(
            f"Missing Backboard environment variables: {', '.join(missing)}",
            exit_code=EXIT_ERROR,
            error_type="ConfigError",
        )
    timeout_raw = os.environ.get("BACKBOARD_TIMEOUT", "120").strip()
    try:
        timeout = float(timeout_raw)
    except ValueError as exc:
        raise CLIError(
            f"Invalid BACKBOARD_TIMEOUT value: {timeout_raw!r}",
            exit_code=EXIT_ERROR,
            error_type="ConfigError",
        ) from exc
    return api_key, provider, model, timeout


def _load_generated_source(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CLIError(
            f"Generated JSON file not found: {path}",
            exit_code=EXIT_ERROR,
            error_type="FileNotFoundError",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CLIError(
            f"Failed to read generated JSON from {path}: {exc}",
            exit_code=EXIT_ERROR,
            error_type="ValueError",
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("source"), str) or not payload["source"].strip():
        raise CLIError(
            f"Generated JSON {path} must be an object with a non-empty 'source' string.",
            exit_code=EXIT_ERROR,
            error_type="ValueError",
        )
    return payload


def _summarize_results(
    result: dict[str, Any],
    difficulty_by_task: dict[str, str] | None = None,
) -> dict[str, Any]:
    results = result.get("results", [])
    counts = dict(sorted(Counter(str(item.get("status", "unknown")) for item in results).items()))
    cases: list[dict[str, Any]] = []
    diff_counter: Counter[str] = Counter()
    for item in results:
        entry: dict[str, Any] = {
            "case_id": item.get("case_id"),
            "task_id": item.get("task_id"),
            "status": item.get("status"),
            "median_ms": item.get("median_ms"),
            "source_sha256": item.get("source_sha256"),
            "elapsed_seconds": item.get("elapsed_seconds"),
        }
        if difficulty_by_task is not None:
            diff = difficulty_by_task.get(str(item.get("task_id")))
            if diff is not None:
                entry["difficulty"] = diff
                diff_counter[diff] += 1
        cases.append(entry)
    summary: dict[str, Any] = {
        "case_count": len(results),
        "status_counts": counts,
        "cases": cases,
    }
    if diff_counter:
        summary["difficulty_counts"] = dict(sorted(diff_counter.items()))
    return summary


def _smoke_assessment(result: dict[str, Any]) -> dict[str, Any]:
    by_id = {item.get("case_id"): item for item in result.get("results", [])}
    broken_ok = by_id.get("broken", {}).get("status") == "compile_error"
    incorrect_ok = by_id.get("incorrect", {}).get("status") == "incorrect"
    gen = by_id.get("generated", {})
    generated_ok = gen.get("status") == "correct" and gen.get("median_ms") is not None
    return {
        "smoke_passed": bool(broken_ok and incorrect_ok and generated_ok),
        "broken_compile_error": broken_ok,
        "incorrect_rejected": incorrect_ok,
        "generated_correct_timed": generated_ok,
        "generated_median_ms": gen.get("median_ms"),
    }


def _submit_batch_with_store(
    *,
    store: Store,
    run_id: str,
    batch: dict[str, Any],
    work_dir: Path,
    kernel_id: str,
    timeout_seconds: int,
    reserve_seconds: float,
    budget_limit: float,
    accelerator: str,
    poll_seconds: float,
) -> tuple[dict[str, Any], float]:
    batch_id = str(batch["batch_id"])
    store.reserve_gpu(run_id, batch_id, reserve_seconds, limit_seconds=budget_limit)

    work_dir.mkdir(parents=True, exist_ok=True)
    batch_path = work_dir / "batch.json"
    batch_path.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    batch_sha256 = _canonical_sha256(batch)

    job_meta = {
        "run_id": run_id,
        "batch_id": batch_id,
        "kernel_id": kernel_id,
        "batch_path": str(batch_path),
        "work_dir": str(work_dir),
        "batch_sha256": batch_sha256,
        "case_count": len(batch["cases"]),
        "timeout_seconds": int(timeout_seconds),
        "accelerator": accelerator,
        "reserved_seconds": float(reserve_seconds),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "job.json").write_text(json.dumps(job_meta, indent=2) + "\n", encoding="utf-8")

    store.event(run_id, "batch_persisted", job_meta)
    store.event(
        run_id,
        "kaggle_push_started",
        {"batch_id": batch_id, "kernel_id": kernel_id, "timeout_seconds": int(timeout_seconds)},
    )

    started = time.monotonic()
    try:
        result = kaggle_worker.submit_and_wait(
            batch=batch,
            work_dir=work_dir,
            kernel_id=kernel_id,
            timeout_seconds=timeout_seconds,
            accelerator=accelerator,
            poll_seconds=poll_seconds,
        )
    except Exception as exc:
        wall_failed = max(0.0, time.monotonic() - started)
        store.event(
            run_id,
            "kaggle_submit_failed",
            {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "error_type": type(exc).__name__,
                "error": _redact_secrets(str(exc)),
                "wall_seconds": round(wall_failed, 6),
            },
        )
        raise

    wall_elapsed = max(0.0, time.monotonic() - started)
    conservative_elapsed = max(float(result["elapsed_seconds"]), wall_elapsed)

    (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    store.record_batch(run_id, batch, result)
    store.settle_gpu(batch_id, conservative_elapsed)
    store.event(
        run_id,
        "batch_completed",
        {
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "result_path": str(work_dir / "result.json"),
            "reported_elapsed_seconds": float(result["elapsed_seconds"]),
            "wall_elapsed_seconds": round(wall_elapsed, 6),
            "settled_seconds": round(conservative_elapsed, 6),
            "summary": _summarize_results(result),
        },
    )
    return result, conservative_elapsed


def _cmd_doctor(args: argparse.Namespace) -> int:
    root, db_path, _, _ = _resolve_paths(args)
    backboard_key_present = bool(os.environ.get("BACKBOARD_API_KEY", "").strip())
    backboard_provider = os.environ.get("BACKBOARD_PROVIDER", "").strip() or None
    backboard_model = os.environ.get("BACKBOARD_MODEL", "").strip() or None

    raw_kernel_id = os.environ.get("KAGGLE_KERNEL_ID", "").strip() or None
    kaggle_username = os.environ.get("KAGGLE_USERNAME", "").strip() or None
    kaggle_owner, kernel_id_valid = _resolve_kaggle_owner_from_env()

    kaggle_config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", "~/.kaggle")).expanduser()
    kaggle_config_file = kaggle_config_dir / "kaggle.json"
    kaggle_credentials_present = (
        bool(os.environ.get("KAGGLE_KEY", "").strip())
        or bool(os.environ.get("KAGGLE_API_TOKEN", "").strip())
        or kaggle_config_file.is_file()
        or (kaggle_config_dir / "access_token").is_file()
    )
    kaggle_cli_available = shutil.which("kaggle") is not None

    manifest_path = root / "benchmarks" / "manifest.json"
    archive_file = root / "runs" / "upstream" / benchmarks.ARCHIVE

    missing: list[str] = []
    if not backboard_key_present:
        missing.append("BACKBOARD_API_KEY")
    if not backboard_provider:
        missing.append("BACKBOARD_PROVIDER")
    if not backboard_model:
        missing.append("BACKBOARD_MODEL")
    if raw_kernel_id and not kernel_id_valid:
        missing.append("KAGGLE_KERNEL_ID (invalid owner/slug format)")
    elif not kaggle_owner:
        missing.append("KAGGLE_KERNEL_ID or KAGGLE_USERNAME")
    if not kaggle_credentials_present:
        missing.append("Kaggle credentials (KAGGLE_KEY, KAGGLE_API_TOKEN, or kaggle.json in KAGGLE_CONFIG_DIR)")
    if not kaggle_cli_available:
        missing.append("kaggle CLI")

    ok = len(missing) == 0
    _emit_json(
        {
            "ok": ok,
            "command": "doctor",
            "checks": {
                "python_version": sys.version.split()[0],
                "backboard_api_key_present": backboard_key_present,
                "backboard_provider": backboard_provider,
                "backboard_model": backboard_model,
                "kaggle_kernel_id": raw_kernel_id,
                "kaggle_kernel_id_valid": kernel_id_valid if raw_kernel_id else None,
                "kaggle_username": kaggle_username,
                "kaggle_owner_resolved": kaggle_owner,
                "kaggle_credentials_present": kaggle_credentials_present,
                "kaggle_cli_available": kaggle_cli_available,
                "manifest_present": manifest_path.is_file(),
                "upstream_archive_present": archive_file.is_file() or (root / "benchmarks/upstream" / benchmarks.ARCHIVE).is_file(),
                "db_path": str(db_path),
                "db_exists": db_path.is_file(),
            },
            "missing": missing,
        }
    )
    return EXIT_OK if ok else EXIT_ERROR


def _cmd_benchmark_prepare(args: argparse.Namespace) -> int:
    root, _, _, _ = _resolve_paths(args)
    manifest = benchmarks.prepare(root=root)
    tasks = manifest["tasks"]
    dev_count = sum(1 for t in tasks if t["split"] == "development")
    heldout_count = sum(1 for t in tasks if t["split"] == "heldout")

    families: dict[str, dict[str, int]] = {}
    difficulties: dict[str, int] = {"hard": 0, "medium": 0}
    difficulty_by_split: dict[str, dict[str, int]] = {
        "development": {"hard": 0, "medium": 0},
        "heldout": {"hard": 0, "medium": 0},
    }
    for t in tasks:
        fam = families.setdefault(t["family"], {"development": 0, "heldout": 0})
        fam[t["split"]] += 1
        diff = str(t["difficulty"])
        difficulties[diff] = difficulties.get(diff, 0) + 1
        split_counts = difficulty_by_split.setdefault(t["split"], {"hard": 0, "medium": 0})
        split_counts[diff] = split_counts.get(diff, 0) + 1

    _emit_json(
        {
            "ok": True,
            "command": "benchmark prepare",
            "schema_version": manifest["schema_version"],
            "version": manifest["version"],
            "name": manifest["name"],
            "upstream_commit": manifest["upstream_commit"],
            "upstream_archive_sha256": manifest["upstream_archive_sha256"],
            "hardware_target": manifest["hardware_target"],
            "manifest_path": str(root / "benchmarks" / "manifest.json"),
            "total_tasks": len(tasks),
            "development_tasks": dev_count,
            "heldout_tasks": heldout_count,
            "difficulties": difficulties,
            "difficulty_by_split": difficulty_by_split,
            "families": families,
        }
    )
    return EXIT_OK


def _cmd_worker_probe(args: argparse.Namespace) -> int:
    _, db_path, runs_dir, budget_limit = _resolve_paths(args)
    batch_id = kaggle_worker.slugify(args.batch_id) if args.batch_id else _new_slug("probe")
    run_id = args.run_id or batch_id
    kernel_id = _resolve_kernel_id(args.kernel_id, batch_id)
    timeout_seconds = int(args.timeout)
    reserve_seconds = float(args.reserve_seconds) if args.reserve_seconds is not None else float(timeout_seconds)

    batch = {"batch_id": batch_id, "cases": []}
    work_dir = runs_dir / "batches" / batch_id

    with Store(db_path) as store:
        store.create_run(
            run_id,
            {
                "kind": "probe",
                "kernel_id": kernel_id,
                "accelerator": args.accelerator,
                "timeout_seconds": timeout_seconds,
            },
        )
        result, settled_seconds = _submit_batch_with_store(
            store=store,
            run_id=run_id,
            batch=batch,
            work_dir=work_dir,
            kernel_id=kernel_id,
            timeout_seconds=timeout_seconds,
            reserve_seconds=reserve_seconds,
            budget_limit=budget_limit,
            accelerator=args.accelerator,
            poll_seconds=args.poll_seconds,
        )
        usage = store.gpu_usage()

    _emit_json(
        {
            "ok": True,
            "command": "worker probe",
            "run_id": run_id,
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "environment": result["environment"],
            "reported_elapsed_seconds": result["elapsed_seconds"],
            "settled_seconds": round(settled_seconds, 6),
            "gpu_usage": usage,
        }
    )
    return EXIT_OK


def _obtain_smoke_source(
    *,
    store: Store,
    run_id: str,
    task_id: str,
    root: Path,
    work_dir: Path,
    generated_json_path: Path | None,
) -> tuple[str, dict[str, Any]]:
    # Enforces development-split prompt prohibition before any inference or file load.
    if task_id != benchmarks.SMOKE_TASK_ID:
        benchmarks.prompt_for(task_id, root=root)
        raise CLIError(
            f"Smoke suite currently targets {benchmarks.SMOKE_TASK_ID}, got {task_id!r}.",
            exit_code=EXIT_ERROR,
            error_type="ValueError",
        )
    prompt = benchmarks.smoke_prompt(task_id, root=root)

    if generated_json_path is not None:
        loaded = _load_generated_source(generated_json_path)
        source = loaded["source"]
        meta = {
            "source_mode": "generated_json",
            "path": str(generated_json_path),
            "provider": loaded.get("provider"),
            "model": loaded.get("model"),
            "message_id": loaded.get("message_id"),
            "thread_id": loaded.get("thread_id"),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        }
        store.event(run_id, "inference_loaded", meta)
        return source, meta

    api_key, provider, model, bb_timeout = _require_backboard_config()
    store.event(
        run_id,
        "inference_started",
        {"task_id": task_id, "provider": provider, "model": model},
    )
    from recursor.observability.ledger import UsageLedger, inference_context

    client = BackboardClient(api_key=api_key, provider=provider, model=model, timeout=bb_timeout,
                             telemetry=UsageLedger(store.path))
    with inference_context(run_id=run_id, stage="smoke", task_id=task_id):
        gen_result = client.generate(prompt)
    source = gen_result["source"]

    work_dir.mkdir(parents=True, exist_ok=True)
    gen_artifact = {
        "task_id": task_id,
        "source": source,
        "provider": gen_result["provider"],
        "model": gen_result["model"],
        "message_id": gen_result["message_id"],
        "thread_id": gen_result["thread_id"],
        "usage": gen_result["usage"],
        "elapsed_seconds": gen_result["elapsed_seconds"],
    }
    (work_dir / "generated.json").write_text(
        json.dumps(gen_artifact, indent=2) + "\n",
        encoding="utf-8",
    )
    meta = {
        "source_mode": "backboard",
        "task_id": task_id,
        "provider": gen_result["provider"],
        "model": gen_result["model"],
        "message_id": gen_result["message_id"],
        "thread_id": gen_result["thread_id"],
        "usage": gen_result["usage"],
        "elapsed_seconds": gen_result["elapsed_seconds"],
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }
    store.event(run_id, "inference_completed", meta)
    return source, meta


def _cmd_run_smoke(args: argparse.Namespace) -> int:
    root, db_path, runs_dir, budget_limit = _resolve_paths(args)
    task_id = args.task_id
    # Enforce held-out prompt prohibition immediately before reserving GPU or running inference.
    if task_id != benchmarks.SMOKE_TASK_ID:
        benchmarks.prompt_for(task_id, root=root)
        raise CLIError(
            f"Smoke suite currently targets {benchmarks.SMOKE_TASK_ID}, got {task_id!r}.",
            exit_code=EXIT_ERROR,
            error_type="ValueError",
        )
    benchmarks.smoke_prompt(task_id, root=root)

    generated_path = Path(args.generated_json).resolve() if args.generated_json else None
    if generated_path is None:
        _, provider, model, _ = _require_backboard_config()
    else:
        loaded = _load_generated_source(generated_path)
        provider = str(loaded.get("provider") or "artifact")
        model = str(loaded.get("model") or "artifact")

    batch_id = kaggle_worker.slugify(args.batch_id) if args.batch_id else _new_slug("smoke")
    run_id = args.run_id or batch_id
    kernel_id = _resolve_kernel_id(args.kernel_id, batch_id)
    timeout_seconds = int(args.timeout)
    reserve_seconds = float(args.reserve_seconds) if args.reserve_seconds is not None else float(timeout_seconds)
    work_dir = runs_dir / "batches" / batch_id

    with Store(db_path) as store:
        store.create_run(
            run_id,
            {
                "kind": "smoke",
                "task_id": task_id,
                "provider": provider,
                "model": model,
                "kernel_id": kernel_id,
                "accelerator": args.accelerator,
                "timeout_seconds": timeout_seconds,
            },
        )
        generated_source, inference_meta = _obtain_smoke_source(
            store=store,
            run_id=run_id,
            task_id=task_id,
            root=root,
            work_dir=work_dir,
            generated_json_path=generated_path,
        )
        cases = benchmarks.smoke_cases(generated_source, root=root)
        batch = {"batch_id": batch_id, "cases": cases}
        result, settled_seconds = _submit_batch_with_store(
            store=store,
            run_id=run_id,
            batch=batch,
            work_dir=work_dir,
            kernel_id=kernel_id,
            timeout_seconds=timeout_seconds,
            reserve_seconds=reserve_seconds,
            budget_limit=budget_limit,
            accelerator=args.accelerator,
            poll_seconds=args.poll_seconds,
        )
        usage = store.gpu_usage()

    summary = _summarize_results(result)
    smoke_check = _smoke_assessment(result)
    _emit_json(
        {
            "ok": smoke_check["smoke_passed"],
            "command": "run smoke",
            "run_id": run_id,
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "inference": inference_meta,
            "environment": result["environment"],
            "smoke": smoke_check,
            "summary": summary,
            "reported_elapsed_seconds": result["elapsed_seconds"],
            "settled_seconds": round(settled_seconds, 6),
            "gpu_usage": usage,
        }
    )
    return EXIT_OK if smoke_check["smoke_passed"] else EXIT_CHECK_FAILED


def _cmd_run_validate(args: argparse.Namespace) -> int:
    root, db_path, runs_dir, budget_limit = _resolve_paths(args)
    generated_path = Path(args.generated_json).resolve() if args.generated_json else None
    include_smoke = bool(args.include_smoke or generated_path is not None)

    provider: str | None = None
    model: str | None = None
    if include_smoke:
        benchmarks.smoke_prompt(benchmarks.SMOKE_TASK_ID, root=root)
        if generated_path is None:
            _, provider, model, _ = _require_backboard_config()
        else:
            loaded = _load_generated_source(generated_path)
            provider = str(loaded.get("provider") or "artifact")
            model = str(loaded.get("model") or "artifact")

    batch_id = kaggle_worker.slugify(args.batch_id) if args.batch_id else _new_slug("validate")
    run_id = args.run_id or batch_id
    kernel_id = _resolve_kernel_id(args.kernel_id, batch_id)
    timeout_seconds = int(args.timeout)
    reserve_seconds = float(args.reserve_seconds) if args.reserve_seconds is not None else float(timeout_seconds)
    work_dir = runs_dir / "batches" / batch_id

    manifest = benchmarks.prepare(root=root)
    split_by_task = {t["task_id"]: t["split"] for t in manifest["tasks"]}
    difficulty_by_task = {t["task_id"]: t["difficulty"] for t in manifest["tasks"]}

    run_config: dict[str, Any] = {
        "kind": "validate",
        "include_smoke": include_smoke,
        "kernel_id": kernel_id,
        "accelerator": args.accelerator,
        "timeout_seconds": timeout_seconds,
    }
    if provider is not None:
        run_config["provider"] = provider
    if model is not None:
        run_config["model"] = model

    with Store(db_path) as store:
        store.create_run(run_id, run_config)
        cases = benchmarks.reference_cases(root=root)
        inference_meta: dict[str, Any] | None = None
        if include_smoke:
            generated_source, inference_meta = _obtain_smoke_source(
                store=store,
                run_id=run_id,
                task_id=benchmarks.SMOKE_TASK_ID,
                root=root,
                work_dir=work_dir,
                generated_json_path=generated_path,
            )
            cases.extend(benchmarks.smoke_cases(generated_source, root=root))

        batch = {"batch_id": batch_id, "cases": cases}
        result, settled_seconds = _submit_batch_with_store(
            store=store,
            run_id=run_id,
            batch=batch,
            work_dir=work_dir,
            kernel_id=kernel_id,
            timeout_seconds=timeout_seconds,
            reserve_seconds=reserve_seconds,
            budget_limit=budget_limit,
            accelerator=args.accelerator,
            poll_seconds=args.poll_seconds,
        )
        usage = store.gpu_usage()

    ref_results = [r for r in result["results"] if str(r.get("case_id", "")).startswith("reference-")]
    dev_ref = [r for r in ref_results if split_by_task.get(r.get("task_id")) == "development"]
    heldout_ref = [r for r in ref_results if split_by_task.get(r.get("task_id")) == "heldout"]
    ref_correct = sum(1 for r in ref_results if r.get("status") == "correct" and r.get("median_ms") is not None)
    all_ref_correct = len(ref_results) == 20 and ref_correct == 20

    smoke_check = _smoke_assessment(result) if include_smoke else None
    passed = all_ref_correct and (smoke_check["smoke_passed"] if smoke_check is not None else True)

    payload: dict[str, Any] = {
        "ok": passed,
        "command": "run validate",
        "run_id": run_id,
        "batch_id": batch_id,
        "kernel_id": kernel_id,
        "include_smoke": include_smoke,
        "environment": result["environment"],
        "reference_summary": {
            "total": len(ref_results),
            "correct_timed": ref_correct,
            "all_correct": all_ref_correct,
            "development_total": len(dev_ref),
            "development_correct": sum(1 for r in dev_ref if r.get("status") == "correct"),
            "heldout_total": len(heldout_ref),
            "heldout_correct": sum(1 for r in heldout_ref if r.get("status") == "correct"),
            "by_difficulty": {
                diff: {
                    "total": sum(1 for r in ref_results if difficulty_by_task.get(r.get("task_id")) == diff),
                    "correct": sum(
                        1
                        for r in ref_results
                        if difficulty_by_task.get(r.get("task_id")) == diff and r.get("status") == "correct"
                    ),
                }
                for diff in ("hard", "medium")
            },
        },
        "summary": _summarize_results(result, difficulty_by_task=difficulty_by_task),
        "reported_elapsed_seconds": result["elapsed_seconds"],
        "settled_seconds": round(settled_seconds, 6),
        "gpu_usage": usage,
    }
    if smoke_check is not None:
        payload["smoke"] = smoke_check
    if inference_meta is not None:
        payload["inference"] = inference_meta

    _emit_json(payload)
    return EXIT_OK if passed else EXIT_CHECK_FAILED


def _find_persisted_jobs(
    store: Store,
    *,
    run_id: str | None,
    batch_id: str | None,
    kernel_id: str | None,
) -> list[dict[str, Any]]:
    runs = store.runs()
    if run_id:
        runs = [r for r in runs if r["run_id"] == run_id]

    jobs_by_batch: dict[str, dict[str, Any]] = {}
    for run in runs:
        for ev in store.events(run["run_id"]):
            if ev["kind"] != "batch_persisted":
                continue
            payload = dict(ev["payload"])
            bid = payload.get("batch_id")
            kid = payload.get("kernel_id")
            if batch_id and bid != batch_id:
                continue
            if kernel_id and kid != kernel_id:
                continue
            if isinstance(bid, str) and bid:
                jobs_by_batch[bid] = payload
    return list(jobs_by_batch.values())


def _cmd_resume(args: argparse.Namespace) -> int:
    _, db_path, _, _ = _resolve_paths(args)
    with Store(db_path) as store:
        if args.batch_id:
            existing = store.get_batch(args.batch_id)
            reservations = {r["batch_id"]: r for r in store.gpu_reservations()}
            res_row = reservations.get(args.batch_id)
            if existing is not None and (res_row is None or res_row["status"] == "settled"):
                _emit_json(
                    {
                        "ok": True,
                        "command": "resume",
                        "already_recorded": True,
                        "run_id": existing["run_id"],
                        "batch_id": existing["batch_id"],
                        "summary": _summarize_results(existing["result"]),
                        "gpu_usage": store.gpu_usage(),
                    }
                )
                return EXIT_OK

        candidates = _find_persisted_jobs(
            store,
            run_id=args.run_id,
            batch_id=args.batch_id,
            kernel_id=args.kernel_id,
        )
        if not candidates:
            raise CLIError(
                "No matching persisted batch found to resume.",
                exit_code=EXIT_ERROR,
                error_type="NotFoundError",
            )

        recorded_ids = {b["batch_id"] for b in store.batches()}
        settled_ids = {r["batch_id"] for r in store.gpu_reservations() if r["status"] == "settled"}
        pending = [
            c
            for c in candidates
            if c["batch_id"] not in recorded_ids or c["batch_id"] not in settled_ids
        ]

        if not pending:
            chosen = candidates[-1]
            existing = store.get_batch(chosen["batch_id"])
            _emit_json(
                {
                    "ok": True,
                    "command": "resume",
                    "already_recorded": True,
                    "run_id": chosen["run_id"],
                    "batch_id": chosen["batch_id"],
                    "kernel_id": chosen["kernel_id"],
                    "summary": _summarize_results(existing["result"]) if existing else None,
                    "gpu_usage": store.gpu_usage(),
                }
            )
            return EXIT_OK

        if len(pending) > 1 and not (args.batch_id or args.kernel_id):
            ids = [p["batch_id"] for p in pending]
            raise CLIError(
                f"Multiple pending batches found ({ids}); specify --batch-id or --kernel-id.",
                exit_code=EXIT_ERROR,
                error_type="AmbiguousResumeError",
            )

        job = pending[-1]
        run_id = str(job["run_id"])
        batch_id = str(job["batch_id"])
        kernel_id = str(job["kernel_id"])
        work_dir = Path(str(job["work_dir"]))
        batch_path = Path(args.batch_file).resolve() if args.batch_file else Path(str(job["batch_path"]))

        if not batch_path.is_file():
            raise CLIError(
                f"Persisted batch manifest not found at {batch_path}",
                exit_code=EXIT_ERROR,
                error_type="FileNotFoundError",
            )
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        expected_sha = job.get("batch_sha256")
        if expected_sha and _canonical_sha256(batch) != expected_sha:
            raise SourceIntegrityError(
                f"Persisted batch manifest {batch_path} digest mismatch for {batch_id!r}"
            )

        timeout_seconds = int(args.timeout) if args.timeout is not None else int(job.get("timeout_seconds", 900))

        store.event(
            run_id,
            "kaggle_resume_started",
            {"batch_id": batch_id, "kernel_id": kernel_id, "timeout_seconds": timeout_seconds},
        )
        started = time.monotonic()
        try:
            result = kaggle_worker.resume_and_wait(
                batch=batch,
                work_dir=work_dir,
                kernel_id=kernel_id,
                timeout_seconds=timeout_seconds,
                poll_seconds=args.poll_seconds,
            )
        except Exception as exc:
            wall_failed = max(0.0, time.monotonic() - started)
            store.event(
                run_id,
                "kaggle_resume_failed",
                {
                    "batch_id": batch_id,
                    "kernel_id": kernel_id,
                    "error_type": type(exc).__name__,
                    "error": _redact_secrets(str(exc)),
                    "wall_seconds": round(wall_failed, 6),
                },
            )
            raise

        wall_elapsed = max(0.0, time.monotonic() - started)
        conservative_elapsed = max(float(result["elapsed_seconds"]), wall_elapsed)

        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        store.record_batch(run_id, batch, result)
        store.settle_gpu(batch_id, conservative_elapsed)
        store.event(
            run_id,
            "batch_completed",
            {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "resumed": True,
                "result_path": str(work_dir / "result.json"),
                "reported_elapsed_seconds": float(result["elapsed_seconds"]),
                "wall_elapsed_seconds": round(wall_elapsed, 6),
                "settled_seconds": round(conservative_elapsed, 6),
                "summary": _summarize_results(result),
            },
        )
        usage = store.gpu_usage()

    _emit_json(
        {
            "ok": True,
            "command": "resume",
            "already_recorded": False,
            "resumed": True,
            "run_id": run_id,
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "environment": result["environment"],
            "summary": _summarize_results(result),
            "reported_elapsed_seconds": result["elapsed_seconds"],
            "settled_seconds": round(conservative_elapsed, 6),
            "gpu_usage": usage,
        }
    )
    return EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    root, db_path, _, budget_limit = _resolve_paths(args)
    manifest_path = root / "benchmarks" / "manifest.json"
    difficulty_by_task: dict[str, str] | None = None
    manifest_difficulties: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest_data = {}
        if isinstance(manifest_data, dict):
            tasks_list = manifest_data.get("tasks", [])
            if isinstance(tasks_list, list):
                difficulty_by_task = {
                    t["task_id"]: str(t["difficulty"])
                    for t in tasks_list
                    if isinstance(t, dict) and isinstance(t.get("task_id"), str) and isinstance(t.get("difficulty"), str)
                }
            if isinstance(manifest_data.get("difficulty_summary"), dict):
                manifest_difficulties = manifest_data["difficulty_summary"]

    if not db_path.exists():
        report_payload: dict[str, Any] = {
            "ok": True,
            "command": "report",
            "db_path": str(db_path),
            "db_exists": False,
            "budget": {
                "limit_seconds": budget_limit,
                "committed_seconds": 0.0,
                "reserved_seconds": 0.0,
                "settled_seconds": 0.0,
                "remaining_seconds": budget_limit,
                "pending_count": 0,
                "settled_count": 0,
            },
            "runs": [],
        }
        if manifest_difficulties is not None:
            report_payload["difficulty_summary"] = manifest_difficulties
        _emit_json(report_payload)
        return EXIT_OK

    with Store(db_path) as store:
        usage = store.gpu_usage()
        all_runs = store.runs()
        if args.run_id:
            all_runs = [r for r in all_runs if r["run_id"] == args.run_id]

        run_reports: list[dict[str, Any]] = []
        total_batches = 0
        for run in all_runs:
            rid = run["run_id"]
            events = store.events(rid)
            batches = store.batches(rid)
            reservations = store.gpu_reservations(rid)
            total_batches += len(batches)

            batch_entries = [
                {
                    "batch_id": b["batch_id"],
                    "created_at": b["created_at"],
                    "environment": b["result"]["environment"],
                    "reported_elapsed_seconds": b["result"]["elapsed_seconds"],
                    **_summarize_results(b["result"], difficulty_by_task=difficulty_by_task),
                }
                for b in batches
            ]
            run_reports.append(
                {
                    "run_id": rid,
                    "created_at": run["created_at"],
                    "config": run["config"],
                    "events_count": len(events),
                    "batches": batch_entries,
                    "gpu_reservations": reservations,
                }
            )

    committed = float(usage["committed_seconds"])
    report_payload = {
        "ok": True,
        "command": "report",
        "db_path": str(db_path),
        "db_exists": True,
        "total_runs": len(run_reports),
        "total_recorded_batches": total_batches,
        "budget": {
            "limit_seconds": budget_limit,
            "remaining_seconds": max(0.0, budget_limit - committed),
            **usage,
        },
        "runs": run_reports,
    }
    if manifest_difficulties is not None:
        report_payload["difficulty_summary"] = manifest_difficulties
    _emit_json(report_payload)
    return EXIT_OK


def _cmd_usage(args: argparse.Namespace) -> int:
    from recursor.observability.ledger import UsageLedger
    from recursor.observability.reporting import render_report

    root, db_path, runs_dir, _ = _resolve_paths(args)
    ledger = UsageLedger(db_path)
    imported = ledger.import_history(root)
    billing = None
    if args.sync_billing:
        key, _, _, _ = _require_backboard_config()
        billing = ledger.sync_billing(key)
    rows = ledger.rows()
    if args.run_id:
        rows = [row for row in rows if row["run_id"] == args.run_id]
    summary = render_report(rows, root / "artifacts/usage-report.html")
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = runs_dir / "usage-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _emit_json({"ok": True, "imported": imported, "billing": billing, "total_calls": summary["total_calls"],
                "overall": summary["overall"], "report_path": summary["report_path"], "summary_path": str(summary_path)})
    return EXIT_OK


def _resolve_skills_dir(args: argparse.Namespace) -> Path:
    _, _, runs_dir, _ = _resolve_paths(args)
    raw = getattr(args, "skills_dir", None)
    return Path(raw).resolve() if raw else runs_dir / "day3" / "skills"


def _cmd_evolve(args: argparse.Namespace) -> int:
    from recursor.evolution.orchestrator import run_evolve

    return run_evolve(args)


def _cmd_skills_list(args: argparse.Namespace) -> int:
    from recursor.evolution.skills import SkillRegistry

    skills_dir = _resolve_skills_dir(args)
    registry = SkillRegistry(skills_dir)
    items = registry.list_skills(status=args.status, tag=args.tag, family=args.family)
    summaries = []
    for item in items:
        s = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        summaries.append(
            {
                "skill_id": s.get("skill_id"),
                "title": s.get("title"),
                "version": s.get("version"),
                "status": s.get("status"),
                "parent_id": s.get("parent_id"),
                "family": s.get("family"),
                "tags": s.get("tags"),
                "origin_task_id": s.get("origin_task_id"),
                "target_transfer_task_id": s.get("target_transfer_task_id"),
                "content_sha256": s.get("content_sha256"),
                "validation": s.get("validation"),
            }
        )
    _emit_json(
        {
            "ok": True,
            "command": "skills list",
            "skills_dir": str(skills_dir),
            "count": len(summaries),
            "skills": summaries,
        }
    )
    return EXIT_OK


def _cmd_skills_show(args: argparse.Namespace) -> int:
    from recursor.evolution.skills import SkillRegistry

    skills_dir = _resolve_skills_dir(args)
    registry = SkillRegistry(skills_dir)
    try:
        item = registry.get(args.skill_id)
    except KeyError:
        raise CLIError(
            f"Skill not found: {args.skill_id}",
            exit_code=EXIT_ERROR,
            error_type="NotFoundError",
        ) from None
    skill = item.to_dict() if hasattr(item, "to_dict") else dict(item)
    markdown_path = str(Path(skills_dir) / f"{skill['skill_id']}.md")
    _emit_json(
        {
            "ok": True,
            "command": "skills show",
            "skills_dir": str(skills_dir),
            "skill_id": args.skill_id,
            "markdown_path": markdown_path,
            "skill": skill,
        }
    )
    return EXIT_OK


def _cmd_skills_dna(args: argparse.Namespace) -> int:
    from recursor.evolution.skills import SkillRegistry

    skills_dir = _resolve_skills_dir(args)
    registry = SkillRegistry(skills_dir)
    dna = registry.export_dna()
    output_path: Path | None = None
    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(dna, indent=2) + "\n", encoding="utf-8")
    payload: dict[str, Any] = {
        "ok": True,
        "command": "skills dna",
        "skills_dir": str(skills_dir),
        **dna,
    }
    if output_path is not None:
        payload["output_path"] = str(output_path)
    _emit_json(payload)
    return EXIT_OK


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS, help="Path to SQLite Store database")
    common.add_argument("--runs-dir", default=argparse.SUPPRESS, help="Directory for batch artifacts")
    common.add_argument("--root", default=argparse.SUPPRESS, help="Project root directory")
    common.add_argument(
        "--budget-limit",
        type=float,
        default=argparse.SUPPRESS,
        help=f"GPU budget limit in seconds (default {DEFAULT_GPU_LIMIT_SECONDS})",
    )

    parser = argparse.ArgumentParser(
        prog="recursor",
        description="RECURSOR CUDA kernel engineering, GPU evaluation, and usage accounting.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="group", required=True)

    p_doctor = subparsers.add_parser("doctor", parents=[common], help="Check environment and credential presence")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_bench = subparsers.add_parser("benchmark", parents=[common], help="Benchmark dataset commands")
    bench_sub = p_bench.add_subparsers(dest="bench_cmd", required=True)
    p_bench_prep = bench_sub.add_parser("prepare", parents=[common], help="Prepare and verify 20-task manifest")
    p_bench_prep.set_defaults(func=_cmd_benchmark_prepare)

    p_worker = subparsers.add_parser("worker", parents=[common], help="Kaggle GPU worker commands")
    worker_sub = p_worker.add_subparsers(dest="worker_cmd", required=True)
    p_probe = worker_sub.add_parser("probe", parents=[common], help="Run 0-case private GPU environment probe")
    p_probe.add_argument("--run-id", default=None)
    p_probe.add_argument("--batch-id", default=None)
    p_probe.add_argument("--kernel-id", default=None)
    p_probe.add_argument("--timeout", type=int, default=600)
    p_probe.add_argument("--reserve-seconds", type=float, default=None)
    p_probe.add_argument("--accelerator", default=kaggle_worker.DEFAULT_ACCELERATOR)
    p_probe.add_argument("--poll-seconds", type=float, default=15.0)
    p_probe.set_defaults(func=_cmd_worker_probe)

    p_run = subparsers.add_parser("run", parents=[common], help="Execute smoke or validation pipelines")
    run_sub = p_run.add_subparsers(dest="run_cmd", required=True)

    p_smoke = run_sub.add_parser("smoke", parents=[common], help="Run 3-case smoke check on CUDA/102")
    p_smoke.add_argument("--task-id", default="CUDA/102")
    p_smoke.add_argument("--generated-json", default=None, help="Reuse saved Backboard JSON instead of calling API")
    p_smoke.add_argument("--run-id", default=None)
    p_smoke.add_argument("--batch-id", default=None)
    p_smoke.add_argument("--kernel-id", default=None)
    p_smoke.add_argument("--timeout", type=int, default=900)
    p_smoke.add_argument("--reserve-seconds", type=float, default=None)
    p_smoke.add_argument("--accelerator", default=kaggle_worker.DEFAULT_ACCELERATOR)
    p_smoke.add_argument("--poll-seconds", type=float, default=15.0)
    p_smoke.set_defaults(func=_cmd_run_smoke)

    p_val = run_sub.add_parser("validate", parents=[common], help="Run 20-task reference validation (and optional smoke)")
    p_val.add_argument("--include-smoke", action="store_true", help="Include 3 smoke cases on CUDA/102 (23 total)")
    p_val.add_argument("--generated-json", default=None, help="Reuse saved Backboard JSON for smoke cases")
    p_val.add_argument("--run-id", default=None)
    p_val.add_argument("--batch-id", default=None)
    p_val.add_argument("--kernel-id", default=None)
    p_val.add_argument("--timeout", type=int, default=1800)
    p_val.add_argument("--reserve-seconds", type=float, default=None)
    p_val.add_argument("--accelerator", default=kaggle_worker.DEFAULT_ACCELERATOR)
    p_val.add_argument("--poll-seconds", type=float, default=15.0)
    p_val.set_defaults(func=_cmd_run_validate)

    from recursor.arena.baseline import run_baseline
    p_baseline = run_sub.add_parser("baseline", parents=[common], help="Run or resume the fixed-model 36-candidate Day 2 arena")
    p_baseline.add_argument("--phase", choices=("all", "generate", "gpu", "report"), default="all")
    p_baseline.add_argument("--parallel", type=int, choices=(1, 2, 3), default=3)
    p_baseline.add_argument("--poll-seconds", type=float, default=30.0)
    p_baseline.add_argument("--once", action="store_true", help="Submit or poll GPU batches once, then exit")
    p_baseline.set_defaults(func=run_baseline)

    p_resume = subparsers.add_parser("resume", parents=[common], help="Resume an existing Kaggle job via status/output only")
    p_resume.add_argument("--run-id", default=None)
    p_resume.add_argument("--batch-id", default=None)
    p_resume.add_argument("--kernel-id", default=None)
    p_resume.add_argument("--batch-file", default=None)
    p_resume.add_argument("--timeout", type=int, default=None)
    p_resume.add_argument("--poll-seconds", type=float, default=15.0)
    p_resume.set_defaults(func=_cmd_resume)

    p_report = subparsers.add_parser("report", parents=[common], help="Report recorded runs and GPU budget")
    p_report.add_argument("--run-id", default=None)
    p_report.set_defaults(func=_cmd_report)

    p_usage = subparsers.add_parser("usage", parents=[common], help="Categorized inference usage and cost ledger")
    p_usage.add_argument("--sync-billing", action="store_true", help="Reconcile read-only Backboard billing events")
    p_usage.add_argument("--run-id", default=None, help="Filter exported report to a single run")
    p_usage.set_defaults(func=_cmd_usage)

    evolve_common = argparse.ArgumentParser(add_help=False)
    evolve_common.add_argument("--db", default=argparse.SUPPRESS, help="Path to SQLite Store database")
    evolve_common.add_argument("--runs-dir", default=argparse.SUPPRESS, help="Directory for batch artifacts")
    evolve_common.add_argument("--root", default=argparse.SUPPRESS, help="Project root directory")
    p_evolve = subparsers.add_parser(
        "evolve",
        parents=[evolve_common],
        help="Run or resume Day 3 evolutionary skill loop",
    )
    p_evolve.add_argument("--run-id", default="day3-evolution")
    p_evolve.add_argument("--generations", default="1,2", help="Comma-separated generation numbers (e.g. '1,2' or '1,2,3,4,5')")
    p_evolve.add_argument("--phase", choices=("all", "generate", "gpu", "reflect", "validate", "report"), default="all")
    p_evolve.add_argument("--parallel", type=int, choices=(1, 2, 3), default=3)
    p_evolve.add_argument("--poll-seconds", type=float, default=30.0)
    p_evolve.add_argument("--once", action="store_true", help="Submit or poll GPU batches once, then exit")
    p_evolve.add_argument("--skills-dir", default=None, help="Skills directory (default <runs_dir>/day3/skills)")
    p_evolve.add_argument("--budget-limit", type=float, default=12600.0, help="Day 3 GPU budget limit in seconds (default 12600.0 / 3.5h)")
    p_evolve.add_argument("--sync-billing", action="store_true", help="Reconcile billing after inference stages (accepted alias)")
    p_evolve.add_argument("--no-sync-billing", action="store_true", help="Skip automatic billing reconciliation after inference stages")
    p_evolve.set_defaults(func=_cmd_evolve)

    p_skills = subparsers.add_parser("skills", parents=[common], help="Inspect and export evolved skills")
    skills_sub = p_skills.add_subparsers(dest="skills_cmd", required=True)

    p_skills_list = skills_sub.add_parser("list", parents=[common], help="List skills with optional filters")
    p_skills_list.add_argument("--skills-dir", default=None, help="Skills directory (default <runs_dir>/day3/skills)")
    p_skills_list.add_argument("--status", choices=("proposed", "experimental", "validated", "rejected"), default=None)
    p_skills_list.add_argument("--tag", default=None)
    p_skills_list.add_argument("--family", default=None)
    p_skills_list.set_defaults(func=_cmd_skills_list)

    p_skills_show = skills_sub.add_parser("show", parents=[common], help="Show full skill record and Markdown path")
    p_skills_show.add_argument("skill_id")
    p_skills_show.add_argument("--skills-dir", default=None, help="Skills directory (default <runs_dir>/day3/skills)")
    p_skills_show.set_defaults(func=_cmd_skills_show)

    p_skills_dna = skills_sub.add_parser("dna", parents=[common], help="Export Skill DNA lineage graph")
    p_skills_dna.add_argument("--skills-dir", default=None, help="Skills directory (default <runs_dir>/day3/skills)")
    p_skills_dna.add_argument("--output", default=None, help="Optional path to write Skill DNA JSON")
    p_skills_dna.set_defaults(func=_cmd_skills_dna)

    p_ablate = subparsers.add_parser("ablate", parents=[common], help="Run or resume Day 5 sealed 8-task 3-way held-out ablation")
    p_ablate.add_argument("--phase", choices=("all", "generate", "gpu", "report"), default="all")
    p_ablate.add_argument("--parallel", type=int, choices=(1, 2, 3, 4, 5, 6), default=3)
    p_ablate.add_argument("--gpu-parallel", type=int, choices=(1, 2, 3, 4), default=2)
    p_ablate.add_argument("--tasks-per-batch", type=int, default=2)
    p_ablate.add_argument("--poll-seconds", type=float, default=15.0)
    p_ablate.add_argument("--timeout", type=int, default=1200)
    p_ablate.add_argument("--seed", type=int, default=20261221)
    p_ablate.set_defaults(func=_cmd_ablate)

    return parser


def _cmd_ablate(args: argparse.Namespace) -> int:
    from recursor.ablation.orchestrator import run_ablation

    root = Path(getattr(args, "root", None) or benchmarks.ROOT).resolve()
    runs_dir = Path(getattr(args, "runs_dir", None) or (root / "runs")).resolve()
    db_path = Path(getattr(args, "db", None) or (runs_dir / "recursor.sqlite")).resolve()
    payload = run_ablation(
        phase=args.phase,
        root=root,
        out_dir=runs_dir / "day5",
        db_path=db_path,
        parallel=args.parallel,
        gpu_parallel=args.gpu_parallel,
        tasks_per_batch=args.tasks_per_batch,
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout,
        seed=args.seed,
    )
    _emit_json(payload)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler: Callable[[argparse.Namespace], int] = args.func

    try:
        _load_local_env(Path(getattr(args, "root", None) or benchmarks.ROOT).resolve())
        return handler(args)
    except CLIError as exc:
        _emit_json({"ok": False, "error_type": exc.error_type, "error": _redact_secrets(str(exc))})
        return exc.exit_code
    except BudgetExceededError as exc:
        _emit_json({"ok": False, "error_type": "BudgetExceededError", "error": _redact_secrets(str(exc))})
        return EXIT_BUDGET_EXCEEDED
    except BackboardError as exc:
        _emit_json({"ok": False, "error_type": "BackboardError", "error": _redact_secrets(str(exc))})
        return EXIT_INFERENCE_ERROR
    except KaggleTimeoutError as exc:
        _emit_json({"ok": False, "error_type": "KaggleTimeoutError", "error": _redact_secrets(str(exc))})
        return EXIT_KAGGLE_TIMEOUT
    except (KaggleWorkerError, SourceIntegrityError) as exc:
        _emit_json({"ok": False, "error_type": type(exc).__name__, "error": _redact_secrets(str(exc))})
        return EXIT_KAGGLE_ERROR
    except (ValueError, FileNotFoundError, OSError) as exc:
        _emit_json({"ok": False, "error_type": type(exc).__name__, "error": _redact_secrets(str(exc))})
        return EXIT_ERROR
