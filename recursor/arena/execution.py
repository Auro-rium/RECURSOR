"""Day 2 Kaggle GPU batch packaging, submission, polling, and collection."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from recursor import benchmarks, kaggle_worker
from recursor.kaggle_worker import DEFAULT_ACCELERATOR, KaggleWorkerError, parse_kernel_status, verify_batch_result
from recursor.storage import BudgetExceededError, SourceIntegrityError, Store

DAY2_RUN_ID = "day2-baseline"
DAY2_STRATEGIES: tuple[str, ...] = ("direct", "memory", "parallel")
DAY2_TIMEOUT_SECONDS = 2400
DAY2_RESERVED_SECONDS = 4800
DAY2_GPU_LIMIT_SECONDS = 10800.0
GLOBAL_GPU_LIMIT_SECONDS = 18000.0
BATCH_SIZE_TASKS = 6
DEV_TASK_COUNT = 12
KAGGLE_CLI_TIMEOUT_SECONDS = 75.0

TERMINAL_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "error",
        "failed",
        "cancelled",
        "canceled",
        "cancelacknowledged",
        "cancel_acknowledged",
    }
)
TERMINAL_STATUSES: frozenset[str] = frozenset({"complete"}) | TERMINAL_FAILURE_STATUSES
KNOWN_STATUSES: frozenset[str] = TERMINAL_STATUSES | frozenset(
    {"queued", "running", "new", "cancelrequested", "cancel_requested"}
)

_TRANSIENT_MARKERS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "connection",
    "500",
    "502",
    "503",
    "504",
    "429",
    "temporary",
    "temporarily",
    "rate limit",
    "too many requests",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "reset by peer",
    "name resolution",
    "network",
)
_MISSING_MARKERS: tuple[str, ...] = (
    "404",
    "not found",
    "does not exist",
    "no kernel found",
)
_SLOT_FULL_MARKERS: tuple[str, ...] = (
    "maximum batch gpu session count",
    "kernel push error",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _load_json_dict(path: Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read {label} at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} at {path} must be a JSON object")
    return data


def _validate_owner(owner: str) -> str:
    if not isinstance(owner, str) or not owner.strip() or "/" in owner or any(ch.isspace() for ch in owner):
        raise ValueError(f"Invalid Kaggle owner: {owner!r}")
    return owner.strip()


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    kaggle_worker.slugify(run_id)
    return run_id.strip()


def _ensure_run_exists(store: Store, run_id: str, dev_task_ids: list[str]) -> None:
    existing = {r["run_id"] for r in store.runs()}
    if run_id in existing:
        return
    store.create_run(
        run_id,
        {
            "kind": "development-baseline",
            "generation": 0,
            "strategies": list(DAY2_STRATEGIES),
            "development_ids": dev_task_ids,
            "day2_gpu_limit_seconds": DAY2_GPU_LIMIT_SECONDS,
            "global_gpu_limit_seconds": GLOBAL_GPU_LIMIT_SECONDS,
        },
    )


def _check_and_reserve_gpu(
    store: Store,
    run_id: str,
    reservations: list[tuple[str, float]],
) -> None:
    """Enforce Day 2 (10800s) and global (18000s) budgets atomically before reserving."""
    existing_all = {r["batch_id"]: r for r in store.gpu_reservations()}
    for batch_id, seconds in reservations:
        prev = existing_all.get(batch_id)
        if prev is not None:
            if prev["run_id"] != run_id or abs(float(prev["reserved_seconds"]) - float(seconds)) > 1e-9:
                raise ValueError(f"Conflicting GPU reservation for batch_id {batch_id!r}")

    additional_needed = sum(
        float(seconds) for batch_id, seconds in reservations if batch_id not in existing_all
    )
    if additional_needed > 0.0:
        usage = store.gpu_usage()
        day2_committed = float(usage["by_run"].get(run_id, {}).get("committed_seconds", 0.0))
        if day2_committed + additional_needed > DAY2_GPU_LIMIT_SECONDS + 1e-12:
            raise BudgetExceededError(
                f"Day 2 GPU budget exceeded for {run_id!r}: "
                f"committed={day2_committed:.1f}s + requested={additional_needed:.1f}s > "
                f"limit={DAY2_GPU_LIMIT_SECONDS:.1f}s"
            )
        global_committed = float(usage["committed_seconds"])
        if global_committed + additional_needed > GLOBAL_GPU_LIMIT_SECONDS + 1e-12:
            raise BudgetExceededError(
                f"Global GPU budget exceeded: "
                f"committed={global_committed:.1f}s + requested={additional_needed:.1f}s > "
                f"limit={GLOBAL_GPU_LIMIT_SECONDS:.1f}s"
            )

    for batch_id, seconds in reservations:
        store.reserve_gpu(
            run_id,
            batch_id,
            float(seconds),
            limit_seconds=GLOBAL_GPU_LIMIT_SECONDS,
        )


def _validate_development_manifest(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest = benchmarks.prepare(root)
    tasks = manifest.get("tasks", [])
    dev_tasks = [t for t in tasks if t.get("split") == "development"]
    if len(dev_tasks) != DEV_TASK_COUNT:
        raise ValueError(f"Expected {DEV_TASK_COUNT} development tasks in manifest, got {len(dev_tasks)}")

    problems = benchmarks.load_tasks(root)
    for task in dev_tasks:
        task_id = task["task_id"]
        if task_id not in problems:
            raise ValueError(f"Development task {task_id!r} missing from ComputeEval archive")
        problem = problems[task_id]
        number = int(task_id.split("/")[1])
        expected_src_digest = benchmarks.digest(problem)
        if task.get("source_digest") != expected_src_digest:
            raise SourceIntegrityError(f"source_digest mismatch for {task_id}")
        adapted_tests = [
            {"path": f["path"], "content": benchmarks.adapt_test(f["content"], number)}
            for f in problem["test_files"]
        ]
        expected_test_digest = benchmarks.digest(adapted_tests)
        if task.get("adapted_test_digest") != expected_test_digest:
            raise SourceIntegrityError(f"adapted_test_digest mismatch for {task_id}")

    return dev_tasks, problems


def _validate_attempts_grid(
    attempts: list[dict[str, Any]],
    dev_tasks: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    if not isinstance(attempts, list):
        raise ValueError("attempts must be a list")

    dev_by_id = {t["task_id"]: t for t in dev_tasks}
    expected_pairs = {(task_id, strategy) for task_id in dev_by_id for strategy in DAY2_STRATEGIES}
    grid: dict[tuple[str, str], dict[str, Any]] = {}
    seen_case_ids: set[str] = set()

    for idx, attempt in enumerate(attempts):
        if not isinstance(attempt, dict):
            raise ValueError(f"attempts[{idx}] must be a dict")
        task_id = attempt.get("task_id")
        if not isinstance(task_id, str) or task_id not in dev_by_id:
            raise ValueError(f"attempts[{idx}].task_id {task_id!r} is not in the 12 development tasks")

        strategy = attempt.get("strategy")
        if not isinstance(strategy, str) or strategy not in DAY2_STRATEGIES:
            raise ValueError(f"attempts[{idx}].strategy {strategy!r} must be one of {DAY2_STRATEGIES}")

        pair = (task_id, strategy)
        if pair in grid:
            raise ValueError(f"Duplicate attempt for {pair}")

        case_id = attempt.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"attempts[{idx}].case_id must be a non-empty string")
        if case_id.startswith("reference-"):
            raise ValueError(f"attempts[{idx}].case_id {case_id!r} must not collide with reference-*")
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id in attempts: {case_id!r}")
        seen_case_ids.add(case_id)

        status = attempt.get("status")
        if status not in ("generated", "inference_error"):
            raise ValueError(f"attempts[{idx}].status {status!r} must be 'generated' or 'inference_error'")

        manifest_entry = dev_by_id[task_id]
        if attempt.get("source_digest") is not None and attempt.get("source_digest") != manifest_entry["source_digest"]:
            raise SourceIntegrityError(f"Attempt {case_id!r} source_digest mismatch for {task_id}")
        if (
            attempt.get("adapted_test_digest") is not None
            and attempt.get("adapted_test_digest") != manifest_entry["adapted_test_digest"]
        ):
            raise SourceIntegrityError(f"Attempt {case_id!r} adapted_test_digest mismatch for {task_id}")

        source = attempt.get("source")
        if status == "generated":
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"Generated attempt {case_id!r} must include non-empty string source")
            actual_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
            for sha_key in ("source_sha256", "sha256"):
                declared_sha = attempt.get(sha_key)
                if declared_sha is not None:
                    if not isinstance(declared_sha, str) or declared_sha.lower() != actual_sha:
                        raise SourceIntegrityError(
                            f"Attempt {case_id!r} {sha_key} mismatch: expected {actual_sha}, got {declared_sha!r}"
                        )
        else:
            if source is not None:
                raise ValueError(f"Inference error attempt {case_id!r} must have source=None")
            for sha_key in ("source_sha256", "sha256"):
                if attempt.get(sha_key) is not None:
                    raise ValueError(f"Inference error attempt {case_id!r} must not declare {sha_key}")

        grid[pair] = attempt

    missing = expected_pairs - set(grid.keys())
    if missing:
        raise ValueError(f"Incomplete attempt grid; missing {len(missing)} pairs: {sorted(missing)[:5]}")

    return grid


def _sanitize_inference_error(attempt: dict[str, Any], batch_id: str) -> dict[str, Any]:
    record = {
        "batch_id": batch_id,
        "case_id": attempt["case_id"],
        "task_id": attempt["task_id"],
        "strategy": attempt["strategy"],
        "status": "inference_error",
        "source": None,
    }
    for key in (
        "error",
        "error_type",
        "provider",
        "model",
        "elapsed_seconds",
        "prompt_sha256",
        "source_digest",
        "adapted_test_digest",
        "created_at",
    ):
        if key in attempt:
            record[key] = attempt[key]
    return record


def _record_event_once(
    store: Store,
    run_id: str,
    kind: str,
    match_key: str,
    match_value: Any,
    payload: dict[str, Any],
) -> None:
    payload_sha = _canonical_sha256(payload)
    for ev in store.events(run_id):
        if ev["kind"] == kind and ev["payload"].get(match_key) == match_value:
            if _canonical_sha256(ev["payload"]) == payload_sha:
                return
    store.event(run_id, kind, payload)


def _persist_batch_artifacts(
    *,
    batch: dict[str, Any],
    work_dir: Path,
    kernel_id: str,
    run_id: str,
    inference_errors: list[dict[str, Any]],
) -> dict[str, Any]:
    batch_id = str(batch["batch_id"])
    batch_sha256 = _canonical_sha256(batch)
    work_dir.mkdir(parents=True, exist_ok=True)
    batch_path = work_dir / "batch.json"
    job_path = work_dir / "job.json"
    pkg_dir = work_dir / "package"
    err_path = work_dir / "inference_errors.json"

    if batch_path.is_file():
        existing_batch = _load_json_dict(batch_path, f"batch.json ({batch_id})")
        if _canonical_sha256(existing_batch) != batch_sha256:
            raise SourceIntegrityError(f"Persisted batch.json digest mismatch for {batch_id!r}")
    else:
        _atomic_write_json(batch_path, batch)

    if job_path.is_file():
        existing_job = _load_json_dict(job_path, f"job.json ({batch_id})")
        if (
            existing_job.get("batch_id") != batch_id
            or existing_job.get("kernel_id") != kernel_id
            or existing_job.get("run_id") != run_id
            or existing_job.get("batch_sha256") != batch_sha256
        ):
            raise SourceIntegrityError(f"Persisted job.json mismatch for {batch_id!r}")
        job_meta = existing_job
    else:
        ref_count = sum(1 for c in batch["cases"] if str(c["case_id"]).startswith("reference-"))
        gen_count = len(batch["cases"]) - ref_count
        job_meta = {
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "timeout_seconds": DAY2_TIMEOUT_SECONDS,
            "reserved_seconds": DAY2_RESERVED_SECONDS,
            "work_dir": str(work_dir),
            "run_id": run_id,
            "accelerator": DEFAULT_ACCELERATOR,
            "batch_path": str(batch_path),
            "batch_sha256": batch_sha256,
            "case_count": len(batch["cases"]),
            "reference_count": ref_count,
            "generated_count": gen_count,
            "inference_error_count": len(inference_errors),
            "created_at": _utc_now_iso(),
        }
        _atomic_write_json(job_path, job_meta)

    if not err_path.is_file():
        _atomic_write_json(
            err_path,
            {"batch_id": batch_id, "run_id": run_id, "inference_errors": inference_errors},
        )

    kernel_py = pkg_dir / "kernel.py"
    kernel_meta_path = pkg_dir / "kernel-metadata.json"
    if not (kernel_py.is_file() and kernel_meta_path.is_file()):
        kaggle_worker.package_batch(batch, pkg_dir, kernel_id, accelerator=DEFAULT_ACCELERATOR)
    else:
        meta = _load_json_dict(kernel_meta_path, f"kernel-metadata.json ({batch_id})")
        if (
            meta.get("id") != kernel_id
            or meta.get("is_private") is not True
            or meta.get("enable_gpu") is not True
            or meta.get("enable_internet") is not False
            or meta.get("accelerator") != DEFAULT_ACCELERATOR
        ):
            raise SourceIntegrityError(f"Persisted kernel-metadata.json mismatch for {batch_id!r}")

    return job_meta


def prepare_batches(
    root: Path,
    run_dir: Path,
    attempts: list[dict[str, Any]],
    owner: str,
    store: Store,
    *,
    run_id: str = DAY2_RUN_ID,
) -> list[dict[str, Any]]:
    """Package two deterministic Day 2 batches (6 dev tasks each) and reserve GPU budget."""
    root = Path(root)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    clean_owner = _validate_owner(owner)
    clean_run_id = _validate_run_id(run_id)

    dev_tasks, problems = _validate_development_manifest(root)
    grid = _validate_attempts_grid(attempts, dev_tasks)
    _ensure_run_exists(store, clean_run_id, [t["task_id"] for t in dev_tasks])

    base_slug = kaggle_worker.slugify(clean_run_id)
    batch_specs = (
        (f"{base_slug}-a", dev_tasks[:BATCH_SIZE_TASKS]),
        (f"{base_slug}-b", dev_tasks[BATCH_SIZE_TASKS:]),
    )

    _check_and_reserve_gpu(
        store,
        clean_run_id,
        [(batch_id, float(DAY2_RESERVED_SECONDS)) for batch_id, _ in batch_specs],
    )

    all_inference_errors: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []

    for batch_id, chunk in batch_specs:
        cases: list[dict[str, Any]] = []
        batch_errors: list[dict[str, Any]] = []

        for task in chunk:
            task_id = task["task_id"]
            num = task_id.split("/")[1]
            baseline_source = problems[task_id]["baseline_solution"]["files"][0]["content"]
            cases.append(
                benchmarks.candidate_case(
                    task_id,
                    f"reference-{num}",
                    baseline_source,
                    root=root,
                )
            )
            for strategy in DAY2_STRATEGIES:
                attempt = grid[(task_id, strategy)]
                if attempt["status"] == "generated":
                    cases.append(
                        benchmarks.candidate_case(
                            task_id,
                            attempt["case_id"],
                            attempt["source"],
                            root=root,
                        )
                    )
                else:
                    err_record = _sanitize_inference_error(attempt, batch_id)
                    batch_errors.append(err_record)
                    all_inference_errors.append(err_record)

        batch = {"batch_id": batch_id, "cases": cases}
        kernel_id = kaggle_worker.make_batch_kernel_id(clean_owner, batch_id, unique_suffix="")
        work_dir = run_dir / batch_id
        job_meta = _persist_batch_artifacts(
            batch=batch,
            work_dir=work_dir,
            kernel_id=kernel_id,
            run_id=clean_run_id,
            inference_errors=batch_errors,
        )
        _record_event_once(
            store,
            clean_run_id,
            "batch_persisted",
            "batch_id",
            batch_id,
            {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "work_dir": str(work_dir),
                "batch_sha256": job_meta["batch_sha256"],
                "case_count": job_meta["case_count"],
                "timeout_seconds": DAY2_TIMEOUT_SECONDS,
                "reserved_seconds": DAY2_RESERVED_SECONDS,
            },
        )
        jobs.append(job_meta)

    err_summary_path = run_dir / "inference_errors.json"
    if not err_summary_path.is_file():
        _atomic_write_json(
            err_summary_path,
            {
                "run_id": clean_run_id,
                "count": len(all_inference_errors),
                "inference_errors": all_inference_errors,
            },
        )

    return jobs


def _is_transient_message(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _TRANSIENT_MARKERS)


def _is_missing_message(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _MISSING_MARKERS)


def _run_kaggle_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["kaggle", *args],
        shell=False,
        capture_output=True,
        text=True,
        timeout=KAGGLE_CLI_TIMEOUT_SECONDS,
        check=False,
    )


def _lookup_existing_status_once(kernel_id: str) -> tuple[str, str | None]:
    """Return ('exists', status), ('missing', None), or ('transient', reason)."""
    try:
        proc = _run_kaggle_cli(["kernels", "status", kernel_id])
    except subprocess.TimeoutExpired as exc:
        return "transient", f"status timed out: {exc}"
    except FileNotFoundError as exc:
        raise KaggleWorkerError(f"Kaggle CLI not found: {exc}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        return "transient", str(exc)

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    # The current Kaggle CLI reports kernels.get permission denial for a slug
    # which has never been created. Confirm absence through the owner's private
    # notebook inventory before treating that response as a missing kernel.
    if "permission 'kernels.get' was denied" in combined.lower():
        owner, slug = kernel_id.split("/", 1)
        configured_owner = os.environ.get("KAGGLE_USERNAME", "").strip()
        if configured_owner == owner:
            try:
                inventory = _run_kaggle_cli(["kernels", "list", "--mine", "--search", slug,
                                             "--page-size", "200", "--format", "json"])
                if inventory.returncode == 0 and inventory.stdout.strip().lower() == "not found":
                    return "missing", None
                items = json.loads(inventory.stdout) if inventory.returncode == 0 else None
                if isinstance(items, list) and len(items) < 200 and all(
                    isinstance(item, dict) and isinstance(item.get("ref"), str) for item in items
                ) and not any(item["ref"] == kernel_id for item in items):
                    return "missing", None
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        return "transient", combined
    if proc.returncode != 0:
        if _is_transient_message(combined):
            return "transient", combined or f"status exit code {proc.returncode}"
        if _is_missing_message(combined):
            return "missing", None
        return "transient", combined or f"status exit code {proc.returncode}"

    try:
        parsed = parse_kernel_status(combined)
    except KaggleWorkerError as exc:
        if _is_missing_message(combined):
            return "missing", None
        if _is_transient_message(combined):
            return "transient", combined
        return "transient", str(exc)

    if parsed in KNOWN_STATUSES:
        return "exists", parsed
    return "transient", f"unrecognized status {parsed!r}: {combined}"


def _lookup_existing_status(
    kernel_id: str,
    *,
    max_retries: int,
    retry_delay: float,
) -> tuple[str, str | None]:
    last_reason = "transient error"
    for attempt in range(max_retries + 1):
        kind, value = _lookup_existing_status_once(kernel_id)
        if kind != "transient":
            return kind, value
        last_reason = value or last_reason
        if attempt < max_retries and retry_delay > 0:
            time.sleep(retry_delay)
    return "transient", last_reason


def _push_kernel_once(pkg_dir: Path, timeout_seconds: int, accelerator: str) -> tuple[str, str]:
    """Return ('pushed', detail), ('slot_full', detail), ('transient', detail), or ('failed', detail)."""
    args = [
        "kernels",
        "push",
        "-p",
        str(pkg_dir),
        "--timeout",
        str(int(timeout_seconds)),
        "--accelerator",
        accelerator,
    ]
    try:
        proc = _run_kaggle_cli(args)
    except subprocess.TimeoutExpired as exc:
        return "transient", f"push timed out: {exc}"
    except FileNotFoundError as exc:
        raise KaggleWorkerError(f"Kaggle CLI not found: {exc}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        return "transient", str(exc)

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    lower = combined.lower()

    if any(marker in lower for marker in _SLOT_FULL_MARKERS):
        if _is_transient_message(combined):
            return "transient", combined
        return "slot_full", combined

    if proc.returncode != 0:
        if _is_transient_message(combined):
            return "transient", combined or f"push exit code {proc.returncode}"
        return "failed", combined or f"push exit code {proc.returncode}"

    if "successfully pushed" in lower or "pushed" in lower:
        return "pushed", combined

    if _is_transient_message(combined):
        return "transient", combined
    return "slot_full", combined or "push confirmation missing"


def _download_output_with_retries(
    kernel_id: str,
    output_dir: Path,
    *,
    max_retries: int,
    retry_delay: float,
) -> tuple[bool, str | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "result.json"
    args = [
        "kernels",
        "output",
        f"{kernel_id}/1",
        "-p",
        str(output_dir),
        "--file-pattern",
        r"^result\.json$",
    ]
    last_error = "output download failed"
    for attempt in range(max_retries + 1):
        try:
            proc = _run_kaggle_cli(args)
        except subprocess.TimeoutExpired as exc:
            last_error = f"output timed out: {exc}"
        except FileNotFoundError as exc:
            raise KaggleWorkerError(f"Kaggle CLI not found: {exc}") from exc
        except (subprocess.SubprocessError, OSError) as exc:
            last_error = str(exc)
        else:
            combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
            if proc.returncode == 0:
                if target.is_file():
                    return True, None
                located = kaggle_worker._locate_result_json(output_dir)
                if located.resolve() != target.resolve():
                    shutil.copyfile(located, target)
                return True, None
            last_error = combined or f"output exit code {proc.returncode}"
            if not _is_transient_message(last_error):
                raise KaggleWorkerError(f"Kaggle output failed for {kernel_id}: {last_error}")

        if attempt < max_retries and retry_delay > 0:
            time.sleep(retry_delay)
    return False, last_error


def _verify_and_record_result(
    *,
    store: Store,
    run_id: str,
    batch_id: str,
    kernel_id: str,
    work_dir: Path,
    reserved_seconds: float,
    expected_batch_sha: str | None,
) -> Path:
    batch_path = work_dir / "batch.json"
    if not batch_path.is_file():
        raise FileNotFoundError(f"Persisted batch.json not found at {batch_path}")
    batch = _load_json_dict(batch_path, f"batch.json ({batch_id})")
    actual_batch_sha = _canonical_sha256(batch)

    if expected_batch_sha is None:
        job_path = work_dir / "job.json"
        if job_path.is_file():
            expected_batch_sha = _load_json_dict(job_path, f"job.json ({batch_id})").get("batch_sha256")
    if expected_batch_sha is not None and actual_batch_sha != expected_batch_sha:
        raise SourceIntegrityError(
            f"batch.json SHA-256 mismatch for {batch_id!r}: expected {expected_batch_sha}, got {actual_batch_sha}"
        )

    result_path = work_dir / "output" / "result.json"
    if not result_path.is_file():
        raise KaggleWorkerError(f"result.json missing at {result_path}")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KaggleWorkerError(f"Failed to parse {result_path}: {exc}") from exc

    verified_result = verify_batch_result(batch, result)
    store.record_batch(run_id, batch, verified_result)
    store.settle_gpu(batch_id, float(reserved_seconds))
    store.event(
        run_id,
        "gpu_result_collected",
        {
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "result_path": str(result_path),
            "batch_sha256": actual_batch_sha,
            "runner_elapsed_seconds": verified_result.get("elapsed_seconds"),
            "budget_charge_seconds": float(reserved_seconds),
        },
    )
    return result_path


def _poll_unsubmitted_job(
    *,
    store: Store,
    run_id: str,
    batch_id: str,
    kernel_id: str,
    work_dir: Path,
    timeout_seconds: int,
    reserved_seconds: float,
    accelerator: str,
    state: dict[str, Any],
    max_retries: int,
    retry_delay: float,
) -> None:
    _check_and_reserve_gpu(store, run_id, [(batch_id, float(reserved_seconds))])

    lookup_state, remote_status = _lookup_existing_status(
        kernel_id,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
    if lookup_state == "exists":
        assert remote_status is not None
        state["submitted"] = True
        state["status"] = remote_status
        state.pop("transient_error", None)
        store.event(
            run_id,
            "kaggle_status",
            {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "status": remote_status,
                "recovered_on_restart": True,
            },
        )
        return

    if lookup_state == "transient":
        state["submitted"] = False
        state["status"] = state.get("status") or "transient_error"
        state["transient_error"] = remote_status
        store.event(
            run_id,
            "kaggle_status_transient_error",
            {"batch_id": batch_id, "kernel_id": kernel_id, "error": remote_status},
        )
        return

    pkg_dir = work_dir / "package"
    if not (pkg_dir / "kernel.py").is_file() or not (pkg_dir / "kernel-metadata.json").is_file():
        raise FileNotFoundError(f"Kaggle package missing in {pkg_dir}")

    for attempt in range(max_retries + 1):
        outcome, detail = _push_kernel_once(pkg_dir, timeout_seconds, accelerator)
        if outcome == "pushed":
            state["submitted"] = True
            state["status"] = "queued"
            state.pop("transient_error", None)
            store.event(
                run_id,
                "kaggle_submitted",
                {
                    "batch_id": batch_id,
                    "kernel_id": kernel_id,
                    "timeout_seconds": int(timeout_seconds),
                    "reserved_seconds": float(reserved_seconds),
                },
            )
            return

        if outcome == "slot_full":
            state["submitted"] = False
            state["status"] = "waiting"
            state["transient_error"] = detail
            store.event(
                run_id,
                "kaggle_push_deferred",
                {"batch_id": batch_id, "kernel_id": kernel_id, "reason": detail},
            )
            return

        if outcome == "failed":
            state["submitted"] = False
            state["status"] = "error"
            state["transient_error"] = detail
            store.event(
                run_id,
                "kaggle_push_failed",
                {"batch_id": batch_id, "kernel_id": kernel_id, "error": detail},
            )
            return

        # On a transient push error, re-verify status before any retry to prevent duplicate pushes.
        recheck_state, recheck_status = _lookup_existing_status(
            kernel_id,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if recheck_state == "exists":
            assert recheck_status is not None
            state["submitted"] = True
            state["status"] = recheck_status
            state.pop("transient_error", None)
            store.event(
                run_id,
                "kaggle_status",
                {
                    "batch_id": batch_id,
                    "kernel_id": kernel_id,
                    "status": recheck_status,
                    "recovered_after_push_error": True,
                },
            )
            return
        if recheck_state == "transient":
            state["submitted"] = False
            state["status"] = state.get("status") or "transient_error"
            state["transient_error"] = f"{detail}; status recheck also transient: {recheck_status}"
            store.event(
                run_id,
                "kaggle_push_transient_error",
                {"batch_id": batch_id, "kernel_id": kernel_id, "error": state["transient_error"]},
            )
            return

        if attempt < max_retries and retry_delay > 0:
            time.sleep(retry_delay)

    state["submitted"] = False
    state["status"] = state.get("status") or "transient_error"
    state["transient_error"] = detail
    store.event(
        run_id,
        "kaggle_push_transient_error",
        {"batch_id": batch_id, "kernel_id": kernel_id, "error": detail},
    )


def poll_once(
    run_dir: Path,
    jobs: list[dict[str, Any]],
    store: Store,
    *,
    max_retries: int = 2,
    retry_delay: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Submit unpushed jobs idempotently, poll Kaggle statuses, and collect verified results."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "job-status.json"
    statuses: dict[str, dict[str, Any]] = (
        _load_json_dict(status_path, "job-status.json") if status_path.is_file() else {}
    )

    result_states: dict[str, dict[str, Any]] = {}
    for job in jobs:
        batch_id = str(job["batch_id"])
        kernel_id = str(job["kernel_id"])
        kaggle_worker.validate_kernel_id(kernel_id)
        run_id = str(job["run_id"])
        _ensure_run_exists(store, run_id, [])
        work_dir = Path(job["work_dir"])
        timeout_seconds = int(job.get("timeout_seconds", DAY2_TIMEOUT_SECONDS))
        reserved_seconds = float(job.get("reserved_seconds", DAY2_RESERVED_SECONDS))
        accelerator = str(job.get("accelerator") or DEFAULT_ACCELERATOR)
        expected_batch_sha = job.get("batch_sha256")

        state = dict(statuses.get(batch_id, {}))
        state.update(
            {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "run_id": run_id,
                "work_dir": str(work_dir),
                "timeout_seconds": timeout_seconds,
                "reserved_seconds": reserved_seconds,
            }
        )

        existing_batch = store.get_batch(batch_id)
        reservations = {r["batch_id"]: r for r in store.gpu_reservations(run_id)}
        res_row = reservations.get(batch_id)
        is_settled_in_store = (
            existing_batch is not None and res_row is not None and res_row["status"] == "settled"
        )
        if is_settled_in_store:
            state["submitted"] = True
            state["status"] = "complete"
            state["recorded"] = True
            state.pop("transient_error", None)
            state["updated_at"] = _utc_now_iso()
            statuses[batch_id] = state
            result_states[batch_id] = dict(state)
            _atomic_write_json(status_path, statuses)
            continue

        events = store.events(run_id)
        submitted_in_events = any(
            ev["kind"] in ("kaggle_submitted", "kaggle_status", "batch_completed", "gpu_result_collected")
            and ev["payload"].get("batch_id") == batch_id
            for ev in events
        )
        submitted = bool(state.get("submitted")) or submitted_in_events or (existing_batch is not None)
        state["submitted"] = submitted
        state["recorded"] = False

        just_checked_remote = False
        if not submitted:
            _poll_unsubmitted_job(
                store=store,
                run_id=run_id,
                batch_id=batch_id,
                kernel_id=kernel_id,
                work_dir=work_dir,
                timeout_seconds=timeout_seconds,
                reserved_seconds=reserved_seconds,
                accelerator=accelerator,
                state=state,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
            state["updated_at"] = _utc_now_iso()
            statuses[batch_id] = state
            _atomic_write_json(status_path, statuses)
            # If recovery on restart discovered the kernel already completed, proceed to collect below.
            if not (state.get("submitted") and state.get("status") == "complete"):
                result_states[batch_id] = dict(state)
                continue
            just_checked_remote = True

        # Already submitted: only poll status and/or download output (never push again).
        if not just_checked_remote and not (
            state.get("status") == "complete" and (work_dir / "output" / "result.json").is_file()
        ):
            lookup_state, remote_status = _lookup_existing_status(
                kernel_id,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
            if lookup_state == "transient":
                state["status"] = state.get("status") or "transient_error"
                state["transient_error"] = remote_status
                store.event(
                    run_id,
                    "kaggle_poll_transient_error",
                    {"batch_id": batch_id, "kernel_id": kernel_id, "error": remote_status},
                )
                state["updated_at"] = _utc_now_iso()
                statuses[batch_id] = state
                result_states[batch_id] = dict(state)
                _atomic_write_json(status_path, statuses)
                continue
            if lookup_state == "missing":
                state["status"] = "error"
                state["transient_error"] = f"Submitted kernel {kernel_id} reported missing on status poll"
                store.event(
                    run_id,
                    "kaggle_batch_failed",
                    {"batch_id": batch_id, "kernel_id": kernel_id, "status": "error", "error": state["transient_error"]},
                )
                state["updated_at"] = _utc_now_iso()
                statuses[batch_id] = state
                result_states[batch_id] = dict(state)
                _atomic_write_json(status_path, statuses)
                continue

            assert remote_status is not None
            prev_status = state.get("status")
            state["status"] = remote_status
            state.pop("transient_error", None)
            if prev_status != remote_status:
                store.event(
                    run_id,
                    "kaggle_status",
                    {"batch_id": batch_id, "kernel_id": kernel_id, "status": remote_status},
                )

        current_status = state.get("status")
        if current_status in TERMINAL_FAILURE_STATUSES:
            _record_event_once(
                store,
                run_id,
                "kaggle_batch_failed",
                "batch_id",
                batch_id,
                {"batch_id": batch_id, "kernel_id": kernel_id, "status": current_status},
            )
            state["recorded"] = False
            state["updated_at"] = _utc_now_iso()
            statuses[batch_id] = state
            result_states[batch_id] = dict(state)
            _atomic_write_json(status_path, statuses)
            continue

        if current_status == "complete":
            output_dir = work_dir / "output"
            result_path = output_dir / "result.json"
            if not result_path.is_file():
                ok, dl_error = _download_output_with_retries(
                    kernel_id,
                    output_dir,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                )
                if not ok:
                    state["transient_error"] = dl_error
                    state["recorded"] = False
                    store.event(
                        run_id,
                        "kaggle_output_transient_error",
                        {"batch_id": batch_id, "kernel_id": kernel_id, "error": dl_error},
                    )
                    state["updated_at"] = _utc_now_iso()
                    statuses[batch_id] = state
                    result_states[batch_id] = dict(state)
                    _atomic_write_json(status_path, statuses)
                    continue

            try:
                saved_path = _verify_and_record_result(
                    store=store,
                    run_id=run_id,
                    batch_id=batch_id,
                    kernel_id=kernel_id,
                    work_dir=work_dir,
                    reserved_seconds=reserved_seconds,
                    expected_batch_sha=expected_batch_sha,
                )
            except (KaggleWorkerError, SourceIntegrityError, ValueError) as exc:
                store.event(
                    run_id,
                    "kaggle_result_verification_failed",
                    {"batch_id": batch_id, "kernel_id": kernel_id, "error": str(exc)},
                )
                raise

            state["recorded"] = True
            state["result_path"] = str(saved_path)
            state.pop("transient_error", None)

        state["updated_at"] = _utc_now_iso()
        statuses[batch_id] = state
        result_states[batch_id] = dict(state)
        _atomic_write_json(status_path, statuses)

    if not status_path.is_file():
        _atomic_write_json(status_path, statuses)
    return result_states
