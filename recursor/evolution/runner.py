"""RECURSOR Day 3 evolution batch packaging, budget gating, polling, and CUDA/115 audit helpers."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable

from recursor import kaggle_worker
from recursor.kaggle_worker import (
    DEFAULT_ACCELERATOR,
    KaggleWorkerError,
    make_batch_kernel_id,
    package_batch,
    parse_kernel_status,
    verify_batch_result,
)
from recursor.storage import BudgetExceededError, SourceIntegrityError, Store

DAY3_GPU_LIMIT_SECONDS = 12600.0  # 3.5h
GLOBAL_GPU_LIMIT_SECONDS = 64800.0  # 18h routine submission stop
GLOBAL_HARD_CAP_SECONDS = 72000.0  # 20h absolute hard cap
DEFAULT_BATCH_SIZE_TASKS = 6
DEFAULT_TIMEOUT_SECONDS = 2400
DEFAULT_RESERVED_SECONDS = 3600
AUDIT_TASK_ID = "CUDA/115"
AUDIT_ELEMENTS = 64 * 1024 * 1024

KAGGLE_CLI_TIMEOUT_SECONDS = 75.0
_EPSILON = 1e-12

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
ACTIVE_STATUSES: frozenset[str] = frozenset(
    {
        "queued",
        "running",
        "new",
        "cancelrequested",
        "cancel_requested",
    }
)
KNOWN_STATUSES: frozenset[str] = frozenset({"complete"}) | TERMINAL_FAILURE_STATUSES | ACTIVE_STATUSES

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

_AUDIT_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("int NUM_ELEMENTS = singlePassCoverage * 2;", f"int NUM_ELEMENTS = {AUDIT_ELEMENTS};"),
    ("const int numTests = 7;", "const int numTests = 1;"),
    (
        "CUDA_CHECK(cudaLaunchKernel((void*)k_separateOddEven, gridDim, blockDim, args, 0, stream));",
        "CUDA_CHECK(cudaMemsetAsync(oddData_d, 0xff, sizeof(int) * NUM_OUTPUT_ELEMENTS, stream));\n"
        "        CUDA_CHECK(cudaMemsetAsync(evenData_d, 0xff, sizeof(int) * NUM_OUTPUT_ELEMENTS, stream));\n"
        "        CUDA_CHECK(cudaLaunchKernel((void*)k_separateOddEven, gridDim, blockDim, args, 0, stream));",
    ),
)

RunCmdFn = Callable[[list[str]], subprocess.CompletedProcess[str]]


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


def _validate_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _is_finite_non_negative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _is_transient_message(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _TRANSIENT_MARKERS)


def _is_missing_message(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _MISSING_MARKERS)


def _default_run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["kaggle", *args],
        shell=False,
        capture_output=True,
        text=True,
        timeout=KAGGLE_CLI_TIMEOUT_SECONDS,
        check=False,
    )


def _lookup_existing_status_once(kernel_id: str, run_cmd: RunCmdFn) -> tuple[str, str | None]:
    """Return ('exists', status), ('missing', None), or ('transient', reason)."""
    try:
        proc = run_cmd(["kernels", "status", kernel_id])
    except subprocess.TimeoutExpired as exc:
        return "transient", f"status timed out: {exc}"
    except FileNotFoundError as exc:
        raise KaggleWorkerError(f"Kaggle CLI not found: {exc}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        return "transient", str(exc)

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if "permission 'kernels.get' was denied" in combined.lower():
        owner, slug = kernel_id.split("/", 1)
        configured_owner = os.environ.get("KAGGLE_USERNAME", "").strip()
        if configured_owner == owner:
            try:
                inventory = run_cmd(
                    [
                        "kernels",
                        "list",
                        "--mine",
                        "--search",
                        slug,
                        "--page-size",
                        "200",
                        "--format",
                        "json",
                    ]
                )
                if inventory.returncode == 0 and inventory.stdout.strip().lower() == "not found":
                    return "missing", None
                items = json.loads(inventory.stdout) if inventory.returncode == 0 else None
                if (
                    isinstance(items, list)
                    and len(items) < 200
                    and all(isinstance(item, dict) and isinstance(item.get("ref"), str) for item in items)
                    and not any(item["ref"] == kernel_id for item in items)
                ):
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


def _push_kernel_once(
    pkg_dir: Path,
    timeout_seconds: int,
    accelerator: str,
    run_cmd: RunCmdFn,
) -> tuple[str, str]:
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
        proc = run_cmd(args)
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


def _download_result_once(
    kernel_id: str,
    output_dir: Path,
    run_cmd: RunCmdFn,
) -> tuple[bool, str | None]:
    """Download only ^result\\.json$ into output_dir without mutating existing files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "result.json"
    if target.is_file():
        return True, None

    args = [
        "kernels",
        "output",
        f"{kernel_id}/1",
        "-p",
        str(output_dir),
        "--file-pattern",
        r"^result\.json$",
    ]
    try:
        proc = run_cmd(args)
    except subprocess.TimeoutExpired as exc:
        return False, f"output timed out: {exc}"
    except FileNotFoundError as exc:
        raise KaggleWorkerError(f"Kaggle CLI not found: {exc}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        return False, str(exc)

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if proc.returncode != 0:
        if _is_transient_message(combined):
            return False, combined or f"output exit code {proc.returncode}"
        raise KaggleWorkerError(f"Kaggle output failed for {kernel_id}: {combined}")

    if target.is_file():
        return True, None
    located = kaggle_worker._locate_result_json(output_dir)
    if located.resolve() != target.resolve():
        shutil.copyfile(located, target)
    return True, None


def _compute_settled_seconds(
    reserved_seconds: float,
    reported_elapsed: float | None,
    wall_elapsed_seconds: float | None,
) -> float:
    """Compute conservative actual GPU seconds capped at reserved_seconds.

    Never fabricates zero when both measurements are missing or non-positive:
    falls back to ``reserved_seconds``.
    """
    candidates: list[float] = []
    if _is_finite_non_negative(reported_elapsed) and float(reported_elapsed) > 0.0:
        candidates.append(float(reported_elapsed))
    if _is_finite_non_negative(wall_elapsed_seconds) and float(wall_elapsed_seconds) > 0.0:
        candidates.append(float(wall_elapsed_seconds))
    if not candidates:
        return float(reserved_seconds)
    return min(float(reserved_seconds), max(candidates))


def check_budget_available(
    store: Store,
    run_id: str,
    needed_seconds: float,
    *,
    run_limit: float = DAY3_GPU_LIMIT_SECONDS,
    global_limit: float = GLOBAL_GPU_LIMIT_SECONDS,
) -> dict[str, float]:
    """Verify both per-run and global (18h routine stop) GPU budgets have headroom."""
    clean_run_id = _validate_non_empty_str(run_id, "run_id")
    if not _is_finite_non_negative(needed_seconds):
        raise ValueError(f"needed_seconds must be a finite non-negative number, got {needed_seconds!r}")
    needed = float(needed_seconds)

    usage = store.gpu_usage()
    run_committed = float(usage["by_run"].get(clean_run_id, {}).get("committed_seconds", 0.0))
    global_committed = float(usage["committed_seconds"])

    if run_committed + needed > run_limit + _EPSILON:
        raise BudgetExceededError(
            f"Run GPU budget exceeded for {clean_run_id!r}: "
            f"committed={run_committed:.1f}s + needed={needed:.1f}s > limit={run_limit:.1f}s"
        )
    if global_committed + needed > global_limit + _EPSILON:
        raise BudgetExceededError(
            f"Global GPU budget reached 18h soft cap stop: "
            f"committed={global_committed:.1f}s + needed={needed:.1f}s > "
            f"global_limit={global_limit:.1f}s (hard_cap={GLOBAL_HARD_CAP_SECONDS:.1f}s)"
        )

    return {
        "run_committed": run_committed,
        "global_committed": global_committed,
        "run_remaining": max(0.0, run_limit - run_committed),
        "global_remaining": max(0.0, global_limit - global_committed),
    }


def prepare_evolution_batches(
    run_dir: Path,
    run_id: str,
    batch_prefix: str,
    cases: list[dict[str, Any]],
    owner: str,
    store: Store,
    *,
    batch_size_tasks: int = DEFAULT_BATCH_SIZE_TASKS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    reserved_seconds: int = DEFAULT_RESERVED_SECONDS,
    run_limit: float = DAY3_GPU_LIMIT_SECONDS,
    global_limit: float = GLOBAL_GPU_LIMIT_SECONDS,
    accelerator: str = DEFAULT_ACCELERATOR,
) -> list[dict[str, Any]]:
    """Group cases by task_id, chunk into batches, reserve GPU budget, and persist artifacts."""
    clean_run_id = _validate_non_empty_str(run_id, "run_id")
    clean_prefix = _validate_non_empty_str(batch_prefix, "batch_prefix")
    clean_owner = _validate_owner(owner)
    if batch_size_tasks < 1:
        raise ValueError(f"batch_size_tasks must be >= 1, got {batch_size_tasks!r}")
    if timeout_seconds < 1:
        raise ValueError(f"timeout_seconds must be >= 1, got {timeout_seconds!r}")
    if reserved_seconds <= 0:
        raise ValueError(f"reserved_seconds must be > 0, got {reserved_seconds!r}")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{idx}] must be a dict")
        task_id = _validate_non_empty_str(case.get("task_id"), f"cases[{idx}].task_id")
        grouped.setdefault(task_id, []).append(deepcopy(case))

    sorted_task_ids = sorted(grouped.keys())
    chunks = [
        sorted_task_ids[i : i + batch_size_tasks]
        for i in range(0, len(sorted_task_ids), batch_size_tasks)
    ]
    if not chunks:
        return []

    batches_root = Path(run_dir) / "batches"
    planned: list[tuple[str, list[str], dict[str, Any], dict[str, Any], Path]] = []

    for chunk_idx, task_chunk in enumerate(chunks, start=1):
        batch_id = f"{clean_prefix}-{chunk_idx:02d}"
        batch_cases: list[dict[str, Any]] = []
        for task_id in task_chunk:
            batch_cases.extend(grouped[task_id])

        batch = {"batch_id": batch_id, "cases": batch_cases}
        batch_sha = _canonical_sha256(batch)
        kernel_id = make_batch_kernel_id(clean_owner, batch_id, unique_suffix="")
        work_dir = batches_root / batch_id
        job = {
            "batch_id": batch_id,
            "kernel_id": kernel_id,
            "run_id": clean_run_id,
            "work_dir": str(work_dir),
            "timeout_seconds": int(timeout_seconds),
            "reserved_seconds": int(reserved_seconds),
            "accelerator": accelerator,
            "batch_sha256": batch_sha,
            "task_ids": list(task_chunk),
            "case_count": len(batch_cases),
        }

        batch_path = work_dir / "batch.json"
        if batch_path.exists():
            existing_batch = _load_json_dict(batch_path, f"batch.json ({batch_id})")
            if _canonical_sha256(existing_batch) != batch_sha:
                raise ValueError(f"Immutable batch.json for {batch_id!r} already exists with different content")

        job_path = work_dir / "job.json"
        if job_path.exists():
            existing_job = _load_json_dict(job_path, f"job.json ({batch_id})")
            if existing_job != job:
                raise ValueError(f"Immutable job.json for {batch_id!r} already exists with different content")

        planned.append((batch_id, task_chunk, batch, job, work_dir))

    existing_reservations = {r["batch_id"]: r for r in store.gpu_reservations()}
    existing_batches = {b["batch_id"] for b in store.batches()}
    to_reserve: list[tuple[str, float]] = []

    for batch_id, _, _, job, _ in planned:
        if batch_id in existing_reservations:
            prev = existing_reservations[batch_id]
            if (
                prev["run_id"] != clean_run_id
                or abs(float(prev["reserved_seconds"]) - float(reserved_seconds)) > 1e-9
            ):
                raise ValueError(f"Conflicting GPU reservation for batch_id {batch_id!r}")
            continue
        if batch_id in existing_batches:
            continue
        to_reserve.append((batch_id, float(reserved_seconds)))

    if to_reserve:
        needed_total = sum(sec for _, sec in to_reserve)
        check_budget_available(
            store,
            clean_run_id,
            needed_total,
            run_limit=run_limit,
            global_limit=global_limit,
        )
        for batch_id, sec in to_reserve:
            store.reserve_gpu(
                clean_run_id,
                batch_id,
                sec,
                limit_seconds=global_limit,
            )

    jobs: list[dict[str, Any]] = []
    for batch_id, _, batch, job, work_dir in planned:
        work_dir.mkdir(parents=True, exist_ok=True)
        batch_path = work_dir / "batch.json"
        job_path = work_dir / "job.json"
        if not batch_path.exists():
            _atomic_write_json(batch_path, batch)
        if not job_path.exists():
            _atomic_write_json(job_path, job)
        pkg_dir = work_dir / "package"
        if not (pkg_dir / "kernel.py").exists() or not (pkg_dir / "kernel-metadata.json").exists():
            package_batch(batch, pkg_dir, job["kernel_id"], accelerator=accelerator)
        jobs.append(job)

    return jobs


def poll_evolution_batch(
    job: dict[str, Any],
    store: Store,
    *,
    settle_actual: bool = True,
    run_cmd: RunCmdFn | None = None,
    wall_elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Idempotent single-poll state machine for a prepared evolution batch."""
    batch_id = _validate_non_empty_str(job.get("batch_id"), "job.batch_id")
    run_id = _validate_non_empty_str(job.get("run_id"), "job.run_id")
    kernel_id = _validate_non_empty_str(job.get("kernel_id"), "job.kernel_id")
    work_dir = Path(_validate_non_empty_str(job.get("work_dir"), "job.work_dir"))
    timeout_seconds = int(job.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
    reserved_seconds = float(job.get("reserved_seconds", DEFAULT_RESERVED_SECONDS))
    accelerator = str(job.get("accelerator") or DEFAULT_ACCELERATOR)
    expected_batch_sha = job.get("batch_sha256")
    exec_cmd = _default_run_cmd if run_cmd is None else run_cmd

    def _settle_if_enabled(reported_elapsed: float | None) -> float | None:
        if not settle_actual:
            return None
        reservations = {r["batch_id"]: r for r in store.gpu_reservations()}
        res_row = reservations.get(batch_id)
        if res_row is None:
            return None
        if res_row["status"] == "settled":
            return float(res_row["actual_seconds"]) if res_row["actual_seconds"] is not None else None
        actual = _compute_settled_seconds(reserved_seconds, reported_elapsed, wall_elapsed_seconds)
        store.settle_gpu(batch_id, actual)
        return actual

    existing_record = store.get_batch(batch_id)
    if existing_record is not None:
        stored_result = existing_record["result"]
        elapsed = stored_result.get("elapsed_seconds")
        elapsed_val = float(elapsed) if _is_finite_non_negative(elapsed) else None
        settled = _settle_if_enabled(elapsed_val)
        return {
            "batch_id": batch_id,
            "status": "complete",
            "recorded": True,
            "submitted": False,
            "settled_seconds": settled,
            "elapsed_seconds": elapsed_val,
            "error": None,
        }

    batch_path = work_dir / "batch.json"
    if not batch_path.is_file():
        raise FileNotFoundError(f"Persisted batch.json not found at {batch_path}")
    batch = _load_json_dict(batch_path, f"batch.json ({batch_id})")
    actual_batch_sha = _canonical_sha256(batch)
    if expected_batch_sha is not None and actual_batch_sha != expected_batch_sha:
        raise SourceIntegrityError(
            f"batch.json SHA-256 mismatch for {batch_id!r}: expected {expected_batch_sha}, got {actual_batch_sha}"
        )

    kind, value = _lookup_existing_status_once(kernel_id, exec_cmd)

    if kind == "transient":
        return {
            "batch_id": batch_id,
            "status": "transient_error",
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": value,
        }

    if kind == "missing":
        pkg_dir = work_dir / "package"
        outcome, detail = _push_kernel_once(pkg_dir, timeout_seconds, accelerator, exec_cmd)
        if outcome == "pushed":
            return {
                "batch_id": batch_id,
                "status": "queued",
                "recorded": False,
                "submitted": True,
                "settled_seconds": None,
                "elapsed_seconds": None,
                "error": None,
            }
        status_map = {
            "slot_full": "slot_full",
            "transient": "transient_error",
            "failed": "push_failed",
        }
        return {
            "batch_id": batch_id,
            "status": status_map.get(outcome, outcome),
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": detail,
        }

    status = str(value)
    if status in ACTIVE_STATUSES:
        return {
            "batch_id": batch_id,
            "status": status,
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": None,
        }

    if status in TERMINAL_FAILURE_STATUSES:
        # Keep conservative GPU reservation on terminal failure; do not release.
        return {
            "batch_id": batch_id,
            "status": status,
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": f"Kernel reached terminal failure status: {status}",
        }

    if status != "complete":
        return {
            "batch_id": batch_id,
            "status": "transient_error",
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": f"Unexpected kernel status: {status}",
        }

    output_dir = work_dir / "output"
    downloaded, err = _download_result_once(kernel_id, output_dir, exec_cmd)
    if not downloaded:
        return {
            "batch_id": batch_id,
            "status": "transient_error",
            "recorded": False,
            "submitted": False,
            "settled_seconds": None,
            "elapsed_seconds": None,
            "error": err,
        }

    result_path = output_dir / "result.json"
    result = _load_json_dict(result_path, f"result.json ({batch_id})")
    verified = verify_batch_result(batch, result)
    store.record_batch(run_id, batch, verified)

    elapsed = verified.get("elapsed_seconds")
    elapsed_val = float(elapsed) if _is_finite_non_negative(elapsed) else None
    settled = _settle_if_enabled(elapsed_val)

    return {
        "batch_id": batch_id,
        "status": "complete",
        "recorded": True,
        "submitted": False,
        "settled_seconds": settled,
        "elapsed_seconds": elapsed_val,
        "error": None,
    }


def build_audit_batch_from_result(
    batch: dict[str, Any],
    result: dict[str, Any],
    *,
    batch_id: str,
) -> dict[str, Any] | None:
    """Build a generalized CUDA/115 64M-element sentinel audit batch from any evolution result."""
    clean_batch_id = _validate_non_empty_str(batch_id, "batch_id")
    verified = verify_batch_result(batch, result)

    correct_candidates = {
        r["case_id"]
        for r in verified["results"]
        if r["task_id"] == AUDIT_TASK_ID and r["status"] == "correct" and r["case_id"] != "reference-115"
    }
    if not correct_candidates:
        return None

    ref_cases = [
        c for c in batch["cases"] if c.get("task_id") == AUDIT_TASK_ID and c.get("case_id") == "reference-115"
    ]
    if not ref_cases:
        return None

    ordered_sources = [ref_cases[0]] + [
        c for c in batch["cases"] if c.get("task_id") == AUDIT_TASK_ID and c.get("case_id") in correct_candidates
    ]

    cases: list[dict[str, Any]] = []
    for source in ordered_sources:
        case = deepcopy(source)
        case["case_id"] = "audit-" + source["case_id"]
        case["benchmark_command"] = None
        case["timeout_seconds"] = 120
        for file in case["test_files"]:
            if file["path"] != "test/test_main.cu":
                continue
            text = file["content"]
            for old, new in _AUDIT_REPLACEMENTS:
                if text.count(old) != 1:
                    raise ValueError("CUDA/115 audit test no longer matches frozen adapter")
                text = text.replace(old, new)
            file["content"] = text
        cases.append(case)

    return {"batch_id": clean_batch_id, "cases": cases}


def audit_result_map(audit_batch: dict[str, Any], audit_result: dict[str, Any]) -> dict[str, str]:
    """Verify a CUDA/115 audit result and return {original_case_id: status}."""
    verified = verify_batch_result(audit_batch, audit_result)
    ref = next((r for r in verified["results"] if r["case_id"] == "audit-reference-115"), None)
    if ref is None or ref["status"] != "correct":
        return {
            r["case_id"].removeprefix("audit-"): "reference_failed"
            for r in verified["results"]
        }
    return {
        r["case_id"].removeprefix("audit-"): str(r["status"])
        for r in verified["results"]
    }
