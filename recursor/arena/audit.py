"""Supplementary benchmark-size correctness audit for CUDA/115."""

from copy import deepcopy
import json
from pathlib import Path

from recursor import kaggle_worker
from recursor.arena import execution as arena_execution
from recursor.storage import Store

BATCH_ID = "day2-audit-115"
TASK_ID = "CUDA/115"
AUDIT_ELEMENTS = 64 * 1024 * 1024
TIMEOUT_SECONDS = 600
RESERVED_SECONDS = 1200


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_batch(run_dir: Path) -> dict | None:
    """Construct the frozen, benchmark-scale correctness test from the original batch."""
    original_dir = run_dir / "day2-baseline-a"
    result_path = original_dir / "output/result.json"
    if not result_path.is_file():
        return None
    original = _read(original_dir / "batch.json")
    result = kaggle_worker.verify_batch_result(original, _read(result_path))
    eligible = {r["case_id"] for r in result["results"]
                if r["task_id"] == TASK_ID and r["status"] == "correct"}
    eligible.add("reference-115")
    cases = []
    for source in original["cases"]:
        if source["case_id"] not in eligible or source["task_id"] != TASK_ID:
            continue
        case = deepcopy(source)
        case["case_id"] = "audit-" + source["case_id"]
        case["benchmark_command"] = None
        case["timeout_seconds"] = 120
        for file in case["test_files"]:
            if file["path"] != "test/test_main.cu":
                continue
            text = file["content"]
            replacements = (
                ("int NUM_ELEMENTS = singlePassCoverage * 2;", f"int NUM_ELEMENTS = {AUDIT_ELEMENTS};"),
                ("const int numTests = 7;", "const int numTests = 1;"),
                ("CUDA_CHECK(cudaLaunchKernel((void*)k_separateOddEven, gridDim, blockDim, args, 0, stream));",
                 "CUDA_CHECK(cudaMemsetAsync(oddData_d, 0xff, sizeof(int) * NUM_OUTPUT_ELEMENTS, stream));\n"
                 "        CUDA_CHECK(cudaMemsetAsync(evenData_d, 0xff, sizeof(int) * NUM_OUTPUT_ELEMENTS, stream));\n"
                 "        CUDA_CHECK(cudaLaunchKernel((void*)k_separateOddEven, gridDim, blockDim, args, 0, stream));"),
            )
            for old, new in replacements:
                if text.count(old) != 1:
                    raise ValueError("CUDA/115 audit test no longer matches frozen adapter")
                text = text.replace(old, new)
            file["content"] = text
        cases.append(case)
    if not cases or cases[0]["case_id"] != "audit-reference-115":
        raise ValueError("CUDA/115 audit requires the original reference")
    return {"batch_id": BATCH_ID, "cases": cases}


def prepare_audit(run_dir: Path, owner: str, store: Store, run_id: str) -> tuple[Path, dict]:
    batch = audit_batch(run_dir)
    if batch is None:
        raise ValueError("Baseline batch A must complete before the workload audit")
    parent = run_dir / "audit"
    path = parent / BATCH_ID
    path.mkdir(parents=True, exist_ok=True)
    kernel_id = kaggle_worker.make_batch_kernel_id(owner, BATCH_ID, unique_suffix="")
    digest = arena_execution._canonical_sha256(batch)
    job = {"batch_id": BATCH_ID, "kernel_id": kernel_id, "run_id": run_id,
           "work_dir": str(path), "timeout_seconds": TIMEOUT_SECONDS, "reserved_seconds": RESERVED_SECONDS,
           "accelerator": kaggle_worker.DEFAULT_ACCELERATOR, "batch_sha256": digest}
    for filename, payload in (("batch.json", batch), ("job.json", job)):
        target = path / filename
        if target.exists():
            if _read(target) != payload:
                raise ValueError("Persisted workload audit differs from its frozen input")
        else:
            arena_execution._atomic_write_json(target, payload)
    if not (path / "package/kernel.py").exists() or not (path / "package/kernel-metadata.json").exists():
        kaggle_worker.package_batch(batch, path / "package", kernel_id)
    arena_execution._check_and_reserve_gpu(store, run_id, [(BATCH_ID, RESERVED_SECONDS)])
    return parent, job


def audit_evidence(run_dir: Path) -> dict | None:
    """Return independently verified evidence without rewriting the original run."""
    path = run_dir / "audit" / BATCH_ID
    if not (path / "batch.json").exists():
        return None
    expected = audit_batch(run_dir)
    batch = _read(path / "batch.json")
    if expected != batch:
        raise ValueError("Workload audit batch differs from its original sources and test contract")
    result_path = path / "output/result.json"
    evidence = {"batch_id": BATCH_ID, "elements": AUDIT_ELEMENTS, "status": "pending",
                "candidates": {c["case_id"].removeprefix("audit-"): None for c in batch["cases"]
                               if c["case_id"] != "audit-reference-115"}}
    if not result_path.is_file():
        return evidence
    result = kaggle_worker.verify_batch_result(batch, _read(result_path))
    ref = next(r for r in result["results"] if r["case_id"] == "audit-reference-115")
    evidence.update(status="complete" if ref["status"] == "correct" else "reference_failed",
                    reference_status=ref["status"], elapsed_seconds=result["elapsed_seconds"],
                    candidates={r["case_id"].removeprefix("audit-"): {
                        "status": r["status"], "test_exit_code": r["test_exit_code"],
                        "source_sha256": r["source_sha256"], "test_log": r["test_log"],
                    } for r in result["results"] if r["case_id"] != "audit-reference-115"})
    return evidence
