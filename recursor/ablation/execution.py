"""Blinded, deterministically interleaved Kaggle T4 batch execution for Day 5."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

from recursor import benchmarks
from recursor.ablation.prompts import ARMS, STRATEGIES
from recursor.kaggle_worker import (
    DEFAULT_ACCELERATOR,
    make_batch_kernel_id,
    resume_and_wait,
    submit_and_wait,
)
from recursor.storage import Store

DEFAULT_TASKS_PER_BATCH = 2
DEFAULT_BATCH_TIMEOUT_SECONDS = 1200
DEFAULT_GPU_PARALLEL = 2


def _blind_case_id(task_id: str, arm: str, strategy: str, salt: str) -> str:
    """Deterministic anonymized execution ID so worker order/logs carry no arm labels."""
    digest = hashlib.sha256(f"{salt}:{task_id}:{arm}:{strategy}".encode("utf-8")).hexdigest()[:10]
    num = task_id.split("/", 1)[1] if "/" in task_id else task_id
    return f"b-{num}-{digest}"


def build_interleaved_batches(
    attempts: list[dict[str, Any]],
    *,
    root: Path = benchmarks.ROOT,
    tasks_per_batch: int = DEFAULT_TASKS_PER_BATCH,
    seed: int = 20261221,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Pack matched, blinded, interleaved GPU batches (all 3 arms + fresh ref in the same batch)."""
    if tasks_per_batch < 1:
        raise ValueError("tasks_per_batch must be >= 1")

    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in attempts:
        if row.get("status") != "generated" or not row.get("source"):
            continue
        by_task.setdefault(row["task_id"], []).append(row)

    task_ids = sorted(by_task.keys())
    all_problems = benchmarks.load_tasks(root)
    rng = random.Random(seed)
    salt = f"recursor-day5-{seed}"

    batches: list[dict[str, Any]] = []
    unblind_map: dict[str, dict[str, Any]] = {}

    for idx in range(0, len(task_ids), tasks_per_batch):
        chunk = task_ids[idx : idx + tasks_per_batch]
        batch_num = (idx // tasks_per_batch) + 1
        batch_id = f"day5-ablation-b{batch_num:02d}"
        cases: list[dict[str, Any]] = []

        for tid in chunk:
            ref_source = all_problems[tid]["baseline_solution"]["files"][0]["content"]
            ref_case_id = f"reference-{tid.split('/', 1)[1]}"
            cases.append(benchmarks.candidate_case(tid, ref_case_id, ref_source, root=root))

            task_rows = list(by_task[tid])
            rng.shuffle(task_rows)
            for row in task_rows:
                blind_id = _blind_case_id(tid, row["arm"], row["strategy"], salt)
                unblind_map[blind_id] = {
                    "case_id": row["case_id"],
                    "task_id": tid,
                    "arm": row["arm"],
                    "strategy": row["strategy"],
                    "prompt_sha256": row.get("prompt_sha256"),
                    "skill_ids": row.get("skill_ids", []),
                    "batch_id": batch_id,
                }
                cases.append(benchmarks.candidate_case(tid, blind_id, row["source"], root=root))

        # Shuffle execution order inside the batch so reference and arms are interleaved.
        rng.shuffle(cases)
        batches.append(
            {
                "batch_id": batch_id,
                "task_ids": chunk,
                "cases": cases,
            }
        )

    return batches, unblind_map


def execute_ablation_batches(
    batches: list[dict[str, Any]],
    *,
    unblind_map: dict[str, dict[str, Any]],
    out_dir: Path,
    owner: str,
    store: Store | None = None,
    timeout_seconds: int = DEFAULT_BATCH_TIMEOUT_SECONDS,
    poll_seconds: float = 15.0,
    accelerator: str = DEFAULT_ACCELERATOR,
    max_parallel: int = DEFAULT_GPU_PARALLEL,
    submit_fn=submit_and_wait,
    resume_fn=resume_and_wait,
) -> list[dict[str, Any]]:
    """Submit (or resume) blinded batches in parallel (up to Kaggle slot cap), persist raw outputs."""
    if max_parallel < 1 or max_parallel > 4:
        raise ValueError(f"max_parallel must be between 1 and 4, got {max_parallel}")

    batches_dir = out_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind_map.json").write_text(
        json.dumps(unblind_map, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    def _run_batch(batch: dict[str, Any]) -> dict[str, Any]:
        batch_id = batch["batch_id"]
        bdir = batches_dir / batch_id
        bdir.mkdir(parents=True, exist_ok=True)

        batch_path = bdir / "batch.json"
        job_path = bdir / "job.json"
        result_path = bdir / "output" / "result.json"

        if result_path.is_file():
            return json.loads(result_path.read_text(encoding="utf-8"))

        if not batch_path.is_file():
            batch_path.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")

        if job_path.is_file():
            job = json.loads(job_path.read_text(encoding="utf-8"))
            kernel_id = job["kernel_id"]
            res = resume_fn(
                batch,
                bdir,
                kernel_id,
                timeout_seconds=timeout_seconds,
                poll_seconds=poll_seconds,
            )
        else:
            kernel_id = make_batch_kernel_id(owner, batch_id)
            job = {
                "batch_id": batch_id,
                "kernel_id": kernel_id,
                "task_ids": batch.get("task_ids", []),
                "case_count": len(batch.get("cases", [])),
                "accelerator": accelerator,
            }
            job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
            if store is not None:
                try:
                    store.record_event(
                        "day5-ablation",
                        "batch_submitted",
                        {"batch_id": batch_id, "kernel_id": kernel_id, "cases": len(batch["cases"])},
                    )
                except Exception:
                    pass
            res = submit_fn(
                batch,
                bdir,
                kernel_id,
                timeout_seconds=timeout_seconds,
                accelerator=accelerator,
                poll_seconds=poll_seconds,
            )

        result_path.parent.mkdir(parents=True, exist_ok=True)
        if not result_path.is_file():
            result_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    results_by_id: dict[str, dict[str, Any]] = {}
    workers = min(max_parallel, max(1, len(batches)))
    if workers == 1:
        for batch in batches:
            res = _run_batch(batch)
            results_by_id[batch["batch_id"]] = res
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_batch, b): b["batch_id"] for b in batches}
            for fut in as_completed(futures):
                bid = futures[fut]
                results_by_id[bid] = fut.result()

    return [results_by_id[b["batch_id"]] for b in batches]


def resolve_kaggle_owner(root: Path = benchmarks.ROOT) -> str:
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    kjson = root / "kaggle.json"
    if kjson.is_file():
        data = json.loads(kjson.read_text(encoding="utf-8"))
        user = str(data.get("username", "")).strip()
        if user:
            return user
    kid = os.environ.get("KAGGLE_KERNEL_ID", "").strip()
    if "/" in kid:
        return kid.split("/", 1)[0].strip()
    raise ValueError("Cannot resolve Kaggle owner username from env or kaggle.json")
