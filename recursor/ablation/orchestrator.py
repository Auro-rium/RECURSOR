"""Resumable orchestrator for the Day 5 sealed 8-task 3-way ablation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from recursor import benchmarks
from recursor.ablation.analysis import (
    audit_heldout_leakage,
    compute_ablation_metrics,
    export_sanitized_replay,
)
from recursor.ablation.execution import (
    DEFAULT_BATCH_TIMEOUT_SECONDS,
    DEFAULT_GPU_PARALLEL,
    DEFAULT_TASKS_PER_BATCH,
    build_interleaved_batches,
    execute_ablation_batches,
    resolve_kaggle_owner,
)
from recursor.ablation.generation import RUN_ID, generate_ablation_candidates
from recursor.ablation.prompts import ARMS, STRATEGIES, verify_frozen_gen5
from recursor.ablation.reporting import render_day5_report
from recursor.inference import BackboardClient
from recursor.storage import Store


def _load_env_if_present(root: Path) -> None:
    env_file = root / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k and k not in os.environ:
            os.environ[k] = v


def _day5_billing_usd(attempts: list[dict[str, Any]]) -> float | None:
    vals = []
    for a in attempts:
        u = a.get("usage")
        if isinstance(u, dict) and isinstance(u.get("cost_usd"), (int, float)):
            vals.append(float(u["cost_usd"]))
    return round(sum(vals), 6) if vals else None


def run_ablation(
    *,
    phase: str = "all",
    root: Path = benchmarks.ROOT,
    out_dir: Path | None = None,
    db_path: Path | None = None,
    parallel: int = 3,
    gpu_parallel: int = DEFAULT_GPU_PARALLEL,
    tasks_per_batch: int = DEFAULT_TASKS_PER_BATCH,
    poll_seconds: float = 15.0,
    timeout_seconds: int = DEFAULT_BATCH_TIMEOUT_SECONDS,
    seed: int = 20261221,
    client: BackboardClient | None = None,
    submit_fn=None,
    resume_fn=None,
) -> dict[str, Any]:
    """Run Day 5 sealed 3-way ablation phases: generate -> gpu -> report."""
    if phase not in {"all", "generate", "gpu", "report"}:
        raise ValueError(f"Invalid phase {phase!r}; expected all, generate, gpu, or report")

    _load_env_if_present(root)
    frozen = verify_frozen_gen5(root)
    target_out = out_dir or (root / "runs" / "day5")
    target_out.mkdir(parents=True, exist_ok=True)
    resolved_db = db_path or (root / "runs" / "recursor.sqlite")

    attempts_path = target_out / "attempts.json"
    attempts: list[dict[str, Any]] = []

    if phase in {"all", "generate"}:
        if client is None:
            api_key = os.environ.get("BACKBOARD_API_KEY", "").strip()
            if not api_key:
                raise ValueError("BACKBOARD_API_KEY is required for ablation generation")
            from recursor.observability.ledger import UsageLedger
            ledger = UsageLedger(resolved_db)
            client = BackboardClient(
                api_key=api_key,
                provider="anthropic",
                model="claude-haiku-5-5",
                telemetry=ledger,
            )
        attempts = generate_ablation_candidates(
            client,
            root=root,
            out_dir=target_out,
            parallel=parallel,
            arms=ARMS,
            strategies=STRATEGIES,
            frozen_manifest=frozen,
        )
    elif attempts_path.is_file():
        attempts = json.loads(attempts_path.read_text(encoding="utf-8"))

    result_payload: dict[str, Any] = {
        "ok": True,
        "run_id": RUN_ID,
        "phase": phase,
        "frozen_snapshot_sha256": frozen["snapshot_sha256"],
        "attempts_total": len(attempts),
        "attempts_generated": sum(1 for a in attempts if a.get("status") == "generated"),
    }

    batch_results: list[dict[str, Any]] = []
    unblind_map: dict[str, dict[str, Any]] = {}

    if phase in {"all", "gpu"}:
        if not attempts:
            raise ValueError("No attempts found; run --phase generate first")
        batches, unblind_map = build_interleaved_batches(
            attempts,
            root=root,
            tasks_per_batch=tasks_per_batch,
            seed=seed,
        )
        owner = resolve_kaggle_owner(root)
        store = Store(resolved_db) if resolved_db.exists() else None
        exec_kwargs: dict[str, Any] = {
            "unblind_map": unblind_map,
            "out_dir": target_out,
            "owner": owner,
            "store": store,
            "timeout_seconds": timeout_seconds,
            "poll_seconds": poll_seconds,
            "max_parallel": gpu_parallel,
        }
        if submit_fn is not None:
            exec_kwargs["submit_fn"] = submit_fn
        if resume_fn is not None:
            exec_kwargs["resume_fn"] = resume_fn
        batch_results = execute_ablation_batches(batches, **exec_kwargs)
        result_payload["gpu_batches"] = len(batch_results)
    elif (target_out / "blind_map.json").is_file():
        unblind_map = json.loads((target_out / "blind_map.json").read_text(encoding="utf-8"))
        batches_dir = target_out / "batches"
        if batches_dir.is_dir():
            for rp in sorted(batches_dir.glob("*/output/result.json")):
                batch_results.append(json.loads(rp.read_text(encoding="utf-8")))

    if phase in {"all", "report"} and batch_results:
        metrics = compute_ablation_metrics(batch_results, unblind_map, attempts=attempts, root=root)
        leakage = audit_heldout_leakage(root=root)
        summary_path = target_out / "summary.json"
        summary_path.write_text(
            json.dumps({"metrics": metrics, "leakage": leakage, "frozen": frozen}, indent=2) + "\n",
            encoding="utf-8",
        )
        replay_path = export_sanitized_replay(metrics, target_out / "replay.json")
        report_path = render_day5_report(
            metrics,
            leakage,
            frozen_manifest=frozen,
            billing_usd=_day5_billing_usd(attempts),
            out_path=root / "artifacts" / "day5-report.html",
        )
        result_payload.update(
            {
                "summary_path": str(summary_path),
                "replay_path": str(replay_path),
                "report_path": str(report_path),
                "leakage_ok": leakage["ok"],
                "scoreboard": metrics["scoreboard"],
                "arms": {k: {fk: v[fk] for fk in ("solved", "total_tasks", "geomean_vs_ref", "regressions_vs_arm_a")} for k, v in metrics["arms"].items()},
                "paired": {k: {"jointly_solved": v["jointly_solved"], "geomean_speedup": v["geomean_speedup"]} for k, v in metrics["paired"].items()},
            }
        )

    return result_payload
