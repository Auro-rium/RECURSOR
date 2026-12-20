"""Coordinate the frozen generation-zero development baseline."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
import time

from recursor import benchmarks
from recursor.storage import Store

RUN_ID = "day2-baseline"
PROVIDER = "anthropic"
MODEL = "claude-haiku-5-5"
STRATEGIES = ("direct", "memory", "parallel")
TERMINAL_FAILURES = {"error", "failed", "cancelled", "canceled", "cancelacknowledged", "cancel_acknowledged"}


def _verify_day1(root: Path, db_path: Path | None = None) -> None:
    from artifacts.build_report import resolve_active_results, _is_verified_timed, _extract_probe_proof

    # A fresh installation records compatibility runs via the public CLI. The
    # original research run used a separate, preserved qualification archive.
    if not (root / "runs/probe/output/probe.json").is_file():
        if db_path is None or not db_path.is_file():
            raise ValueError("Run the GPU probe, smoke check and reference validation before the baseline")
        _verify_recorded_compatibility(root, db_path)
        return

    def load(path: str) -> dict:
        return json.loads((root / path).read_text(encoding="utf-8"))

    entries = resolve_active_results(root)["entries"]
    if len(entries) != 20 or not all(_is_verified_timed(e["result"]) for e in entries):
        raise ValueError("Day 1 compatibility gate requires 20 verified reference timings")
    probe = _extract_probe_proof(load("runs/probe/output/probe.json"))
    if not probe["passed"]:
        raise ValueError("Day 1 GPU probe did not pass")
    smoke = {r["case_id"]: r for r in load("runs/haiku-smoke/output/result.json")["results"]}
    if (smoke["broken"]["status"] != "compile_error" or smoke["incorrect"]["status"] != "incorrect"
            or not _is_verified_timed(smoke["generated"])):
        raise ValueError("Day 1 Haiku correctness controls did not pass")


def _verify_recorded_compatibility(root: Path, db_path: Path) -> None:
    from artifacts.build_report import _is_verified_timed
    from recursor.kaggle_worker import verify_batch_result

    expected = {case["case_id"]: case for case in benchmarks.reference_cases(root)}
    with Store(db_path) as store:
        configs = {row["run_id"]: row["config"] for row in store.runs()}
        records = store.batches()
    probe_ok = smoke_ok = refs_ok = False
    for record in records:
        config = configs[record["run_id"]]
        batch, result = record["batch"], record["result"]
        if config.get("kind") not in {"probe", "smoke", "validate"}:
            continue
        env = result.get("environment", {})
        if (env.get("gpu_name") != "Tesla T4" or str(env.get("compute_capability")) != "7.5"
                or not str(env.get("nvcc_version", "")).startswith("13.0")):
            continue
        verify_batch_result(batch, result)
        if config["kind"] == "probe" and not batch["cases"]:
            probe_ok = True
        by_id = {r["case_id"]: r for r in result["results"]}
        if config["kind"] == "validate":
            ref_cases = {c["case_id"]: c for c in batch["cases"] if c["case_id"] in expected}
            if ref_cases == expected and all(_is_verified_timed(by_id.get(cid)) for cid in expected):
                refs_ok = True
        if (config.get("provider"), config.get("model")) == (PROVIDER, MODEL):
            if (by_id.get("broken", {}).get("status") == "compile_error"
                    and by_id.get("incorrect", {}).get("status") == "incorrect"
                    and _is_verified_timed(by_id.get("generated"))):
                smoke_ok = True
    if not (probe_ok and refs_ok and smoke_ok):
        raise ValueError("Compatibility requires recorded T4/CUDA 13.0 probe, 20 verified references and pinned Haiku smoke controls")


def run_baseline(args) -> int:
    """Run or resume a single experiment, preserving durable generation and GPU checkpoints."""
    from recursor.cli import (
        EXIT_OK, EXIT_CHECK_FAILED, CLIError, _canonical_sha256, _emit_json,
        _require_backboard_config, _resolve_kaggle_owner_from_env,
    )

    root = Path(args.root).resolve() if getattr(args, "root", None) else benchmarks.ROOT
    if not 0 < args.poll_seconds <= 60:
        raise ValueError("--poll-seconds must be greater than zero and at most 60")
    from recursor.cli import _resolve_paths
    _, db_path, _, _ = _resolve_paths(args)
    run_dir = (Path(args.runs_dir).resolve() if getattr(args, "runs_dir", None) else db_path.parent) / "day2"
    run_dir.mkdir(parents=True, exist_ok=True)
    output = root / "artifacts/day2-report.html"

    with (run_dir / ".baseline.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CLIError("Day 2 baseline is already running") from None

        if args.phase == "report":
            from recursor.arena.reporting import report
            _emit_json(report(root, run_dir, output))
            return EXIT_OK

        manifest = benchmarks.prepare(root)
        dev = [t for t in manifest["tasks"] if t["split"] == "development"]
        if len(dev) != 12:
            raise ValueError("Baseline requires the frozen 12 development tasks")
        _verify_day1(root, db_path)
        config = {
            "kind": "development-baseline", "generation": 0, "provider": PROVIDER,
            "model": MODEL, "strategies": list(STRATEGIES), "manifest_sha256": _canonical_sha256(manifest),
            "development_ids": [t["task_id"] for t in dev], "skills": [],
            "feedback": False, "candidate_limit": 36, "day2_gpu_limit_seconds": 10800,
        }

        with Store(db_path) as store:
            store.create_run(RUN_ID, config)
            attempts_path = run_dir / "attempts.json"
            frozen = attempts_path.is_file()
            if args.phase == "generate" and frozen:
                attempts = json.loads(attempts_path.read_text(encoding="utf-8"))
                _emit_json({"phase": "generation", "attempts": len(attempts),
                            "generated": sum(a["status"] == "generated" for a in attempts), "reused": True})
                return EXIT_OK if len(attempts) == 36 else EXIT_CHECK_FAILED
            if args.phase in ("all", "generate") and not frozen:
                from recursor.arena.generation import generate_baseline
                from recursor.inference import BackboardClient
                from recursor.observability.ledger import UsageLedger

                key, provider, model, timeout = _require_backboard_config()
                if (provider, model) != (PROVIDER, MODEL):
                    raise CLIError("Baseline requires the pinned Anthropic Claude Haiku 5.5 model")
                client = BackboardClient(key, provider, model, timeout, telemetry=UsageLedger(db_path))
                attempts = generate_baseline(root, run_dir, client, store, run_id=RUN_ID, max_workers=args.parallel)
                generated = sum(a["status"] == "generated" for a in attempts)
                _emit_json({"phase": "generation", "attempts": len(attempts), "generated": generated})
                if args.phase == "generate":
                    return EXIT_OK if len(attempts) == 36 else EXIT_CHECK_FAILED
            else:
                attempts = json.loads(attempts_path.read_text(encoding="utf-8"))

            from recursor.arena.execution import prepare_batches, poll_once
            from recursor.arena.reporting import report

            owner, valid = _resolve_kaggle_owner_from_env()
            if not owner or not valid:
                raise CLIError("Valid Kaggle owner configuration is required")
            jobs = prepare_batches(root, run_dir, attempts, owner, store, run_id=RUN_ID)
            previous = None
            while True:
                states = poll_once(run_dir, jobs, store)
                snapshot = {key: {"status": state.get("status"), "recorded": state.get("recorded", False)}
                            for key, state in states.items()}
                if snapshot != previous:
                    _emit_json({"phase": "gpu", "jobs": snapshot})
                    previous = snapshot
                summary = report(root, run_dir, output)
                if all(state.get("recorded") for state in states.values()) and len(states) == len(jobs):
                    from artifacts.build_report import _is_verified_timed
                    from recursor.arena.audit import prepare_audit, audit_evidence

                    refs = []
                    for job in jobs:
                        result = json.loads((run_dir / job["batch_id"] / "output/result.json").read_text())
                        refs.extend(r for r in result["results"] if r["case_id"].startswith("reference-"))
                    if len(refs) != 12 or not all(_is_verified_timed(r) for r in refs):
                        _emit_json({"phase": "reference_review_required", "summary": summary})
                        return EXIT_CHECK_FAILED
                    audit_dir, audit_job = prepare_audit(run_dir, owner, store, RUN_ID)
                    while True:
                        audit_states = poll_once(audit_dir, [audit_job], store)
                        audit_state = audit_states[audit_job["batch_id"]]
                        summary = report(root, run_dir, output)
                        _emit_json({"phase": "workload_audit", "status": audit_state["status"],
                                    "recorded": audit_state["recorded"]})
                        if audit_state["recorded"]:
                            break
                        if audit_state["status"] in TERMINAL_FAILURES:
                            return EXIT_CHECK_FAILED
                        if args.once:
                            return EXIT_OK
                        time.sleep(args.poll_seconds)
                    evidence = audit_evidence(run_dir)
                    passed = evidence is not None and evidence["status"] == "complete" and summary.get("complete") is True
                    _emit_json({"phase": "complete" if passed else "reference_review_required",
                                "report": str(output), "summary": summary})
                    return EXIT_OK if passed else EXIT_CHECK_FAILED
                if any(state.get("status") in TERMINAL_FAILURES for state in states.values()):
                    _emit_json({"phase": "incomplete", "report": str(output), "summary": summary})
                    return EXIT_CHECK_FAILED
                if args.once:
                    return EXIT_OK
                time.sleep(args.poll_seconds)
