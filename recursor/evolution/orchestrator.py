"""RECURSOR Day 3 resumable evolution orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence
import uuid

from recursor import benchmarks
from recursor.evolution.prompts import (
    STRATEGIES,
    compose_generation_prompt,
    sha256_text,
)
from recursor.evolution.reflection import reflect_on_generation
from recursor.evolution.retrieval import extract_dev_feedback, retrieve_skills
from recursor.evolution.runner import (
    AUDIT_TASK_ID,
    DAY3_GPU_LIMIT_SECONDS,
    GLOBAL_GPU_LIMIT_SECONDS,
    TERMINAL_FAILURE_STATUSES,
    audit_result_map,
    build_audit_batch_from_result,
    poll_evolution_batch,
    prepare_evolution_batches,
)
from recursor.evolution.skills import Skill, SkillRegistry, make_skill_id
from recursor.evolution.snapshots import (
    GenerationSnapshot,
    build_snapshot,
    verify_snapshot,
    write_snapshot,
)
from recursor.evolution.validation import (
    DEFAULT_TRANSFER_TASK_COUNT,
    evaluate_multi_task_outcomes,
    evaluate_transfer,
    measure_noise_pct,
    rank_and_cap_proposals,
    select_transfer_target,
    select_transfer_targets,
)
from recursor.observability.ledger import UsageLedger, inference_context
from recursor.storage import BudgetExceededError, Store

DEFAULT_DAY3_RUN_ID = "day3-evolution"
DEFAULT_GENERATIONS: tuple[int, ...] = (1, 2)
MAX_WORKERS_LIMIT = 3
PINNED_PROVIDER = "anthropic"
PINNED_MODEL = "claude-haiku-5-5"
PHASES: tuple[str, ...] = ("all", "generate", "gpu", "reflect", "validate", "report")

EXIT_OK = 0
EXIT_CHECK_FAILED = 2
EXIT_BUDGET_EXCEEDED = 3

MAX_INSTRUCTION_OVERRIDE_CHARS = 1200
_ALLOWED_ATTEMPT_STATUSES = frozenset({"generated", "inference_error"})
_INFERENCE_PHASES: frozenset[str] = frozenset({"all", "generate", "reflect", "validate"})
_AUDIT_PASS_STATUSES: frozenset[str] = frozenset({"correct", "pass", "passed", "ok", "verified"})
_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|authorization|x-api-key)\s*[:=]\s*[^\s,;\"']+"
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _redact_secrets(text: str, client: Any = None) -> str:
    redacted = _SECRET_RE.sub(r"\1=[REDACTED]", text)
    candidates = [
        getattr(client, "_api_key", None) if client is not None else None,
        os.environ.get("BACKBOARD_API_KEY"),
        os.environ.get("KAGGLE_KEY"),
    ]
    for secret in candidates:
        if isinstance(secret, str) and secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _task_slug(task_id: str) -> str:
    suffix = task_id.split("/", 1)[1] if "/" in task_id else task_id
    clean = re.sub(r"[^a-z0-9]+", "-", suffix.lower()).strip("-")
    if not clean:
        raise ValueError(f"Cannot derive slug from task_id {task_id!r}")
    return clean


def _make_gen_case_id(generation: int, task_id: str, strategy: str, *, prefix: str = "gen") -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported strategy {strategy!r}; expected one of {STRATEGIES}")
    return f"{prefix}{generation}-{_task_slug(task_id)}-{strategy}"


def _make_ref_case_id(task_id: str) -> str:
    return f"reference-{_task_slug(task_id)}"


def _is_finite_positive(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _is_finite_non_negative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _parse_generations(raw: Any) -> tuple[int, ...]:
    if raw is None:
        return DEFAULT_GENERATIONS
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            return DEFAULT_GENERATIONS
        gens = [int(p) for p in parts]
    elif isinstance(raw, (list, tuple)):
        gens = [int(g) for g in raw]
    else:
        gens = [int(raw)]
    if not gens:
        raise ValueError("generations must be non-empty")
    for g in gens:
        if g < 1:
            raise ValueError(f"Evolution generation must be >= 1, got {g!r}")
    # Preserve order while deduplicating.
    seen: set[int] = set()
    ordered: list[int] = []
    for g in gens:
        if g not in seen:
            seen.add(g)
            ordered.append(g)
    return tuple(ordered)


def _validate_client(client: Any) -> tuple[str, str]:
    provider = getattr(client, "provider", None)
    model = getattr(client, "model", None)
    generate_fn = getattr(client, "generate", None)
    if not callable(generate_fn):
        raise ValueError("client must provide a callable generate(prompt) method")
    if provider != PINNED_PROVIDER or model != PINNED_MODEL:
        raise ValueError(
            f"Evolution generation requires pinned {PINNED_PROVIDER}/{PINNED_MODEL}, "
            f"got {provider!r}/{model!r}"
        )
    return provider, model


def _validate_existing_attempt(
    path: Path,
    *,
    case_id: str,
    task_id: str,
    strategy: str,
    prompt_sha256: str,
    provider: str,
    model: str,
) -> dict[str, Any] | None:
    """Validate a persisted attempt checkpoint; return it if reusable, None to retry."""
    try:
        data = _load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid existing attempt checkpoint {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Existing attempt checkpoint {path} must be a JSON object")
    if "prompt" in data:
        raise ValueError(f"Attempt checkpoint {path} must not store raw prompt text")

    if data.get("case_id") != case_id or data.get("task_id") != task_id or data.get("strategy") != strategy:
        return None
    if data.get("provider") != provider or data.get("model") != model:
        return None
    if data.get("prompt_sha256") != prompt_sha256:
        return None

    status = data.get("status")
    if status not in _ALLOWED_ATTEMPT_STATUSES:
        return None
    if status == "generated":
        source = data.get("source")
        if not isinstance(source, str) or not source.strip():
            return None
        return dict(data)
    # inference_error -> retry
    return None


def _run_inference_call(
    client: Any,
    prompt: str,
    context: dict[str, Any],
) -> tuple[dict[str, Any] | None, float, str | None, str | None]:
    started = time.monotonic()
    try:
        with inference_context(**context):
            result = client.generate(prompt)
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - started)
        detail = _redact_secrets(str(exc), client).strip()
        msg = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        return None, elapsed, type(exc).__name__, msg[:800]
    elapsed = max(0.0, time.monotonic() - started)
    return result, elapsed, None, None


def _build_attempt_record(
    *,
    case_id: str,
    task_id: str,
    strategy: str,
    generation: int,
    prompt_sha256: str,
    skill_ids: list[str],
    skill_hashes: dict[str, str],
    feedback_count: int,
    provider: str,
    model: str,
    result: dict[str, Any] | None,
    measured_elapsed: float,
    error_type: str | None,
    call_error: str | None,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": case_id,
        "task_id": task_id,
        "strategy": strategy,
        "generation": generation,
        "prompt_sha256": prompt_sha256,
        "skill_ids": list(skill_ids),
        "skill_hashes": dict(sorted(skill_hashes.items())),
        "feedback_count": int(feedback_count),
        "provider": provider,
        "model": model,
        "message_id": None,
        "thread_id": None,
        "usage": {},
        "elapsed_seconds": float(measured_elapsed),
    }

    if call_error is not None:
        base.update(
            {
                "status": "inference_error",
                "source": None,
                "source_sha256": None,
                "error_type": error_type or "InferenceError",
                "error": call_error,
            }
        )
        return base

    if not isinstance(result, dict):
        base.update(
            {
                "status": "inference_error",
                "source": None,
                "source_sha256": None,
                "error_type": "InvalidResponse",
                "error": f"Invalid inference result type: {type(result).__name__}",
            }
        )
        return base

    resp_elapsed = result.get("elapsed_seconds")
    elapsed_seconds = float(resp_elapsed) if _is_finite_non_negative(resp_elapsed) else float(measured_elapsed)
    raw_usage = result.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}

    resp_provider = _optional_nonempty_str(result.get("provider")) or provider
    resp_model = _optional_nonempty_str(result.get("model")) or model
    message_id = _optional_nonempty_str(result.get("message_id"))
    thread_id = _optional_nonempty_str(result.get("thread_id"))

    if resp_provider != provider or resp_model != model:
        base.update(
            {
                "status": "inference_error",
                "source": None,
                "source_sha256": None,
                "message_id": message_id,
                "thread_id": thread_id,
                "usage": usage,
                "elapsed_seconds": elapsed_seconds,
                "error_type": "ModelMismatch",
                "error": f"Expected {provider}/{model}, got {resp_provider}/{resp_model}",
            }
        )
        return base

    source = result.get("source")
    if not isinstance(source, str) or not source.strip():
        base.update(
            {
                "status": "inference_error",
                "source": None,
                "source_sha256": None,
                "message_id": message_id,
                "thread_id": thread_id,
                "usage": usage,
                "elapsed_seconds": elapsed_seconds,
                "error_type": "EmptySource",
                "error": "Inference response missing non-empty source",
            }
        )
        return base

    base.update(
        {
            "status": "generated",
            "source": source,
            "source_sha256": sha256_text(source),
            "message_id": message_id,
            "thread_id": thread_id,
            "usage": usage,
            "elapsed_seconds": elapsed_seconds,
            "error_type": None,
            "error": None,
        }
    )
    return base


def _prior_results_for_task(prior_results: Any, task_id: str) -> list[dict[str, Any]]:
    if prior_results is None:
        return []
    if isinstance(prior_results, dict):
        if task_id in prior_results and isinstance(prior_results[task_id], list):
            return [r for r in prior_results[task_id] if isinstance(r, dict)]
        return []
    if isinstance(prior_results, (list, tuple)):
        return [
            r
            for r in prior_results
            if isinstance(r, dict) and r.get("task_id") == task_id
        ]
    return []


def _skill_meta_from_retrieved(retrieved: Sequence[Any]) -> tuple[list[str], dict[str, str]]:
    ids: list[str] = []
    hashes: dict[str, str] = {}
    for item in retrieved:
        skill = getattr(item, "skill", item)
        sid = getattr(skill, "skill_id", None)
        sha = getattr(skill, "content_sha256", None)
        if isinstance(sid, str) and sid:
            ids.append(sid)
            if isinstance(sha, str) and sha:
                hashes[sid] = sha
    return ids, hashes


def generate_generation_candidates(
    root: Path,
    run_dir: Path,
    gen_dir: Path,
    generation: int,
    dev_tasks: Sequence[dict[str, Any]],
    client: Any,
    registry: SkillRegistry,
    store: Store,
    *,
    run_id: str,
    prior_results: Any = None,
    audit_results: dict[str, Any] | None = None,
    max_workers: int = 3,
    explicit_skills: Sequence[Skill] | None = None,
    instruction_overrides: dict[str, str] | None = None,
    incumbents: dict[str, dict[str, Any]] | None = None,
    incumbent_sources: dict[str, str] | None = None,
    case_prefix: str = "gen",
    stage: str = "evolution_generation",
    emit_event: bool = True,
) -> list[dict[str, Any]]:
    """Generate len(dev_tasks) * 3 candidates with deterministic skill retrieval and checkpoints."""
    root_path = Path(root)
    gen_path = Path(gen_dir)
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError(f"max_workers must be an integer >= 1, got {max_workers!r}")
    workers = min(max_workers, MAX_WORKERS_LIMIT)

    provider, model = _validate_client(client)

    attempts_dir = gen_path / "generation"
    attempts_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    for task in dev_tasks:
        task_id = str(task["task_id"])
        task_prior = _prior_results_for_task(prior_results, task_id)
        feedback_items = extract_dev_feedback(
            task_id,
            task_prior,
            audit_results=audit_results,
            max_items=3,
        )
        for strategy in STRATEGIES:
            if explicit_skills is not None:
                retrieved = list(explicit_skills)[:3]
            else:
                retrieved = retrieve_skills(
                    task,
                    registry,
                    limit=3,
                    strategy=strategy,
                    require_validated=True,
                )
            skill_ids, skill_hashes = _skill_meta_from_retrieved(retrieved)
            override = (
                instruction_overrides.get(strategy)
                if isinstance(instruction_overrides, dict)
                else None
            )
            inc_summary = (
                incumbents.get(task_id)
                if isinstance(incumbents, dict)
                else None
            )
            parent_source: str | None = None
            if (
                explicit_skills is None
                and strategy == "parallel"
                and isinstance(inc_summary, dict)
                and isinstance(incumbent_sources, dict)
            ):
                med_ms = inc_summary.get("median_ms")
                bv_ms = inc_summary.get("best_verified_ms")
                use_bv = (
                    _is_finite_positive(bv_ms)
                    and (not _is_finite_positive(med_ms) or float(bv_ms) < float(med_ms))
                    and inc_summary.get("best_verified_case_id") in incumbent_sources
                )
                pick_cid = (
                    inc_summary.get("best_verified_case_id")
                    if use_bv
                    else inc_summary.get("case_id")
                )
                if isinstance(pick_cid, str) and pick_cid in incumbent_sources:
                    parent_source = incumbent_sources[pick_cid]
            composed = compose_generation_prompt(
                task_id,
                strategy,
                root=root_path,
                retrieved_skills=retrieved,
                feedback_items=feedback_items,
                instruction_override=override,
                parent_source=parent_source,
                incumbent_summary=inc_summary,
            )
            prompt = str(composed["prompt"])
            prompt_sha = str(composed.get("prompt_sha256") or sha256_text(prompt))
            case_id = _make_gen_case_id(generation, task_id, strategy, prefix=case_prefix)
            specs.append(
                {
                    "case_id": case_id,
                    "task_id": task_id,
                    "strategy": strategy,
                    "prompt": prompt,
                    "prompt_sha256": prompt_sha,
                    "skill_ids": skill_ids,
                    "skill_hashes": skill_hashes,
                    "feedback_count": len(feedback_items),
                }
            )

    by_case_id: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    reused_count = 0

    for spec in specs:
        ckpt_path = attempts_dir / f"{spec['case_id']}.json"
        if ckpt_path.is_file():
            existing = _validate_existing_attempt(
                ckpt_path,
                case_id=spec["case_id"],
                task_id=spec["task_id"],
                strategy=spec["strategy"],
                prompt_sha256=spec["prompt_sha256"],
                provider=provider,
                model=model,
            )
            if existing is not None:
                by_case_id[spec["case_id"]] = existing
                reused_count += 1
                continue
        pending.append(spec)

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_spec = {
                executor.submit(
                    _run_inference_call,
                    client,
                    spec["prompt"],
                    {
                        "run_id": run_id,
                        "stage": stage,
                        "generation": generation,
                        "task_id": spec["task_id"],
                        "strategy": spec["strategy"],
                        "attempt_id": spec["case_id"],
                    },
                ): spec
                for spec in pending
            }
            for future in as_completed(future_to_spec):
                spec = future_to_spec[future]
                result, elapsed, err_type, call_error = future.result()
                record = _build_attempt_record(
                    case_id=spec["case_id"],
                    task_id=spec["task_id"],
                    strategy=spec["strategy"],
                    generation=generation,
                    prompt_sha256=spec["prompt_sha256"],
                    skill_ids=spec["skill_ids"],
                    skill_hashes=spec["skill_hashes"],
                    feedback_count=spec["feedback_count"],
                    provider=provider,
                    model=model,
                    result=result,
                    measured_elapsed=elapsed,
                    error_type=err_type,
                    call_error=call_error,
                )
                ckpt_path = attempts_dir / f"{spec['case_id']}.json"
                _atomic_write_json(ckpt_path, record)
                by_case_id[spec["case_id"]] = record

    ordered_attempts = [by_case_id[spec["case_id"]] for spec in specs]
    _atomic_write_json(gen_path / "attempts.json", ordered_attempts)

    if emit_event:
        generated = sum(1 for a in ordered_attempts if a.get("status") == "generated")
        errors = sum(1 for a in ordered_attempts if a.get("status") != "generated")
        store.event(
            run_id,
            "generation_completed",
            {
                "generation": generation,
                "stage": stage,
                "total": len(ordered_attempts),
                "generated": generated,
                "errors": errors,
                "reused": reused_count,
                "gen_dir": str(gen_path),
            },
        )

    return ordered_attempts


def _extract_timing_median(entry: dict[str, Any]) -> float | None:
    if _is_finite_positive(entry.get("median_ms")):
        return float(entry["median_ms"])
    timing = entry.get("timing")
    if isinstance(timing, dict) and _is_finite_positive(timing.get("median_ms")):
        return float(timing["median_ms"])
    return None


def _extract_timing_samples(entry: dict[str, Any]) -> list[float]:
    direct = entry.get("timing_samples_ms")
    if isinstance(direct, list):
        return [float(x) for x in direct if _is_finite_positive(x)]
    timing = entry.get("timing")
    if isinstance(timing, dict):
        samples = timing.get("samples_ms") or timing.get("samples") or []
        if isinstance(samples, list):
            return [float(x) for x in samples if _is_finite_positive(x)]
    return []


def _extract_audit_map(audit: Any) -> dict[str, str]:
    """Normalize workload_audit (nested {'candidates': {cid: {'status': ...}}} or flat {cid: status})."""
    if not isinstance(audit, dict):
        return {}
    raw_map: dict[str, Any]
    if isinstance(audit.get("candidates"), dict):
        raw_map = audit["candidates"]
    else:
        raw_map = audit
    out: dict[str, str] = {}
    for cid, info in raw_map.items():
        if isinstance(info, dict):
            status = info.get("status")
        else:
            status = info
        if isinstance(status, str) and status.strip():
            out[str(cid)] = status.strip().lower()
    return out


def _normalize_candidate_row(
    entry: dict[str, Any],
    *,
    audit_map: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    cid = str(entry.get("case_id", "") or "")
    tid = str(entry.get("task_id") or task_id or "")
    raw_status = entry.get("status") or entry.get("gpu_status") or entry.get("final_status") or entry.get("attempt_status")
    status = str(raw_status).strip().lower() if isinstance(raw_status, str) and raw_status.strip() else "unknown"
    src_sha = entry.get("source_sha256")
    timing = entry.get("timing") if isinstance(entry.get("timing"), dict) else None
    median_ms = _extract_timing_median(entry)
    samples = _extract_timing_samples(entry)
    noise_pct: float | None = None
    if _is_finite_non_negative(entry.get("noise_pct")):
        noise_pct = float(entry["noise_pct"])
    elif samples:
        noise_pct = measure_noise_pct(samples)

    disq, audit_stat = _is_audit_disqualified(cid, src_sha, audit_map)
    if audit_stat is None:
        raw_audit_stat = entry.get("audit_status")
        if isinstance(raw_audit_stat, str) and raw_audit_stat.strip():
            audit_stat = raw_audit_stat.strip().lower()
            disq = audit_stat not in _AUDIT_PASS_STATUSES

    row: dict[str, Any] = {
        "case_id": cid,
        "task_id": tid,
        "status": "audit_disqualified" if disq else status,
        "audit_status": audit_stat,
    }
    if entry.get("strategy"):
        row["strategy"] = entry["strategy"]
    if isinstance(src_sha, str) and src_sha.strip():
        row["source_sha256"] = src_sha.strip()
    if _is_finite_positive(median_ms):
        row["median_ms"] = float(median_ms)
    if samples:
        row["timing_samples_ms"] = list(samples)
    if noise_pct is not None:
        row["noise_pct"] = round(float(noise_pct), 3)
    if timing is not None:
        row["timing"] = timing
    ptxas = entry.get("ptxas") if isinstance(entry.get("ptxas"), dict) else None
    if ptxas is None and isinstance(entry.get("compile_log"), str):
        regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", entry["compile_log"], re.I)]
        smem = [int(m.group(1)) for m in re.finditer(r"(\d+)\s+bytes\s+smem", entry["compile_log"], re.I)]
        spills = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", entry["compile_log"], re.I)]
        if regs or smem or spills:
            ptxas = {
                "registers_per_thread": max(regs, default=0),
                "smem_bytes": max(smem, default=0),
                "spill_bytes": max((s[0] + s[1] for s in spills), default=0),
            }
    if ptxas is not None:
        row["ptxas"] = ptxas
    return row


def _failure_excerpt(entry: dict[str, Any], max_len: int = 240) -> str:
    for key in ("error", "failure_reason", "compile_log", "test_log", "benchmark_log"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = _redact_secrets(" ".join(val.split()))
            if len(cleaned) > max_len:
                return cleaned[: max_len - 3] + "..."
            return cleaned
    return ""


def _is_audit_disqualified(case_id: str, source_sha256: str | None, audit_map: dict[str, Any] | None) -> tuple[bool, str | None]:
    if not audit_map:
        return False, None
    status = audit_map.get(case_id)
    if status is None and source_sha256:
        status = audit_map.get(source_sha256)
    if status is None:
        return False, None
    if isinstance(status, dict):
        norm = str(status.get("status", "")).strip().lower()
    else:
        norm = str(status).strip().lower()
    if not norm:
        return False, None
    if norm in {"correct", "pass", "passed", "ok", "verified"}:
        return False, norm
    return True, norm


def _iter_result_groups(batch_results: Any) -> list[list[dict[str, Any]]]:
    """Normalize batch results into a list of same-batch result lists."""
    if not batch_results:
        return []
    if isinstance(batch_results, dict):
        if isinstance(batch_results.get("results"), list):
            return [[r for r in batch_results["results"] if isinstance(r, dict)]]
        return []
    if not isinstance(batch_results, (list, tuple)):
        return []
    if all(isinstance(x, dict) and "results" in x and isinstance(x["results"], list) for x in batch_results):
        return [[r for r in x["results"] if isinstance(r, dict)] for x in batch_results]
    # Flat list of case results: group by batch_id if present.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in batch_results:
        if not isinstance(item, dict):
            continue
        bid = str(item.get("batch_id") or "__single__")
        grouped.setdefault(bid, []).append(item)
    return list(grouped.values())


def summarize_generation_tasks(
    dev_tasks: Sequence[dict[str, Any]],
    batch_results: Any,
    *,
    audit_map: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Summarize per-task outcomes pairing each candidate with its same-batch fresh reference."""
    groups = _iter_result_groups(batch_results)

    per_task_candidates: dict[str, list[tuple[dict[str, Any], float | None]]] = {
        str(t["task_id"]): [] for t in dev_tasks
    }
    per_task_ref: dict[str, dict[str, Any]] = {}

    for group in groups:
        refs_in_batch: dict[str, dict[str, Any]] = {}
        for r in group:
            cid = str(r.get("case_id", ""))
            tid = str(r.get("task_id", ""))
            if cid.startswith("reference-") and tid:
                refs_in_batch[tid] = r
                ref_ms = _extract_timing_median(r)
                if tid not in per_task_ref or (_is_finite_positive(ref_ms)):
                    per_task_ref[tid] = r

        for r in group:
            cid = str(r.get("case_id", ""))
            tid = str(r.get("task_id", ""))
            if not tid or cid.startswith("reference-") or cid.startswith("audit-"):
                continue
            ref_entry = refs_in_batch.get(tid)
            ref_ms = _extract_timing_median(ref_entry) if ref_entry is not None else None
            per_task_candidates.setdefault(tid, []).append((r, ref_ms))

    summaries: list[dict[str, Any]] = []
    for task in dev_tasks:
        tid = str(task["task_id"])
        ref_entry = per_task_ref.get(tid)
        default_ref_ms = _extract_timing_median(ref_entry) if ref_entry is not None else None
        ref_samples = _extract_timing_samples(ref_entry) if ref_entry is not None else []
        ref_noise_pct = measure_noise_pct(ref_samples) if ref_samples else None

        entries = per_task_candidates.get(tid, [])
        passing: list[tuple[dict[str, Any], float | None, float | None]] = []
        disqualified_count = 0
        failures: list[dict[str, str]] = []
        status_counts: dict[str, int] = {}
        candidate_rows: list[dict[str, Any]] = []

        for cand, batch_ref_ms in entries:
            cid = str(cand.get("case_id", ""))
            status = str(cand.get("status", "unknown")).strip().lower()
            src_sha = cand.get("source_sha256")
            norm_row = _normalize_candidate_row(cand, audit_map=audit_map, task_id=tid)
            candidate_rows.append(norm_row)
            disq, audit_stat = _is_audit_disqualified(cid, src_sha, audit_map)
            if disq:
                disqualified_count += 1
                status = "audit_disqualified"
                status_counts[status] = status_counts.get(status, 0) + 1
                failures.append(
                    {
                        "case_id": cid,
                        "status": status,
                        "excerpt": f"Disqualified by workload audit (status={audit_stat})",
                    }
                )
                continue

            status_counts[status] = status_counts.get(status, 0) + 1
            cand_ms = _extract_timing_median(cand)
            paired_ref = batch_ref_ms if _is_finite_positive(batch_ref_ms) else default_ref_ms
            if status == "correct":
                passing.append((cand, cand_ms, paired_ref))
            else:
                failures.append(
                    {
                        "case_id": cid,
                        "status": status,
                        "excerpt": _failure_excerpt(cand),
                    }
                )

        best_cand: dict[str, Any] | None = None
        best_ms: float | None = None
        best_ref_ms: float | None = default_ref_ms
        best_speedup: float | None = None
        best_noise_pct: float | None = None

        timed_passing = [p for p in passing if _is_finite_positive(p[1])]
        if timed_passing:
            timed_passing.sort(key=lambda item: float(item[1]))
            best_cand, best_ms, best_ref_ms = timed_passing[0]
            if _is_finite_positive(best_ref_ms) and _is_finite_positive(best_ms):
                best_speedup = float(best_ref_ms) / float(best_ms)
            best_samples = _extract_timing_samples(best_cand)
            best_noise_pct = measure_noise_pct(best_samples) if best_samples else None
        elif passing:
            best_cand, best_ms, best_ref_ms = passing[0]

        summaries.append(
            {
                "task_id": tid,
                "family": task.get("family", "general"),
                "solved": bool(passing),
                "passing_count": len(passing),
                "candidate_count": len(entries),
                "audit_disqualified_count": disqualified_count,
                "best_case_id": best_cand.get("case_id") if best_cand else None,
                "best_strategy": best_cand.get("strategy") if best_cand else None,
                "best_median_ms": round(best_ms, 6) if _is_finite_positive(best_ms) else None,
                "reference_median_ms": round(best_ref_ms, 6) if _is_finite_positive(best_ref_ms) else None,
                "speedup_vs_ref": round(best_speedup, 4) if _is_finite_positive(best_speedup) else None,
                "noise_pct": round(best_noise_pct, 3) if best_noise_pct is not None else None,
                "reference_noise_pct": round(ref_noise_pct, 3) if ref_noise_pct is not None else None,
                "status_counts": status_counts,
                "failure_excerpts": failures[:3],
                "candidates": candidate_rows,
            }
        )

    return summaries


def _load_gen0_baseline(runs_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Read-only loader for Day 2 Gen 0 baseline leaderboard.json."""
    lb_path = runs_dir / "day2" / "leaderboard.json"
    if not lb_path.is_file():
        return [], {}, {}
    try:
        data = _load_json(lb_path)
    except (OSError, json.JSONDecodeError):
        return [], {}, {}
    if not isinstance(data, dict):
        return [], {}, {}

    audit_map = _extract_audit_map(data.get("workload_audit"))

    candidates: list[dict[str, Any]] = []
    candidates_by_task: dict[str, list[dict[str, Any]]] = {}
    for c in data.get("candidates", []):
        if not isinstance(c, dict):
            continue
        case_id = c.get("case_id")
        task_id = c.get("task_id")
        gpu_status = c.get("gpu_status") or c.get("final_status") or c.get("attempt_status")
        timing = c.get("timing") if isinstance(c.get("timing"), dict) else None
        median_ms = timing.get("median_ms") if timing else c.get("median_ms")
        timing_samples_ms = timing.get("samples_ms") if timing else c.get("timing_samples_ms")
        if not isinstance(timing_samples_ms, list):
            timing_samples_ms = None
        audit_status = audit_map.get(str(case_id)) if case_id is not None else None
        cand_row: dict[str, Any] = {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": c.get("strategy"),
            "status": gpu_status,
            "source": c.get("source"),
            "source_sha256": c.get("source_sha256"),
            "compile_log": c.get("compile_log"),
            "test_log": c.get("test_log"),
            "benchmark_log": c.get("benchmark_log"),
            "failure_reason": c.get("failure_reason"),
            "timing": timing,
            "median_ms": float(median_ms) if _is_finite_positive(median_ms) else None,
            "timing_samples_ms": (
                [float(x) for x in timing_samples_ms if _is_finite_positive(x)]
                if timing_samples_ms is not None
                else None
            ),
            "audit_status": audit_status,
        }
        candidates.append(cand_row)
        if task_id:
            candidates_by_task.setdefault(str(task_id), []).append(
                _normalize_candidate_row(cand_row, audit_map=audit_map, task_id=str(task_id))
            )

    tasks_map: dict[str, dict[str, Any]] = {}
    for t in data.get("tasks", []):
        if not isinstance(t, dict) or not t.get("task_id"):
            continue
        tid = str(t["task_id"])
        best = t.get("best_candidate") if isinstance(t.get("best_candidate"), dict) else {}
        ref = t.get("reference") if isinstance(t.get("reference"), dict) else {}
        best_timing = best.get("timing") if isinstance(best.get("timing"), dict) else {}
        ref_timing = ref.get("timing") if isinstance(ref.get("timing"), dict) else {}
        best_ms = best_timing.get("median_ms")
        ref_ms = ref_timing.get("median_ms")
        speedup = (
            float(ref_ms) / float(best_ms)
            if _is_finite_positive(ref_ms) and _is_finite_positive(best_ms)
            else None
        )
        tasks_map[tid] = {
            "task_id": tid,
            "solved": int(t.get("valid_count") or 0) > 0,
            "best_median_ms": float(best_ms) if _is_finite_positive(best_ms) else None,
            "reference_median_ms": float(ref_ms) if _is_finite_positive(ref_ms) else None,
            "speedup_vs_ref": speedup,
            "valid_count": int(t.get("valid_count") or 0),
            "candidates": list(candidates_by_task.get(tid, [])),
        }

    # Include any task present in candidates even if omitted from tasks list.
    for tid, task_cands in candidates_by_task.items():
        if tid not in tasks_map:
            tasks_map[tid] = {
                "task_id": tid,
                "solved": any(
                    c.get("status") == "correct" for c in task_cands
                ),
                "candidates": list(task_cands),
            }

    return candidates, tasks_map, audit_map


def _build_gpu_cases_from_attempts(
    root: Path,
    attempts: Sequence[dict[str, Any]],
    *,
    include_references: bool = True,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen_ref_tasks: set[str] = set()
    ref_lookup: dict[str, dict[str, Any]] = {}
    if include_references:
        for ref_case in benchmarks.reference_cases(root):
            ref_lookup[str(ref_case["task_id"])] = ref_case

    for attempt in attempts:
        if attempt.get("status") != "generated":
            continue
        source = attempt.get("source")
        if not isinstance(source, str) or not source.strip():
            continue
        task_id = str(attempt["task_id"])
        if include_references and task_id not in seen_ref_tasks and task_id in ref_lookup:
            cases.append(ref_lookup[task_id])
            seen_ref_tasks.add(task_id)
        cases.append(
            benchmarks.candidate_case(
                task_id,
                str(attempt["case_id"]),
                source,
                root=root,
            )
        )
    return cases


def _poll_jobs_until_done(
    jobs: list[dict[str, Any]],
    store: Store,
    *,
    poll_seconds: float,
    once: bool,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Poll prepared jobs until all recorded, terminal failure, or --once."""
    while True:
        states: dict[str, dict[str, Any]] = {}
        for job in jobs:
            states[job["batch_id"]] = poll_evolution_batch(
                job,
                store,
                settle_actual=True,
            )
        if jobs and all(s.get("recorded") for s in states.values()):
            return states, "complete"
        if any(s.get("status") in TERMINAL_FAILURE_STATUSES for s in states.values()):
            return states, "failed"
        if once:
            return states, "pending"
        time.sleep(poll_seconds)


def _load_recorded_batch_pair(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    work_dir = Path(job["work_dir"])
    batch_path = work_dir / "batch.json"
    result_path = work_dir / "output" / "result.json"
    if not batch_path.is_file() or not result_path.is_file():
        return None
    return _load_json(batch_path), _load_json(result_path)


def _run_cuda115_audit_if_needed(
    *,
    run_dir: Path,
    run_id: str,
    batch_prefix: str,
    batch_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    owner: str,
    store: Store,
    budget_limit: float,
    poll_seconds: float,
    once: bool,
) -> tuple[dict[str, str], str]:
    """Build and poll a CUDA/115 67M audit batch if any CUDA/115 candidate passed."""
    audit_map: dict[str, str] = {}
    for idx, (batch, result) in enumerate(batch_pairs, start=1):
        audit_batch = build_audit_batch_from_result(
            batch,
            result,
            batch_id=f"{batch_prefix}-audit-{idx:02d}",
        )
        if audit_batch is None:
            continue
        audit_jobs = prepare_evolution_batches(
            run_dir,
            run_id,
            f"{batch_prefix}-audit-{idx:02d}",
            audit_batch["cases"],
            owner,
            store,
            batch_size_tasks=1,
            run_limit=budget_limit,
            global_limit=GLOBAL_GPU_LIMIT_SECONDS,
        )
        _, status = _poll_jobs_until_done(
            audit_jobs,
            store,
            poll_seconds=poll_seconds,
            once=once,
        )
        if status != "complete":
            return audit_map, status
        for ajob in audit_jobs:
            pair = _load_recorded_batch_pair(ajob)
            if pair is not None:
                ab, ar = pair
                audit_map.update(audit_result_map(ab, ar))
    return audit_map, "complete"


def _summary_to_eval_task_result(
    summary: dict[str, Any] | None,
    *,
    raw_results: Sequence[dict[str, Any]] | None = None,
    task_id: str | None = None,
    audit_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a task summary (or raw batch results) into evaluate_transfer input format."""
    if raw_results is not None:
        filtered = [
            _normalize_candidate_row(r, audit_map=audit_map, task_id=task_id)
            for r in raw_results
            if isinstance(r, dict)
            and (task_id is None or str(r.get("task_id")) == task_id)
            and not str(r.get("case_id", "")).startswith("reference-")
            and not str(r.get("case_id", "")).startswith("audit-")
        ]
        return {"results": filtered}

    if not isinstance(summary, dict):
        return {"candidates": []}
    if isinstance(summary.get("candidates"), list):
        return {
            **summary,
            "candidates": [
                _normalize_candidate_row(c, audit_map=audit_map, task_id=task_id or summary.get("task_id"))
                for c in summary["candidates"]
                if isinstance(c, dict)
            ],
        }
    if isinstance(summary.get("results"), list):
        return {
            **summary,
            "results": [
                _normalize_candidate_row(r, audit_map=audit_map, task_id=task_id or summary.get("task_id"))
                for r in summary["results"]
                if isinstance(r, dict)
            ],
        }

    if not summary.get("solved"):
        return {"candidates": []}

    cand: dict[str, Any] = {
        "case_id": summary.get("best_case_id") or "baseline-best",
        "task_id": summary.get("task_id") or task_id,
        "status": "correct",
        "audit_status": None,
    }
    if summary.get("best_strategy"):
        cand["strategy"] = summary["best_strategy"]
    if _is_finite_positive(summary.get("best_median_ms")):
        cand["median_ms"] = float(summary["best_median_ms"])
    if _is_finite_non_negative(summary.get("noise_pct")):
        cand["noise_pct"] = float(summary["noise_pct"])
    return {"candidates": [cand]}


def _is_origin_verified_correct(
    skill: Skill,
    current_raw_results: Sequence[dict[str, Any]] | None,
    baseline_candidates: Sequence[dict[str, Any]] | None,
    audit_map: dict[str, Any] | None,
    baseline_audit: dict[str, Any] | None,
) -> bool:
    """Fail-closed check that a skill's origin candidate/task is verified correct and audit-clean."""
    combined_audit: dict[str, Any] = {}
    if isinstance(baseline_audit, dict):
        combined_audit.update(_extract_audit_map(baseline_audit))
    if isinstance(audit_map, dict):
        combined_audit.update(_extract_audit_map(audit_map))

    def _entry_is_verified(entry: dict[str, Any]) -> bool:
        status = str(
            entry.get("status")
            or entry.get("gpu_status")
            or entry.get("final_status")
            or ""
        ).strip().lower()
        if status != "correct":
            return False
        cid = str(entry.get("case_id") or "")
        src_sha = entry.get("source_sha256")
        disq, _ = _is_audit_disqualified(cid, src_sha, combined_audit)
        return not disq

    pools: list[Sequence[dict[str, Any]]] = []
    if current_raw_results:
        pools.append(current_raw_results)
    if baseline_candidates:
        pools.append(baseline_candidates)

    origin_case_id = (skill.origin_case_id or "").strip()
    if origin_case_id:
        for pool in pools:
            for entry in pool:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("case_id") or "") == origin_case_id:
                    return _entry_is_verified(entry)
        return False

    origin_task_id = (skill.origin_task_id or "").strip()
    if not origin_task_id:
        return False
    for pool in pools:
        for entry in pool:
            if not isinstance(entry, dict):
                continue
            cid = str(entry.get("case_id") or "")
            if cid.startswith("reference-") or cid.startswith("audit-"):
                continue
            if str(entry.get("task_id") or "") == origin_task_id and _entry_is_verified(entry):
                return True
    return False


def _compute_generation_metrics(
    task_summaries: Sequence[dict[str, Any]],
    *,
    incumbent_improved_count: int = 0,
    incumbent_retained_count: int = 0,
) -> dict[str, Any]:
    total = len(task_summaries)
    solved = sum(1 for t in task_summaries if t.get("solved"))
    speedups = [float(t["speedup_vs_ref"]) for t in task_summaries if _is_finite_positive(t.get("speedup_vs_ref"))]
    disqualified = sum(int(t.get("audit_disqualified_count") or 0) for t in task_summaries)
    return {
        "total_tasks": total,
        "solved_tasks": solved,
        "solve_rate": round(solved / total, 4) if total else 0.0,
        "mean_speedup": round(sum(speedups) / len(speedups), 4) if speedups else None,
        "max_speedup": round(max(speedups), 4) if speedups else None,
        "audit_disqualified_count": disqualified,
        "incumbent_improved_count": int(incumbent_improved_count),
        "incumbent_retained_count": int(incumbent_retained_count),
    }


def _load_candidate_sources(day3_dir: Path) -> dict[str, str]:
    path = day3_dir / "candidate_sources.json"
    if not path.is_file():
        return {}
    try:
        data = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): v
        for k, v in data.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def _update_candidate_sources(day3_dir: Path, attempts: Sequence[dict[str, Any]]) -> dict[str, str]:
    sources = _load_candidate_sources(day3_dir)
    changed = False
    for att in attempts:
        if not isinstance(att, dict) or att.get("status") != "generated":
            continue
        cid = att.get("case_id")
        src = att.get("source")
        if isinstance(cid, str) and cid.strip() and isinstance(src, str) and src.strip():
            # Never store secrets or prompt keys; only raw CUDA source by case_id.
            if _SECRET_RE.search(src):
                continue
            if sources.get(cid) != src:
                sources[cid] = src
                changed = True
    if changed:
        _atomic_write_json(day3_dir / "candidate_sources.json", dict(sorted(sources.items())))
    return sources


def _load_incumbents(day3_dir: Path) -> dict[str, dict[str, Any]]:
    path = day3_dir / "incumbents.json"
    if not path.is_file():
        return {}
    try:
        data = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def _seed_incumbents_from_baseline(
    day3_dir: Path,
    gen0_candidates: Sequence[dict[str, Any]],
    gen0_audit: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    incumbents = _load_incumbents(day3_dir)
    if incumbents:
        return incumbents
    audit_map = _extract_audit_map(gen0_audit)
    for cand in gen0_candidates:
        if not isinstance(cand, dict):
            continue
        tid = cand.get("task_id")
        cid = cand.get("case_id")
        if not tid or not cid:
            continue
        status = str(cand.get("status") or "").strip().lower()
        if status != "correct":
            continue
        src_sha = cand.get("source_sha256")
        disq, _ = _is_audit_disqualified(str(cid), src_sha, audit_map)
        if disq:
            continue
        median_ms = _extract_timing_median(cand)
        if not _is_finite_positive(median_ms):
            continue
        tid_s = str(tid)
        existing = incumbents.get(tid_s)
        if existing is None or float(median_ms) < float(existing.get("median_ms", float("inf"))):
            incumbents[tid_s] = {
                "task_id": tid_s,
                "case_id": str(cid),
                "strategy": cand.get("strategy"),
                "generation": 0,
                "median_ms": float(median_ms),
                "source_sha256": src_sha,
            }
    if incumbents:
        _atomic_write_json(day3_dir / "incumbents.json", dict(sorted(incumbents.items())))
    return incumbents


def _update_incumbents(
    day3_dir: Path,
    task_summaries: Sequence[dict[str, Any]],
    audit_map: dict[str, Any] | None,
    *,
    generation: int,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Update persistent verified incumbents only when strictly faster and audit-clean."""
    incumbents = _load_incumbents(day3_dir)
    norm_audit = _extract_audit_map(audit_map)
    improved = 0
    retained = 0
    changed = False

    for summary in task_summaries:
        if not isinstance(summary, dict):
            continue
        tid = summary.get("task_id")
        if not tid:
            continue
        tid_s = str(tid)
        best_cand: dict[str, Any] | None = None
        cands = summary.get("candidates")
        if isinstance(cands, list):
            valid_cands = []
            for c in cands:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("case_id") or "")
                status = str(c.get("status") or "").strip().lower()
                if status != "correct":
                    continue
                disq, _ = _is_audit_disqualified(cid, c.get("source_sha256"), norm_audit)
                if disq:
                    continue
                med = _extract_timing_median(c)
                if _is_finite_positive(med):
                    valid_cands.append((float(med), c))
            if valid_cands:
                valid_cands.sort(key=lambda pair: pair[0])
                best_ms, best_cand = valid_cands[0]
            else:
                best_ms = None
        elif summary.get("solved") and _is_finite_positive(summary.get("best_median_ms")):
            cid = str(summary.get("best_case_id") or "")
            disq, _ = _is_audit_disqualified(cid, None, norm_audit)
            if not disq:
                best_ms = float(summary["best_median_ms"])
                best_cand = {
                    "case_id": cid,
                    "strategy": summary.get("best_strategy"),
                    "source_sha256": summary.get("best_source_sha256"),
                }
            else:
                best_ms = None
        else:
            best_ms = None

        existing = incumbents.get(tid_s)
        if best_cand is not None and _is_finite_positive(best_ms):
            existing_ms = existing.get("median_ms") if isinstance(existing, dict) else None
            if existing is None or not _is_finite_positive(existing_ms) or float(best_ms) < float(existing_ms):
                incumbents[tid_s] = {
                    "task_id": tid_s,
                    "case_id": str(best_cand.get("case_id") or ""),
                    "strategy": best_cand.get("strategy"),
                    "generation": int(generation),
                    "median_ms": float(best_ms),
                    "source_sha256": best_cand.get("source_sha256"),
                }
                improved += 1
                changed = True
            else:
                retained += 1
        elif existing is not None:
            retained += 1

    if changed:
        _atomic_write_json(day3_dir / "incumbents.json", dict(sorted(incumbents.items())))
    return incumbents, improved, retained


def _incumbent_floor_ms(incumbent: dict[str, Any] | None) -> float | None:
    """Return min(median_ms, best_verified_ms) across main-gen and transfer-validation runs."""
    if not isinstance(incumbent, dict):
        return None
    candidates: list[float] = []
    for key in ("median_ms", "best_verified_ms"):
        val = incumbent.get(key)
        if _is_finite_positive(val):
            candidates.append(float(val))
    return min(candidates) if candidates else None


def _update_best_verified_ms(
    day3_dir: Path,
    task_id: str,
    *,
    median_ms: float | None,
    case_id: str | None = None,
    source_sha256: str | None = None,
    generation: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Record a transfer-validation winner into best_verified_ms without altering main-gen median_ms."""
    incumbents = _load_incumbents(day3_dir)
    if not _is_finite_positive(median_ms):
        return incumbents
    tid_s = str(task_id)
    entry = dict(incumbents.get(tid_s) or {"task_id": tid_s})
    floor_vals = [
        float(entry[k]) for k in ("best_verified_ms", "median_ms") if _is_finite_positive(entry.get(k))
    ]
    if floor_vals and float(median_ms) >= min(floor_vals):
        return incumbents
    entry["best_verified_ms"] = float(median_ms)
    if case_id:
        entry["best_verified_case_id"] = str(case_id)
    if source_sha256:
        entry["best_verified_source_sha256"] = str(source_sha256)
    if generation is not None:
        entry["best_verified_generation"] = int(generation)
    incumbents[tid_s] = entry
    _atomic_write_json(day3_dir / "incumbents.json", dict(sorted(incumbents.items())))
    return incumbents


def _load_strategy_overrides(day3_dir: Path) -> dict[str, str]:
    path = day3_dir / "strategy_overrides.json"
    if not path.is_file():
        return {}
    try:
        data = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for strategy, text in data.items():
        if strategy not in STRATEGIES or not isinstance(text, str):
            continue
        cleaned = text.strip()
        if not cleaned or _SECRET_RE.search(cleaned):
            continue
        out[strategy] = cleaned[:MAX_INSTRUCTION_OVERRIDE_CHARS]
    return out


def _persist_instruction_override(day3_dir: Path, skill: Skill) -> list[str]:
    """Persist a validated instruction mutation skill into strategy_overrides.json."""
    if not isinstance(skill.evidence, dict) or skill.evidence.get("mutation_type") != "instruction":
        return []
    snippet = (skill.summary or skill.body or "").strip()
    if not snippet:
        return []
    snippet = _redact_secrets(snippet)[:MAX_INSTRUCTION_OVERRIDE_CHARS].strip()
    if not snippet:
        return []
    strategies = [s for s in skill.recommended_strategies if s in STRATEGIES]
    if not strategies:
        return []
    overrides = _load_strategy_overrides(day3_dir)
    updated: list[str] = []
    for strategy in strategies:
        overrides[strategy] = snippet
        updated.append(strategy)
    if updated:
        _atomic_write_json(day3_dir / "strategy_overrides.json", dict(sorted(overrides.items())))
    return updated


def _register_proposals(
    registry: SkillRegistry,
    outcome: Any,
    *,
    source_by_case: dict[str, str] | None = None,
) -> list[Skill]:
    registered: list[Skill] = []
    sources = source_by_case or {}
    for proposal in getattr(outcome, "proposals", ()):
        skill_id = make_skill_id(proposal.title, proposal.origin_generation)
        if registry.exists(skill_id):
            registered.append(registry.get(skill_id))
            continue
        origin_case_id = getattr(proposal, "origin_case_id", None)
        origin_source = (
            sources.get(origin_case_id)
            if isinstance(origin_case_id, str) and origin_case_id
            else None
        )
        origin_source_sha256 = sha256_text(origin_source) if origin_source else None
        mutation_type = getattr(proposal, "mutation_type", "skill")
        skill = registry.register_proposed(
            skill_id=skill_id,
            title=proposal.title,
            version=1,
            parent_id=proposal.parent_id,
            family=proposal.family,
            tags=tuple(proposal.tags),
            origin_task_id=proposal.origin_task_id,
            origin_generation=proposal.origin_generation,
            origin_case_id=origin_case_id,
            origin_source=origin_source,
            origin_source_sha256=origin_source_sha256,
            target_transfer_task_id=proposal.target_transfer_task_id,
            recommended_strategies=tuple(proposal.recommended_strategies),
            failure_conditions=tuple(proposal.failure_conditions),
            hypotheses=tuple(proposal.hypotheses),
            evidence={"claims": list(proposal.evidence_claims), "mutation_type": mutation_type},
            summary=proposal.summary,
            body=proposal.body or proposal.summary,
        )
        registered.append(skill)
    return registered


def _build_client(db_path: Path) -> Any:
    from recursor.cli import CLIError, _require_backboard_config
    from recursor.inference import BackboardClient

    key, provider, model, timeout = _require_backboard_config()
    if (provider, model) != (PINNED_PROVIDER, PINNED_MODEL):
        raise CLIError(
            f"Evolution requires pinned {PINNED_PROVIDER}/{PINNED_MODEL}, got {provider}/{model}"
        )
    return BackboardClient(key, provider, model, timeout, telemetry=UsageLedger(db_path))


def _resolve_owner() -> str:
    from recursor.cli import CLIError, _resolve_kaggle_owner_from_env

    owner, valid = _resolve_kaggle_owner_from_env()
    if not owner or not valid:
        raise CLIError("Valid Kaggle owner configuration is required")
    return owner


def _parent_snapshot_sha(day3_dir: Path, generation: int) -> str | None:
    prev_path = day3_dir / f"gen-{generation - 1}" / "snapshot.json"
    if not prev_path.is_file():
        return None
    return verify_snapshot(prev_path).snapshot_sha256


def _maybe_write_snapshot(
    *,
    day3_dir: Path,
    gen_dir: Path,
    generation: int,
    run_id: str,
    config: dict[str, Any],
    registry: SkillRegistry,
    task_summaries: list[dict[str, Any]],
    incumbent_improved_count: int = 0,
    incumbent_retained_count: int = 0,
) -> GenerationSnapshot:
    snap_path = gen_dir / "snapshot.json"
    if snap_path.is_file():
        return verify_snapshot(snap_path)
    validated = [s.skill_id for s in registry.list_skills(status="validated")]
    rejected = [s.skill_id for s in registry.list_skills(status="rejected")]
    proposed = [s.skill_id for s in registry.list_skills(status="proposed")]
    snapshot = build_snapshot(
        generation=generation,
        run_id=run_id,
        parent_snapshot_sha256=_parent_snapshot_sha(day3_dir, generation),
        config=config,
        skill_registry_hashes=registry.hashes(),
        validated_skill_ids=validated,
        rejected_skill_ids=rejected,
        proposed_skill_ids=proposed,
        metrics=_compute_generation_metrics(
            task_summaries,
            incumbent_improved_count=incumbent_improved_count,
            incumbent_retained_count=incumbent_retained_count,
        ),
        tasks_summary=task_summaries,
    )
    write_snapshot(snap_path, snapshot)
    return snapshot


def _invoke_report(day3_dir: Path, root: Path, registry: SkillRegistry) -> dict[str, Any]:
    from recursor.evolution.reporting import write_day3_report

    output_path = root / "artifacts" / "day3-report.html"
    return write_day3_report(day3_dir, output_path, registry=registry, root=root)


def run_evolve(args: Any) -> int:
    """Run or resume the RECURSOR Day 3 evolution pipeline."""
    from recursor.cli import CLIError, _emit_json, _resolve_paths

    root = Path(args.root).resolve() if getattr(args, "root", None) else benchmarks.ROOT
    _, db_path, _, _ = _resolve_paths(args)
    runs_dir = Path(args.runs_dir).resolve() if getattr(args, "runs_dir", None) else db_path.parent
    day3_dir = runs_dir / "day3"
    day3_dir.mkdir(parents=True, exist_ok=True)

    run_id = str(getattr(args, "run_id", None) or DEFAULT_DAY3_RUN_ID).strip()
    generations = _parse_generations(getattr(args, "generations", None))
    phase = str(getattr(args, "phase", None) or "all").strip().lower()
    if phase not in PHASES:
        raise ValueError(f"Unsupported phase {phase!r}; expected one of {PHASES}")

    parallel = int(getattr(args, "parallel", 3) or 3)
    if not (1 <= parallel <= MAX_WORKERS_LIMIT):
        raise ValueError(f"--parallel must be in [1, {MAX_WORKERS_LIMIT}]")

    poll_seconds = float(getattr(args, "poll_seconds", 30.0) or 30.0)
    if not (0.0 < poll_seconds <= 60.0):
        raise ValueError("--poll-seconds must be in (0, 60]")

    once = bool(getattr(args, "once", False))
    skills_dir = Path(getattr(args, "skills_dir", None) or (day3_dir / "skills")).resolve()
    budget_limit = float(getattr(args, "budget_limit", DAY3_GPU_LIMIT_SECONDS) or DAY3_GPU_LIMIT_SECONDS)
    no_sync_billing = bool(getattr(args, "no_sync_billing", False))

    lock_path = day3_dir / ".evolve.lock"
    with lock_path.open("a", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CLIError("Day 3 evolution is already running") from None

        registry = SkillRegistry(skills_dir)

        if phase == "report":
            report_result = _invoke_report(day3_dir, root, registry)
            _emit_json({"phase": "report", "run_id": run_id, "report": report_result})
            return EXIT_OK

        manifest = benchmarks.prepare(root)
        dev_tasks = [t for t in manifest.get("tasks", []) if t.get("split") == "development"]
        valid_dev_ids = [str(t["task_id"]) for t in dev_tasks]
        dev_by_id = {str(t["task_id"]): t for t in dev_tasks}

        run_config = {
            "kind": "day3-evolution",
            "provider": PINNED_PROVIDER,
            "model": PINNED_MODEL,
            "strategies": list(STRATEGIES),
            "generations": list(generations),
            "development_ids": valid_dev_ids,
            "budget_limit_seconds": budget_limit,
        }

        gen0_candidates, gen0_tasks_map, gen0_audit = _load_gen0_baseline(runs_dir)
        prior_results: Any = gen0_candidates
        prior_audit: dict[str, Any] = dict(gen0_audit)
        baseline_tasks_map: dict[str, dict[str, Any]] = dict(gen0_tasks_map)
        _seed_incumbents_from_baseline(day3_dir, gen0_candidates, gen0_audit)
        source_by_case: dict[str, str] = {}
        for c in gen0_candidates:
            cid = c.get("case_id")
            src = c.get("source")
            if isinstance(cid, str) and cid.strip() and isinstance(src, str) and src.strip():
                source_by_case[cid] = src
        source_by_case.update(_load_candidate_sources(day3_dir))
        strategy_overrides = _load_strategy_overrides(day3_dir)

        client: Any = None
        owner: str | None = None
        overall_summary: dict[str, Any] = {
            "run_id": run_id,
            "phase": phase,
            "generations": {},
            "status": "complete",
        }

        try:
            with Store(db_path) as store:
                existing_runs = {r["run_id"] for r in store.runs()}
                if run_id not in existing_runs:
                    store.create_run(run_id, run_config)

                for gen in generations:
                    gen_dir = day3_dir / f"gen-{gen}"
                    gen_dir.mkdir(parents=True, exist_ok=True)
                    gen_info: dict[str, Any] = {"generation": gen}
                    overall_summary["generations"][str(gen)] = gen_info

                    # --- Phase: generate ---
                    attempts_path = gen_dir / "attempts.json"
                    attempts: list[dict[str, Any]] = []
                    if phase in ("all", "generate"):
                        if client is None:
                            client = _build_client(db_path)
                        strategy_overrides = _load_strategy_overrides(day3_dir)
                        incumbents = _load_incumbents(day3_dir)
                        attempts = generate_generation_candidates(
                            root,
                            day3_dir,
                            gen_dir,
                            gen,
                            dev_tasks,
                            client,
                            registry,
                            store,
                            run_id=run_id,
                            prior_results=prior_results,
                            audit_results=prior_audit,
                            max_workers=parallel,
                            instruction_overrides=strategy_overrides,
                            incumbents=incumbents,
                            incumbent_sources=source_by_case,
                        )
                        source_by_case.update(_update_candidate_sources(day3_dir, attempts))
                        gen_info["generated"] = sum(1 for a in attempts if a.get("status") == "generated")
                        gen_info["attempts"] = len(attempts)
                        if phase == "generate":
                            continue
                    elif attempts_path.is_file():
                        attempts = _load_json(attempts_path)
                        source_by_case.update(_update_candidate_sources(day3_dir, attempts))

                    # --- Phase: gpu ---
                    task_summaries: list[dict[str, Any]] = []
                    audit_map: dict[str, str] = {}
                    current_raw_results: list[dict[str, Any]] = []
                    incumbent_improved_count = 0
                    incumbent_retained_count = 0
                    summaries_path = gen_dir / "task_summaries.json"
                    audit_path = gen_dir / "audit_map.json"
                    if phase in ("all", "gpu"):
                        if not attempts:
                            overall_summary["status"] = "incomplete"
                            gen_info["gpu"] = "missing_attempts"
                            _emit_json(overall_summary)
                            return EXIT_CHECK_FAILED
                        if owner is None:
                            owner = _resolve_owner()
                        cases = _build_gpu_cases_from_attempts(root, attempts, include_references=True)
                        jobs = prepare_evolution_batches(
                            gen_dir,
                            run_id,
                            f"{run_id}-g{gen}",
                            cases,
                            owner,
                            store,
                            run_limit=budget_limit,
                            global_limit=GLOBAL_GPU_LIMIT_SECONDS,
                        )
                        states, gpu_status = _poll_jobs_until_done(
                            jobs,
                            store,
                            poll_seconds=poll_seconds,
                            once=once,
                        )
                        gen_info["gpu"] = gpu_status
                        gen_info["batches"] = {k: v.get("status") for k, v in states.items()}
                        if gpu_status == "pending":
                            overall_summary["status"] = "pending"
                            _emit_json(overall_summary)
                            return EXIT_OK
                        if gpu_status != "complete":
                            overall_summary["status"] = "incomplete"
                            _emit_json(overall_summary)
                            return EXIT_CHECK_FAILED

                        batch_pairs = [
                            pair for job in jobs if (pair := _load_recorded_batch_pair(job)) is not None
                        ]
                        audit_map, audit_status = _run_cuda115_audit_if_needed(
                            run_dir=gen_dir,
                            run_id=run_id,
                            batch_prefix=f"{run_id}-g{gen}",
                            batch_pairs=batch_pairs,
                            owner=owner,
                            store=store,
                            budget_limit=budget_limit,
                            poll_seconds=poll_seconds,
                            once=once,
                        )
                        gen_info["audit"] = audit_status
                        if audit_status == "pending":
                            overall_summary["status"] = "pending"
                            _emit_json(overall_summary)
                            return EXIT_OK
                        if audit_status != "complete":
                            overall_summary["status"] = "incomplete"
                            _emit_json(overall_summary)
                            return EXIT_CHECK_FAILED

                        _atomic_write_json(audit_path, audit_map)
                        current_raw_results = [
                            item
                            for _, r in batch_pairs
                            for item in r.get("results", [])
                            if isinstance(item, dict)
                        ]
                        task_summaries = summarize_generation_tasks(
                            dev_tasks,
                            [result for _, result in batch_pairs],
                            audit_map=audit_map,
                        )
                        _atomic_write_json(summaries_path, task_summaries)
                        _, incumbent_improved_count, incumbent_retained_count = _update_incumbents(
                            day3_dir,
                            task_summaries,
                            audit_map,
                            generation=gen,
                        )
                        gen_info["incumbent_improved_count"] = incumbent_improved_count
                        gen_info["incumbent_retained_count"] = incumbent_retained_count
                        if phase == "gpu":
                            continue
                    else:
                        if summaries_path.is_file():
                            task_summaries = _load_json(summaries_path)
                        if audit_path.is_file():
                            audit_map = _load_json(audit_path)
                        for ts in task_summaries:
                            if isinstance(ts, dict) and isinstance(ts.get("candidates"), list):
                                current_raw_results.extend(
                                    c for c in ts["candidates"] if isinstance(c, dict)
                                )

                    # Update baseline map for next generation & transfer evaluation.
                    current_tasks_map = {str(t["task_id"]): t for t in task_summaries}
                    for tid, tsum in current_tasks_map.items():
                        baseline_tasks_map[tid] = tsum
                    prior_results = [
                        {
                            "task_id": t["task_id"],
                            "status": "correct" if t.get("solved") else "failed",
                            "failure_excerpts": t.get("failure_excerpts", []),
                        }
                        for t in task_summaries
                    ]
                    prior_audit = dict(audit_map)

                    # --- Phase: reflect ---
                    proposed_skills: list[Skill] = []
                    if phase in ("all", "reflect"):
                        if client is None:
                            client = _build_client(db_path)
                        outcome = reflect_on_generation(
                            client,
                            gen,
                            task_summaries,
                            registry=registry,
                            run_id=run_id,
                            run_dir=day3_dir,
                            valid_dev_task_ids=valid_dev_ids,
                            max_proposals=2,
                            reuse_checkpoint=True,
                        )
                        proposed_skills = _register_proposals(
                            registry,
                            outcome,
                            source_by_case=source_by_case,
                        )
                        gen_info["reflection_status"] = outcome.status
                        gen_info["proposed_skills"] = [s.skill_id for s in proposed_skills]
                        if phase == "reflect":
                            continue
                    else:
                        proposed_skills = registry.list_skills(status="proposed")

                    # --- Phase: validate ---
                    if phase in ("all", "validate"):
                        ranked, _deferred = rank_and_cap_proposals(proposed_skills, max_count=2)
                        val_outcomes: list[dict[str, Any]] = []
                        for skill in ranked:
                            target_ids = [
                                tid
                                for tid in select_transfer_targets(
                                    skill,
                                    dev_tasks,
                                    leaderboard_tasks=baseline_tasks_map,
                                    count=DEFAULT_TRANSFER_TASK_COUNT,
                                )
                                if tid and tid in dev_by_id
                            ]
                            if not target_ids:
                                val_dict = {"reason": "no_valid_transfer_target"}
                                registry.update_status(
                                    skill.skill_id,
                                    "rejected",
                                    validation=val_dict,
                                )
                                val_outcomes.append(
                                    {
                                        "skill_id": skill.skill_id,
                                        "origin_task_id": skill.origin_task_id,
                                        "target_task_id": None,
                                        "target_task_ids": [],
                                        "decision": "rejected",
                                        "reason": "no_valid_transfer_target",
                                        "validation": val_dict,
                                    }
                                )
                                continue

                            # Mark skill experimental for matched multi-task transfer validation.
                            primary_target_id = target_ids[0]
                            if skill.status == "proposed":
                                registry.update_status(
                                    skill.skill_id,
                                    "experimental",
                                    target_transfer_task_id=primary_target_id,
                                )

                            if client is None:
                                client = _build_client(db_path)
                            if owner is None:
                                owner = _resolve_owner()

                            incumbents_now = _load_incumbents(day3_dir)
                            origin_correct = _is_origin_verified_correct(
                                skill,
                                current_raw_results,
                                gen0_candidates,
                                audit_map,
                                gen0_audit,
                            )

                            target_decisions: list[dict[str, Any]] = []
                            for target_id in target_ids:
                                val_dir = gen_dir / "validation" / skill.skill_id / _task_slug(target_id)
                                val_attempts = generate_generation_candidates(
                                    root,
                                    day3_dir,
                                    val_dir,
                                    gen,
                                    [dev_by_id[target_id]],
                                    client,
                                    registry,
                                    store,
                                    run_id=run_id,
                                    prior_results=None,
                                    audit_results=None,
                                    max_workers=parallel,
                                    explicit_skills=[skill],
                                    instruction_overrides=strategy_overrides,
                                    incumbents=incumbents_now,
                                    case_prefix=f"val-{skill.skill_id[:16]}-g",
                                    stage="transfer_validation",
                                    emit_event=False,
                                )
                                source_by_case.update(_update_candidate_sources(day3_dir, val_attempts))
                                val_cases = _build_gpu_cases_from_attempts(root, val_attempts, include_references=True)
                                val_jobs = prepare_evolution_batches(
                                    val_dir,
                                    run_id,
                                    f"{run_id}-g{gen}-val-{_task_slug(target_id)}",
                                    val_cases,
                                    owner,
                                    store,
                                    batch_size_tasks=1,
                                    run_limit=budget_limit,
                                    global_limit=GLOBAL_GPU_LIMIT_SECONDS,
                                )
                                _, val_gpu_status = _poll_jobs_until_done(
                                    val_jobs,
                                    store,
                                    poll_seconds=poll_seconds,
                                    once=once,
                                )
                                if val_gpu_status == "pending":
                                    overall_summary["status"] = "pending"
                                    gen_info["validations"] = val_outcomes
                                    _emit_json(overall_summary)
                                    return EXIT_OK
                                if val_gpu_status != "complete":
                                    overall_summary["status"] = "incomplete"
                                    gen_info["validations"] = val_outcomes
                                    _emit_json(overall_summary)
                                    return EXIT_CHECK_FAILED

                                val_pairs = [
                                    pair for vjob in val_jobs if (pair := _load_recorded_batch_pair(vjob)) is not None
                                ]
                                val_audit_map: dict[str, str] = {}
                                if target_id == AUDIT_TASK_ID:
                                    val_audit_map, val_audit_status = _run_cuda115_audit_if_needed(
                                        run_dir=val_dir,
                                        run_id=run_id,
                                        batch_prefix=f"{run_id}-g{gen}-val-{_task_slug(target_id)}",
                                        batch_pairs=val_pairs,
                                        owner=owner,
                                        store=store,
                                        budget_limit=budget_limit,
                                        poll_seconds=poll_seconds,
                                        once=once,
                                    )
                                    if val_audit_status == "pending":
                                        overall_summary["status"] = "pending"
                                        _emit_json(overall_summary)
                                        return EXIT_OK
                                    if val_audit_status != "complete":
                                        overall_summary["status"] = "incomplete"
                                        _emit_json(overall_summary)
                                        return EXIT_CHECK_FAILED

                                val_raw_results = [
                                    item
                                    for _, r in val_pairs
                                    for item in r.get("results", [])
                                    if isinstance(item, dict)
                                ]
                                cand_summary_list = summarize_generation_tasks(
                                    [dev_by_id[target_id]],
                                    [r for _, r in val_pairs],
                                    audit_map=val_audit_map,
                                )
                                cand_summary = cand_summary_list[0] if cand_summary_list else {"task_id": target_id, "solved": False}
                                base_summary = baseline_tasks_map.get(target_id) or {"task_id": target_id, "solved": False}
                                inc_floor = _incumbent_floor_ms(incumbents_now.get(target_id))

                                t_decision = evaluate_transfer(
                                    _summary_to_eval_task_result(base_summary, task_id=target_id),
                                    _summary_to_eval_task_result(
                                        cand_summary,
                                        raw_results=val_raw_results,
                                        task_id=target_id,
                                        audit_map=val_audit_map or None,
                                    ),
                                    origin_task_id=skill.origin_task_id,
                                    target_task_id=target_id,
                                    origin_correct=origin_correct,
                                    candidate_audit_map=val_audit_map or None,
                                    incumbent_best_ms=inc_floor,
                                    mutation_type=(
                                        skill.evidence.get("mutation_type")
                                        if isinstance(skill.evidence, dict)
                                        else None
                                    ),
                                    matched_budget=True,
                                )
                                t_dict = t_decision.to_dict()
                                transfer_case_id = cand_summary.get("best_case_id")
                                transfer_source_sha256: str | None = None
                                if isinstance(transfer_case_id, str) and transfer_case_id:
                                    t_dict["transfer_case_id"] = transfer_case_id
                                    transfer_src = source_by_case.get(transfer_case_id)
                                    if transfer_src:
                                        transfer_source_sha256 = sha256_text(transfer_src)
                                    else:
                                        for r in val_raw_results:
                                            if str(r.get("case_id") or "") == transfer_case_id:
                                                raw_sha = r.get("source_sha256")
                                                if isinstance(raw_sha, str) and raw_sha.strip():
                                                    transfer_source_sha256 = raw_sha.strip()
                                                break
                                    if transfer_source_sha256:
                                        t_dict["transfer_source_sha256"] = transfer_source_sha256

                                # Record transfer-validation winner in best_verified_ms without
                                # overwriting main-generation incumbents.
                                if cand_summary.get("solved") and _is_finite_positive(cand_summary.get("best_median_ms")):
                                    incumbents_now = _update_best_verified_ms(
                                        day3_dir,
                                        target_id,
                                        median_ms=float(cand_summary["best_median_ms"]),
                                        case_id=str(transfer_case_id) if transfer_case_id else None,
                                        source_sha256=transfer_source_sha256,
                                        generation=gen,
                                    )
                                target_decisions.append(t_dict)

                            promoted_multi, multi_reason = evaluate_multi_task_outcomes(target_decisions)
                            primary_decision = dict(target_decisions[0])
                            primary_decision["target_task_ids"] = target_ids
                            primary_decision["target_decisions"] = target_decisions
                            primary_decision["required_transfer_tasks"] = len(target_ids)
                            primary_decision["passed_transfer_tasks"] = sum(
                                1 for td in target_decisions if td.get("promoted")
                            )
                            if promoted_multi:
                                primary_decision["promoted"] = True
                                primary_decision["status"] = "validated"
                                primary_decision["reason"] = multi_reason
                            else:
                                primary_decision["promoted"] = False
                                primary_decision["status"] = "rejected"
                                primary_decision["reason"] = multi_reason

                            new_status = "validated" if promoted_multi else "rejected"
                            updated_skill = registry.update_status(
                                skill.skill_id,
                                new_status,
                                validation=primary_decision,
                                target_transfer_task_id=primary_target_id,
                            )
                            if new_status == "validated":
                                _persist_instruction_override(day3_dir, updated_skill)
                            val_outcomes.append(
                                {
                                    "skill_id": skill.skill_id,
                                    "origin_task_id": skill.origin_task_id,
                                    "target_task_id": primary_target_id,
                                    "target_task_ids": target_ids,
                                    "decision": new_status,
                                    "reason": primary_decision["reason"],
                                    "validation": primary_decision,
                                }
                            )
                        _atomic_write_json(gen_dir / "validation.json", val_outcomes)
                        gen_info["validations"] = val_outcomes

                    # --- Snapshot ---
                    if task_summaries or (gen_dir / "snapshot.json").is_file():
                        snapshot = _maybe_write_snapshot(
                            day3_dir=day3_dir,
                            gen_dir=gen_dir,
                            generation=gen,
                            run_id=run_id,
                            config=run_config,
                            registry=registry,
                            task_summaries=task_summaries,
                            incumbent_improved_count=incumbent_improved_count,
                            incumbent_retained_count=incumbent_retained_count,
                        )
                        gen_info["snapshot_sha256"] = snapshot.snapshot_sha256

                if not no_sync_billing and phase in _INFERENCE_PHASES:
                    api_key = os.environ.get("BACKBOARD_API_KEY", "").strip()
                    if api_key:
                        try:
                            overall_summary["billing_sync"] = UsageLedger(db_path).sync_billing(api_key)
                        except Exception as exc:
                            overall_summary["billing_sync"] = {
                                "ok": False,
                                "error": _redact_secrets(f"{type(exc).__name__}: {exc}")[:500],
                            }

        except BudgetExceededError as exc:
            overall_summary["status"] = "budget_exceeded"
            overall_summary["error"] = _redact_secrets(str(exc))
            _emit_json(overall_summary)
            return EXIT_BUDGET_EXCEEDED

        if phase == "all":
            try:
                overall_summary["report"] = _invoke_report(day3_dir, root, registry)
            except ImportError:
                overall_summary["report"] = {"status": "unavailable"}

        _emit_json(overall_summary)
        return EXIT_OK
