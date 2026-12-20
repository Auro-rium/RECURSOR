"""Day 2 baseline generation for the frozen 12 development tasks across 3 strategies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

from recursor import benchmarks
from recursor.inference import BackboardClient
from recursor.storage import Store

PINNED_PROVIDER = "anthropic"
PINNED_MODEL = "claude-haiku-5-5"
STRATEGIES: tuple[str, str, str] = ("direct", "memory", "parallel")
ALLOWED_STATUSES = frozenset({"generated", "inference_error"})
MAX_WORKERS_LIMIT = 3

STRATEGY_INSTRUCTIONS: dict[str, str] = {
    "direct": (
        "Strategy (direct): Implement a clean, straightforward, correctness-first CUDA "
        "solution following the contract directly. Focus on exact indexing, boundary and "
        "edge-case guards, numerical accuracy, and simple global-memory accesses."
    ),
    "memory": (
        "Strategy (memory): Optimize the CUDA kernel's memory hierarchy usage while "
        "preserving exact mathematical correctness and boundary guards. Focus on coalesced "
        "global memory accesses, shared-memory tiling with bank-conflict avoidance, "
        "read-only/constant caching where applicable, and vectorized loads/stores when aligned."
    ),
    "parallel": (
        "Strategy (parallel): Optimize parallel execution and throughput while preserving "
        "exact mathematical correctness and boundary guards. Focus on warp-level primitives "
        "and shuffles where appropriate, balanced block dimensions and occupancy, thread "
        "coarsening or grid-stride loops, minimal divergence, and minimal synchronization."
    ),
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _optional_nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _redact_secrets(text: str, client: Any) -> str:
    redacted = text
    candidates = [
        getattr(client, "_api_key", None),
        os.environ.get("BACKBOARD_API_KEY"),
    ]
    for secret in candidates:
        if isinstance(secret, str) and secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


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


def make_case_id(task_id: str, strategy: str) -> str:
    """Build deterministic baseline case ID such as 'candidate-185-direct'."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported strategy {strategy!r}; expected one of {STRATEGIES}")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"Invalid task_id: {task_id!r}")
    suffix = task_id.split("/", 1)[1] if "/" in task_id else task_id
    clean_num = re.sub(r"[^a-z0-9]+", "-", suffix.lower()).strip("-")
    if not clean_num:
        raise ValueError(f"Cannot derive case_id from task_id {task_id!r}")
    return f"candidate-{clean_num}-{strategy}"


def build_strategy_prompt(base_prompt: str, strategy: str) -> str:
    """Combine a model-visible development prompt with a fixed strategy directive."""
    if not isinstance(base_prompt, str) or not base_prompt.strip():
        raise ValueError("base_prompt must be a non-empty string")
    if strategy not in STRATEGY_INSTRUCTIONS:
        raise ValueError(f"Unsupported strategy {strategy!r}")
    return f"{base_prompt.rstrip()}\n\n{STRATEGY_INSTRUCTIONS[strategy]}\n"


def _validate_client(client: BackboardClient) -> tuple[str, str]:
    provider = getattr(client, "provider", None)
    model = getattr(client, "model", None)
    generate_fn = getattr(client, "generate", None)
    if not callable(generate_fn):
        raise ValueError("client must provide a callable generate(prompt) method")
    if provider != PINNED_PROVIDER or model != PINNED_MODEL:
        raise ValueError(
            f"Baseline generation requires pinned {PINNED_PROVIDER}/{PINNED_MODEL}, "
            f"got {provider!r}/{model!r}"
        )
    return provider, model


def _validate_existing_attempt(
    path: Path,
    *,
    case_id: str,
    task_id: str,
    strategy: str,
    prompt: str,
    prompt_sha256: str,
    provider: str,
    model: str,
) -> dict[str, Any] | None:
    """Validate a persisted per-attempt JSON checkpoint; return it if reusable."""
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid existing attempt file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Existing attempt file {path} must contain a JSON object")

    if data.get("case_id") != case_id or data.get("task_id") != task_id or data.get("strategy") != strategy:
        raise ValueError(f"Existing attempt {path} identity mismatch")
    if data.get("provider") != provider or data.get("model") != model:
        raise ValueError(
            f"Existing attempt {path} model mismatch: "
            f"expected {provider}/{model}, got {data.get('provider')!r}/{data.get('model')!r}"
        )
    if data.get("prompt") != prompt or data.get("prompt_sha256") != prompt_sha256:
        raise ValueError(f"Existing attempt {path} prompt mismatch for {case_id}")

    status = data.get("status")
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Existing attempt {path} has invalid status {status!r}")

    elapsed = data.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or float(elapsed) < 0.0:
        raise ValueError(f"Existing attempt {path} has invalid elapsed_seconds {elapsed!r}")

    usage = data.get("usage")
    if not isinstance(usage, dict):
        raise ValueError(f"Existing attempt {path} must have a dict usage field")

    if status == "generated":
        source = data.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Existing generated attempt {path} missing non-empty source")
        if data.get("error") is not None:
            raise ValueError(f"Existing generated attempt {path} must have error=None")
        return {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": strategy,
            "status": "generated",
            "prompt_sha256": prompt_sha256,
            "prompt": prompt,
            "source": source,
            "provider": provider,
            "model": model,
            "message_id": _optional_nonempty_str(data.get("message_id")),
            "thread_id": _optional_nonempty_str(data.get("thread_id")),
            "usage": dict(usage),
            "elapsed_seconds": float(elapsed),
            "error": None,
        }

    # status == "inference_error": validate fields, then return None so caller retries.
    if data.get("source") is not None:
        raise ValueError(f"Existing inference_error attempt {path} must have source=None")
    if not isinstance(data.get("error"), str) or not data["error"].strip():
        raise ValueError(f"Existing inference_error attempt {path} missing error message")
    return None


def _run_inference_call(client: BackboardClient, prompt: str, context: dict) -> tuple[dict[str, Any] | None, float, str | None]:
    """Execute one fresh-thread Backboard call in a worker thread without touching disk or Store."""
    from recursor.observability.ledger import inference_context

    start = time.monotonic()
    try:
        with inference_context(**context):
            result = client.generate(prompt)
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - start)
        detail = _redact_secrets(str(exc), client).strip()
        msg = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        return None, elapsed, msg
    elapsed = max(0.0, time.monotonic() - start)
    return result, elapsed, None


def _build_attempt_record(
    *,
    case_id: str,
    task_id: str,
    strategy: str,
    prompt: str,
    prompt_sha256: str,
    client: BackboardClient,
    provider: str,
    model: str,
    result: dict[str, Any] | None,
    measured_elapsed: float,
    call_error: str | None,
) -> dict[str, Any]:
    if call_error is not None:
        return {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": strategy,
            "status": "inference_error",
            "prompt_sha256": prompt_sha256,
            "prompt": prompt,
            "source": None,
            "provider": provider,
            "model": model,
            "message_id": None,
            "thread_id": None,
            "usage": {},
            "elapsed_seconds": float(measured_elapsed),
            "error": call_error,
        }

    if not isinstance(result, dict):
        return {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": strategy,
            "status": "inference_error",
            "prompt_sha256": prompt_sha256,
            "prompt": prompt,
            "source": None,
            "provider": provider,
            "model": model,
            "message_id": None,
            "thread_id": None,
            "usage": {},
            "elapsed_seconds": float(measured_elapsed),
            "error": f"Invalid inference result type: {type(result).__name__}",
        }

    resp_elapsed_raw = result.get("elapsed_seconds")
    if (
        not isinstance(resp_elapsed_raw, bool)
        and isinstance(resp_elapsed_raw, (int, float))
        and math.isfinite(float(resp_elapsed_raw))
        and float(resp_elapsed_raw) >= 0.0
    ):
        elapsed_seconds = float(resp_elapsed_raw)
    else:
        elapsed_seconds = float(measured_elapsed)

    resp_provider = _optional_nonempty_str(result.get("provider")) or provider
    resp_model = _optional_nonempty_str(result.get("model")) or model
    if resp_provider != provider or resp_model != model:
        return {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": strategy,
            "status": "inference_error",
            "prompt_sha256": prompt_sha256,
            "prompt": prompt,
            "source": None,
            "provider": provider,
            "model": model,
            "message_id": _optional_nonempty_str(result.get("message_id")),
            "thread_id": _optional_nonempty_str(result.get("thread_id")),
            "usage": dict(result["usage"]) if isinstance(result.get("usage"), dict) else {},
            "elapsed_seconds": elapsed_seconds,
            "error": f"Mismatched model response: expected {provider}/{model}, got {resp_provider}/{resp_model}",
        }

    source = result.get("source")
    if not isinstance(source, str) or not source.strip():
        return {
            "case_id": case_id,
            "task_id": task_id,
            "strategy": strategy,
            "status": "inference_error",
            "prompt_sha256": prompt_sha256,
            "prompt": prompt,
            "source": None,
            "provider": provider,
            "model": model,
            "message_id": _optional_nonempty_str(result.get("message_id")),
            "thread_id": _optional_nonempty_str(result.get("thread_id")),
            "usage": dict(result["usage"]) if isinstance(result.get("usage"), dict) else {},
            "elapsed_seconds": elapsed_seconds,
            "error": "Inference response missing non-empty source",
        }

    raw_usage = result.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    return {
        "case_id": case_id,
        "task_id": task_id,
        "strategy": strategy,
        "status": "generated",
        "prompt_sha256": prompt_sha256,
        "prompt": prompt,
        "source": source,
        "provider": provider,
        "model": model,
        "message_id": _optional_nonempty_str(result.get("message_id")),
        "thread_id": _optional_nonempty_str(result.get("thread_id")),
        "usage": usage,
        "elapsed_seconds": elapsed_seconds,
        "error": None,
    }


def _ensure_run_exists(
    store: Store,
    *,
    run_id: str,
    provider: str,
    model: str,
    development_ids: list[str],
) -> None:
    existing_runs = {r["run_id"] for r in store.runs()}
    if run_id in existing_runs:
        return
    store.create_run(
        run_id,
        {
            "kind": "development-baseline",
            "generation": 0,
            "provider": provider,
            "model": model,
            "strategies": list(STRATEGIES),
            "development_ids": development_ids,
        },
    )


def generate_baseline(
    root: Path,
    run_dir: Path,
    client: BackboardClient,
    store: Store,
    *,
    run_id: str = "day2-baseline",
    max_workers: int = 3,
) -> list[dict]:
    """Generate 36 baseline candidates (12 dev tasks x 3 strategies) with durable checkpoints."""
    root_path = Path(root)
    run_path = Path(run_dir)
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or not (1 <= max_workers <= MAX_WORKERS_LIMIT):
        raise ValueError(f"max_workers must be an integer in [1, {MAX_WORKERS_LIMIT}]")

    provider, model = _validate_client(client)

    manifest = benchmarks.prepare(root_path)
    dev_tasks = [t for t in manifest.get("tasks", []) if t.get("split") == "development"]
    dev_ids = [t["task_id"] for t in dev_tasks]
    if len(dev_tasks) != 12 or len(set(dev_ids)) != 12:
        raise ValueError(f"Expected 12 unique development tasks, got {len(dev_tasks)}")
    if benchmarks.SMOKE_TASK_ID in dev_ids:
        raise ValueError(f"Smoke task {benchmarks.SMOKE_TASK_ID} cannot appear in development baseline")

    gen_dir = run_path / "generation"
    gen_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, str]] = []
    for task_id in dev_ids:
        base_prompt = benchmarks.prompt_for(task_id, root=root_path)
        for strategy in STRATEGIES:
            case_id = make_case_id(task_id, strategy)
            prompt = build_strategy_prompt(base_prompt, strategy)
            prompt_sha256 = _sha256_text(prompt)
            specs.append(
                {
                    "case_id": case_id,
                    "task_id": task_id,
                    "strategy": strategy,
                    "prompt": prompt,
                    "prompt_sha256": prompt_sha256,
                }
            )

    attempts_by_id: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, str]] = []
    reused_count = 0

    for spec in specs:
        attempt_file = gen_dir / f"{spec['case_id']}.json"
        if attempt_file.is_file():
            existing = _validate_existing_attempt(
                attempt_file,
                case_id=spec["case_id"],
                task_id=spec["task_id"],
                strategy=spec["strategy"],
                prompt=spec["prompt"],
                prompt_sha256=spec["prompt_sha256"],
                provider=provider,
                model=model,
            )
            if existing is not None:
                attempts_by_id[spec["case_id"]] = existing
                reused_count += 1
                continue
        pending.append(spec)

    if pending:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as executor:
            future_to_spec = {
                executor.submit(_run_inference_call, client, spec["prompt"], {
                    "run_id": run_id, "stage": "baseline_generation", "generation": 0,
                    "task_id": spec["task_id"], "strategy": spec["strategy"], "attempt_id": spec["case_id"],
                }): spec
                for spec in pending
            }
            for future in as_completed(future_to_spec):
                spec = future_to_spec[future]
                result, measured_elapsed, call_error = future.result()
                attempt = _build_attempt_record(
                    case_id=spec["case_id"],
                    task_id=spec["task_id"],
                    strategy=spec["strategy"],
                    prompt=spec["prompt"],
                    prompt_sha256=spec["prompt_sha256"],
                    client=client,
                    provider=provider,
                    model=model,
                    result=result,
                    measured_elapsed=measured_elapsed,
                    call_error=call_error,
                )
                _atomic_write_json(gen_dir / f"{spec['case_id']}.json", attempt)
                attempts_by_id[spec["case_id"]] = attempt

    attempts = sorted(attempts_by_id.values(), key=lambda item: item["case_id"])
    attempts_path = run_path / "attempts.json"
    _atomic_write_json(attempts_path, attempts)

    _ensure_run_exists(
        store,
        run_id=run_id,
        provider=provider,
        model=model,
        development_ids=dev_ids,
    )
    store.event(
        run_id,
        "generation_completed",
        {
            "run_id": run_id,
            "provider": provider,
            "model": model,
            "strategies": list(STRATEGIES),
            "total_attempts": len(attempts),
            "generated_count": sum(1 for a in attempts if a["status"] == "generated"),
            "error_count": sum(1 for a in attempts if a["status"] == "inference_error"),
            "reused_count": reused_count,
            "new_calls_count": len(pending),
            "attempts_path": str(attempts_path),
            "attempts": [
                {
                    "case_id": a["case_id"],
                    "task_id": a["task_id"],
                    "strategy": a["strategy"],
                    "status": a["status"],
                    "prompt_sha256": a["prompt_sha256"],
                    "source_sha256": _sha256_text(a["source"]) if isinstance(a["source"], str) else None,
                    "provider": a["provider"],
                    "model": a["model"],
                    "message_id": a["message_id"],
                    "thread_id": a["thread_id"],
                    "usage": a["usage"],
                    "elapsed_seconds": a["elapsed_seconds"],
                    "error": a["error"],
                }
                for a in attempts
            ],
        },
    )

    return attempts
