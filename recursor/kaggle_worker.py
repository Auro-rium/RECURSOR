"""Kaggle GPU batch packaging, CLI submission, polling, and verification."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
DEFAULT_RUNNER_PATH = Path(__file__).resolve().parent.parent / "worker" / "runner.py"
VALID_STATUSES = frozenset({"compile_error", "incorrect", "correct", "timeout", "error"})

_KERNEL_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_STATUS_QUOTED_RE = re.compile(r'has\s+status\s+["\']?([A-Za-z0-9_.]+)["\']?', re.IGNORECASE)
_STATUS_ENUM_RE = re.compile(r"KernelWorkerStatus\.([A-Za-z0-9_]+)", re.IGNORECASE)
_MAX_SLUG_LENGTH = 50

_TERMINAL_SUCCESS_STATUSES = frozenset({"complete"})
_TERMINAL_FAILURE_STATUSES = frozenset(
    {
        "error",
        "failed",
        "cancelacknowledged",
        "cancel_acknowledged",
        "cancelled",
        "canceled",
    }
)
_ACTIVE_STATUSES = frozenset(
    {
        "queued",
        "running",
        "new",
        "cancelrequested",
        "cancel_requested",
    }
)


class KaggleWorkerError(RuntimeError):
    """Raised when Kaggle packaging, CLI execution, status, or result verification fails."""


class KaggleTimeoutError(TimeoutError, KaggleWorkerError):
    """Raised when a Kaggle submission or subprocess exceeds its deadline."""


def slugify(text: str) -> str:
    """Convert text into a Kaggle-compatible lowercase hyphenated slug."""
    if not isinstance(text, str):
        raise ValueError("slug input must be a string")
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        raise ValueError(f"cannot derive non-empty slug from {text!r}")
    return slug


def validate_kernel_id(kernel_id: str) -> tuple[str, str]:
    """Validate 'owner/slug' kernel id and return (owner, slug)."""
    if not isinstance(kernel_id, str) or kernel_id.count("/") != 1:
        raise ValueError(f"kernel_id must be 'owner/slug', got {kernel_id!r}")
    owner, slug = kernel_id.split("/", 1)
    if not owner or any(ch.isspace() or ch == "\x00" for ch in owner):
        raise ValueError(f"invalid kernel owner in {kernel_id!r}")
    if not _KERNEL_SLUG_RE.match(slug) or len(slug) > _MAX_SLUG_LENGTH:
        raise ValueError(
            f"kernel slug must be lowercase [a-z0-9-] (<= {_MAX_SLUG_LENGTH} chars), got {slug!r}"
        )
    return owner, slug


def make_batch_kernel_id(owner: str, batch_id: str, unique_suffix: str | None = None) -> str:
    """Build a unique Kaggle kernel id ('owner/slug') derived from batch_id."""
    if not isinstance(owner, str) or not owner or "/" in owner or any(c.isspace() for c in owner):
        raise ValueError(f"invalid Kaggle owner: {owner!r}")
    suffix = uuid.uuid4().hex[:8] if unique_suffix is None else unique_suffix
    base_slug = slugify(f"recursor-{batch_id}")
    if suffix:
        clean_suffix = slugify(suffix)
        max_base = max(1, _MAX_SLUG_LENGTH - len(clean_suffix) - 1)
        trimmed_base = base_slug[:max_base].strip("-") or "batch"
        slug = f"{trimmed_base}-{clean_suffix}"
    else:
        slug = base_slug[:_MAX_SLUG_LENGTH].strip("-")
    kernel_id = f"{owner}/{slug}"
    validate_kernel_id(kernel_id)
    return kernel_id


def _validate_batch_schema(batch: dict[str, Any]) -> None:
    if not isinstance(batch, dict):
        raise ValueError("batch must be a dict")
    batch_id = batch.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("batch.batch_id must be a non-empty string")
    cases = batch.get("cases")
    if not isinstance(cases, list):
        raise ValueError("batch.cases must be a list")


def _extract_embeddable_runner_source(runner_path: Path) -> str:
    if not runner_path.is_file():
        raise FileNotFoundError(f"runner source not found: {runner_path}")
    source = runner_path.read_text(encoding="utf-8")
    marker = "# --- CLI ENTRYPOINT ---"
    if marker in source:
        source = source.split(marker, 1)[0]
    elif '\nif __name__ == "__main__":' in source:
        source = source.split('\nif __name__ == "__main__":', 1)[0]
    return source.rstrip() + "\n"


def package_batch(
    batch: dict[str, Any],
    directory: Path,
    kernel_id: str,
    accelerator: str = DEFAULT_ACCELERATOR,
    runner_path: Path | None = None,
) -> Path:
    """Create a self-contained Kaggle script package and private GPU metadata."""
    _validate_batch_schema(batch)
    _, slug = validate_kernel_id(kernel_id)

    title = slug
    if slugify(title) != slug:
        raise ValueError(f"kernel title {title!r} does not match slug {slug!r}")

    pkg_dir = Path(directory)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    resolved_runner = DEFAULT_RUNNER_PATH if runner_path is None else Path(runner_path)
    runner_source = _extract_embeddable_runner_source(resolved_runner)
    batch_json = json.dumps(batch, ensure_ascii=True, separators=(",", ":"))

    script_source = (
        f"{runner_source}\n"
        f"EMBEDDED_BATCH_JSON = {batch_json!r}\n\n\n"
        "def run_embedded_batch() -> int:\n"
        "    batch_payload = json.loads(EMBEDDED_BATCH_JSON)\n"
        '    with tempfile.TemporaryDirectory(prefix="recursor_kaggle_") as tmp_dir:\n'
        "        result = run_batch(batch_payload, work_dir=Path(tmp_dir))\n"
        "    payload_text = json.dumps(result, indent=2)\n"
        '    out_paths = [Path.cwd() / "result.json"]\n'
        '    kaggle_working = Path("/kaggle/working")\n'
        "    if kaggle_working.is_dir():\n"
        '        kw_out = kaggle_working / "result.json"\n'
        "        if kw_out.resolve() != out_paths[0].resolve():\n"
        "            out_paths.append(kw_out)\n"
        "    for out_path in out_paths:\n"
        '        out_path.write_text(payload_text, encoding="utf-8")\n'
        "    print(\n"
        '        f"RECURSOR_COMPLETE batch_id={result[\'batch_id\']} "\n'
        '        f"cases={len(result[\'results\'])} elapsed={result[\'elapsed_seconds\']}"\n'
        "    )\n"
        "    return 0\n\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(run_embedded_batch())\n"
    )

    script_path = pkg_dir / "kernel.py"
    compile(script_source, str(script_path), "exec")
    script_path.write_text(script_source, encoding="utf-8")

    metadata: dict[str, Any] = {
        "id": kernel_id,
        "title": title,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if accelerator:
        metadata["accelerator"] = accelerator

    metadata_path = pkg_dir / "kernel-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return pkg_dir


def parse_kernel_status(output: str) -> str:
    """Parse normalized status string from `kaggle kernels status` output."""
    text = output.strip()
    if not text:
        raise KaggleWorkerError("Empty output from kaggle kernels status")

    match = _STATUS_QUOTED_RE.search(text)
    if match:
        raw = match.group(1)
    else:
        enum_match = _STATUS_ENUM_RE.search(text)
        if enum_match:
            raw = enum_match.group(1)
        elif len(text.split()) == 1:
            raw = text
        else:
            raise KaggleWorkerError(f"Unrecognized kaggle kernels status output: {text!r}")

    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw.strip().lower()


def _remaining_timeout(deadline: float, cap_seconds: float, phase: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise KaggleTimeoutError(f"Deadline exceeded before {phase}")
    return min(cap_seconds, remaining)


def _run_kaggle_cli(args: list[str], timeout_seconds: float, phase: str) -> str:
    cmd = ["kaggle", *args]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise KaggleTimeoutError(f"Kaggle CLI {phase} timed out after {timeout_seconds:.2f}s") from exc
    except OSError as exc:
        raise KaggleWorkerError(f"Failed to invoke Kaggle CLI during {phase}: {exc}") from exc

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if proc.returncode != 0 or (phase == "push" and "kernel push error" in combined.lower()):
        raise KaggleWorkerError(
            f"Kaggle CLI {phase} failed with exit code {proc.returncode}: {combined}"
        )
    return combined


def verify_batch_result(batch: dict[str, Any], result: Any) -> dict[str, Any]:
    """Verify result JSON structure, source SHA-256 correlation, and timing invariants."""
    if not isinstance(result, dict):
        raise KaggleWorkerError("result.json root must be a JSON object")
    if result.get("batch_id") != batch.get("batch_id"):
        raise KaggleWorkerError(
            f"batch_id mismatch: expected {batch.get('batch_id')!r}, got {result.get('batch_id')!r}"
        )
    if not isinstance(result.get("environment"), dict):
        raise KaggleWorkerError("result.environment must be an object")

    elapsed = result.get("elapsed_seconds")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise KaggleWorkerError(f"invalid batch elapsed_seconds: {elapsed!r}")

    expected_cases = batch["cases"]
    actual_results = result.get("results")
    if not isinstance(actual_results, list):
        raise KaggleWorkerError("result.results must be a list")
    if len(actual_results) != len(expected_cases):
        raise KaggleWorkerError(
            f"result count mismatch: expected {len(expected_cases)}, got {len(actual_results)}"
        )

    for idx, (expected_case, actual_case) in enumerate(zip(expected_cases, actual_results)):
        if not isinstance(actual_case, dict):
            raise KaggleWorkerError(f"result[{idx}] must be an object")
        if actual_case.get("case_id") != expected_case.get("case_id"):
            raise KaggleWorkerError(
                f"result[{idx}].case_id mismatch: expected {expected_case.get('case_id')!r}, "
                f"got {actual_case.get('case_id')!r}"
            )
        if actual_case.get("task_id") != expected_case.get("task_id"):
            raise KaggleWorkerError(
                f"result[{idx}].task_id mismatch: expected {expected_case.get('task_id')!r}, "
                f"got {actual_case.get('task_id')!r}"
            )

        candidate_source = expected_case.get("candidate_source")
        expected_sha = (
            hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
            if isinstance(candidate_source, str)
            else ""
        )
        if actual_case.get("source_sha256") != expected_sha:
            raise KaggleWorkerError(
                f"result[{idx}].source_sha256 mismatch: expected {expected_sha!r}, "
                f"got {actual_case.get('source_sha256')!r}"
            )

        status = actual_case.get("status")
        if status not in VALID_STATUSES:
            raise KaggleWorkerError(f"result[{idx}].status invalid: {status!r}")

        samples = actual_case.get("timing_samples_ms")
        median_ms = actual_case.get("median_ms")
        if not isinstance(samples, list):
            raise KaggleWorkerError(f"result[{idx}].timing_samples_ms must be a list")

        for s_idx, sample in enumerate(samples):
            if (
                isinstance(sample, bool)
                or not isinstance(sample, (int, float))
                or not math.isfinite(sample)
                or sample <= 0.0
            ):
                raise KaggleWorkerError(
                    f"result[{idx}].timing_samples_ms[{s_idx}] invalid: {sample!r}"
                )

        has_benchmark = expected_case.get("benchmark_command") is not None
        if status == "correct" and has_benchmark:
            if not samples:
                raise KaggleWorkerError(f"result[{idx}] correct benchmark missing timing samples")
            if (
                isinstance(median_ms, bool)
                or not isinstance(median_ms, (int, float))
                or not math.isfinite(median_ms)
                or median_ms <= 0.0
            ):
                raise KaggleWorkerError(f"result[{idx}].median_ms invalid: {median_ms!r}")
        else:
            if samples or median_ms is not None:
                raise KaggleWorkerError(
                    f"result[{idx}] unexpected timing data for status={status!r}, "
                    f"has_benchmark={has_benchmark}"
                )

    return result


def _locate_result_json(output_dir: Path) -> Path:
    root = output_dir.resolve()
    direct = root / "result.json"
    if direct.is_file() and not direct.is_symlink():
        return direct
    for candidate in sorted(root.rglob("result.json")):
        if candidate.is_symlink():
            continue
        resolved = candidate.resolve()
        if resolved.is_relative_to(root) and resolved.is_file():
            return resolved
    raise KaggleWorkerError(f"result.json not found in kernel output directory {output_dir}")


def _validate_deadline_args(timeout_seconds: int | float, poll_seconds: float) -> None:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be positive")
    if (
        isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not math.isfinite(poll_seconds)
        or poll_seconds < 0
    ):
        raise ValueError("poll_seconds must be non-negative")


def _wait_and_collect(
    batch: dict[str, Any],
    output_dir: Path,
    kernel_id: str,
    deadline: float,
    timeout_seconds: int | float,
    poll_seconds: float,
) -> dict[str, Any]:
    while True:
        status_output = _run_kaggle_cli(
            ["kernels", "status", kernel_id],
            timeout_seconds=_remaining_timeout(deadline, 30.0, "status"),
            phase="status",
        )
        status = parse_kernel_status(status_output)
        if status in _TERMINAL_SUCCESS_STATUSES:
            break
        if status in _TERMINAL_FAILURE_STATUSES:
            raise KaggleWorkerError(
                f"Kaggle kernel {kernel_id} failed with status {status!r}: {status_output}"
            )
        if status not in _ACTIVE_STATUSES:
            raise KaggleWorkerError(
                f"Kaggle kernel {kernel_id} returned unknown status {status!r}: {status_output}"
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise KaggleTimeoutError(
                f"Kaggle kernel {kernel_id} did not complete within {timeout_seconds}s"
            )
        if poll_seconds > 0:
            time.sleep(min(float(poll_seconds), remaining))

    output_dir.mkdir(parents=True, exist_ok=True)
    _run_kaggle_cli(
        ["kernels", "output", kernel_id, "-p", str(output_dir)],
        timeout_seconds=_remaining_timeout(deadline, 120.0, "output"),
        phase="output",
    )

    result_path = _locate_result_json(output_dir)
    try:
        parsed = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KaggleWorkerError(f"Failed to parse {result_path}: {exc}") from exc

    return verify_batch_result(batch, parsed)


def submit_and_wait(
    batch: dict[str, Any],
    work_dir: Path,
    kernel_id: str,
    timeout_seconds: int = 900,
    accelerator: str = DEFAULT_ACCELERATOR,
    poll_seconds: float = 15,
) -> dict[str, Any]:
    """Package, push to Kaggle, poll until completion within deadline, and verify result.json."""
    _validate_deadline_args(timeout_seconds, poll_seconds)
    _validate_batch_schema(batch)
    validate_kernel_id(kernel_id)

    deadline = time.monotonic() + float(timeout_seconds)
    work_path = Path(work_dir)
    pkg_dir = work_path / "package"
    output_dir = work_path / "output"

    package_batch(batch, pkg_dir, kernel_id, accelerator=accelerator)

    push_args = [
        "kernels",
        "push",
        "-p",
        str(pkg_dir),
        "--timeout",
        str(int(math.ceil(timeout_seconds))),
    ]
    if accelerator:
        push_args.extend(["--accelerator", accelerator])

    _run_kaggle_cli(
        push_args,
        timeout_seconds=_remaining_timeout(deadline, 60.0, "push"),
        phase="push",
    )

    return _wait_and_collect(
        batch=batch,
        output_dir=output_dir,
        kernel_id=kernel_id,
        deadline=deadline,
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
    )


def resume_and_wait(
    batch: dict[str, Any],
    work_dir: Path,
    kernel_id: str,
    timeout_seconds: int = 900,
    poll_seconds: float = 15,
) -> dict[str, Any]:
    """Poll an existing Kaggle kernel via status/output only (no repeat push)."""
    _validate_deadline_args(timeout_seconds, poll_seconds)
    _validate_batch_schema(batch)
    validate_kernel_id(kernel_id)

    deadline = time.monotonic() + float(timeout_seconds)
    output_dir = Path(work_dir) / "output"
    return _wait_and_collect(
        batch=batch,
        output_dir=output_dir,
        kernel_id=kernel_id,
        deadline=deadline,
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
    )
