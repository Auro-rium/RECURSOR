"""Self-contained GPU batch runner for RECURSOR.

Executes trusted CUDA benchmark cases in isolated per-case directories using
Python stdlib only, with no shell evaluation, strict path/argv/source checks,
correctness-first execution, and RECURSOR_TIMING_MS extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any

VALID_STATUSES = frozenset({"compile_error", "incorrect", "correct", "timeout", "error"})

_TIMING_LINE_RE = re.compile(r"^\s*RECURSOR_TIMING_MS\s*=\s*(\S+)\s*$", re.MULTILINE)
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9]+(?:\.[0-9]+)*)(?:,\s*(V[0-9.]+))?")

_DISALLOWED_INCLUDE_HEADERS = (
    "fstream",
    "filesystem",
    "fcntl.h",
    "dirent.h",
    "sys/stat.h",
    "unistd.h",
    "spawn.h",
    "sys/wait.h",
    "dlfcn.h",
    "sys/ptrace.h",
    "sys/socket.h",
    "netinet/in.h",
    "arpa/inet.h",
    "netdb.h",
)

_DISALLOWED_HEADER_PREFIXES = (
    "netinet/",
    "curl/",
)

_INCLUDE_DIRECTIVE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)
_PREPROCESSOR_BANNED_RE = re.compile(r"^\s*#\s*(include_next|embed)\b", re.MULTILINE)

_DISALLOWED_CALL_RE = re.compile(
    r"\b("
    r"fopen|freopen|fdopen|fclose|fread|fwrite|fseek|ftell|tmpfile|mkstemp|mkdtemp|"
    r"open|openat|creat|unlink|rmdir|mkdir|chmod|chown|opendir|readdir|"
    r"system|popen|pclose|fork|vfork|clone|execve|execl|execle|execlp|"
    r"execv|execvp|execvpe|posix_spawn|posix_spawnp|dlopen|dlsym|kill|ptrace|"
    r"socket|connect|bind|listen|accept|sendto|recvfrom|sendmsg|recvmsg|getaddrinfo"
    r")\s*\("
)

_DISALLOWED_IDENT_RE = re.compile(
    r"\b(ifstream|ofstream|fstream|__asm__|__asm|asm)\b|std\s*::\s*filesystem\b"
)

_SECRET_ENV_SUBSTRINGS = (
    "KAGGLE",
    "BACKBOARD",
    "OPENAI",
    "ANTHROPIC",
    "GEMINI",
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
)

_DISALLOWED_NVCC_FLAGS = frozenset({"-ccbin", "--compiler-bindir"})
_NVCC_PATH_VALUE_FLAGS = frozenset({"-o", "-I", "-L", "-isystem", "-include", "--include-path"})
_NVCC_SHORT_ATTACHED_PATH_FLAGS = ("-o", "-I", "-L")


def _strip_comments_and_strings(source: str) -> tuple[str, str]:
    """Return (no_comments, no_comments_or_strings) preserving line boundaries."""
    no_comments: list[str] = []
    code_only: list[str] = []
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            no_comments.append(" ")
            code_only.append(" ")
            continue

        if ch == "/" and nxt == "*":
            i += 2
            while i < n - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    no_comments.append("\n")
                    code_only.append("\n")
                i += 1
            i += 2
            no_comments.append(" ")
            code_only.append(" ")
            continue

        if ch == "'" and i > 0 and source[i - 1] in "0123456789abcdefABCDEF" and not (
            i >= 2 and source[i - 2 : i] == "u8"
        ):
            no_comments.append(ch)
            code_only.append(ch)
            i += 1
            continue

        if ch in ('"', "'"):
            quote = ch
            no_comments.append(ch)
            code_only.append(ch)
            i += 1
            while i < n:
                c = source[i]
                no_comments.append(c)
                if c == "\n":
                    code_only.append("\n")
                if c == "\\" and i + 1 < n:
                    i += 1
                    no_comments.append(source[i])
                    i += 1
                    continue
                i += 1
                if c == quote:
                    break
            code_only.append(quote)
            continue

        no_comments.append(ch)
        code_only.append(ch)
        i += 1

    return "".join(no_comments), "".join(code_only)


def _is_unsafe_include_target(target: str) -> bool:
    normalized = target.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or normalized.startswith("~"):
        return True
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        return True
    if normalized in _DISALLOWED_INCLUDE_HEADERS:
        return True
    return any(normalized.startswith(prefix) for prefix in _DISALLOWED_HEADER_PREFIXES)


def validate_candidate_source(source: str) -> list[str]:
    """Validate candidate CUDA source against basic host/process/network/asm policy."""
    if not isinstance(source, str) or not source.strip():
        return ["candidate_source must be a non-empty string"]

    violations: list[str] = []
    no_comments, code_only = _strip_comments_and_strings(source)

    for match in _PREPROCESSOR_BANNED_RE.finditer(no_comments):
        violations.append(f"disallowed preprocessor directive #{match.group(1)}")

    for match in _INCLUDE_DIRECTIVE_RE.finditer(no_comments):
        target = match.group(2)
        if _is_unsafe_include_target(target):
            violations.append(f"disallowed include target {target!r}")

    for match in _DISALLOWED_CALL_RE.finditer(code_only):
        violations.append(f"disallowed host/process/network call {match.group(1)}()")

    for match in _DISALLOWED_IDENT_RE.finditer(code_only):
        violations.append(f"disallowed identifier or inline asm {match.group(0)!r}")

    return sorted(set(violations))


def safe_relative_path(raw_path: str) -> PurePosixPath:
    """Validate and normalize a relative POSIX path inside a case directory."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("path must be a non-empty string")
    if "\x00" in raw_path:
        raise ValueError("path contains NUL byte")
    if "\\" in raw_path:
        raise ValueError(f"backslash not permitted in path: {raw_path!r}")
    if raw_path.startswith("/") or raw_path.startswith("~"):
        raise ValueError(f"absolute or home path not permitted: {raw_path!r}")
    if len(raw_path) >= 2 and raw_path[1] == ":" and raw_path[0].isalpha():
        raise ValueError(f"drive-qualified path not permitted: {raw_path!r}")

    posix = PurePosixPath(raw_path)
    if posix.is_absolute():
        raise ValueError(f"absolute path not permitted: {raw_path!r}")
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"unsafe path components in {raw_path!r}")
    return posix


def resolve_case_path(case_dir: Path, raw_path: str) -> Path:
    """Resolve a safe relative path strictly within case_dir without symlink escape."""
    rel = safe_relative_path(raw_path)
    root = case_dir.resolve()
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink path component not permitted: {raw_path!r}")
    resolved = current.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"path escapes case directory: {raw_path!r}")
    return current


def _validate_non_path_token(token: str) -> None:
    if "\x00" in token:
        raise ValueError("argv token contains NUL byte")
    if token.startswith("/") or token.startswith("~") or "\\" in token:
        raise ValueError(f"unsafe path-like argv token: {token!r}")
    if ".." in token.replace("\\", "/").split("/"):
        raise ValueError(f"path traversal in argv token: {token!r}")


def _split_command(command: str | list[str]) -> list[str]:
    if isinstance(command, str):
        tokens = shlex.split(command, posix=True)
    elif isinstance(command, list) and all(isinstance(t, str) for t in command):
        tokens = list(command)
    else:
        raise ValueError("command must be a string or list of strings")
    if not tokens:
        raise ValueError("command cannot be empty")
    return tokens


def _expand_glob_token(pattern: str, case_dir: Path) -> list[str]:
    if "\x00" in pattern or "\\" in pattern:
        raise ValueError(f"unsafe glob pattern: {pattern!r}")
    if pattern.startswith("/") or pattern.startswith("~"):
        raise ValueError(f"absolute glob pattern not permitted: {pattern!r}")
    parts = PurePosixPath(pattern).parts
    if not parts or any(part in ("", "..") for part in parts):
        raise ValueError(f"unsafe glob pattern components: {pattern!r}")

    root = case_dir.resolve()
    matches: list[str] = []
    for match in sorted(case_dir.glob(pattern)):
        resolved = match.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError(f"glob match escapes case directory: {match}")
        matches.append(resolved.relative_to(root).as_posix())
    if not matches:
        raise ValueError(f"glob pattern matched no files: {pattern!r}")
    return matches


def prepare_build_argv(command: str | list[str], case_dir: Path) -> list[str]:
    """Parse, validate, and glob-expand an nvcc build command without shell evaluation."""
    tokens = _split_command(command)
    if tokens[0] != "nvcc":
        raise ValueError(f"disallowed build executable: {tokens[0]!r}")

    argv = ["nvcc"]
    expect_path = False

    for token in tokens[1:]:
        if "\x00" in token:
            raise ValueError("argv token contains NUL byte")

        if expect_path:
            rel = safe_relative_path(token)
            resolve_case_path(case_dir, rel.as_posix())
            argv.append(rel.as_posix())
            expect_path = False
            continue

        if token in _DISALLOWED_NVCC_FLAGS or any(
            token.startswith(f"{flag}=") for flag in _DISALLOWED_NVCC_FLAGS
        ):
            raise ValueError(f"disallowed nvcc flag: {token!r}")

        if token in _NVCC_PATH_VALUE_FLAGS:
            argv.append(token)
            expect_path = True
            continue

        if token.startswith("-"):
            attached = next((f for f in _NVCC_SHORT_ATTACHED_PATH_FLAGS if token.startswith(f)), None)
            if attached is not None and len(token) > len(attached):
                path_part = token[len(attached) :]
                rel = safe_relative_path(path_part)
                resolve_case_path(case_dir, rel.as_posix())
                argv.append(f"{attached}{rel.as_posix()}")
                continue
            if "=" in token:
                _, value = token.split("=", 1)
                _validate_non_path_token(value)
            else:
                _validate_non_path_token(token)
            argv.append(token)
            continue

        if any(ch in token for ch in "*?["):
            argv.extend(_expand_glob_token(token, case_dir))
        else:
            rel = safe_relative_path(token)
            resolve_case_path(case_dir, rel.as_posix())
            argv.append(rel.as_posix())

    if expect_path:
        raise ValueError("build command ends with flag expecting a path")
    if not any(t.startswith(("--ptxas-options", "-Xptxas")) for t in argv[1:]):
        argv.append("--ptxas-options=-v")
    return argv


_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem", re.IGNORECASE)
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)


def parse_ptxas_info(compile_log: str) -> dict[str, int] | None:
    """Parse max registers/thread, static smem bytes, and lmem spill bytes from ptxas -v output."""
    if not compile_log:
        return None
    regs = [int(m.group(1)) for m in _PTXAS_REGS_RE.finditer(compile_log)]
    smem = [int(m.group(1)) for m in _PTXAS_SMEM_RE.finditer(compile_log)]
    spills = [(int(m.group(1)), int(m.group(2))) for m in _PTXAS_SPILL_RE.finditer(compile_log)]
    if not regs and not smem and not spills:
        return None
    spill_stores = max((s[0] for s in spills), default=0)
    spill_loads = max((s[1] for s in spills), default=0)
    return {
        "registers_per_thread": max(regs, default=0),
        "smem_bytes": max(smem, default=0),
        "spill_bytes": max((s[0] + s[1] for s in spills), default=0),
        "spill_stores_bytes": spill_stores,
        "spill_loads_bytes": spill_loads,
    }


def prepare_runner_argv(command: str | list[str]) -> list[str]:
    """Parse and validate a ./test.out command without shell evaluation."""
    tokens = _split_command(command)
    if tokens[0] != "./test.out":
        raise ValueError(f"disallowed execution executable: {tokens[0]!r}")

    argv = ["./test.out"]
    for token in tokens[1:]:
        _validate_non_path_token(token)
        if any(ch in token for ch in "*?["):
            raise ValueError(f"glob not permitted in execution argv: {token!r}")
        argv.append(token)
    return argv


def parse_timing_samples(output: str) -> list[float]:
    """Extract finite positive RECURSOR_TIMING_MS values from benchmark output."""
    samples: list[float] = []
    for match in _TIMING_LINE_RE.finditer(output):
        raw_val = match.group(1)
        try:
            value = float(raw_val)
        except ValueError as exc:
            raise ValueError(f"invalid RECURSOR_TIMING_MS value: {raw_val!r}") from exc
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"non-finite or non-positive RECURSOR_TIMING_MS value: {raw_val!r}")
        samples.append(value)
    return samples


def _sanitized_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(secret in upper for secret in _SECRET_ENV_SUBSTRINGS):
            continue
        env[key] = value
    return env


def _format_process_log(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    parts: list[str] = []
    for chunk in (stdout, stderr):
        if chunk is None:
            continue
        text = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def _run_subprocess(
    argv: list[str],
    cwd: Path,
    timeout_seconds: float,
    env: dict[str, str],
) -> tuple[int | None, str, bool]:
    """Execute argv with shell=False and return (exit_code, combined_log, timed_out)."""
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        return completed.returncode, _format_process_log(completed.stdout, completed.stderr), False
    except subprocess.TimeoutExpired as exc:
        partial = _format_process_log(exc.stdout, exc.stderr)
        suffix = f"Process timed out after {timeout_seconds}s"
        log = f"{partial}\n{suffix}".strip() if partial else suffix
        return None, log, True


def query_environment() -> dict[str, Any]:
    """Query actual GPU and nvcc environment without fabricating unavailable fields."""
    env_info: dict[str, Any] = {
        "gpu_name": None,
        "nvcc_version": None,
        "compute_capability": None,
        "driver_version": None,
        "gpu_memory": None,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    clean_env = _sanitized_env()

    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=15,
            env=clean_env,
        )
        if smi.returncode == 0:
            lines = [ln.strip() for ln in smi.stdout.splitlines() if ln.strip()]
            if lines:
                cols = [c.strip() for c in lines[0].split(",")]
                if len(cols) >= 1 and cols[0]:
                    env_info["gpu_name"] = cols[0]
                if len(cols) >= 2 and cols[1]:
                    env_info["compute_capability"] = cols[1]
                if len(cols) >= 3 and cols[2]:
                    env_info["driver_version"] = cols[2]
                if len(cols) >= 4 and cols[3]:
                    env_info["gpu_memory"] = cols[3]
                if len(lines) > 1:
                    env_info["gpu_count"] = len(lines)
        else:
            env_info["nvidia_smi_error"] = _format_process_log(smi.stdout, smi.stderr) or (
                f"exit code {smi.returncode}"
            )
    except (OSError, subprocess.SubprocessError) as exc:
        env_info["nvidia_smi_error"] = str(exc)

    try:
        nvcc = subprocess.run(
            ["nvcc", "--version"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=15,
            env=clean_env,
        )
        if nvcc.returncode == 0:
            raw = nvcc.stdout.strip()
            match = _NVCC_RELEASE_RE.search(raw)
            if match:
                version = match.group(1)
                if match.group(2):
                    version = f"{version} ({match.group(2)})"
                env_info["nvcc_version"] = version
            elif raw:
                env_info["nvcc_version"] = raw.splitlines()[-1].strip()
        else:
            env_info["nvcc_error"] = _format_process_log(nvcc.stdout, nvcc.stderr) or (
                f"exit code {nvcc.returncode}"
            )
    except (OSError, subprocess.SubprocessError) as exc:
        env_info["nvcc_error"] = str(exc)

    return env_info


def _write_case_files(
    case_dir: Path,
    candidate_source: str,
    context_files: list[dict[str, Any]],
    test_files: list[dict[str, Any]],
) -> None:
    for group_name, entries in (("context_files", context_files), ("test_files", test_files)):
        if not isinstance(entries, list):
            raise ValueError(f"{group_name} must be a list")
        for entry in entries:
            if not isinstance(entry, dict) or "path" not in entry or "content" not in entry:
                raise ValueError(f"invalid entry in {group_name}")
            if not isinstance(entry["content"], str):
                raise ValueError(f"file content in {group_name} must be a string")
            rel = safe_relative_path(entry["path"])
            if rel.as_posix() == "solution.cu":
                raise ValueError(f"{group_name} cannot overwrite solution.cu")
            dest = resolve_case_path(case_dir, rel.as_posix())
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(entry["content"], encoding="utf-8")

    solution_path = resolve_case_path(case_dir, "solution.cu")
    solution_path.write_text(candidate_source, encoding="utf-8")


def run_case(case: dict[str, Any], case_dir: Path) -> dict[str, Any]:
    """Run a single case inside an isolated case_dir and return its structured result."""
    started = time.monotonic()
    case_id = str(case.get("case_id", ""))
    task_id = str(case.get("task_id", ""))
    candidate_source = case.get("candidate_source", "")
    source_sha256 = (
        hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
        if isinstance(candidate_source, str)
        else ""
    )

    result: dict[str, Any] = {
        "case_id": case_id,
        "task_id": task_id,
        "source_sha256": source_sha256,
        "status": "error",
        "compile_exit_code": None,
        "test_exit_code": None,
        "benchmark_exit_code": None,
        "timing_samples_ms": [],
        "median_ms": None,
        "compile_log": "",
        "test_log": "",
        "benchmark_log": "",
        "elapsed_seconds": 0.0,
    }

    def finalize() -> dict[str, Any]:
        result["elapsed_seconds"] = round(time.monotonic() - started, 6)
        return result

    if not case_id or not task_id:
        result["compile_log"] = "case_id and task_id are required"
        return finalize()

    timeout_raw = case.get("timeout_seconds", 60)
    if not isinstance(timeout_raw, (int, float)) or timeout_raw <= 0:
        result["compile_log"] = f"invalid timeout_seconds: {timeout_raw!r}"
        return finalize()
    timeout_seconds = float(timeout_raw)

    violations = validate_candidate_source(candidate_source)
    if violations:
        result["compile_log"] = "Candidate source policy violation: " + "; ".join(violations)
        return finalize()

    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        _write_case_files(
            case_dir,
            candidate_source,
            case.get("context_files") or [],
            case.get("test_files") or [],
        )
        build_argv = prepare_build_argv(case["build_command"], case_dir)
        test_argv = prepare_runner_argv(case["test_command"])
        bench_cmd = case.get("benchmark_command")
        bench_argv = prepare_runner_argv(bench_cmd) if bench_cmd is not None else None
    except (KeyError, ValueError, OSError) as exc:
        result["compile_log"] = f"Case setup error: {exc}"
        return finalize()

    env = _sanitized_env()

    try:
        compile_rc, compile_log, compile_timed_out = _run_subprocess(
            build_argv, case_dir, timeout_seconds, env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result["compile_log"] = f"Compile execution failed: {exc}"
        return finalize()

    result["compile_exit_code"] = compile_rc
    result["compile_log"] = compile_log
    ptxas = parse_ptxas_info(compile_log)
    if ptxas is not None:
        result["ptxas"] = ptxas
    if compile_timed_out:
        result["status"] = "timeout"
        return finalize()
    if compile_rc != 0:
        result["status"] = "compile_error"
        return finalize()

    try:
        test_rc, test_log, test_timed_out = _run_subprocess(
            test_argv, case_dir, timeout_seconds, env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result["test_log"] = f"Test execution failed: {exc}"
        return finalize()

    result["test_exit_code"] = test_rc
    result["test_log"] = test_log
    if test_timed_out:
        result["status"] = "timeout"
        return finalize()
    if test_rc != 0:
        result["status"] = "incorrect"
        return finalize()

    if bench_argv is None:
        result["status"] = "correct"
        return finalize()

    try:
        bench_rc, bench_log, bench_timed_out = _run_subprocess(
            bench_argv, case_dir, timeout_seconds, env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result["benchmark_log"] = f"Benchmark execution failed: {exc}"
        return finalize()

    result["benchmark_exit_code"] = bench_rc
    result["benchmark_log"] = bench_log
    if bench_timed_out:
        result["status"] = "timeout"
        return finalize()
    if bench_rc != 0:
        result["status"] = "error"
        return finalize()

    try:
        samples = parse_timing_samples(bench_log)
    except ValueError as exc:
        result["benchmark_log"] = f"{bench_log}\nTiming parse error: {exc}".strip()
        result["status"] = "error"
        return finalize()

    if not samples:
        result["benchmark_log"] = f"{bench_log}\nNo RECURSOR_TIMING_MS samples reported".strip()
        result["status"] = "error"
        return finalize()

    result["timing_samples_ms"] = samples
    result["median_ms"] = float(statistics.median(samples))
    result["status"] = "correct"
    return finalize()


def _safe_dir_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return cleaned[:48] or "case"


def run_batch(batch: dict[str, Any], work_dir: Path | str | None = None) -> dict[str, Any]:
    """Execute a batch of cases in fresh per-case directories and return batch results."""
    if not isinstance(batch, dict):
        raise ValueError("batch must be a dict")
    batch_id = batch.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("batch.batch_id must be a non-empty string")
    cases = batch.get("cases")
    if not isinstance(cases, list):
        raise ValueError("batch.cases must be a list")

    batch_start = time.monotonic()
    environment = query_environment()
    results: list[dict[str, Any]] = []

    def _execute_in_root(root: Path) -> None:
        cases_root = root / "cases"
        cases_root.mkdir(parents=True, exist_ok=True)
        for idx, case in enumerate(cases):
            if not isinstance(case, dict):
                results.append(
                    {
                        "case_id": f"index-{idx}",
                        "task_id": "",
                        "source_sha256": "",
                        "status": "error",
                        "compile_exit_code": None,
                        "test_exit_code": None,
                        "benchmark_exit_code": None,
                        "timing_samples_ms": [],
                        "median_ms": None,
                        "compile_log": "case entry must be a dict",
                        "test_log": "",
                        "benchmark_log": "",
                        "elapsed_seconds": 0.0,
                    }
                )
                continue
            slug = _safe_dir_slug(str(case.get("case_id", f"case_{idx}")))
            case_dir = Path(tempfile.mkdtemp(prefix=f"{idx:04d}_{slug}_", dir=cases_root))
            results.append(run_case(case, case_dir))

    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="recursor_batch_") as tmp_dir:
            _execute_in_root(Path(tmp_dir))
    else:
        root_path = Path(work_dir)
        root_path.mkdir(parents=True, exist_ok=True)
        _execute_in_root(root_path)

    return {
        "batch_id": batch_id,
        "environment": environment,
        "results": results,
        "elapsed_seconds": round(time.monotonic() - batch_start, 6),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RECURSOR GPU batch runner")
    parser.add_argument("--batch", required=True, help="Path to input batch JSON file")
    parser.add_argument("--output", default="result.json", help="Path to write result JSON")
    parser.add_argument("--work-dir", default=None, help="Optional per-case workspace root")
    args = parser.parse_args(argv)

    batch_data = json.loads(Path(args.batch).read_text(encoding="utf-8"))
    result = run_batch(batch_data, work_dir=args.work_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


# --- CLI ENTRYPOINT ---
if __name__ == "__main__":
    raise SystemExit(main())
