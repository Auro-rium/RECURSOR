"""Pinned ComputeEval 2026.1 tasks, with a CUDA-event timing adaptation."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a7010c15104402ea085e66baf845c60cd0f9991e"
ARCHIVE = "2026-1-problems.tar.gz"
URL = f"https://raw.githubusercontent.com/NVIDIA/compute-eval/{COMMIT}/data/releases/{ARCHIVE}"
SHA256 = "f5c656daffea59c7212ddda7fb2204edee9f2aa06316d58dac8597381b9c3ee8"
SCHEMA_VERSION = 2
SUITE_VERSION = "v2"
SMOKE_TASK_ID = "CUDA/102"
HARDWARE_TARGET = {
    "gpu": "NVIDIA Tesla T4",
    "accelerator": "NvidiaTeslaT4",
    "compute_capability": "7.5",
    "sm": "7.5",
    "cuda_toolkit": "13.0",
}
FAMILIES = {
    "memory_layout": ([185, 207, 115], [172, 22]),
    "reductions": ([134, 189, 90], [136, 99]),
    "tiled_numerics": ([168, 120, 14], [126, 106]),
    "stencils": ([121, 231, 20], [124, 114]),
}
EXPECTED_DIFFICULTIES = {
    "CUDA/185": "hard",
    "CUDA/207": "hard",
    "CUDA/115": "medium",
    "CUDA/172": "hard",
    "CUDA/22": "medium",
    "CUDA/134": "hard",
    "CUDA/189": "hard",
    "CUDA/90": "medium",
    "CUDA/136": "hard",
    "CUDA/99": "medium",
    "CUDA/168": "hard",
    "CUDA/120": "hard",
    "CUDA/14": "medium",
    "CUDA/126": "hard",
    "CUDA/106": "medium",
    "CUDA/121": "hard",
    "CUDA/231": "hard",
    "CUDA/20": "medium",
    "CUDA/124": "hard",
    "CUDA/114": "medium",
}
STREAM_TASKS = {185, 207, 172, 134, 168, 120, 126, 121, 231, 124, 115, 90, 99}
TIMING_POLICY = "30 CUDA-event samples per benchmark iteration on its launch stream; existing warmup retained; benchmark region includes any original per-iteration reset/copy operations."
REGION = re.compile(
    r'nvtxRangePushA\(\s*"bench_region"\s*\)\s*;\s*'
    r"for\s*\(\s*int\s+(?P<var>[A-Za-z_]\w*)\s*=\s*0\s*;\s*"
    r"(?P=var)\s*<\s*[^;]+;\s*"
    r"(?:\+\+\s*(?P=var)|(?P=var)\s*\+\+)\s*\)\s*\{"
)
_RANGE_POP_RE = re.compile(r"nvtxRangePop\s*\(\s*\)\s*;")


def archive_path(root: Path = ROOT) -> Path:
    path = root / "runs/upstream" / ARCHIVE
    bundled = root / "benchmarks/upstream" / ARCHIVE
    if not path.exists() and bundled.is_file():
        path = bundled
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("ComputeEval archive checksum mismatch")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("ComputeEval archive checksum mismatch")
    return path


def load_tasks(root: Path = ROOT) -> dict[str, dict]:
    with tarfile.open(archive_path(root), "r:gz") as tar:
        member = tar.extractfile("problems.jsonl")
        if member is None:
            raise ValueError("Archive has no problems.jsonl")
        problems = {p["task_id"]: p for p in map(json.loads, member)}
    return problems


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_RANGE_PUSH_RE = re.compile(r'nvtxRangePushA\(\s*"bench_region"\s*\)\s*;')


def adapt_test(text: str, task_number: int) -> str:
    """Keep original correctness path; instrument only the known benchmark loop."""
    if not _RANGE_PUSH_RE.search(text):
        return text
    matches = list(REGION.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"Unsupported timing region for CUDA/{task_number}")
    match = matches[0]
    loop_var = match.group("var")
    pop_match = _RANGE_POP_RE.search(text, match.end())
    if pop_match is None:
        raise ValueError("Unterminated benchmark region")
    close = pop_match.start()
    close_end = pop_match.end()
    # The pinned dataset has one canonical for-loop region per selected task.
    depth = 1
    end = match.end()
    while end < close and depth:
        depth += int(text[end] == "{") - int(text[end] == "}")
        end += 1
    if depth or end > close:
        raise ValueError("Unbalanced benchmark loop")
    body = text[match.end():end - 1]
    stream = "stream" if task_number in STREAM_TASKS else "0"
    before = f"""
    recursor_check(cudaDeviceSynchronize());
    cudaEvent_t recursor_start, recursor_end;
    recursor_check(cudaEventCreate(&recursor_start));
    recursor_check(cudaEventCreate(&recursor_end));
    for (int {loop_var} = 0; {loop_var} < 30; ++{loop_var}) {{
        recursor_check(cudaEventRecord(recursor_start, {stream}));
"""
    after = f"""
        recursor_check(cudaGetLastError());
        recursor_check(cudaEventRecord(recursor_end, {stream}));
        recursor_check(cudaEventSynchronize(recursor_end));
        float recursor_ms = 0;
        recursor_check(cudaEventElapsedTime(&recursor_ms, recursor_start, recursor_end));
        std::printf("RECURSOR_TIMING_MS=%.9f\\n", recursor_ms);
    }}
    recursor_check(cudaEventDestroy(recursor_start));
    recursor_check(cudaEventDestroy(recursor_end));
"""
    changed = text[:match.start()] + before + body + after + text[end:close] + text[close_end:]
    changed = re.sub(r"^\s*#include\s*<nvtx3/nvToolsExt\.h>\s*$", "", changed, flags=re.MULTILINE)
    helper = """#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
static void recursor_check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA event adapter: %s\\n", cudaGetErrorString(e));
        std::exit(91);
    }
}
"""
    return helper + changed


def validate_manifest_difficulties(tasks: list[dict]) -> dict[str, dict[str, int]]:
    """Validate RECURSOR-20 v2 split and difficulty counts against HARD_SUITE.md."""
    if len(tasks) != 20:
        raise ValueError(f"Expected 20 tasks in manifest, got {len(tasks)}")
    if any(t["task_id"] == SMOKE_TASK_ID for t in tasks):
        raise ValueError(f"{SMOKE_TASK_ID} is smoke-only and must not be in the 20-task suite")

    by_split = {
        "development": {"hard": 0, "medium": 0},
        "heldout": {"hard": 0, "medium": 0},
    }
    by_family: dict[tuple[str, str], dict[str, int]] = {}
    for entry in tasks:
        task_id = entry["task_id"]
        split = entry["split"]
        family = entry["family"]
        difficulty = entry.get("difficulty")
        if split not in by_split:
            raise ValueError(f"Invalid split {split!r} for {task_id}")
        if difficulty not in ("hard", "medium"):
            raise ValueError(f"Invalid difficulty {difficulty!r} for {task_id}")
        if EXPECTED_DIFFICULTIES.get(task_id) != difficulty:
            raise ValueError(
                f"Task {task_id} difficulty {difficulty!r} != expected {EXPECTED_DIFFICULTIES.get(task_id)!r}"
            )
        by_split[split][difficulty] += 1
        fam_counts = by_family.setdefault((family, split), {"hard": 0, "medium": 0})
        fam_counts[difficulty] += 1

    if by_split["development"] != {"hard": 8, "medium": 4}:
        raise ValueError(f"Invalid development difficulty counts: {by_split['development']}")
    if by_split["heldout"] != {"hard": 4, "medium": 4}:
        raise ValueError(f"Invalid heldout difficulty counts: {by_split['heldout']}")
    for family in FAMILIES:
        if by_family.get((family, "development")) != {"hard": 2, "medium": 1}:
            raise ValueError(f"Invalid development difficulty counts for {family}: {by_family.get((family, 'development'))}")
        if by_family.get((family, "heldout")) != {"hard": 1, "medium": 1}:
            raise ValueError(f"Invalid heldout difficulty counts for {family}: {by_family.get((family, 'heldout'))}")

    return {
        "total": {"hard": 12, "medium": 8},
        "development": by_split["development"],
        "heldout": by_split["heldout"],
    }


def build_manifest(root: Path = ROOT) -> dict:
    """Build and validate the RECURSOR-20 v2 manifest from the pinned ComputeEval archive."""
    source = load_tasks(root)
    tasks = []
    for family, (development, heldout) in FAMILIES.items():
        for split, numbers in (("development", development), ("heldout", heldout)):
            for number in numbers:
                task_id = f"CUDA/{number}"
                problem = source[task_id]
                assert problem["group"] == "cuda-kernels"
                assert problem["benchmark_command"] == "./test.out --perf"
                assert problem["test_command"] == "./test.out"
                assert len(problem["baseline_solution"]["files"]) == 1
                assert problem["baseline_solution"]["files"][0]["path"] == "solution.cu"
                metadata = problem["metadata"]
                difficulty = str(metadata["difficulty"]).strip().lower()
                # The pinned ComputeEval records have prompts, rather than title fields.
                title = {
                    185: "Bank-conflict-aware logarithm lookup",
                    207: "Vectorized bitwise element computation",
                    115: "Coalesced odd/even separation",
                    172: "Occupancy-aware pairwise distances",
                    22: "Tiled matrix transpose",
                    134: "Warp-level moving-energy reduction",
                    189: "Cooperative parallel prefix sum",
                    90: "Shared-memory dot product",
                    136: "Grid-stride maximum reduction",
                    99: "Hierarchical L2 norm",
                    168: "Batched 32x32 matrix multiplication",
                    120: "Smith-Waterman sequence alignment",
                    14: "Shared-memory matrix multiplication",
                    126: "Sparse CSR matrix-vector multiplication",
                    106: "Kronecker matrix product",
                    121: "Red-black Gauss-Seidel Poisson solver",
                    231: "201-tap Gaussian convolution",
                    20: "One-dimensional stencil",
                    124: "Two-dimensional wave propagation",
                    114: "Shared-memory bilinear interpolation",
                }[number]
                tests = [{"path": f["path"], "content": adapt_test(f["content"], number)} for f in problem["test_files"]]
                assert sum("RECURSOR_TIMING_MS" in f["content"] for f in tests) == 1
                tasks.append(
                    {
                        "task_id": task_id,
                        "title": title,
                        "family": family,
                        "split": split,
                        "difficulty": difficulty,
                        "tags": metadata["tags"],
                        "min_cuda_toolkit": problem["min_cuda_toolkit"],
                        "source_digest": digest(problem),
                        "adapted_test_digest": digest(tests),
                        "build_command": problem["build_command"],
                    }
                )
    difficulty_summary = validate_manifest_difficulties(tasks)
    return {
        "schema_version": SCHEMA_VERSION,
        "version": SUITE_VERSION,
        "name": "RECURSOR-20 v2 (ComputeEval-derived)",
        "upstream_commit": COMMIT,
        "upstream_archive_sha256": SHA256,
        "hardware_target": dict(HARDWARE_TARGET),
        "smoke_task_id": SMOKE_TASK_ID,
        "difficulty_summary": difficulty_summary,
        "timing_policy": TIMING_POLICY,
        "tasks": tasks,
    }


def prepare(root: Path = ROOT) -> dict:
    manifest = build_manifest(root)
    out = root / "benchmarks/manifest.json"
    qual = root / "benchmarks/qualification_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing != manifest:
            if qual.exists() and json.loads(qual.read_text(encoding="utf-8")) == existing:
                out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                return manifest
            raise ValueError(
                "Existing manifest differs from active v2 manifest and does not match archived qualification_manifest.json; preserve frozen task selection"
            )
        return manifest
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def qualification_reusable_ids(new_manifest: dict, old_manifest: dict) -> list[str]:
    """Return task_ids whose source, adapted test, and build command exactly match the old manifest."""
    if (
        "upstream_commit" in new_manifest
        and "upstream_commit" in old_manifest
        and new_manifest["upstream_commit"] != old_manifest["upstream_commit"]
    ):
        return []
    if (
        "upstream_archive_sha256" in new_manifest
        and "upstream_archive_sha256" in old_manifest
        and new_manifest["upstream_archive_sha256"] != old_manifest["upstream_archive_sha256"]
    ):
        return []

    old_by_id = {t["task_id"]: t for t in old_manifest.get("tasks", [])}
    reusable: list[str] = []
    for entry in new_manifest.get("tasks", []):
        task_id = entry["task_id"]
        prev = old_by_id.get(task_id)
        if prev is None:
            continue
        if (
            isinstance(entry.get("source_digest"), str)
            and entry["source_digest"]
            and entry.get("source_digest") == prev.get("source_digest")
            and isinstance(entry.get("adapted_test_digest"), str)
            and entry["adapted_test_digest"]
            and entry.get("adapted_test_digest") == prev.get("adapted_test_digest")
            and isinstance(entry.get("build_command"), str)
            and entry["build_command"]
            and entry.get("build_command") == prev.get("build_command")
        ):
            reusable.append(task_id)
    return reusable


def _render_prompt(task_id: str, root: Path = ROOT) -> str:
    p = load_tasks(root)[task_id]
    headers = "\n\n".join(f"File: {f['path']}\n{f['content']}" for f in p["context_files"])
    return f"""Implement the CUDA task below in a complete solution.cu source file.
Return only CUDA C++ source. Use the provided header contract. Focus on correct math,
bounds handling, and compatibility with CUDA 13.0 / NVIDIA T4 (SM 7.5).
Do not define main(), access files or network, or print any output. Avoid external
dependencies except CUDA standard headers and the contract headers.

{p['prompt']}

{headers}"""


def prompt_for(task_id: str, root: Path = ROOT, *, allow_smoke: bool = False) -> str:
    """Only model-visible prompt and contract files, never tests or references."""
    manifest = prepare(root)
    selected = next((t for t in manifest["tasks"] if t["task_id"] == task_id), None)
    if selected is not None:
        if selected["split"] != "development":
            raise ValueError("Task is not in development split")
        return _render_prompt(task_id, root)
    if allow_smoke and task_id == SMOKE_TASK_ID:
        return _render_prompt(task_id, root)
    raise ValueError("Task is not in development split")


def smoke_prompt(task_id: str = SMOKE_TASK_ID, root: Path = ROOT) -> str:
    """Return the model-visible prompt for the smoke-only task outside the 20-task suite."""
    if task_id != SMOKE_TASK_ID:
        raise ValueError(f"Smoke suite targets {SMOKE_TASK_ID}, got {task_id!r}")
    return prompt_for(task_id, root=root, allow_smoke=True)


def candidate_case(task_id: str, case_id: str, source: str, root: Path = ROOT, *, allow_smoke: bool = False) -> dict:
    manifest = prepare(root)
    allowed_ids = {t["task_id"] for t in manifest["tasks"]}
    if task_id not in allowed_ids and not (allow_smoke and task_id == SMOKE_TASK_ID):
        raise ValueError("Task is outside the frozen manifest")
    p = load_tasks(root)[task_id]
    number = int(task_id.split("/")[1])
    return {"case_id": case_id, "task_id": task_id, "candidate_source": source,
            "context_files": p["context_files"],
            "test_files": [{"path": f["path"], "content": adapt_test(f["content"], number)} for f in p["test_files"]],
            "build_command": p["build_command"] + " -arch=native",
            "test_command": p["test_command"], "benchmark_command": p["benchmark_command"],
            "timeout_seconds": int(p["timeout_seconds"])}


def reference_cases(root: Path = ROOT) -> list[dict]:
    tasks = load_tasks(root)
    return [candidate_case(entry["task_id"], "reference-" + entry["task_id"].split("/")[1],
                           tasks[entry["task_id"]]["baseline_solution"]["files"][0]["content"], root)
            for entry in prepare(root)["tasks"]]


def smoke_cases(generated_source: str, root: Path = ROOT) -> list[dict]:
    task_id = SMOKE_TASK_ID
    broken = '#include "k_backgroundSubtraction.h"\n__global__ void k_backgroundSubtraction(float* a,float* b,float* c,int n) { this_is_not_valid_cuda; }'
    incorrect = '#include "k_backgroundSubtraction.h"\n__global__ void k_backgroundSubtraction(float* a,float* b,float* c,int n) { int i=blockIdx.x*blockDim.x+threadIdx.x; if (i<n) c[i]=12345.f; }'
    return [candidate_case(task_id, "broken", broken, root, allow_smoke=True),
            candidate_case(task_id, "incorrect", incorrect, root, allow_smoke=True),
            candidate_case(task_id, "generated", generated_source, root, allow_smoke=True)]
