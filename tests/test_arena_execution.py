"""Unit tests for recursor.arena.execution (mocked Kaggle CLI, no live calls)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor import benchmarks
from recursor.arena import execution as arena_execution  # noqa: E402
from recursor.kaggle_worker import KaggleWorkerError  # noqa: E402
from recursor.storage import BudgetExceededError, SourceIntegrityError, Store  # noqa: E402


def _build_synthetic_archive(root: Path) -> tuple[str, list[str], list[str]]:
    """Create a self-contained ComputeEval tar.gz archive in root for offline tests."""
    problems: list[dict] = []
    dev_ids: list[str] = []
    heldout_ids: list[str] = []

    for _family, (dev_nums, heldout_nums) in benchmarks.FAMILIES.items():
        for split, nums in (("development", dev_nums), ("heldout", heldout_nums)):
            for num in nums:
                task_id = f"CUDA/{num}"
                if split == "development":
                    dev_ids.append(task_id)
                else:
                    heldout_ids.append(task_id)
                prompt = (
                    f"Implement CUDA kernel for {task_id}."
                    if split == "development"
                    else f"HELDOUT_SECRET_PROMPT_{num}"
                )
                test_sentinel = (
                    f"// dev test {num}"
                    if split == "development"
                    else f"// HELDOUT_TEST_SENTINEL_{num}"
                )
                problems.append(
                    {
                        "task_id": task_id,
                        "group": "cuda-kernels",
                        "prompt": prompt,
                        "context_files": [
                            {"path": "include/contract.h", "content": f"#pragma once\nvoid run_{num}();\n"}
                        ],
                        "test_files": [
                            {
                                "path": "test/test_main.cu",
                                "content": (
                                    f"{test_sentinel}\n"
                                    "#include <nvtx3/nvToolsExt.h>\n"
                                    "int main() {\n"
                                    "    cudaStream_t stream = 0;\n"
                                    '    nvtxRangePushA("bench_region");\n'
                                    "    for (int i = 0; i < 5; ++i) {\n"
                                    "        (void)stream;\n"
                                    "    }\n"
                                    "    nvtxRangePop();\n"
                                    "    return 0;\n"
                                    "}\n"
                                ),
                            }
                        ],
                        "baseline_solution": {
                            "files": [
                                {
                                    "path": "solution.cu",
                                    "content": (
                                        '#include "include/contract.h"\n'
                                        f"__global__ void ref_{num}() {{}}\n"
                                        f"void run_{num}() {{ ref_{num}<<<1, 1>>>(); }}\n"
                                    ),
                                }
                            ]
                        },
                        "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                        "test_command": "./test.out",
                        "benchmark_command": "./test.out --perf",
                        "timeout_seconds": 60,
                        "min_cuda_toolkit": "12.0",
                        "metadata": {
                            "difficulty": benchmarks.EXPECTED_DIFFICULTIES[task_id],
                            "tags": ["kernel"],
                        },
                    }
                )

    jsonl_bytes = ("\n".join(json.dumps(p) for p in problems) + "\n").encode("utf-8")
    archive_file = root / "runs" / "upstream" / benchmarks.ARCHIVE
    archive_file.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_file, "w:gz") as tar:
        info = tarfile.TarInfo("problems.jsonl")
        info.size = len(jsonl_bytes)
        tar.addfile(info, io.BytesIO(jsonl_bytes))
    archive_sha = hashlib.sha256(archive_file.read_bytes()).hexdigest()
    return archive_sha, dev_ids, heldout_ids


def _make_attempts(
    dev_ids: list[str],
    *,
    error_pairs: set[tuple[str, str]] | None = None,
    include_digests: bool = False,
    manifest: dict | None = None,
) -> list[dict]:
    error_pairs = error_pairs or set()
    by_task = {t["task_id"]: t for t in manifest["tasks"]} if manifest else {}
    attempts: list[dict] = []
    for task_id in dev_ids:
        num = task_id.split("/")[1]
        for strategy in arena_execution.DAY2_STRATEGIES:
            case_id = f"candidate-{num}-{strategy}"
            is_err = (task_id, strategy) in error_pairs
            source = None if is_err else (
                '#include "include/contract.h"\n'
                f"__global__ void cand_{num}_{strategy}() {{}}\n"
                f"void run_{num}() {{ cand_{num}_{strategy}<<<1, 1>>>(); }}\n"
            )
            entry: dict = {
                "case_id": case_id,
                "task_id": task_id,
                "strategy": strategy,
                "status": "inference_error" if is_err else "generated",
                "source": source,
            }
            if is_err:
                entry["error_type"] = "BackboardError"
                entry["error"] = "simulated timeout"
            elif include_digests:
                assert source is not None
                entry["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
                if task_id in by_task:
                    entry["source_digest"] = by_task[task_id]["source_digest"]
                    entry["adapted_test_digest"] = by_task[task_id]["adapted_test_digest"]
            attempts.append(entry)
    return attempts


def _make_result_for_batch(batch: dict) -> dict:
    results = []
    for case in batch["cases"]:
        sha = hashlib.sha256(case["candidate_source"].encode("utf-8")).hexdigest()
        results.append(
            {
                "case_id": case["case_id"],
                "task_id": case["task_id"],
                "source_sha256": sha,
                "status": "correct",
                "compile_exit_code": 0,
                "test_exit_code": 0,
                "benchmark_exit_code": 0,
                "timing_samples_ms": [1.0 + i * 0.01 for i in range(30)],
                "median_ms": 1.145,
                "compile_log": "",
                "test_log": "PASS",
                "benchmark_log": "RECURSOR_TIMING_MS=1.145",
                "elapsed_seconds": 1.5,
            }
        )
    return {
        "batch_id": batch["batch_id"],
        "environment": {
            "gpu_name": "Tesla T4",
            "nvcc_version": "12.2",
            "compute_capability": "7.5",
        },
        "results": results,
        "elapsed_seconds": 42.0,
    }


class ArenaExecutionTests(unittest.TestCase):
    def test_new_private_kernel_permission_message_checks_owner_inventory(self) -> None:
        denied = subprocess.CompletedProcess([], 1, "", "Permission 'kernels.get' was denied")
        with patch.dict("os.environ", {"KAGGLE_USERNAME": "owner"}):
            with patch.object(arena_execution, "_run_kaggle_cli", side_effect=[
                denied, subprocess.CompletedProcess([], 0, "Not found\n", "")
            ]):
                self.assertEqual(arena_execution._lookup_existing_status_once("owner/new-kernel"), ("missing", None))
            with patch.object(arena_execution, "_run_kaggle_cli", side_effect=[
                denied, subprocess.CompletedProcess([], 0, '[{"ref":"owner/new-kernel"}]', "")
            ]):
                self.assertEqual(arena_execution._lookup_existing_status_once("owner/new-kernel")[0], "transient")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self.root / "runs" / "day2"
        self.db_path = self.root / "runs" / "recursor.sqlite"
        self.archive_sha, self.dev_ids, self.heldout_ids = _build_synthetic_archive(self.root)
        self._sha_patch = patch.object(benchmarks, "SHA256", self.archive_sha)
        self._sha_patch.start()
        self.manifest = benchmarks.prepare(self.root)
        self.store = Store(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._sha_patch.stop()
        self._tmp.cleanup()

    def test_prepare_batches_layout_packaging_and_no_heldout_leak(self) -> None:
        error_pairs = {("CUDA/185", "memory"), ("CUDA/20", "parallel")}
        attempts = _make_attempts(
            self.dev_ids,
            error_pairs=error_pairs,
            include_digests=True,
            manifest=self.manifest,
        )

        jobs = arena_execution.prepare_batches(
            self.root,
            self.run_dir,
            attempts,
            "auroriumnexus",
            self.store,
        )

        self.assertEqual([j["batch_id"] for j in jobs], ["day2-baseline-a", "day2-baseline-b"])
        for job in jobs:
            self.assertEqual(job["run_id"], "day2-baseline")
            self.assertEqual(job["timeout_seconds"], 2400)
            self.assertEqual(job["reserved_seconds"], 4800)
            self.assertTrue(job["kernel_id"].startswith("auroriumnexus/recursor-day2-baseline-"))

            work_dir = Path(job["work_dir"])
            self.assertTrue((work_dir / "batch.json").is_file())
            self.assertTrue((work_dir / "job.json").is_file())
            self.assertTrue((work_dir / "package" / "kernel.py").is_file())
            self.assertTrue((work_dir / "package" / "kernel-metadata.json").is_file())

            meta = json.loads((work_dir / "package" / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], job["kernel_id"])
            self.assertIs(meta["is_private"], True)
            self.assertIs(meta["enable_gpu"], True)
            self.assertIs(meta["enable_internet"], False)
            self.assertEqual(meta["accelerator"], "NvidiaTeslaT4")

        batch_a = json.loads((self.run_dir / "day2-baseline-a" / "batch.json").read_text(encoding="utf-8"))
        batch_b = json.loads((self.run_dir / "day2-baseline-b" / "batch.json").read_text(encoding="utf-8"))

        a_tasks = list(dict.fromkeys(c["task_id"] for c in batch_a["cases"]))
        b_tasks = list(dict.fromkeys(c["task_id"] for c in batch_b["cases"]))
        self.assertEqual(len(a_tasks), 6)
        self.assertEqual(len(b_tasks), 6)
        self.assertTrue(set(a_tasks).isdisjoint(set(b_tasks)))
        self.assertEqual(set(a_tasks) | set(b_tasks), set(self.dev_ids))

        # Each batch has 6 references + 17 generated attempts (1 error excluded from each batch)
        self.assertEqual(len(batch_a["cases"]), 6 + 17)
        self.assertEqual(len(batch_b["cases"]), 6 + 17)
        a_ids = {c["case_id"] for c in batch_a["cases"]}
        b_ids = {c["case_id"] for c in batch_b["cases"]}
        self.assertNotIn("candidate-185-memory", a_ids)
        self.assertNotIn("candidate-20-parallel", b_ids)
        for tid in a_tasks:
            self.assertIn(f"reference-{tid.split('/')[1]}", a_ids)
        for tid in b_tasks:
            self.assertIn(f"reference-{tid.split('/')[1]}", b_ids)

        # Inference errors preserved separately
        err_summary = json.loads((self.run_dir / "inference_errors.json").read_text(encoding="utf-8"))
        self.assertEqual(err_summary["count"], 2)
        self.assertEqual(
            {e["case_id"] for e in err_summary["inference_errors"]},
            {"candidate-185-memory", "candidate-20-parallel"},
        )

        # Budget reserved conservatively before push (4800 + 4800 = 9600)
        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 9600.0)
        self.assertAlmostEqual(usage["committed_seconds"], 9600.0)
        self.assertEqual(usage["pending_count"], 2)

        # No heldout prompt or heldout test files leaked into run_dir or store
        for file_path in self.run_dir.rglob("*"):
            if file_path.is_file():
                text = file_path.read_text(encoding="utf-8")
                self.assertNotIn("HELDOUT_SECRET_PROMPT_", text)
                self.assertNotIn("HELDOUT_TEST_SENTINEL_", text)
                for heldout_id in self.heldout_ids:
                    self.assertNotIn(heldout_id, text)

        # Idempotent call succeeds without duplicating reservations or events
        jobs_again = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        self.assertEqual(jobs_again, jobs)
        self.assertAlmostEqual(self.store.gpu_usage()["committed_seconds"], 9600.0)

    def test_prepare_batches_validates_grid_digests_and_heldout_isolation(self) -> None:
        # Incomplete grid
        attempts = _make_attempts(self.dev_ids)
        with self.assertRaises(ValueError):
            arena_execution.prepare_batches(self.root, self.run_dir, attempts[:-1], "auroriumnexus", self.store)

        # Heldout task in attempts rejected
        bad_heldout = _make_attempts(self.dev_ids)
        bad_heldout[0]["task_id"] = self.heldout_ids[0]
        with self.assertRaises(ValueError):
            arena_execution.prepare_batches(self.root, self.run_dir, bad_heldout, "auroriumnexus", self.store)

        # Generated attempt with null source rejected
        bad_null_src = _make_attempts(self.dev_ids)
        bad_null_src[0]["source"] = None
        with self.assertRaises(ValueError):
            arena_execution.prepare_batches(self.root, self.run_dir, bad_null_src, "auroriumnexus", self.store)

        # Inference error with non-null source rejected
        bad_err_src = _make_attempts(self.dev_ids)
        bad_err_src[0]["status"] = "inference_error"
        with self.assertRaises(ValueError):
            arena_execution.prepare_batches(self.root, self.run_dir, bad_err_src, "auroriumnexus", self.store)

        # Mismatched source_sha256 rejected
        bad_sha = _make_attempts(self.dev_ids, include_digests=True, manifest=self.manifest)
        bad_sha[0]["source_sha256"] = "0" * 64
        with self.assertRaises(SourceIntegrityError):
            arena_execution.prepare_batches(self.root, self.run_dir, bad_sha, "auroriumnexus", self.store)

        # Mismatched manifest source_digest rejected
        bad_digest = _make_attempts(self.dev_ids, include_digests=True, manifest=self.manifest)
        bad_digest[0]["source_digest"] = "f" * 64
        with self.assertRaises(SourceIntegrityError):
            arena_execution.prepare_batches(self.root, self.run_dir, bad_digest, "auroriumnexus", self.store)

    def test_gpu_budget_limits_day1_plus_day2_and_day2_cap(self) -> None:
        attempts = _make_attempts(self.dev_ids)

        # Day 1 uses 7200s -> 7200 + 9600 = 16800 <= 18000 succeeds
        self.store.create_run("day1", {"kind": "day1"})
        self.store.reserve_gpu("day1", "day1-full", 7200.0, limit_seconds=18000.0)
        self.store.settle_gpu("day1-full", 7200.0)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        self.assertEqual(len(jobs), 2)
        self.assertAlmostEqual(self.store.gpu_usage()["committed_seconds"], 16800.0)

        # Exceeding 18000s global limit rejected before reserving
        with tempfile.TemporaryDirectory() as tmp2:
            db2 = Path(tmp2) / "s2.sqlite"
            run2 = Path(tmp2) / "day2"
            with Store(db2) as s2:
                s2.create_run("day1", {"kind": "day1"})
                s2.reserve_gpu("day1", "day1-over", 9000.0, limit_seconds=18000.0)
                with self.assertRaises(BudgetExceededError):
                    arena_execution.prepare_batches(self.root, run2, attempts, "auroriumnexus", s2)
                self.assertAlmostEqual(s2.gpu_usage()["committed_seconds"], 9000.0)

        # Exceeding 10800s Day 2 limit rejected before reserving
        with tempfile.TemporaryDirectory() as tmp3:
            db3 = Path(tmp3) / "s3.sqlite"
            run3 = Path(tmp3) / "day2"
            with Store(db3) as s3:
                s3.create_run("day2-baseline", {"kind": "day2"})
                s3.reserve_gpu("day2-baseline", "prior-day2", 2000.0, limit_seconds=10800.0)
                with self.assertRaises(BudgetExceededError):
                    arena_execution.prepare_batches(self.root, run3, attempts, "auroriumnexus", s3)
                self.assertAlmostEqual(s3.gpu_usage()["committed_seconds"], 2000.0)

    def test_poll_once_full_lifecycle_mimics_collector_with_version_1_and_settles_conservatively(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)

        batches = {
            j["batch_id"]: json.loads((Path(j["work_dir"]) / "batch.json").read_text(encoding="utf-8"))
            for j in jobs
        }
        expected_results = {bid: _make_result_for_batch(b) for bid, b in batches.items()}

        cli_calls: list[list[str]] = []
        poll_phase = {"step": 0}

        def fake_run(cmd, **kwargs):
            self.assertIs(kwargs.get("shell"), False)
            cli_calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                kid = cmd[3]
                if poll_phase["step"] == 0:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 - Not Found")
                if poll_phase["step"] == 1:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kid} has status "running"', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kid} has status "complete"', stderr="")

            if cmd[:3] == ["kaggle", "kernels", "push"]:
                self.assertEqual(cmd[cmd.index("--timeout") + 1], "2400")
                self.assertEqual(cmd[cmd.index("--accelerator") + 1], "NvidiaTeslaT4")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Kernel version 1 successfully pushed.", stderr=""
                )

            if cmd[:3] == ["kaggle", "kernels", "output"]:
                kid_ver = cmd[3]
                self.assertTrue(kid_ver.endswith("/1"))
                self.assertIn("--file-pattern", cmd)
                self.assertEqual(cmd[cmd.index("--file-pattern") + 1], r"^result\.json$")
                kid = kid_ver[:-2]
                bid = next(j["batch_id"] for j in jobs if j["kernel_id"] == kid)
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(expected_results[bid]), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="Downloaded result.json", stderr="")

            raise AssertionError(f"Unexpected command: {cmd}")

        with patch("subprocess.run", side_effect=fake_run):
            # Step 0: pre-push 404 -> push both
            s0 = arena_execution.poll_once(self.run_dir, jobs, self.store)
            self.assertEqual({k: v["status"] for k, v in s0.items()}, {
                "day2-baseline-a": "queued",
                "day2-baseline-b": "queued",
            })
            self.assertFalse(any(v["recorded"] for v in s0.values()))

            # Step 1: running -> no push
            poll_phase["step"] = 1
            s1 = arena_execution.poll_once(self.run_dir, jobs, self.store)
            self.assertEqual({k: v["status"] for k, v in s1.items()}, {
                "day2-baseline-a": "running",
                "day2-baseline-b": "running",
            })

            # Step 2: complete -> download /1 output, verify SHA, record, settle full 4800s each
            poll_phase["step"] = 2
            s2 = arena_execution.poll_once(self.run_dir, jobs, self.store)
            self.assertEqual({k: v["status"] for k, v in s2.items()}, {
                "day2-baseline-a": "complete",
                "day2-baseline-b": "complete",
            })
            self.assertTrue(all(v["recorded"] for v in s2.values()))

            # Step 3: already recorded and settled -> zero Kaggle CLI calls
            calls_before = len(cli_calls)
            s3 = arena_execution.poll_once(self.run_dir, jobs, self.store)
            self.assertEqual(len(cli_calls), calls_before)
            self.assertTrue(all(v["recorded"] for v in s3.values()))

        push_calls = [c for c in cli_calls if c[:3] == ["kaggle", "kernels", "push"]]
        self.assertEqual(len(push_calls), 2)

        for job in jobs:
            bid = job["batch_id"]
            self.assertTrue((self.run_dir / bid / "output" / "result.json").is_file())
            self.assertIsNotNone(self.store.get_batch(bid))

        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 0.0)
        self.assertAlmostEqual(usage["settled_seconds"], 9600.0)
        self.assertEqual(usage["settled_count"], 2)

        status_file = json.loads((self.run_dir / "job-status.json").read_text(encoding="utf-8"))
        self.assertTrue(status_file["day2-baseline-a"]["recorded"])
        self.assertTrue(status_file["day2-baseline-b"]["recorded"])

    def test_poll_once_idempotent_restart_recovers_existing_remote_without_push(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)

        # Simulate lost job-status.json while kernels already exist remotely (-a running, -b complete)
        batch_b = json.loads((self.run_dir / "day2-baseline-b" / "batch.json").read_text(encoding="utf-8"))
        res_b = _make_result_for_batch(batch_b)
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                raise AssertionError("Must NEVER push when remote status already exists")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                kid = cmd[3]
                if kid.endswith("-a"):
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{kid} has status "running"', stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kid} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(res_b), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with patch("subprocess.run", side_effect=fake_run):
            states = arena_execution.poll_once(self.run_dir, jobs, self.store)

        self.assertEqual(states["day2-baseline-a"]["status"], "running")
        self.assertFalse(states["day2-baseline-a"]["recorded"])
        self.assertTrue(states["day2-baseline-a"]["submitted"])
        self.assertEqual(states["day2-baseline-b"]["status"], "complete")
        self.assertTrue(states["day2-baseline-b"]["recorded"])

        # Only batch-b settled (4800s settled, 4800s still reserved for batch-a)
        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["settled_seconds"], 4800.0)
        self.assertAlmostEqual(usage["reserved_seconds"], 4800.0)

    def test_poll_once_distinguishes_missing_vs_transient_and_retries_without_duplicate_push(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        job_a = [jobs[0]]

        # 1) Persistent transient error on pre-push lookup -> never pushes
        with patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["kaggle"], 1, stdout="", stderr="503 Service Unavailable"),
        ):
            st = arena_execution.poll_once(self.run_dir, job_a, self.store, max_retries=1)
        self.assertFalse(st["day2-baseline-a"]["submitted"])
        self.assertFalse(st["day2-baseline-a"]["recorded"])
        self.assertEqual(st["day2-baseline-a"]["status"], "transient_error")

        # 2) Transient status once then 404 -> pushes once; push times out, then recheck finds it queued!
        seq = iter(
            [
                subprocess.CompletedProcess(["kaggle"], 1, stdout="", stderr="429 Too Many Requests"),
                subprocess.CompletedProcess(["kaggle"], 1, stdout="", stderr="404 Not Found"),
                subprocess.TimeoutExpired(["kaggle", "kernels", "push"], 75),
                subprocess.CompletedProcess(["kaggle"], 0, stdout='recursor has status "queued"', stderr=""),
            ]
        )

        def fake_seq(cmd, **kwargs):
            nxt = next(seq)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        with patch("subprocess.run", side_effect=fake_seq):
            st2 = arena_execution.poll_once(self.run_dir, job_a, self.store, max_retries=2)
        self.assertTrue(st2["day2-baseline-a"]["submitted"])
        self.assertEqual(st2["day2-baseline-a"]["status"], "queued")
        self.assertFalse(st2["day2-baseline-a"]["recorded"])

        # 3) Output download transient once then succeeds on retry
        batch_a = json.loads((self.run_dir / "day2-baseline-a" / "batch.json").read_text(encoding="utf-8"))
        res_a = _make_result_for_batch(batch_a)
        dl_attempts = {"count": 0}

        def fake_complete_dl(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout='recursor has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                dl_attempts["count"] += 1
                if dl_attempts["count"] == 1:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="502 Bad Gateway")
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(res_a), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with patch("subprocess.run", side_effect=fake_complete_dl):
            st3 = arena_execution.poll_once(self.run_dir, job_a, self.store, max_retries=2)
        self.assertEqual(dl_attempts["count"], 2)
        self.assertTrue(st3["day2-baseline-a"]["recorded"])
        self.assertAlmostEqual(self.store.gpu_usage()["settled_seconds"], 4800.0)

    def test_poll_once_terminal_failure_does_not_settle_gpu(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        job_a = [jobs[0]]

        def fake_fail(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout='recursor has status "KernelWorkerStatus.ERROR"', stderr=""
                )
            raise AssertionError(f"Unexpected cmd: {cmd}")

        # Mark submitted first so status poll detects terminal error
        (self.run_dir / "job-status.json").write_text(
            json.dumps({"day2-baseline-a": {"submitted": True, "status": "running", "recorded": False}}),
            encoding="utf-8",
        )
        with patch("subprocess.run", side_effect=fake_fail):
            st = arena_execution.poll_once(self.run_dir, job_a, self.store)

        self.assertEqual(st["day2-baseline-a"]["status"], "error")
        self.assertFalse(st["day2-baseline-a"]["recorded"])
        self.assertIsNone(self.store.get_batch("day2-baseline-a"))
        # Full 9600s remains conservatively reserved (unsettled)
        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 9600.0)
        self.assertAlmostEqual(usage["settled_seconds"], 0.0)

    def test_poll_once_rejects_corrupted_result_sha_without_settling(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        job_a = [jobs[0]]

        batch_a = json.loads((self.run_dir / "day2-baseline-a" / "batch.json").read_text(encoding="utf-8"))
        bad_res = _make_result_for_batch(batch_a)
        bad_res["results"][0]["source_sha256"] = "0" * 64

        (self.run_dir / "job-status.json").write_text(
            json.dumps({"day2-baseline-a": {"submitted": True, "status": "running", "recorded": False}}),
            encoding="utf-8",
        )

        def fake_bad_result(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout='recursor has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(bad_res), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with patch("subprocess.run", side_effect=fake_bad_result):
            with self.assertRaises(KaggleWorkerError):
                arena_execution.poll_once(self.run_dir, job_a, self.store)

        self.assertIsNone(self.store.get_batch("day2-baseline-a"))
        self.assertAlmostEqual(self.store.gpu_usage()["settled_seconds"], 0.0)

    def test_poll_once_slot_full_defers_without_marking_submitted(self) -> None:
        attempts = _make_attempts(self.dev_ids)
        jobs = arena_execution.prepare_batches(self.root, self.run_dir, attempts, "auroriumnexus", self.store)
        job_a = [jobs[0]]

        def fake_slot_full(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 Not Found")
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="Kernel push error: Maximum batch GPU session count of 2 reached.",
                    stderr="",
                )
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with patch("subprocess.run", side_effect=fake_slot_full):
            st = arena_execution.poll_once(self.run_dir, job_a, self.store)

        self.assertEqual(st["day2-baseline-a"]["status"], "waiting")
        self.assertFalse(st["day2-baseline-a"]["submitted"])
        self.assertFalse(st["day2-baseline-a"]["recorded"])


if __name__ == "__main__":
    unittest.main()
