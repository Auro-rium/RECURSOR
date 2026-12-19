"""Unit tests for recursor.storage using Python stdlib unittest."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recursor.storage import (  # noqa: E402
    DEFAULT_GPU_LIMIT_SECONDS,
    BudgetExceededError,
    SourceIntegrityError,
    Store,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_sample_batch_and_result(
    batch_id: str = "batch-001",
    source_a: str = '__global__ void k1() {}\n',
    source_b: str = '__global__ void k2() { broken }\n',
    sha_a_override: str | None = None,
    sha_b_override: str | None = None,
) -> tuple[dict, dict]:
    batch = {
        "batch_id": batch_id,
        "cases": [
            {
                "case_id": f"{batch_id}-c1",
                "task_id": "CUDA/101",
                "candidate_source": source_a,
                "context_files": [{"path": "include/contract.h", "content": "void k1();"}],
                "test_files": [{"path": "test/test_main.cu", "content": "int main() { return 0; }"}],
                "build_command": "nvcc -I include -o test.out solution.cu test/*.cu -arch=native",
                "test_command": "./test.out",
                "benchmark_command": "./test.out --perf",
                "timeout_seconds": 60,
            },
            {
                "case_id": f"{batch_id}-c2",
                "task_id": "CUDA/102",
                "candidate_source": source_b,
                "context_files": [],
                "test_files": [{"path": "test/test_main.cu", "content": "int main() { return 0; }"}],
                "build_command": "nvcc -o test.out solution.cu test/*.cu -arch=native",
                "test_command": "./test.out",
                "benchmark_command": None,
                "timeout_seconds": 60,
            },
        ],
    }
    result = {
        "batch_id": batch_id,
        "environment": {
            "gpu_name": "Tesla T4",
            "nvcc_version": "12.2",
            "compute_capability": "7.5",
        },
        "results": [
            {
                "case_id": f"{batch_id}-c1",
                "task_id": "CUDA/101",
                "source_sha256": sha_a_override or _sha256(source_a),
                "status": "correct",
                "compile_exit_code": 0,
                "test_exit_code": 0,
                "benchmark_exit_code": 0,
                "timing_samples_ms": [1.1, 1.0, 1.2],
                "median_ms": 1.1,
                "compile_log": "",
                "test_log": "PASS",
                "benchmark_log": "RECURSOR_TIMING_MS=1.1",
                "elapsed_seconds": 4.2,
            },
            {
                "case_id": f"{batch_id}-c2",
                "task_id": "CUDA/102",
                "source_sha256": sha_b_override or _sha256(source_b),
                "status": "compile_error",
                "compile_exit_code": 1,
                "test_exit_code": None,
                "benchmark_exit_code": None,
                "timing_samples_ms": [],
                "median_ms": None,
                "compile_log": "error: expected ';'",
                "test_log": "",
                "benchmark_log": "",
                "elapsed_seconds": 0.9,
            },
        ],
        "elapsed_seconds": 5.1,
    }
    return batch, result


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "nested" / "recursor.db"
        self.store = Store(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_wal_mode_and_reopen_persistence(self) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

        self.store.create_run("run-1", {"provider": "backboard", "model": "claude", "max_tokens": 2048})
        event_id = self.store.event("run-1", "run_started", {"step": 1})
        self.assertIsInstance(event_id, int)
        self.store.close()

        reopened = Store(self.db_path)
        try:
            runs = reopened.runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], "run-1")
            self.assertEqual(runs[0]["config"]["model"], "claude")
            events = reopened.events("run-1")
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["id"], event_id)
            self.assertEqual(events[0]["kind"], "run_started")
            self.assertEqual(events[0]["payload"], {"step": 1})
        finally:
            reopened.close()

    def test_runs_create_idempotency_and_secret_rejection(self) -> None:
        cfg = {"provider": "backboard", "model": "gpt-4.1", "temperature": 0.0, "max_tokens": 1024}
        self.store.create_run("run-a", cfg)
        # Idempotent retry with identical config (even with different key order)
        self.store.create_run("run-a", {"max_tokens": 1024, "temperature": 0.0, "model": "gpt-4.1", "provider": "backboard"})
        self.store.create_run("run-b", {"provider": "backboard", "model": "gemini"})

        runs = self.store.runs()
        self.assertEqual([r["run_id"] for r in runs], ["run-a", "run-b"])
        self.assertEqual(runs[0]["config"], cfg)

        # Conflicting config for existing run_id must fail
        with self.assertRaises(ValueError):
            self.store.create_run("run-a", {"provider": "backboard", "model": "other"})

        # Secrets / model keys must be rejected
        for bad_cfg in (
            {"api_key": "secret-val"},
            {"model_key": "secret-val"},
            {"nested": {"Backboard_API_Key": "secret-val"}},
            {"credentials": [{"access_token": "tok"}]},
        ):
            with self.assertRaises(ValueError):
                self.store.create_run("run-bad", bad_cfg)

    def test_events_ordering_isolation_and_validation(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})
        self.store.create_run("run-2", {"model": "m2"})

        id1 = self.store.event("run-1", "prompt", {"attempt": 1})
        id2 = self.store.event("run-2", "prompt", {"attempt": 1})
        id3 = self.store.event("run-1", "compiled", {"ok": True, "warnings": ["w1"]})

        self.assertLess(id1, id2)
        self.assertLess(id2, id3)

        r1_events = self.store.events("run-1")
        self.assertEqual([e["id"] for e in r1_events], [id1, id3])
        self.assertEqual([e["kind"] for e in r1_events], ["prompt", "compiled"])
        self.assertEqual(r1_events[1]["payload"], {"ok": True, "warnings": ["w1"]})

        r2_events = self.store.events("run-2")
        self.assertEqual([e["id"] for e in r2_events], [id2])
        self.assertEqual(self.store.events("nonexistent-run"), [])

        with self.assertRaises(ValueError):
            self.store.event("unknown-run", "prompt", {})

    def test_record_batch_preserves_sources_and_results(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})
        batch, result = _make_sample_batch_and_result("batch-preserve")
        self.store.record_batch("run-1", batch, result)

        # Idempotent retry with identical batch & result succeeds
        self.store.record_batch("run-1", batch, result)

        # Verify persisted candidate source, sha256, and full result payloads in SQLite
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            batch_row = conn.execute(
                "SELECT * FROM batches WHERE batch_id = ?", ("batch-preserve",)
            ).fetchone()
            self.assertIsNotNone(batch_row)
            self.assertEqual(batch_row["run_id"], "run-1")
            self.assertEqual(json.loads(batch_row["batch_json"]), batch)
            self.assertEqual(json.loads(batch_row["result_json"]), result)

            case_rows = conn.execute(
                "SELECT * FROM batch_cases WHERE batch_id = ? ORDER BY case_id ASC",
                ("batch-preserve",),
            ).fetchall()
            self.assertEqual(len(case_rows), 2)
            self.assertEqual(
                case_rows[0]["candidate_source"],
                batch["cases"][0]["candidate_source"],
            )
            self.assertEqual(
                case_rows[0]["source_sha256"],
                _sha256(batch["cases"][0]["candidate_source"]),
            )

            res_rows = conn.execute(
                "SELECT * FROM case_results WHERE batch_id = ? ORDER BY case_id ASC",
                ("batch-preserve",),
            ).fetchall()
            self.assertEqual(len(res_rows), 2)
            self.assertEqual(res_rows[0]["status"], "correct")
            self.assertAlmostEqual(res_rows[0]["median_ms"], 1.1)
            self.assertEqual(res_rows[1]["status"], "compile_error")
            self.assertIsNone(res_rows[1]["median_ms"])

        # Conflicting retry with same batch_id but altered result must fail
        _, altered_result = _make_sample_batch_and_result("batch-preserve")
        altered_result["elapsed_seconds"] = 99.0
        with self.assertRaises(ValueError):
            self.store.record_batch("run-1", batch, altered_result)

    def test_record_batch_integrity_checks_and_atomic_rollback(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})

        # Bad sha256 on second case must roll back entire batch atomically
        bad_batch, bad_result = _make_sample_batch_and_result(
            "batch-bad-sha",
            sha_b_override="0" * 64,
        )
        with self.assertRaises(SourceIntegrityError):
            self.store.record_batch("run-1", bad_batch, bad_result)

        with sqlite3.connect(str(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM batch_cases").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM case_results").fetchone()[0], 0)

        # Mismatched batch_id
        batch, result = _make_sample_batch_and_result("batch-mismatch")
        result["batch_id"] = "other-batch"
        with self.assertRaises(SourceIntegrityError):
            self.store.record_batch("run-1", batch, result)

        # Missing result for a case
        batch2, result2 = _make_sample_batch_and_result("batch-missing-case")
        result2["results"] = result2["results"][:1]
        with self.assertRaises(SourceIntegrityError):
            self.store.record_batch("run-1", batch2, result2)

        # Extra unknown case_id in results
        batch3, result3 = _make_sample_batch_and_result("batch-extra-case")
        result3["results"].append(
            {
                "case_id": "unknown-case",
                "task_id": "CUDA/999",
                "source_sha256": _sha256(""),
                "status": "error",
            }
        )
        with self.assertRaises(SourceIntegrityError):
            self.store.record_batch("run-1", batch3, result3)

        # Mismatched task_id
        batch4, result4 = _make_sample_batch_and_result("batch-bad-task")
        result4["results"][0]["task_id"] = "CUDA/WRONG"
        with self.assertRaises(SourceIntegrityError):
            self.store.record_batch("run-1", batch4, result4)

        # Invalid status
        batch5, result5 = _make_sample_batch_and_result("batch-bad-status")
        result5["results"][0]["status"] = "fabricated"
        with self.assertRaises(ValueError):
            self.store.record_batch("run-1", batch5, result5)

        # Unknown run_id
        batch6, result6 = _make_sample_batch_and_result("batch-no-run")
        with self.assertRaises(ValueError):
            self.store.record_batch("missing-run", batch6, result6)

    def test_gpu_budget_preventing_overcommit_and_conservative_failure(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})
        self.store.create_run("run-2", {"model": "m2"})

        # Default limit is 7200s
        self.assertEqual(DEFAULT_GPU_LIMIT_SECONDS, 7200.0)
        self.store.reserve_gpu("run-1", "b-full", 7200.0)
        with self.assertRaises(BudgetExceededError):
            self.store.reserve_gpu("run-1", "b-over", 0.5)

        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 7200.0)
        self.assertAlmostEqual(usage["settled_seconds"], 0.0)
        self.assertAlmostEqual(usage["committed_seconds"], 7200.0)
        self.assertEqual(usage["pending_count"], 1)
        self.assertEqual(usage["settled_count"], 0)

        # Settling b-full for actual 1200s frees 6000s of budget
        self.store.settle_gpu("b-full", 1200.0)
        # Failed submission b-failed stays unsettled and holds 4000s conservatively
        self.store.reserve_gpu("run-2", "b-failed", 4000.0)

        # Committed is now 1200 + 4000 = 5200; requesting 2001 exceeds 7200
        with self.assertRaises(BudgetExceededError):
            self.store.reserve_gpu("run-2", "b-too-big", 2001.0)

        # Requesting exact remaining 2000 succeeds
        self.store.reserve_gpu("run-2", "b-fit", 2000.0)

        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 6000.0)
        self.assertAlmostEqual(usage["settled_seconds"], 1200.0)
        self.assertAlmostEqual(usage["committed_seconds"], 7200.0)
        self.assertEqual(usage["pending_count"], 2)
        self.assertEqual(usage["settled_count"], 1)
        self.assertAlmostEqual(usage["by_run"]["run-1"]["committed_seconds"], 1200.0)
        self.assertAlmostEqual(usage["by_run"]["run-2"]["committed_seconds"], 6000.0)

    def test_gpu_reservation_and_settlement_retries_and_validation(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})

        # Reserve 600 out of 1000
        self.store.reserve_gpu("run-1", "b1", 600.0, limit_seconds=1000.0)
        # Retry identical reserve_gpu must succeed idempotently even though 600+600 > 1000
        self.store.reserve_gpu("run-1", "b1", 600.0, limit_seconds=1000.0)

        # Conflicting retry with different seconds must fail
        with self.assertRaises(ValueError):
            self.store.reserve_gpu("run-1", "b1", 500.0, limit_seconds=1000.0)

        # Settle and retry identical settle_gpu
        self.store.settle_gpu("b1", 185.5)
        self.store.settle_gpu("b1", 185.5)
        # Retry reserve_gpu after settlement must still be idempotent and NOT unsettle
        self.store.reserve_gpu("run-1", "b1", 600.0, limit_seconds=1000.0)

        usage = self.store.gpu_usage()
        self.assertAlmostEqual(usage["reserved_seconds"], 0.0)
        self.assertAlmostEqual(usage["settled_seconds"], 185.5)
        self.assertEqual(usage["settled_count"], 1)

        # Conflicting settle_gpu must fail
        with self.assertRaises(ValueError):
            self.store.settle_gpu("b1", 200.0)

        # Unknown batch_id settlement must fail
        with self.assertRaises(ValueError):
            self.store.settle_gpu("unknown-batch", 10.0)

        # Invalid numeric arguments
        for bad_sec in (0.0, -5.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.store.reserve_gpu("run-1", "b-invalid", bad_sec)
        for bad_actual in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.store.settle_gpu("b1", bad_actual)

    def test_concurrent_reservations_cannot_overcommit(self) -> None:
        self.store.create_run("run-1", {"model": "m1"})
        limit = 500.0
        per_worker = 150.0  # At most 3 of 8 workers can succeed (450 <= 500)
        barrier = threading.Barrier(8)
        results: list[str] = []
        results_lock = threading.Lock()

        def worker(idx: int) -> None:
            local_store = Store(self.db_path)
            try:
                barrier.wait(timeout=5.0)
                local_store.reserve_gpu("run-1", f"concurrent-{idx}", per_worker, limit_seconds=limit)
                outcome = "ok"
            except BudgetExceededError:
                outcome = "rejected"
            finally:
                local_store.close()
            with results_lock:
                results.append(outcome)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(len(results), 8)
        self.assertEqual(results.count("ok"), 3)
        self.assertEqual(results.count("rejected"), 5)
        self.assertAlmostEqual(self.store.gpu_usage()["committed_seconds"], 450.0)


if __name__ == "__main__":
    unittest.main()
