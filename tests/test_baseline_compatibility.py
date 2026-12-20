"""Verify the public CLI qualification path without historical private runs."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from recursor import benchmarks
from recursor.arena.baseline import _verify_recorded_compatibility, MODEL, PROVIDER
from recursor.storage import Store


class BaselineCompatibilityTests(unittest.TestCase):
    def test_recorded_cli_runs_satisfy_baseline_gate(self):
        root = Path(__file__).resolve().parents[1]
        env = {"gpu_name": "Tesla T4", "compute_capability": "7.5", "nvcc_version": "13.0"}

        def record(store, kind, cases, statuses, **config):
            store.create_run(kind, {"kind": kind, **config})
            batch = {"batch_id": kind, "cases": cases}
            results = []
            for case, status in zip(cases, statuses):
                samples = [1.0] * 30 if status == "correct" and case.get("benchmark_command") else []
                results.append({"case_id": case["case_id"], "task_id": case["task_id"],
                                "source_sha256": hashlib.sha256(case["candidate_source"].encode()).hexdigest(),
                                "status": status, "timing_samples_ms": samples,
                                "median_ms": 1.0 if samples else None, "elapsed_seconds": 1.0})
            store.record_batch(kind, batch, {"batch_id": kind, "environment": env, "elapsed_seconds": 1.0,
                                             "results": results})

        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "recursor.sqlite"
            with Store(db) as store:
                record(store, "probe", [], [])
                refs = benchmarks.reference_cases(root)
                record(store, "validate", refs, ["correct"] * 20)
                with self.assertRaises(ValueError):
                    _verify_recorded_compatibility(root, db)
                record(store, "smoke", benchmarks.smoke_cases("__global__ void candidate() {}", root),
                       ["compile_error", "incorrect", "correct"], provider=PROVIDER, model=MODEL)
            _verify_recorded_compatibility(root, db)
