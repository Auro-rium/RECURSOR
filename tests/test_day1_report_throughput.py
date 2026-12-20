"""Focused tests for Day 1 HTML report throughput metrics and probe completion gate."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifacts import build_report  # noqa: E402


def _make_samples(median_ms: float, count: int = 30) -> list[float]:
    return [median_ms for _ in range(count)]


def _copy_if_exists(src_root: Path, dst_root: Path, rel_path: str) -> None:
    recorded = {
        "runs/generated.json": "generated.json",
        "runs/probe/output/probe.json": "probe.json",
        "runs/validation/output/result.json": "validation.json",
        "runs/hard-validation/batch.json": "hard_batch.json",
        "runs/day1-status.json": "status.json",
    }
    src = src_root / "tests/fixtures/qualification" / recorded[rel_path] if rel_path in recorded else src_root / rel_path
    if src.is_file():
        dst = dst_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_json(root: Path, rel_path: str, payload: object) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_build_report(root: Path) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        build_report.main(root)
    return (root / "artifacts/day1-report.html").read_text(encoding="utf-8")


class Day1ReportThroughputTests(unittest.TestCase):
    def test_compute_throughput_metrics_verified_math(self) -> None:
        # CUDA/14: 2 * 4096^3 FLOPs, single T4 rated peak 8.1 FP32 TFLOP/s
        res14 = {
            "status": "correct",
            "timing_samples_ms": _make_samples(138.5912322995, 30),
            "median_ms": 138.5912322995,
        }
        tp14 = build_report.compute_throughput_metrics("CUDA/14", res14)
        self.assertTrue(tp14["verified"])
        self.assertEqual(tp14["samples"], 30)
        expected_gflops_14 = (2 * (4096 ** 3)) / (138.5912322995 * 1e6)
        self.assertAlmostEqual(tp14["effective_gflops"], expected_gflops_14, places=5)
        self.assertAlmostEqual(tp14["effective_tflops"], expected_gflops_14 / 1000.0, places=6)
        self.assertAlmostEqual(
            tp14["pct_rated_single_fp32"],
            ((expected_gflops_14 / 1000.0) / 8.1) * 100.0,
            places=5,
        )
        self.assertIsNone(tp14["logical_gb_s"])

        # CUDA/106: 128^4 FP32 multiplications
        res106 = {
            "status": "correct",
            "timing_samples_ms": _make_samples(7.157920122, 30),
            "median_ms": 7.157920122,
        }
        tp106 = build_report.compute_throughput_metrics("CUDA/106", res106)
        self.assertTrue(tp106["verified"])
        self.assertAlmostEqual(
            tp106["effective_gflops"],
            (128 ** 4) / (7.157920122 * 1e6),
            places=5,
        )
        self.assertIsNone(tp106["pct_rated_single_fp32"])
        self.assertIsNone(tp106["logical_gb_s"])

        # CUDA/102: 2^24 FP32 subtractions and 12 * 2^24 minimum logical bytes
        res102 = {
            "status": "correct",
            "timing_samples_ms": _make_samples(0.765951991, 30),
            "median_ms": 0.765951991,
        }
        tp102 = build_report.compute_throughput_metrics("CUDA/102", res102)
        self.assertTrue(tp102["verified"])
        self.assertAlmostEqual(
            tp102["effective_gflops"],
            (2 ** 24) / (0.765951991 * 1e6),
            places=5,
        )
        self.assertAlmostEqual(
            tp102["logical_gb_s"],
            (12 * (2 ** 24)) / (0.765951991 * 1e6),
            places=5,
        )
        self.assertIsNone(tp102["pct_rated_single_fp32"])

    def test_compute_throughput_rejects_unverified_or_under_30_samples(self) -> None:
        bad_results = [
            None,
            {},
            {"status": "correct", "timing_samples_ms": _make_samples(1.0, 29), "median_ms": 1.0},
            {"status": "incorrect", "timing_samples_ms": _make_samples(1.0, 30), "median_ms": 1.0},
            {"status": "compile_error", "timing_samples_ms": _make_samples(1.0, 30), "median_ms": 1.0},
            {"status": "correct", "timing_samples_ms": _make_samples(1.0, 30), "median_ms": None},
            {"status": "correct", "timing_samples_ms": _make_samples(1.0, 30), "median_ms": 0.0},
            {"status": "correct", "timing_samples_ms": _make_samples(1.0, 30), "median_ms": math.nan},
        ]
        for task_id in ("CUDA/14", "CUDA/106", "CUDA/102"):
            for bad in bad_results:
                with self.subTest(task_id=task_id, bad=bad):
                    tp = build_report.compute_throughput_metrics(task_id, bad)
                    self.assertFalse(tp["verified"])
                    self.assertIsNone(tp["median_ms"])
                    self.assertIsNone(tp["effective_gflops"])
                    self.assertIsNone(tp["effective_tflops"])
                    self.assertIsNone(tp["pct_rated_single_fp32"])
                    self.assertIsNone(tp["logical_gb_s"])

    def test_recorded_snapshot_report_contains_titles_evidence_specs_and_unavailable_haiku(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            for rel in (
                "benchmarks/manifest.json",
                "benchmarks/qualification_manifest.json",
                "runs/generated.json",
                "runs/probe/output/probe.json",
                "runs/validation/output/result.json",
                "runs/hard-validation/batch.json",
                "runs/day1-status.json",
                "runs/kaggle-quota.json",
            ):
                _copy_if_exists(REPO_ROOT, tmp_root, rel)

            html_text = _run_build_report(tmp_root)

        self.assertIn("GPU VERIFICATION PENDING", html_text)
        self.assertIn("Day 1 pipeline", html_text)
        self.assertIn("Timeline &amp; job status", html_text)
        self.assertIn("Probe compile+exec gate: PASS", html_text)
        self.assertIn("compile=0, exec=0", html_text)
        self.assertIn("value=31", html_text)

        # Theoretical ceiling disclosure and citation
        self.assertIn("https://www.nvidia.com/en-us/data-center/tesla-t4/", html_text)
        self.assertIn("8.1 FP32 TFLOP/s", html_text)
        self.assertIn("320+ GB/s", html_text)
        self.assertIn("16.2 TFLOP/s", html_text)
        self.assertIn("one GPU per candidate", html_text)
        self.assertIn("No hardware performance counters or hardware utilization were measured", html_text)

        # Actual verified throughput metrics from recorded day1-validation results
        self.assertIn("991.69 GFLOP/s (0.992 TFLOP/s)", html_text)
        self.assertIn("12.24% of 8.1 TFLOP/s", html_text)
        self.assertIn("37.50 GFLOP/s", html_text)
        self.assertIn("21.90 GFLOP/s", html_text)
        self.assertIn("262.84 GB/s", html_text)

        # Haiku smoke is still queued in snapshot -> must show unavailable, separate from GPT-4o
        self.assertIn("Qualification smoke (GPT-4o)", html_text)
        self.assertIn("Haiku claude-haiku-5-5", html_text)
        self.assertIn("unavailable", html_text)

        # All 20 active task IDs and titles must appear
        manifest = json.loads((REPO_ROOT / "benchmarks/manifest.json").read_text(encoding="utf-8"))
        for task in manifest["tasks"]:
            self.assertIn(task["task_id"], html_text)
            self.assertIn(task["title"], html_text)
            self.assertIn(task["difficulty"], html_text)

    def test_haiku_smoke_verified_shows_separate_throughput_when_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            for rel in (
                "benchmarks/manifest.json",
                "benchmarks/qualification_manifest.json",
                "runs/generated.json",
                "runs/probe/output/probe.json",
                "runs/validation/output/result.json",
                "runs/hard-validation/batch.json",
                "runs/kaggle-quota.json",
            ):
                _copy_if_exists(REPO_ROOT, tmp_root, rel)

            _write_json(
                tmp_root,
                "runs/day1-status.json",
                {
                    "probe": "complete",
                    "validation": "complete",
                    "haiku-smoke": "complete",
                    "hard-validation": "queued",
                    "probe_recorded": True,
                    "validation_recorded": True,
                    "haiku_submitted": True,
                    "haiku-smoke_recorded": True,
                    "hard_validation_submitted": True,
                },
            )
            _write_json(
                tmp_root,
                "runs/haiku-smoke/output/result.json",
                {
                    "batch_id": "day1-haiku-smoke",
                    "elapsed_seconds": 9.5,
                    "results": [
                        {"case_id": "broken", "task_id": "CUDA/102", "status": "compile_error", "timing_samples_ms": [], "median_ms": None},
                        {"case_id": "incorrect", "task_id": "CUDA/102", "status": "incorrect", "timing_samples_ms": [], "median_ms": None},
                        {"case_id": "generated", "task_id": "CUDA/102", "status": "correct", "timing_samples_ms": _make_samples(0.8, 30), "median_ms": 0.8},
                    ],
                },
            )

            html_text = _run_build_report(tmp_root)

        self.assertIn("HAIKU SMOKE VERIFIED · REFERENCE VALIDATION PENDING", html_text)
        # GPT-4o qualification metrics remain intact
        self.assertIn("21.90 GFLOP/s", html_text)
        self.assertIn("262.84 GB/s", html_text)
        # Haiku metrics computed separately from 0.8 ms median
        self.assertIn("20.97 GFLOP/s", html_text)
        self.assertIn("251.66 GB/s", html_text)

    def test_completion_gate_requires_probe_compile_and_exec(self) -> None:
        manifest = json.loads((REPO_ROOT / "benchmarks/manifest.json").read_text(encoding="utf-8"))
        all_ref_results = [
            {
                "case_id": "reference-" + t["task_id"].split("/")[-1],
                "task_id": t["task_id"],
                "status": "correct",
                "compile_exit_code": 0,
                "test_exit_code": 0,
                "benchmark_exit_code": 0,
                "timing_samples_ms": _make_samples(2.0, 30),
                "median_ms": 2.0,
            }
            for t in manifest["tasks"]
        ]
        smoke_pass_payload = {
            "batch_id": "day1-haiku-smoke",
            "results": [
                {"case_id": "broken", "task_id": "CUDA/102", "status": "compile_error", "timing_samples_ms": [], "median_ms": None},
                {"case_id": "incorrect", "task_id": "CUDA/102", "status": "incorrect", "timing_samples_ms": [], "median_ms": None},
                {"case_id": "generated", "task_id": "CUDA/102", "status": "correct", "timing_samples_ms": _make_samples(0.8, 30), "median_ms": 0.8},
            ],
        }

        scenarios = [
            ("missing_probe", None, "HAIKU SMOKE VERIFIED · REFERENCE VALIDATION PENDING"),
            ("exec_failed", {"compile": {"returncode": 0}, "execution": {"returncode": 1}}, "GPU RESULTS RECEIVED · REVIEW REQUIRED"),
            ("compile_failed", {"compile": {"returncode": 2}, "execution": {"returncode": 0}}, "GPU RESULTS RECEIVED · REVIEW REQUIRED"),
            ("probe_passed", {"compile": {"returncode": 0}, "execution": {"returncode": 0}}, "VERIFIED ROUND TRIP"),
        ]

        for name, probe_payload, expected_status in scenarios:
            with self.subTest(scenario=name):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_root = Path(tmp_dir)
                    _copy_if_exists(REPO_ROOT, tmp_root, "benchmarks/manifest.json")
                    _copy_if_exists(REPO_ROOT, tmp_root, "benchmarks/qualification_manifest.json")
                    _copy_if_exists(REPO_ROOT, tmp_root, "runs/generated.json")
                    _write_json(tmp_root, "runs/hard-validation/output/result.json", {"results": all_ref_results})
                    _write_json(tmp_root, "runs/haiku-smoke/output/result.json", smoke_pass_payload)
                    if probe_payload is not None:
                        _write_json(tmp_root, "runs/probe/output/probe.json", probe_payload)

                    html_text = _run_build_report(tmp_root)

                self.assertIn(expected_status, html_text)
                if expected_status != "VERIFIED ROUND TRIP":
                    self.assertNotIn("VERIFIED ROUND TRIP", html_text)

    def test_under_30_samples_triggers_review_and_unavailable_throughput(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            _copy_if_exists(REPO_ROOT, tmp_root, "benchmarks/manifest.json")
            _copy_if_exists(REPO_ROOT, tmp_root, "benchmarks/qualification_manifest.json")
            _copy_if_exists(REPO_ROOT, tmp_root, "runs/generated.json")
            _write_json(tmp_root, "runs/probe/output/probe.json", {"compile": {"returncode": 0}, "execution": {"returncode": 0}})
            _write_json(
                tmp_root,
                "runs/hard-validation/output/result.json",
                {
                    "results": [
                        {
                            "case_id": "reference-14",
                            "task_id": "CUDA/14",
                            "status": "correct",
                            "timing_samples_ms": _make_samples(100.0, 29),
                            "median_ms": 100.0,
                        }
                    ]
                },
            )

            html_text = _run_build_report(tmp_root)

        self.assertIn("GPU RESULTS RECEIVED · REVIEW REQUIRED", html_text)
        # 2*4096^3 / (100 * 1e6) = 1374.39 GFLOP/s must NOT appear since only 29 samples exist
        self.assertNotIn("1374.39 GFLOP/s", html_text)
        self.assertIn("unavailable", html_text)


if __name__ == "__main__":
    unittest.main()
