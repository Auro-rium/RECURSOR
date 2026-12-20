"""Offline fixture tests for recursor.arena.reporting and generated HTML evaluation."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import html as html_lib
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor.arena import reporting as arena_report  # noqa: E402


DEV_TASKS = [
    ("CUDA/185", "Bank-conflict-aware logarithm lookup", "memory_layout", "hard"),
    ("CUDA/207", "Vectorized bitwise element computation", "memory_layout", "hard"),
    ("CUDA/115", "Coalesced odd/even separation", "memory_layout", "medium"),
    ("CUDA/134", "Warp-level moving-energy reduction", "reductions", "hard"),
    ("CUDA/189", "Cooperative parallel prefix sum", "reductions", "hard"),
    ("CUDA/90", "Shared-memory dot product", "reductions", "medium"),
    ("CUDA/168", "Batched 32x32 matrix multiplication", "tiled_numerics", "hard"),
    ("CUDA/120", "Smith-Waterman sequence alignment", "tiled_numerics", "hard"),
    ("CUDA/14", "Shared-memory matrix multiplication", "tiled_numerics", "medium"),
    ("CUDA/121", "Red-black Gauss-Seidel Poisson solver", "stencils", "hard"),
    ("CUDA/231", "201-tap Gaussian convolution", "stencils", "hard"),
    ("CUDA/20", "One-dimensional stencil", "stencils", "medium"),
]

HELDOUT_TASKS = [
    ("CUDA/172", "Occupancy-aware pairwise distances", "memory_layout", "hard"),
    ("CUDA/22", "Tiled matrix transpose", "memory_layout", "medium"),
    ("CUDA/136", "Grid-stride maximum reduction", "reductions", "hard"),
    ("CUDA/99", "Hierarchical L2 norm", "reductions", "medium"),
    ("CUDA/126", "Sparse CSR matrix-vector multiplication", "tiled_numerics", "hard"),
    ("CUDA/106", "Kronecker matrix product", "tiled_numerics", "medium"),
    ("CUDA/124", "Two-dimensional wave propagation", "stencils", "hard"),
    ("CUDA/114", "Shared-memory bilinear interpolation", "stencils", "medium"),
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_manifest(root: Path) -> None:
    tasks = []
    for tid, title, family, diff in DEV_TASKS:
        tasks.append(
            {
                "task_id": tid,
                "title": title,
                "family": family,
                "split": "development",
                "difficulty": diff,
            }
        )
    for tid, title, family, diff in HELDOUT_TASKS:
        tasks.append(
            {
                "task_id": tid,
                "title": title,
                "family": family,
                "split": "heldout",
                "difficulty": diff,
            }
        )
    manifest_dir = root / "benchmarks"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "version": "v2",
                "name": "RECURSOR-20 v2 (fixture)",
                "upstream_commit": "a7010c15104402ea085e66baf845c60cd0f9991e",
                "tasks": tasks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _samples(center: float, count: int = 30, spread: float = 0.05) -> list[float]:
    return [round(center + ((i % 5) - 2) * spread, 6) for i in range(count)]


def _make_batch_case(case_id: str, task_id: str, source: str) -> dict:
    return {
        "case_id": case_id,
        "task_id": task_id,
        "candidate_source": source,
        "context_files": [],
        "test_files": [{"path": "test/test_main.cu", "content": "int main() { return 0; }\n"}],
        "build_command": "nvcc -I include -o test.out solution.cu test/*.cu -arch=native",
        "test_command": "./test.out",
        "benchmark_command": "./test.out --perf",
        "timeout_seconds": 60,
    }


def _make_case_result(
    case_id: str,
    task_id: str,
    source: str,
    status: str,
    *,
    samples: list[float] | None = None,
    compile_log: str = "",
    test_log: str = "",
    benchmark_log: str = "",
) -> dict:
    if status == "correct":
        timing = list(samples or [])
        sorted_t = sorted(timing)
        mid = len(sorted_t) // 2
        median_ms = (
            sorted_t[mid]
            if len(sorted_t) % 2 == 1
            else (sorted_t[mid - 1] + sorted_t[mid]) / 2.0
        )
        return {
            "case_id": case_id,
            "task_id": task_id,
            "source_sha256": _sha256(source),
            "status": "correct",
            "compile_exit_code": 0,
            "test_exit_code": 0,
            "benchmark_exit_code": 0,
            "timing_samples_ms": timing,
            "median_ms": median_ms,
            "compile_log": compile_log,
            "test_log": test_log,
            "benchmark_log": benchmark_log,
            "elapsed_seconds": 2.1,
        }
    return {
        "case_id": case_id,
        "task_id": task_id,
        "source_sha256": _sha256(source),
        "status": status,
        "compile_exit_code": 2 if status == "compile_error" else 0,
        "test_exit_code": 1 if status == "incorrect" else None,
        "benchmark_exit_code": None,
        "timing_samples_ms": [],
        "median_ms": None,
        "compile_log": compile_log,
        "test_log": test_log,
        "benchmark_log": benchmark_log,
        "elapsed_seconds": 0.9,
    }


class _ScriptAndTagParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[tuple[dict[str, str | None], str]] = []
        self.links: list[dict[str, str | None]] = []
        self.details_ids: list[str] = []
        self._in_script = False
        self._cur_attrs: dict[str, str | None] = {}
        self._cur_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "script":
            self._in_script = True
            self._cur_attrs = attr_map
            self._cur_buf = []
        elif tag == "link":
            self.links.append(attr_map)
        elif tag == "details" and "id" in attr_map and attr_map["id"]:
            self.details_ids.append(attr_map["id"])

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._cur_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_script:
            self.scripts.append((self._cur_attrs, "".join(self._cur_buf)))
            self._in_script = False
            self._cur_attrs = {}
            self._cur_buf = []


class ArenaReportTests(unittest.TestCase):
    def _build_complete_fixture(self, root: Path, secret_value: str = "") -> tuple[Path, Path]:
        _make_manifest(root)
        run_dir = root / "runs" / "day2"
        run_dir.mkdir(parents=True, exist_ok=True)
        output = root / "artifacts" / "day2-report.html"

        attempts: list[dict] = []
        batch_a_cases: list[dict] = []
        batch_a_results: list[dict] = []
        batch_b_cases: list[dict] = []
        batch_b_results: list[dict] = []

        for idx, (tid, _, _, _) in enumerate(DEV_TASKS):
            num = tid.split("/")[1]
            in_a = idx < 6
            cases_target = batch_a_cases if in_a else batch_b_cases
            results_target = batch_a_results if in_a else batch_b_results

            ref_center = 2.0 + idx * 0.5
            ref_src = f"// reference kernel for {tid}\n__global__ void ref_{num}() {{}}\n"
            cases_target.append(_make_batch_case(f"reference-{num}", tid, ref_src))
            results_target.append(
                _make_case_result(
                    f"reference-{num}",
                    tid,
                    ref_src,
                    "correct",
                    samples=_samples(ref_center, 30, 0.04),
                )
            )

            for s_idx, strat in enumerate(("direct", "memory", "parallel")):
                cid = f"cuda-{num}-{strat}"
                # Make task 0 direct fail inference; task 1 memory compile_error; task 2 parallel incorrect; task 3 parallel timeout.
                if idx == 0 and strat == "direct":
                    err_msg = f"Backboard HTTP 502 {secret_value} </script><img onerror=alert(9)>"
                    attempts.append(
                        {
                            "case_id": cid,
                            "task_id": tid,
                            "strategy": strat,
                            "status": "inference_error",
                            "source": None,
                            "provider": "anthropic",
                            "model": "claude-haiku-5-5",
                            "usage": {"input_tokens": 100, "output_tokens": 0, "total_tokens": 100},
                            "elapsed_seconds": 1.25,
                            "error": err_msg,
                            "prompt_sha256": _sha256(f"prompt-{cid}"),
                        }
                    )
                    continue

                src = f"// {cid} <script>alert('xss')</script>\n__global__ void k_{num}_{strat}() {{}}\n"
                if idx == 0 and strat == "memory":
                    src = f"// </script><img src=x onerror=alert(1)>\n__global__ void k_{num}_{strat}() {{}}\n"

                attempts.append(
                    {
                        "case_id": cid,
                        "task_id": tid,
                        "strategy": strat,
                        "status": "generated",
                        "source": src,
                        "provider": "anthropic",
                        "model": "claude-haiku-5-5",
                        "usage": {"input_tokens": 200 + idx, "output_tokens": 300 + s_idx * 10, "total_tokens": 500 + idx + s_idx * 10},
                        "elapsed_seconds": 2.0 + s_idx * 0.3,
                        "error": None,
                        "prompt_sha256": _sha256(f"prompt-{cid}"),
                    }
                )
                cases_target.append(_make_batch_case(cid, tid, src))

                if idx == 1 and strat == "memory":
                    results_target.append(
                        _make_case_result(
                            cid,
                            tid,
                            src,
                            "compile_error",
                            compile_log="solution.cu(2): error: <bad> & </script> syntax",
                        )
                    )
                elif idx == 2 and strat == "parallel":
                    results_target.append(
                        _make_case_result(
                            cid,
                            tid,
                            src,
                            "incorrect",
                            test_log="assertion failed at index 7",
                        )
                    )
                elif idx == 3 and strat == "parallel":
                    results_target.append(
                        _make_case_result(
                            cid,
                            tid,
                            src,
                            "timeout",
                            test_log="Process timed out after 60s",
                        )
                    )
                else:
                    # memory fastest (beats ref), parallel slower than ref, direct slightly faster/equal
                    mult = 0.75 if strat == "memory" else (0.90 if strat == "direct" else 1.25)
                    results_target.append(
                        _make_case_result(
                            cid,
                            tid,
                            src,
                            "correct",
                            samples=_samples(ref_center * mult, 30, 0.02),
                        )
                    )

        (run_dir / "attempts.json").write_text(json.dumps(attempts, indent=2), encoding="utf-8")

        for bid, cases, results, elapsed in (
            ("day2-baseline-a", batch_a_cases, batch_a_results, 120.5),
            ("day2-baseline-b", batch_b_cases, batch_b_results, 118.2),
        ):
            bdir = run_dir / bid
            (bdir / "output").mkdir(parents=True, exist_ok=True)
            (bdir / "batch.json").write_text(
                json.dumps({"batch_id": bid, "cases": cases}, indent=2),
                encoding="utf-8",
            )
            (bdir / "output" / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": bid,
                        "environment": {
                            "gpu_name": "Tesla T4",
                            "nvcc_version": "13.0 (V13.0.88)",
                            "compute_capability": "7.5",
                        },
                        "results": results,
                        "elapsed_seconds": elapsed,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        (run_dir / "jobs.json").write_text(
            json.dumps(
                {
                    "day2-baseline-a": {"batch_id": "day2-baseline-a", "kernel_id": "owner/recursor-day2-a"},
                    "day2-baseline-b": {"batch_id": "day2-baseline-b", "kernel_id": "owner/recursor-day2-b"},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (run_dir / "job-status.json").write_text(
            json.dumps(
                {
                    "day2-baseline-a": {"status": "complete", "recorded": True},
                    "day2-baseline-b": {"status": "complete", "recorded": True},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return run_dir, output

    def test_workload_audit_excludes_failed_candidate_and_preserves_raw_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, output = self._build_complete_fixture(root)
            evidence = {"batch_id": "day2-audit-115", "elements": 67108864,
                        "status": "complete", "reference_status": "correct",
                        "candidates": {"cuda-115-direct": {"status": "incorrect",
                                                           "test_exit_code": -6,
                                                           "test_log": "assertion failed"}}}
            with patch("recursor.arena.audit.audit_evidence", return_value=evidence):
                summary = arena_report.report(root, run_dir, output)
            lb = json.loads((run_dir / "leaderboard.json").read_text())
            candidate = next(c for c in lb["candidates"] if c["case_id"] == "cuda-115-direct")
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["summary"]["valid_candidates"], 31)
            self.assertEqual(candidate["final_status"], "audit_incorrect")
            self.assertEqual(candidate["gpu_status"], "correct")
            self.assertEqual(candidate["timing"]["sample_count"], 30)
            self.assertIsNone(candidate["speedup_vs_ref"])
            self.assertNotIn(candidate["case_id"], {c["case_id"] for c in lb["ranked_candidates"]})
            self.assertIn("67,108,864", output.read_text())

    def test_complete_day2_arena_ranking_heatmap_dispersion_and_html(self) -> None:
        secret = "bb-super-secret-token-98765"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, output = self._build_complete_fixture(root, secret_value=secret)

            with patch.dict(os.environ, {"BACKBOARD_API_KEY": secret}):
                summary = arena_report.report(root, run_dir, output)

            self.assertTrue(summary["ok"])
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["reasons"], [])

            lb_path = run_dir / "leaderboard.json"
            self.assertTrue(lb_path.is_file())
            self.assertTrue(output.is_file())

            lb = json.loads(lb_path.read_text(encoding="utf-8"))
            self.assertEqual(lb["status"], "complete")
            self.assertTrue(lb["complete"])
            self.assertEqual(len(lb["tasks"]), 12)
            self.assertEqual(len(lb["candidates"]), 36)

            # 36 total: 1 inference_error, 1 compile_error, 1 incorrect, 1 timeout => 32 valid, 34 compiled
            self.assertEqual(lb["summary"]["valid_candidates"], 32)
            self.assertEqual(lb["summary"]["compiled_candidates"], 34)
            self.assertEqual(lb["summary"]["inference_errors"], 1)
            self.assertEqual(lb["summary"]["failures"], 4)
            self.assertEqual(lb["best_vs_reference"]["solved_tasks"], 12)
            self.assertEqual(lb["best_vs_reference"]["tasks_beating_reference"], 12)

            # Verify valid candidates are sorted by median_ms ascending
            medians = [c["timing"]["median_ms"] for c in lb["ranked_candidates"]]
            self.assertEqual(len(medians), 32)
            self.assertEqual(medians, sorted(medians))
            self.assertEqual(
                [c["latency_rank"] for c in lb["ranked_candidates"]],
                list(range(1, 33)),
            )

            # Verify timing dispersion populated
            first_cand = lb["ranked_candidates"][0]
            self.assertEqual(first_cand["timing"]["sample_count"], 30)
            self.assertGreater(first_cand["timing"]["iqr_ms"], 0.0)
            self.assertGreater(first_cand["timing"]["stdev_ms"], 0.0)
            self.assertIsNotNone(first_cand["timing"]["cv_pct"])
            self.assertIsNotNone(first_cand["timing"]["mad_ms"])

            # Verify inference cost not fabricated
            self.assertIsNone(lb["inference"]["recorded_cost_usd"])
            self.assertGreater(lb["inference"]["total_tokens"], 0)

            # Evaluate generated HTML
            html_text = output.read_text(encoding="utf-8")
            self.assertTrue(html_text.startswith("<!doctype html>"))
            self.assertIn("</html>", html_text)
            self.assertIn("12 &times; 3 Strategy Heatmap", html_text)
            self.assertIn("Replayable Per-Task Kernel Race", html_text)
            self.assertIn("Best Candidate vs Same-Batch Reference", html_text)
            self.assertIn("All Failures &amp; Incomplete Slots (4)", html_text)

            # No secret leakage
            self.assertNotIn(secret, html_text)
            self.assertNotIn(secret, json.dumps(lb))

            # No heldout leakage
            for held_tid, _, _, _ in HELDOUT_TASKS:
                self.assertNotIn(held_tid, html_text)
                self.assertNotIn(held_tid, json.dumps(lb))

            # XSS payload must never appear unescaped in HTML body or script tags
            self.assertNotIn("<script>alert('xss')</script>", html_text)
            self.assertNotIn("</script><img", html_text)
            self.assertIn(html_lib.escape("<script>alert('xss')</script>", quote=True), html_text)

            parser = _ScriptAndTagParser()
            parser.feed(html_text)
            self.assertEqual(len(parser.details_ids), 36)

            # Zero external stylesheet or script references
            for link_attrs in parser.links:
                href = link_attrs.get("href") or ""
                self.assertFalse(href.startswith(("http://", "https://", "//")))
            for script_attrs, _ in parser.scripts:
                self.assertIsNone(script_attrs.get("src"))

            by_id = {attrs.get("id"): body for attrs, body in parser.scripts}
            self.assertIn("leaderboard-data", by_id)
            self.assertIn("replay-data", by_id)
            embedded_lb = json.loads(by_id["leaderboard-data"])
            self.assertEqual(embedded_lb["summary"], lb["summary"])
            embedded_replay = json.loads(by_id["replay-data"])
            self.assertEqual(len(embedded_replay), 12)
            self.assertEqual(len(embedded_replay[0]["lanes"]), 4)

    def test_same_batch_reference_isolation_and_missing_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_manifest(root)
            run_dir = root / "runs" / "day2"
            run_dir.mkdir(parents=True, exist_ok=True)
            output = root / "artifacts" / "day2-report.html"

            # Put conflicting Day 1 hard-validation reference-185 to confirm it is NEVER used.
            day1_res_dir = root / "runs" / "hard-validation" / "output"
            day1_res_dir.mkdir(parents=True, exist_ok=True)
            (day1_res_dir / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day1-hard-validation",
                        "environment": {},
                        "results": [
                            _make_case_result(
                                "reference-185",
                                "CUDA/185",
                                "__global__ void d1() {}",
                                "correct",
                                samples=_samples(999.0, 30),
                            )
                        ],
                        "elapsed_seconds": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            src_185 = "__global__ void cand185() {}"
            src_207 = "__global__ void cand207() {}"
            ref_185_a = "__global__ void ref185a() {}"
            ref_185_b = "__global__ void ref185b() {}"

            attempts = [
                {
                    "case_id": "c-185-direct",
                    "task_id": "CUDA/185",
                    "strategy": "direct",
                    "status": "generated",
                    "source": src_185,
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {"total_tokens": 10},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("p1"),
                },
                {
                    "case_id": "c-207-direct",
                    "task_id": "CUDA/207",
                    "strategy": "direct",
                    "status": "generated",
                    "source": src_207,
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {"total_tokens": 10},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("p2"),
                },
            ]
            (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")

            # Batch A has c-185-direct AND reference-185 (median=10.0), plus c-207-direct WITHOUT reference-207.
            (run_dir / "day2-baseline-a" / "output").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-a" / "batch.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-a",
                        "cases": [
                            _make_batch_case("c-185-direct", "CUDA/185", src_185),
                            _make_batch_case("reference-185", "CUDA/185", ref_185_a),
                            _make_batch_case("c-207-direct", "CUDA/207", src_207),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "day2-baseline-a" / "output" / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-a",
                        "environment": {"gpu_name": "Tesla T4"},
                        "results": [
                            _make_case_result("c-185-direct", "CUDA/185", src_185, "correct", samples=_samples(5.0, 30, 0.0)),
                            _make_case_result("reference-185", "CUDA/185", ref_185_a, "correct", samples=_samples(10.0, 30, 0.0)),
                            _make_case_result("c-207-direct", "CUDA/207", src_207, "correct", samples=_samples(4.0, 30, 0.0)),
                        ],
                        "elapsed_seconds": 5.0,
                    }
                ),
                encoding="utf-8",
            )

            # Batch B has a DIFFERENT reference-185 (median=2.0) and a reference-207 (median=8.0) - must NOT leak to Batch A candidates!
            (run_dir / "day2-baseline-b" / "output").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-b" / "batch.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-b",
                        "cases": [
                            _make_batch_case("reference-185", "CUDA/185", ref_185_b),
                            _make_batch_case("reference-207", "CUDA/207", "__global__ void r207b() {}"),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "day2-baseline-b" / "output" / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-b",
                        "environment": {"gpu_name": "Tesla T4"},
                        "results": [
                            _make_case_result("reference-185", "CUDA/185", ref_185_b, "correct", samples=_samples(2.0, 30, 0.0)),
                            _make_case_result("reference-207", "CUDA/207", "__global__ void r207b() {}", "correct", samples=_samples(8.0, 30, 0.0)),
                        ],
                        "elapsed_seconds": 3.0,
                    }
                ),
                encoding="utf-8",
            )

            arena_report.report(root, run_dir, output)
            lb = json.loads((run_dir / "leaderboard.json").read_text(encoding="utf-8"))
            by_cid = {c["case_id"]: c for c in lb["candidates"]}

            self.assertAlmostEqual(by_cid["c-185-direct"]["reference"]["median_ms"], 10.0)
            self.assertAlmostEqual(by_cid["c-185-direct"]["speedup_vs_ref"], 2.0)

            # c-207-direct was in day2-baseline-a, which had NO reference-207; must NOT borrow from day2-baseline-b!
            self.assertIsNone(by_cid["c-207-direct"]["reference"])
            self.assertIsNone(by_cid["c-207-direct"]["speedup_vs_ref"])
            self.assertFalse(lb["complete"])

    def test_requires_at_least_30_valid_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_manifest(root)
            run_dir = root / "runs" / "day2"
            run_dir.mkdir(parents=True, exist_ok=True)
            output = root / "artifacts" / "day2-report.html"

            src = "__global__ void k29() {}"
            ref_src = "__global__ void r29() {}"
            (run_dir / "attempts.json").write_text(
                json.dumps(
                    [
                        {
                            "case_id": "c-185-direct",
                            "task_id": "CUDA/185",
                            "strategy": "direct",
                            "status": "generated",
                            "source": src,
                            "provider": "anthropic",
                            "model": "claude-haiku-5-5",
                            "usage": {},
                            "elapsed_seconds": 1.0,
                            "error": None,
                            "prompt_sha256": _sha256("p"),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (run_dir / "day2-baseline-a" / "output").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-a" / "batch.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-a",
                        "cases": [
                            _make_batch_case("c-185-direct", "CUDA/185", src),
                            _make_batch_case("reference-185", "CUDA/185", ref_src),
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "day2-baseline-a" / "output" / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-a",
                        "environment": {},
                        "results": [
                            _make_case_result("c-185-direct", "CUDA/185", src, "correct", samples=_samples(1.0, 29)),
                            _make_case_result("reference-185", "CUDA/185", ref_src, "correct", samples=_samples(2.0, 29)),
                        ],
                        "elapsed_seconds": 2.0,
                    }
                ),
                encoding="utf-8",
            )

            summary = arena_report.report(root, run_dir, output)
            lb = json.loads((run_dir / "leaderboard.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["complete"])
            self.assertEqual(lb["ranked_candidates"], [])
            cand = next(c for c in lb["candidates"] if c["case_id"] == "c-185-direct")
            self.assertFalse(cand["valid"])
            self.assertEqual(cand["final_status"], "insufficient_samples")
            self.assertEqual(cand["timing"]["sample_count"], 29)
            self.assertIsNone(cand["speedup_vs_ref"])

    def test_incomplete_pending_not_submitted_and_failed_batch_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_manifest(root)
            run_dir = root / "runs" / "day2"
            run_dir.mkdir(parents=True, exist_ok=True)
            output = root / "artifacts" / "day2-report.html"

            src_pending = "__global__ void kp() {}"
            src_unsub = "__global__ void ku() {}"
            src_failed_batch = "__global__ void kf() {}"
            attempts = [
                {
                    "case_id": "c-185-direct",
                    "task_id": "CUDA/185",
                    "strategy": "direct",
                    "status": "generated",
                    "source": src_pending,
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("p1"),
                },
                {
                    "case_id": "c-185-memory",
                    "task_id": "CUDA/185",
                    "strategy": "memory",
                    "status": "generated",
                    "source": src_unsub,
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("p2"),
                },
                {
                    "case_id": "c-168-direct",
                    "task_id": "CUDA/168",
                    "strategy": "direct",
                    "status": "generated",
                    "source": src_failed_batch,
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("p3"),
                },
            ]
            (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")

            # Batch A exists without result.json (running)
            (run_dir / "day2-baseline-a").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-a" / "batch.json").write_text(
                json.dumps({"batch_id": "day2-baseline-a", "cases": [_make_batch_case("c-185-direct", "CUDA/185", src_pending)]}),
                encoding="utf-8",
            )
            # Batch B exists without result.json (failed)
            (run_dir / "day2-baseline-b").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-b" / "batch.json").write_text(
                json.dumps({"batch_id": "day2-baseline-b", "cases": [_make_batch_case("c-168-direct", "CUDA/168", src_failed_batch)]}),
                encoding="utf-8",
            )
            (run_dir / "job-status.json").write_text(
                json.dumps(
                    {
                        "day2-baseline-a": {"status": "running", "recorded": False},
                        "day2-baseline-b": {"status": "error", "recorded": False},
                    }
                ),
                encoding="utf-8",
            )

            summary = arena_report.report(root, run_dir, output)
            self.assertEqual(summary["status"], "incomplete")
            self.assertFalse(summary["complete"])
            lb = json.loads((run_dir / "leaderboard.json").read_text(encoding="utf-8"))
            by_cid = {c["case_id"]: c for c in lb["candidates"]}
            self.assertEqual(by_cid["c-185-direct"]["final_status"], "pending_gpu")
            self.assertEqual(by_cid["c-185-memory"]["final_status"], "not_submitted")
            self.assertEqual(by_cid["c-168-direct"]["final_status"], "batch_failed")
            self.assertEqual(by_cid["cuda-20-parallel"]["final_status"], "missing")
            self.assertEqual(lb["ranked_candidates"], [])

    def test_rejects_tampered_sha256_and_attempt_batch_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_manifest(root)
            run_dir = root / "runs" / "day2"
            run_dir.mkdir(parents=True, exist_ok=True)
            output = root / "artifacts" / "day2-report.html"

            src_a = "__global__ void real_a() {}"
            src_b = "__global__ void real_b() {}"
            (run_dir / "attempts.json").write_text(
                json.dumps(
                    [
                        {
                            "case_id": "c-185-direct",
                            "task_id": "CUDA/185",
                            "strategy": "direct",
                            "status": "generated",
                            "source": src_a,
                            "provider": "anthropic",
                            "model": "claude-haiku-5-5",
                            "usage": {},
                            "elapsed_seconds": 1.0,
                            "error": None,
                            "prompt_sha256": _sha256("p1"),
                        },
                        {
                            "case_id": "c-168-direct",
                            "task_id": "CUDA/168",
                            "strategy": "direct",
                            "status": "generated",
                            "source": src_b,
                            "provider": "anthropic",
                            "model": "claude-haiku-5-5",
                            "usage": {},
                            "elapsed_seconds": 1.0,
                            "error": None,
                            "prompt_sha256": _sha256("p2"),
                        },
                    ]
                ),
                encoding="utf-8",
            )

            # Batch A: tampered result source_sha256
            (run_dir / "day2-baseline-a" / "output").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-a" / "batch.json").write_text(
                json.dumps({"batch_id": "day2-baseline-a", "cases": [_make_batch_case("c-185-direct", "CUDA/185", src_a)]}),
                encoding="utf-8",
            )
            bad_res = _make_case_result("c-185-direct", "CUDA/185", src_a, "correct", samples=_samples(1.0, 30))
            bad_res["source_sha256"] = "0" * 64
            (run_dir / "day2-baseline-a" / "output" / "result.json").write_text(
                json.dumps({"batch_id": "day2-baseline-a", "environment": {}, "results": [bad_res], "elapsed_seconds": 1.0}),
                encoding="utf-8",
            )

            # Batch B: valid batch result, but batch candidate_source differs from attempts.json source
            altered_b = "__global__ void tampered_b() {}"
            (run_dir / "day2-baseline-b" / "output").mkdir(parents=True, exist_ok=True)
            (run_dir / "day2-baseline-b" / "batch.json").write_text(
                json.dumps({"batch_id": "day2-baseline-b", "cases": [_make_batch_case("c-168-direct", "CUDA/168", altered_b)]}),
                encoding="utf-8",
            )
            (run_dir / "day2-baseline-b" / "output" / "result.json").write_text(
                json.dumps(
                    {
                        "batch_id": "day2-baseline-b",
                        "environment": {},
                        "results": [_make_case_result("c-168-direct", "CUDA/168", altered_b, "correct", samples=_samples(1.0, 30))],
                        "elapsed_seconds": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            summary = arena_report.report(root, run_dir, output)
            self.assertEqual(summary["status"], "verification_error")
            self.assertFalse(summary["complete"])
            lb = json.loads((run_dir / "leaderboard.json").read_text(encoding="utf-8"))
            self.assertEqual(lb["ranked_candidates"], [])
            by_cid = {c["case_id"]: c for c in lb["candidates"]}
            self.assertEqual(by_cid["c-185-direct"]["final_status"], "verification_error")
            self.assertEqual(by_cid["c-168-direct"]["final_status"], "verification_error")

    def test_heldout_records_excluded_and_sqlite_ledger_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, output = self._build_complete_fixture(root)

            # Inject a heldout attempt record into attempts.json; report must ignore/exclude it.
            attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
            attempts.append(
                {
                    "case_id": "leak-172-direct",
                    "task_id": "CUDA/172",
                    "strategy": "direct",
                    "status": "generated",
                    "source": "__global__ void secret_heldout_kernel() {}",
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "usage": {"total_tokens": 999},
                    "elapsed_seconds": 1.0,
                    "error": None,
                    "prompt_sha256": _sha256("heldout"),
                }
            )
            (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")

            # Create read-only SQLite ledger fixture
            db_path = root / "runs" / "recursor.sqlite"
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, config_json TEXT NOT NULL, created_at TEXT NOT NULL)")
                conn.execute(
                    "CREATE TABLE gpu_reservations (batch_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, reserved_seconds REAL NOT NULL, actual_seconds REAL, status TEXT NOT NULL, reserved_at TEXT NOT NULL, settled_at TEXT)"
                )
                conn.execute(
                    "INSERT INTO runs VALUES (?, ?, ?)",
                    ("day2-baseline", json.dumps({"day2_gpu_limit_seconds": 10800}), "2026-12-20T00:00:00+00:00"),
                )
                conn.execute(
                    "INSERT INTO gpu_reservations VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("day2-baseline-a", "day2-baseline", 4800.0, 120.5, "settled", "2026-12-20T00:00:00+00:00", "2026-12-20T00:03:00+00:00"),
                )
                conn.execute(
                    "INSERT INTO gpu_reservations VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("day2-baseline-b", "day2-baseline", 4800.0, 118.2, "settled", "2026-12-20T00:00:00+00:00", "2026-12-20T00:03:00+00:00"),
                )

            arena_report.report(root, run_dir, output)
            lb_text = (run_dir / "leaderboard.json").read_text(encoding="utf-8")
            html_text = output.read_text(encoding="utf-8")
            lb = json.loads(lb_text)

            self.assertNotIn("secret_heldout_kernel", lb_text)
            self.assertNotIn("secret_heldout_kernel", html_text)
            self.assertNotIn("CUDA/172", lb_text)
            self.assertNotIn("CUDA/172", html_text)
            self.assertIsNotNone(lb["gpu_ledger"])
            self.assertAlmostEqual(lb["gpu_ledger"]["day2_settled_seconds"], 238.7)
            self.assertAlmostEqual(lb["gpu_ledger"]["limit_seconds"], 10800.0)

    def test_cli_module_invocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, output = self._build_complete_fixture(root)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = arena_report.main(
                    ["--root", str(root), "--run-dir", str(run_dir), "--output", str(output)]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["status"], "complete")
            self.assertTrue((run_dir / "leaderboard.json").is_file())
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
