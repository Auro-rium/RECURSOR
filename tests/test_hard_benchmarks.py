"""Tests for RECURSOR-20 v2 hard suite, migration, timing adaptation, and smoke isolation."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor import benchmarks, cli  # noqa: E402
from recursor.storage import Store  # noqa: E402

# Snapshot of overlapping tasks from the archived v1 qualification manifest
# (adapted_test_digest must remain byte-identical for overlapping tasks).
V1_OVERLAPPING_ADAPTED_DIGESTS = {
    "CUDA/115": "b35c7480ff4aea904552872cb95be113263fc947b9c6cc1b404fd3bd417c3491",
    "CUDA/90": "38a7bfbe145ed4437dcb717d3a787140a32791186814468ce0272d1d040738b6",
    "CUDA/99": "fcd0b984a305fbd729ab3e2072d372b50ca5f7c93c5aa6ead980627864315cfc",
    "CUDA/14": "9826a230c539b3372329a734c8403df319cf6e9f579f1d8e90d6c4fd7f79ea8d",
    "CUDA/168": "72b9e5a82ca31a55fac2e41f246b6b2a5b97287e493befde1f7eb080ab112667",
    "CUDA/106": "7d2fe242a8525af2042a41e2a3cc983ef403e0fc1595371bb20d6f9ade035050",
    "CUDA/22": "b30aaaf8d339181aee3a36134a9f7c2807bab4dba5843ecf54b5fe61b6603786",
    "CUDA/126": "ac36ab3dbe0f7c0380dbc758fba79778153e058d134fcf26281ecc6dd1b10b26",
    "CUDA/20": "e700e4a287c389039ac93db74272ede2ed67b96534628089caf6872b6a8770ff",
    "CUDA/114": "5671ca655a61694866eab6cfaf6e5403453b81910d35cc8787ca83859bb0fa01",
}

V1_SMOKE_ADAPTED_DIGEST = "896c0db1b289cbde8d6548e8ff33b3a564ab858aef6d41d11a464b5912ec2714"


def _seed_temp_upstream(tmp_root: Path) -> None:
    src_archive = REPO_ROOT / "runs" / "upstream" / benchmarks.ARCHIVE
    dst_archive = tmp_root / "runs" / "upstream" / benchmarks.ARCHIVE
    dst_archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_archive, dst_archive)


class HardBenchmarkSuiteTests(unittest.TestCase):
    maxDiff = None

    def test_v2_manifest_selection_metadata_and_overlapping_bytes(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
            manifest = benchmarks.build_manifest(REPO_ROOT)

        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["version"], "v2")
        self.assertEqual(manifest["upstream_commit"], benchmarks.COMMIT)
        self.assertEqual(manifest["upstream_archive_sha256"], benchmarks.SHA256)
        self.assertEqual(manifest["smoke_task_id"], "CUDA/102")
        self.assertEqual(manifest["hardware_target"]["accelerator"], "NvidiaTeslaT4")
        self.assertEqual(manifest["hardware_target"]["sm"], "7.5")
        self.assertEqual(manifest["hardware_target"]["cuda_toolkit"], "13.0")
        self.assertEqual(
            manifest["difficulty_summary"],
            {
                "total": {"hard": 12, "medium": 8},
                "development": {"hard": 8, "medium": 4},
                "heldout": {"hard": 4, "medium": 4},
            },
        )

        expected_tasks = {
            "memory_layout": {
                "development": [("CUDA/185", "hard"), ("CUDA/207", "hard"), ("CUDA/115", "medium")],
                "heldout": [("CUDA/172", "hard"), ("CUDA/22", "medium")],
            },
            "reductions": {
                "development": [("CUDA/134", "hard"), ("CUDA/189", "hard"), ("CUDA/90", "medium")],
                "heldout": [("CUDA/136", "hard"), ("CUDA/99", "medium")],
            },
            "tiled_numerics": {
                "development": [("CUDA/168", "hard"), ("CUDA/120", "hard"), ("CUDA/14", "medium")],
                "heldout": [("CUDA/126", "hard"), ("CUDA/106", "medium")],
            },
            "stencils": {
                "development": [("CUDA/121", "hard"), ("CUDA/231", "hard"), ("CUDA/20", "medium")],
                "heldout": [("CUDA/124", "hard"), ("CUDA/114", "medium")],
            },
        }

        actual_by_family_split: dict[str, dict[str, list[tuple[str, str]]]] = {}
        by_id = {}
        for entry in manifest["tasks"]:
            self.assertTrue(isinstance(entry.get("title"), str) and entry["title"])
            self.assertIn(entry["difficulty"], ("hard", "medium"))
            self.assertTrue(entry["source_digest"])
            self.assertTrue(entry["adapted_test_digest"])
            self.assertTrue(entry["build_command"])
            fam_map = actual_by_family_split.setdefault(entry["family"], {"development": [], "heldout": []})
            fam_map[entry["split"]].append((entry["task_id"], entry["difficulty"]))
            by_id[entry["task_id"]] = entry

        self.assertEqual(actual_by_family_split, expected_tasks)
        self.assertNotIn("CUDA/102", by_id)

        for tid, expected_digest in V1_OVERLAPPING_ADAPTED_DIGESTS.items():
            self.assertEqual(by_id[tid]["adapted_test_digest"], expected_digest, msg=tid)

        # Verify CUDA/102 smoke adapted test bytes also remain identical to v1.
        smoke_problem = benchmarks.load_tasks(REPO_ROOT)["CUDA/102"]
        smoke_tests = [
            {"path": f["path"], "content": benchmarks.adapt_test(f["content"], 102)}
            for f in smoke_problem["test_files"]
        ]
        self.assertEqual(benchmarks.digest(smoke_tests), V1_SMOKE_ADAPTED_DIGEST)

    def test_active_manifest_on_disk_matches_build_manifest(self) -> None:
        disk_path = REPO_ROOT / "benchmarks" / "manifest.json"
        self.assertTrue(disk_path.is_file())
        disk_manifest = json.loads(disk_path.read_text(encoding="utf-8"))
        with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
            expected_manifest = benchmarks.build_manifest(REPO_ROOT)
        self.assertEqual(disk_manifest, expected_manifest)

    def test_validate_manifest_difficulties_rejects_invalid_splits(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
            manifest = benchmarks.build_manifest(REPO_ROOT)
        bad_tasks = [dict(t) for t in manifest["tasks"]]
        bad_tasks[0]["difficulty"] = "medium"
        with self.assertRaises(ValueError):
            benchmarks.validate_manifest_difficulties(bad_tasks)

        with self.assertRaises(ValueError):
            benchmarks.validate_manifest_difficulties(manifest["tasks"][:-1])

    def test_adapt_test_generalizes_loop_variable_whitespace_and_increments(self) -> None:
        variants = [
            ("r", 'nvtxRangePushA("bench_region");\nfor (int r = 0; r < iters; r++) {\n    launch(r, stream);\n}\nnvtxRangePop();'),
            ("r", 'nvtxRangePushA( "bench_region" ) ;\nfor(\tint  r=0;\tr < 10 ; ++r )\n{\n    launch(r, stream);\n}\nnvtxRangePop( );'),
            ("i", 'nvtxRangePushA("bench_region");\nfor (int i = 0; i < N; i++) {\n    launch(i, stream);\n}\nnvtxRangePop();'),
        ]
        for expected_var, body in variants:
            with self.subTest(var=expected_var, body=body):
                adapted = benchmarks.adapt_test("#include <nvtx3/nvToolsExt.h>\n" + body, 185)
                self.assertIn(f"for (int {expected_var} = 0; {expected_var} < 30; ++{expected_var}) {{", adapted)
                self.assertIn("cudaEventRecord(recursor_start, stream)", adapted)
                self.assertIn(f"launch({expected_var}, stream);", adapted)
                self.assertNotIn("nvtxRangePushA", adapted)
                self.assertNotIn("nvtxRangePop", adapted)
                self.assertNotIn("nvToolsExt.h", adapted)

        # Verify default stream vs explicit stream across all 21 tasks.
        tasks = benchmarks.load_tasks(REPO_ROOT)
        explicit = {185, 207, 172, 134, 168, 120, 126, 121, 231, 124, 115, 90, 99}
        default = {189, 136, 22, 14, 106, 20, 114, 102}
        self.assertEqual(benchmarks.STREAM_TASKS, explicit)
        self.assertTrue(explicit.isdisjoint(default))
        for num in explicit | default:
            tid = f"CUDA/{num}"
            adapted = [
                benchmarks.adapt_test(f["content"], num)
                for f in tasks[tid]["test_files"]
                if "nvtxRangePushA" in f["content"]
            ]
            self.assertEqual(len(adapted), 1, msg=tid)
            expected_stream = "stream" if num in explicit else "0"
            self.assertIn(f"cudaEventRecord(recursor_start, {expected_stream})", adapted[0], msg=tid)

    def test_manifest_migration_and_conflict_checks(self) -> None:
        qual_stub = {
            "name": "RECURSOR-20 (ComputeEval-derived)",
            "upstream_commit": benchmarks.COMMIT,
            "upstream_archive_sha256": benchmarks.SHA256,
            "tasks": [{"task_id": "CUDA/102"}],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            _seed_temp_upstream(tmp_root)
            manifest_path = tmp_root / "benchmarks" / "manifest.json"
            qual_path = tmp_root / "benchmarks" / "qualification_manifest.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)

            # Conflict when manifest differs from v2 and qualification_manifest.json is absent.
            manifest_path.write_text(json.dumps(qual_stub, indent=2) + "\n", encoding="utf-8")
            with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
                with self.assertRaises(ValueError):
                    benchmarks.prepare(tmp_root)
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), qual_stub)

            # Conflict when manifest differs from both v2 and archived qualification_manifest.json.
            qual_path.write_text(json.dumps({**qual_stub, "extra": True}, indent=2) + "\n", encoding="utf-8")
            with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
                with self.assertRaises(ValueError):
                    benchmarks.prepare(tmp_root)
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), qual_stub)

            # Exact match with archived qualification_manifest.json migrates manifest and preserves qualification file.
            qual_text = json.dumps(qual_stub, indent=2) + "\n"
            qual_path.write_text(qual_text, encoding="utf-8")
            with patch("urllib.request.urlopen", side_effect=AssertionError("offline test")):
                migrated = benchmarks.prepare(tmp_root)
            self.assertEqual(migrated["version"], "v2")
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), migrated)
            self.assertEqual(qual_path.read_text(encoding="utf-8"), qual_text)

    def test_qualification_reusable_ids(self) -> None:
        old_manifest = {
            "upstream_commit": benchmarks.COMMIT,
            "upstream_archive_sha256": benchmarks.SHA256,
            "tasks": [
                {
                    "task_id": "CUDA/102",
                    "source_digest": "s102",
                    "adapted_test_digest": "a102",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
                {
                    "task_id": "CUDA/115",
                    "source_digest": "s115",
                    "adapted_test_digest": "a115",
                    "build_command": "nvcc -std=c++17 -I include -o test.out solution.cu test/*.cu",
                },
                {
                    "task_id": "CUDA/90",
                    "source_digest": "s90",
                    "adapted_test_digest": "a90",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
                {
                    "task_id": "CUDA/14",
                    "source_digest": "s14",
                    "adapted_test_digest": "a14",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
                {
                    "task_id": "CUDA/22",
                    "source_digest": "s22",
                    "adapted_test_digest": "a22",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
            ],
        }
        new_manifest = {
            "upstream_commit": benchmarks.COMMIT,
            "upstream_archive_sha256": benchmarks.SHA256,
            "tasks": [
                # Exact match -> reusable
                {
                    "task_id": "CUDA/115",
                    "source_digest": "s115",
                    "adapted_test_digest": "a115",
                    "build_command": "nvcc -std=c++17 -I include -o test.out solution.cu test/*.cu",
                },
                # Changed adapted_test_digest -> NOT reusable
                {
                    "task_id": "CUDA/90",
                    "source_digest": "s90",
                    "adapted_test_digest": "a90-changed",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
                # Changed source_digest -> NOT reusable
                {
                    "task_id": "CUDA/14",
                    "source_digest": "s14-changed",
                    "adapted_test_digest": "a14",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
                # Changed build_command -> NOT reusable
                {
                    "task_id": "CUDA/22",
                    "source_digest": "s22",
                    "adapted_test_digest": "a22",
                    "build_command": "nvcc -std=c++17 -I include -o test.out solution.cu test/*.cu",
                },
                # New task -> NOT reusable
                {
                    "task_id": "CUDA/185",
                    "source_digest": "s185",
                    "adapted_test_digest": "a185",
                    "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
                },
            ],
        }
        self.assertEqual(benchmarks.qualification_reusable_ids(new_manifest, old_manifest), ["CUDA/115"])

        qual_path = REPO_ROOT / "benchmarks" / "qualification_manifest.json"
        active_path = REPO_ROOT / "benchmarks" / "manifest.json"
        self.assertTrue(qual_path.is_file())
        qual_disk = json.loads(qual_path.read_text(encoding="utf-8"))
        active_disk = json.loads(active_path.read_text(encoding="utf-8"))
        self.assertNotEqual(qual_disk, active_disk)
        self.assertEqual(
            set(benchmarks.qualification_reusable_ids(active_disk, qual_disk)),
            set(V1_OVERLAPPING_ADAPTED_DIGESTS),
        )

    def test_smoke_outside_suite_and_report_difficulty(self) -> None:
        with self.assertRaises(ValueError):
            benchmarks.candidate_case("CUDA/102", "c1", "// src", root=REPO_ROOT)
        case = benchmarks.candidate_case("CUDA/102", "c1", "// src", root=REPO_ROOT, allow_smoke=True)
        self.assertEqual(case["task_id"], "CUDA/102")
        self.assertEqual(len(benchmarks.smoke_cases("// src", root=REPO_ROOT)), 3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "report.db"
            batch = {
                "batch_id": "val-diff-check",
                "cases": [
                    {"case_id": "reference-185", "task_id": "CUDA/185", "candidate_source": "// 185"},
                    {"case_id": "reference-115", "task_id": "CUDA/115", "candidate_source": "// 115"},
                ],
            }
            result = {
                "batch_id": "val-diff-check",
                "environment": {"gpu_name": "Tesla T4", "nvcc_version": "13.0", "compute_capability": "7.5"},
                "elapsed_seconds": 5.0,
                "results": [
                    {
                        "case_id": "reference-185",
                        "task_id": "CUDA/185",
                        "source_sha256": hashlib.sha256(b"// 185").hexdigest(),
                        "status": "correct",
                        "median_ms": 0.5,
                        "timing_samples_ms": [0.5],
                        "elapsed_seconds": 2.0,
                    },
                    {
                        "case_id": "reference-115",
                        "task_id": "CUDA/115",
                        "source_sha256": hashlib.sha256(b"// 115").hexdigest(),
                        "status": "correct",
                        "median_ms": 0.3,
                        "timing_samples_ms": [0.3],
                        "elapsed_seconds": 2.0,
                    },
                ],
            }
            with Store(db_path) as store:
                store.create_run("run-1", {"kind": "validate"})
                store.record_batch("run-1", batch, result)

            buf = io.StringIO()
            with redirect_stdout(buf), patch.object(cli, "_load_local_env"):
                rc = cli.main(["--root", str(REPO_ROOT), "--db", str(db_path), "report"])
            self.assertEqual(rc, cli.EXIT_OK)
            report_out = json.loads(buf.getvalue())
            self.assertEqual(report_out["difficulty_summary"]["total"], {"hard": 12, "medium": 8})
            batch_summary = report_out["runs"][0]["batches"][0]
            self.assertEqual(batch_summary["difficulty_counts"], {"hard": 1, "medium": 1})
            self.assertEqual([c["difficulty"] for c in batch_summary["cases"]], ["hard", "medium"])


if __name__ == "__main__":
    unittest.main()
