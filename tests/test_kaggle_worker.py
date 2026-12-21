"""Unit tests for worker/runner.py and recursor/kaggle_worker.py (mocked CLI/runner, no live API)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor import kaggle_worker  # noqa: E402
from worker import runner  # noqa: E402


def _make_sample_case(
    case_id: str = "case-1",
    task_id: str = "CUDA/1",
    candidate_source: str = (
        "#include <cuda_runtime.h>\n"
        '#include "include/contract.h"\n'
        "__global__ void k() {}\n"
        "void launch() { k<<<1, 1>>>(); cudaDeviceSynchronize(); }\n"
    ),
    benchmark_command: str | None = "./test.out --perf",
    timeout_seconds: int = 30,
) -> dict:
    return {
        "case_id": case_id,
        "task_id": task_id,
        "candidate_source": candidate_source,
        "context_files": [{"path": "include/contract.h", "content": "#pragma once\nvoid launch();\n"}],
        "test_files": [
            {"path": "test/test_a.cu", "content": "void test_a() {}\n"},
            {"path": "test/test_b.cu", "content": "int main() { return 0; }\n"},
        ],
        "build_command": "nvcc -I include -o test.out solution.cu test/*.cu -arch=native",
        "test_command": "./test.out",
        "benchmark_command": benchmark_command,
        "timeout_seconds": timeout_seconds,
    }


class RunnerTests(unittest.TestCase):
    def test_query_environment_parses_nvidia_smi_and_nvcc(self) -> None:
        calls: list[tuple[list[str], bool]] = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("shell")))
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Tesla T4, 7.5, 535.104.05, 15360 MiB\n", stderr=""
                )
            if cmd[0] == "nvcc":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.2, V12.2.140\n",
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {cmd}")

        with patch("subprocess.run", side_effect=fake_run):
            env = runner.query_environment()

        self.assertEqual(env["gpu_name"], "Tesla T4")
        self.assertEqual(env["compute_capability"], "7.5")
        self.assertEqual(env["driver_version"], "535.104.05")
        self.assertEqual(env["gpu_memory"], "15360 MiB")
        self.assertEqual(env["nvcc_version"], "12.2 (V12.2.140)")
        self.assertTrue(all(shell is False for _, shell in calls))

    def test_query_environment_missing_tools_does_not_fabricate(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError("no binary")):
            env = runner.query_environment()

        self.assertIsNone(env["gpu_name"])
        self.assertIsNone(env["nvcc_version"])
        self.assertIsNone(env["compute_capability"])
        self.assertIn("nvidia_smi_error", env)
        self.assertIn("nvcc_error", env)

    def test_run_batch_allows_zero_cases(self) -> None:
        batch = {"batch_id": "empty-batch", "cases": []}
        with patch("subprocess.run", side_effect=FileNotFoundError("no gpu")):
            result = runner.run_batch(batch)

        self.assertEqual(result["batch_id"], "empty-batch")
        self.assertEqual(result["results"], [])
        self.assertIsInstance(result["environment"], dict)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.0)

    def test_run_case_correct_with_glob_expansion_and_timing(self) -> None:
        case = _make_sample_case()
        expected_sha = hashlib.sha256(case["candidate_source"].encode("utf-8")).hexdigest()
        recorded_calls: list[tuple[list[str], dict]] = []

        def fake_run(cmd, **kwargs):
            recorded_calls.append((cmd, kwargs))
            if cmd[0] == "nvcc":
                return subprocess.CompletedProcess(cmd, 0, stdout="ptxas info\n", stderr="")
            if cmd == ["./test.out"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="PASS\n", stderr="")
            if cmd == ["./test.out", "--perf"]:
                lines = "\n".join(f"RECURSOR_TIMING_MS={1.0 + i * 0.1:.3f}" for i in range(30))
                return subprocess.CompletedProcess(cmd, 0, stdout=lines + "\n", stderr="")
            raise AssertionError(f"unexpected command: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            case_dir = Path(tmp_dir) / "case"
            with patch("subprocess.run", side_effect=fake_run):
                res = runner.run_case(case, case_dir)

            self.assertTrue((case_dir / "solution.cu").is_file())
            self.assertTrue((case_dir / "include/contract.h").is_file())
            self.assertTrue((case_dir / "test/test_a.cu").is_file())
            self.assertTrue((case_dir / "test/test_b.cu").is_file())

        self.assertEqual(res["status"], "correct")
        self.assertEqual(res["source_sha256"], expected_sha)
        self.assertEqual(res["compile_exit_code"], 0)
        self.assertEqual(res["test_exit_code"], 0)
        self.assertEqual(res["benchmark_exit_code"], 0)
        self.assertEqual(len(res["timing_samples_ms"]), 30)
        self.assertAlmostEqual(res["median_ms"], 2.45, places=6)
        self.assertIn("ptxas info", res["compile_log"])
        self.assertIn("PASS", res["test_log"])

        build_cmd, build_kwargs = recorded_calls[0]
        self.assertEqual(
            build_cmd,
            [
                "nvcc",
                "-I",
                "include",
                "-o",
                "test.out",
                "solution.cu",
                "test/test_a.cu",
                "test/test_b.cu",
                "-arch=native",
                "--ptxas-options=-v",
            ],
        )
        self.assertIs(build_kwargs["shell"], False)

    def test_parse_ptxas_info_extracts_regs_smem_spills(self) -> None:
        log = (
            "ptxas info    : Used 48 registers, 2048 bytes smem, 360 bytes cmem[0]\n"
            "ptxas info    : 16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n"
            "ptxas info    : Used 32 registers, 4096 bytes smem\n"
        )
        parsed = runner.parse_ptxas_info(log)
        self.assertEqual(
            parsed,
            {
                "registers_per_thread": 48,
                "smem_bytes": 4096,
                "spill_bytes": 20,
                "spill_stores_bytes": 8,
                "spill_loads_bytes": 12,
            },
        )
        self.assertIsNone(runner.parse_ptxas_info("compiled cleanly with no ptxas"))

    def test_run_case_correct_without_benchmark_command(self) -> None:
        case = _make_sample_case(benchmark_command=None)
        called: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            called.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_run):
                res = runner.run_case(case, Path(tmp_dir) / "case")

        self.assertEqual(res["status"], "correct")
        self.assertIsNone(res["benchmark_exit_code"])
        self.assertEqual(res["timing_samples_ms"], [])
        self.assertIsNone(res["median_ms"])
        self.assertEqual(len(called), 2)

    def test_run_case_incorrect_skips_benchmark(self) -> None:
        case = _make_sample_case()
        called: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            called.append(cmd)
            if cmd[0] == "nvcc":
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd == ["./test.out"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="mismatch at idx 3\n")
            raise AssertionError("benchmark should not run when correctness fails")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_run):
                res = runner.run_case(case, Path(tmp_dir) / "case")

        self.assertEqual(res["status"], "incorrect")
        self.assertEqual(res["compile_exit_code"], 0)
        self.assertEqual(res["test_exit_code"], 1)
        self.assertIsNone(res["benchmark_exit_code"])
        self.assertEqual(res["timing_samples_ms"], [])
        self.assertIsNone(res["median_ms"])
        self.assertIn("mismatch", res["test_log"])
        self.assertEqual(len(called), 2)

    def test_run_case_compile_error_skips_test_and_benchmark(self) -> None:
        case = _make_sample_case()

        def fake_run(cmd, **kwargs):
            if cmd[0] == "nvcc":
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="syntax error\n")
            raise AssertionError("test/benchmark should not run on compile error")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_run):
                res = runner.run_case(case, Path(tmp_dir) / "case")

        self.assertEqual(res["status"], "compile_error")
        self.assertEqual(res["compile_exit_code"], 2)
        self.assertIsNone(res["test_exit_code"])
        self.assertIsNone(res["benchmark_exit_code"])
        self.assertIn("syntax error", res["compile_log"])

    def test_run_case_timeouts_across_phases(self) -> None:
        for fail_phase in ("compile", "test", "benchmark"):
            with self.subTest(fail_phase=fail_phase):
                case = _make_sample_case(timeout_seconds=5)

                def fake_run(cmd, **kwargs):
                    if cmd[0] == "nvcc":
                        if fail_phase == "compile":
                            raise subprocess.TimeoutExpired(cmd, 5, output="partial compile\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if cmd == ["./test.out"]:
                        if fail_phase == "test":
                            raise subprocess.TimeoutExpired(cmd, 5, output="partial test\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
                    if cmd == ["./test.out", "--perf"]:
                        raise subprocess.TimeoutExpired(cmd, 5, output="partial bench\n")
                    raise AssertionError(f"unexpected cmd: {cmd}")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    with patch("subprocess.run", side_effect=fake_run):
                        res = runner.run_case(case, Path(tmp_dir) / "case")

                self.assertEqual(res["status"], "timeout")
                if fail_phase == "compile":
                    self.assertIsNone(res["compile_exit_code"])
                    self.assertIn("partial compile", res["compile_log"])
                elif fail_phase == "test":
                    self.assertEqual(res["compile_exit_code"], 0)
                    self.assertIsNone(res["test_exit_code"])
                    self.assertIn("partial test", res["test_log"])
                else:
                    self.assertEqual(res["test_exit_code"], 0)
                    self.assertIsNone(res["benchmark_exit_code"])
                    self.assertIn("partial bench", res["benchmark_log"])

    def test_run_case_rejects_invalid_or_missing_timing(self) -> None:
        for bench_stdout in ("no timing line\n", "RECURSOR_TIMING_MS=nan\n", "RECURSOR_TIMING_MS=-0.5\n"):
            with self.subTest(bench_stdout=bench_stdout):
                case = _make_sample_case()

                def fake_run(cmd, **kwargs):
                    if cmd[0] == "nvcc":
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if cmd == ["./test.out"]:
                        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout=bench_stdout, stderr="")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    with patch("subprocess.run", side_effect=fake_run):
                        res = runner.run_case(case, Path(tmp_dir) / "case")

                self.assertEqual(res["status"], "error")
                self.assertEqual(res["timing_samples_ms"], [])
                self.assertIsNone(res["median_ms"])

    def test_safe_relative_paths_and_unsafe_argv_rejected(self) -> None:
        for bad_path in ("../escape.cu", "/etc/passwd", "a/../../b.h", "a\\b.h", "x\x00y", "C:foo.cu"):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError):
                    runner.safe_relative_path(bad_path)

        with tempfile.TemporaryDirectory() as tmp_dir:
            case_dir = Path(tmp_dir)
            (case_dir / "solution.cu").write_text("", encoding="utf-8")
            for bad_cmd in (
                "gcc solution.cu",
                "nvcc -o /tmp/evil solution.cu",
                "nvcc ../secret.cu",
                "nvcc -ccbin /bin/sh solution.cu",
                "nvcc missing/*.cu",
            ):
                with self.subTest(bad_cmd=bad_cmd):
                    with self.assertRaises(ValueError):
                        runner.prepare_build_argv(bad_cmd, case_dir)

            for bad_exec in ("./other.out", "python test.py", "./test.out /etc/passwd", "./test.out ../x"):
                with self.subTest(bad_exec=bad_exec):
                    with self.assertRaises(ValueError):
                        runner.prepare_runner_argv(bad_exec)

    def test_candidate_source_policy(self) -> None:
        valid_cuda = (
            "#include <cuda_runtime.h>\n"
            "#include <cstdio>\n"
            '#include "include/contract.h"\n'
            "// system() in comment is ignored\n"
            '__global__ void k() { printf("asm ok\\n"); }\n'
            "void launch() { int read = 1; (void)read; k<<<1, 1>>>(); }\n"
        )
        self.assertEqual(runner.validate_candidate_source(valid_cuda), [])

        bad_sources = [
            '#include "/etc/passwd"\nvoid launch() {}',
            '#include "../secret.h"\nvoid launch() {}',
            "#include_next <stdio.h>\nvoid launch() {}",
            '#embed "secret.bin"\nvoid launch() {}',
            "#include <fstream>\nvoid launch() {}",
            'void launch() { fopen("/etc/passwd", "r"); }',
            'void launch() { system("id"); }',
            "#include <sys/socket.h>\nvoid launch() {}",
            '__global__ void k() { asm volatile("nop;"); }',
        ]
        for src in bad_sources:
            with self.subTest(src=src):
                violations = runner.validate_candidate_source(src)
                self.assertTrue(violations, f"Expected violation for: {src}")


class KaggleWorkerTests(unittest.TestCase):
    def test_make_batch_kernel_id_and_validation(self) -> None:
        kid = kaggle_worker.make_batch_kernel_id("alice", "Day1_Batch_01", unique_suffix="ab12")
        self.assertEqual(kid, "alice/recursor-day1-batch-01-ab12")
        owner, slug = kaggle_worker.validate_kernel_id(kid)
        self.assertEqual(owner, "alice")
        self.assertEqual(kaggle_worker.slugify(slug), slug)

        for bad in ("noslash", "alice/UpperCase", "alice/bad_slug", "alice/", "/slug", "alice/" + "a" * 60):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    kaggle_worker.validate_kernel_id(bad)

    def test_package_batch_metadata_and_self_contained_script(self) -> None:
        batch = {
            "batch_id": "batch-pkg-1",
            "cases": [_make_sample_case(candidate_source='// quotes """ \'\'\'\n__global__ void k() {}\n')],
        }
        kernel_id = "alice/recursor-batch-pkg-1"

        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = kaggle_worker.package_batch(batch, Path(tmp_dir) / "pkg", kernel_id)
            meta = json.loads((pkg_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
            script_text = (pkg_dir / "kernel.py").read_text(encoding="utf-8")

        self.assertEqual(meta["id"], kernel_id)
        self.assertEqual(kaggle_worker.slugify(meta["title"]), "recursor-batch-pkg-1")
        self.assertIs(meta["is_private"], True)
        self.assertIs(meta["enable_gpu"], True)
        self.assertIs(meta["enable_tpu"], False)
        self.assertIs(meta["enable_internet"], False)
        self.assertEqual(meta["language"], "python")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertEqual(meta["code_file"], "kernel.py")
        self.assertEqual(meta["accelerator"], "NvidiaTeslaT4")

        compile(script_text, "kernel.py", "exec")
        self.assertIn("def run_batch(", script_text)
        self.assertIn("RECURSOR_TIMING_MS", script_text)
        self.assertIn("batch-pkg-1", script_text)
        self.assertNotIn("# --- CLI ENTRYPOINT ---", script_text)

    def test_packaged_script_executes_zero_cases_standalone(self) -> None:
        batch = {"batch_id": "zero-batch", "cases": []}
        kernel_id = "alice/recursor-zero-batch"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            pkg_dir = kaggle_worker.package_batch(batch, tmp / "pkg", kernel_id)
            script_path = pkg_dir / "kernel.py"

            spec = importlib.util.spec_from_file_location("packaged_kaggle_kernel", script_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            run_dir = tmp / "kaggle_working"
            run_dir.mkdir()
            prev_cwd = Path.cwd()
            try:
                os.chdir(run_dir)
                with patch("subprocess.run", side_effect=FileNotFoundError("mocked")):
                    rc = mod.run_embedded_batch()
            finally:
                os.chdir(prev_cwd)

            self.assertEqual(rc, 0)
            written = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(written["batch_id"], "zero-batch")
            self.assertEqual(written["results"], [])

    def test_submit_and_wait_full_lifecycle_mocked_cli(self) -> None:
        case = _make_sample_case()
        batch = {"batch_id": "batch-live-mock", "cases": [case]}
        kernel_id = "alice/recursor-batch-live-mock"
        expected_sha = hashlib.sha256(case["candidate_source"].encode("utf-8")).hexdigest()
        expected_result = {
            "batch_id": "batch-live-mock",
            "environment": {"gpu_name": "Tesla T4", "nvcc_version": "12.2", "compute_capability": "7.5"},
            "results": [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "source_sha256": expected_sha,
                    "status": "correct",
                    "compile_exit_code": 0,
                    "test_exit_code": 0,
                    "benchmark_exit_code": 0,
                    "timing_samples_ms": [1.5, 1.4, 1.6],
                    "median_ms": 1.5,
                    "compile_log": "",
                    "test_log": "ok",
                    "benchmark_log": "RECURSOR_TIMING_MS=1.5",
                    "elapsed_seconds": 0.42,
                }
            ],
            "elapsed_seconds": 0.75,
        }

        statuses = iter(
            [
                f'{kernel_id} has status "queued"',
                f'{kernel_id} has status "KernelWorkerStatus.RUNNING"',
                f'{kernel_id} has status "complete"',
            ]
        )
        cli_calls: list[tuple[list[str], bool]] = []

        def fake_cli(cmd, **kwargs):
            cli_calls.append((cmd, kwargs.get("shell")))
            self.assertGreater(kwargs["timeout"], 0)
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="Kernel version 1 pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=next(statuses), stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(expected_result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="Output files downloaded", stderr="")
            raise AssertionError(f"unexpected CLI command: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_cli):
                actual = kaggle_worker.submit_and_wait(
                    batch,
                    Path(tmp_dir),
                    kernel_id,
                    timeout_seconds=120,
                    poll_seconds=0,
                )

        self.assertEqual(actual, expected_result)
        self.assertEqual(len(cli_calls), 5)
        self.assertTrue(all(shell is False for _, shell in cli_calls))
        push_cmd = cli_calls[0][0]
        self.assertEqual(push_cmd[:4], ["kaggle", "kernels", "push", "-p"])
        self.assertEqual(push_cmd[push_cmd.index("--timeout") + 1], "120")
        self.assertEqual(push_cmd[push_cmd.index("--accelerator") + 1], "NvidiaTeslaT4")
        self.assertEqual(cli_calls[1][0], ["kaggle", "kernels", "status", kernel_id])
        self.assertEqual(cli_calls[4][0][:4], ["kaggle", "kernels", "output", kernel_id])

    def test_packaged_script_emits_result_to_kaggle_working_when_present(self) -> None:
        batch = {"batch_id": "kw-batch", "cases": []}
        kernel_id = "alice/recursor-kw-batch"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            pkg_dir = kaggle_worker.package_batch(batch, tmp / "pkg", kernel_id)
            script_path = pkg_dir / "kernel.py"
            spec = importlib.util.spec_from_file_location("packaged_kaggle_kw", script_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            other_cwd = tmp / "other_cwd"
            other_cwd.mkdir()
            fake_kw = tmp / "fake_kaggle_working"
            fake_kw.mkdir()
            real_path = Path

            def patched_path(*args, **kwargs):
                if args == ("/kaggle/working",):
                    return fake_kw
                return real_path(*args, **kwargs)

            prev_cwd = Path.cwd()
            try:
                os.chdir(other_cwd)
                with patch.object(mod, "Path", side_effect=patched_path):
                    mod.Path.cwd = real_path.cwd
                    with patch("subprocess.run", side_effect=FileNotFoundError("mocked")):
                        rc = mod.run_embedded_batch()
            finally:
                os.chdir(prev_cwd)

            self.assertEqual(rc, 0)
            self.assertTrue((other_cwd / "result.json").is_file())
            self.assertTrue((fake_kw / "result.json").is_file())
            kw_json = json.loads((fake_kw / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(kw_json["batch_id"], "kw-batch")

    def test_resume_and_wait_never_pushes(self) -> None:
        batch = {"batch_id": "resume-batch", "cases": []}
        kernel_id = "alice/recursor-resume-batch"
        expected_result = {
            "batch_id": "resume-batch",
            "environment": {"gpu_name": "Tesla T4", "nvcc_version": "12.2", "compute_capability": "7.5"},
            "results": [],
            "elapsed_seconds": 0.12,
        }
        cli_calls: list[list[str]] = []

        def fake_cli(cmd, **kwargs):
            cli_calls.append(cmd)
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                raise AssertionError("resume_and_wait must never push")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel_id} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "result.json").write_text(json.dumps(expected_result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_cli):
                actual = kaggle_worker.resume_and_wait(
                    batch, Path(tmp_dir), kernel_id, timeout_seconds=60, poll_seconds=0
                )

        self.assertEqual(actual, expected_result)
        self.assertEqual([c[:3] for c in cli_calls], [["kaggle", "kernels", "status"], ["kaggle", "kernels", "output"]])

    def test_submit_and_wait_zero_cases_mocked_cli(self) -> None:
        batch = {"batch_id": "empty-submit", "cases": []}
        kernel_id = "alice/recursor-empty-submit"
        expected_result = {
            "batch_id": "empty-submit",
            "environment": {"gpu_name": "Tesla T4", "nvcc_version": "12.2", "compute_capability": "7.5"},
            "results": [],
            "elapsed_seconds": 0.05,
        }

        def fake_cli(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel_id} has status "complete"', stderr="")
            if cmd[:3] == ["kaggle", "kernels", "output"]:
                out_dir = Path(cmd[cmd.index("-p") + 1])
                (out_dir / "result.json").write_text(json.dumps(expected_result), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_cli):
                actual = kaggle_worker.submit_and_wait(batch, Path(tmp_dir), kernel_id, poll_seconds=0)

        self.assertEqual(actual, expected_result)

    def test_kaggle_push_error_with_zero_exit_code(self) -> None:
        result = subprocess.CompletedProcess(["kaggle"], 0, stdout="Kernel push error: Maximum batch GPU session count of 2 reached.", stderr="")
        with patch("subprocess.run", return_value=result):
            with self.assertRaises(kaggle_worker.KaggleWorkerError):
                kaggle_worker._run_kaggle_cli(["kernels", "push"], 30, "push")

    def test_submit_and_wait_status_error_fails_without_output_pull(self) -> None:
        batch = {"batch_id": "fail-batch", "cases": []}
        kernel_id = "alice/recursor-fail-batch"

        def fake_cli(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f'{kernel_id} has status "KernelWorkerStatus.ERROR"', stderr=""
                )
            raise AssertionError(f"should not run: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("subprocess.run", side_effect=fake_cli):
                with self.assertRaises(kaggle_worker.KaggleWorkerError):
                    kaggle_worker.submit_and_wait(batch, Path(tmp_dir), kernel_id, poll_seconds=0)

    def test_submit_and_wait_subprocess_timeout_and_deadline_timeout(self) -> None:
        batch = {"batch_id": "timeout-batch", "cases": []}
        kernel_id = "alice/recursor-timeout-batch"

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch(
                "subprocess.run",
                side_effect=subprocess.TimeoutExpired(["kaggle", "kernels", "push"], 60),
            ):
                with self.assertRaises(kaggle_worker.KaggleTimeoutError):
                    kaggle_worker.submit_and_wait(batch, Path(tmp_dir), kernel_id, poll_seconds=0)

        monotonic_ticks = iter([100.0, 100.1, 100.2, 115.0])

        def fake_running(cmd, **kwargs):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
            if cmd[:3] == ["kaggle", "kernels", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel_id} has status "running"', stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch(
                "recursor.kaggle_worker.time.monotonic",
                side_effect=lambda: next(monotonic_ticks, 115.0),
            ):
                with patch("subprocess.run", side_effect=fake_running):
                    with self.assertRaises(kaggle_worker.KaggleTimeoutError):
                        kaggle_worker.submit_and_wait(
                            batch, Path(tmp_dir), kernel_id, timeout_seconds=10, poll_seconds=0
                        )

    def test_submit_and_wait_rejects_corrupted_or_mismatched_results(self) -> None:
        case = _make_sample_case()
        batch = {"batch_id": "verify-batch", "cases": [case]}
        kernel_id = "alice/recursor-verify-batch"
        good_sha = hashlib.sha256(case["candidate_source"].encode("utf-8")).hexdigest()

        bad_payloads = [
            None,
            {
                "batch_id": "wrong-batch",
                "environment": {},
                "results": [],
                "elapsed_seconds": 0.1,
            },
            {
                "batch_id": "verify-batch",
                "environment": {},
                "results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "source_sha256": "0" * 64,
                        "status": "correct",
                        "timing_samples_ms": [1.0],
                        "median_ms": 1.0,
                    }
                ],
                "elapsed_seconds": 0.1,
            },
            {
                "batch_id": "verify-batch",
                "environment": {},
                "results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "source_sha256": good_sha,
                        "status": "incorrect",
                        "timing_samples_ms": [1.0],
                        "median_ms": 1.0,
                    }
                ],
                "elapsed_seconds": 0.1,
            },
            {
                "batch_id": "verify-batch",
                "environment": {},
                "results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "source_sha256": good_sha,
                        "status": "correct",
                        "timing_samples_ms": [],
                        "median_ms": None,
                    }
                ],
                "elapsed_seconds": 0.1,
            },
        ]

        for payload in bad_payloads:
            with self.subTest(payload=payload):
                def fake_cli(cmd, **kwargs):
                    if cmd[:3] == ["kaggle", "kernels", "push"]:
                        return subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr="")
                    if cmd[:3] == ["kaggle", "kernels", "status"]:
                        return subprocess.CompletedProcess(cmd, 0, stdout=f'{kernel_id} has status "complete"', stderr="")
                    if cmd[:3] == ["kaggle", "kernels", "output"]:
                        out_dir = Path(cmd[cmd.index("-p") + 1])
                        if payload is not None:
                            (out_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
                    raise AssertionError(f"unexpected cmd: {cmd}")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    with patch("subprocess.run", side_effect=fake_cli):
                        with self.assertRaises(kaggle_worker.KaggleWorkerError):
                            kaggle_worker.submit_and_wait(batch, Path(tmp_dir), kernel_id, poll_seconds=0)


if __name__ == "__main__":
    unittest.main()
