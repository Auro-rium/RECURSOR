"""Mocked HTTP tests for recursor.inference.BackboardClient."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch
import urllib.error

from recursor.inference import BACKBOARD_MESSAGES_URL, BackboardClient, BackboardError


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object] | str) -> None:
        if isinstance(payload, str):
            self._raw = payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class BackboardClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api_key = "test-secret-key-do-not-use"
        self.client = BackboardClient(
            api_key=self.api_key,
            provider="openrouter",
            model="moonshotai/kimi-k2.6",
            timeout=45.0,
        )

    def test_request_format_fresh_thread_and_response_fields(self) -> None:
        captured: list[tuple[object, float | None]] = []

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            captured.append((req, timeout))
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": (
                        "Here is the kernel:\n"
                        "```cuda\n"
                        "#include <cuda_runtime.h>\n"
                        "__global__ void scale(float* x) { x[threadIdx.x] *= 2.0f; }\n"
                        "```\n"
                    ),
                    "message_id": "msg-123",
                    "thread_id": "thr-456",
                    "model_provider": "openrouter",
                    "model_name": "moonshotai/kimi-k2.6",
                    "input_tokens": 21,
                    "output_tokens": 34,
                    "total_tokens": 55,
                    "context_usage": {"utilization": 0.02},
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.client.generate("Write a CUDA scaling kernel.")

        self.assertEqual(len(captured), 1)
        req, timeout = captured[0]
        self.assertEqual(timeout, 45.0)
        self.assertEqual(req.full_url, BACKBOARD_MESSAGES_URL)
        self.assertEqual(req.get_method(), "POST")
        normalized_headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(normalized_headers.get("x-api-key"), self.api_key)
        self.assertEqual(normalized_headers.get("content-type"), "application/json")

        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(
            body,
            {
                "content": "Write a CUDA scaling kernel.",
                "llm_provider": "openrouter",
                "model_name": "moonshotai/kimi-k2.6",
                "memory": "off",
                "web_search": "off",
                "stream": False,
            },
        )
        self.assertNotIn("thread_id", body)

        self.assertEqual(
            result["source"],
            "#include <cuda_runtime.h>\n"
            "__global__ void scale(float* x) { x[threadIdx.x] *= 2.0f; }",
        )
        self.assertEqual(result["provider"], "openrouter")
        self.assertEqual(result["model"], "moonshotai/kimi-k2.6")
        self.assertEqual(result["message_id"], "msg-123")
        self.assertEqual(result["thread_id"], "thr-456")
        self.assertEqual(
            result["usage"],
            {
                "input_tokens": 21,
                "output_tokens": 34,
                "total_tokens": 55,
                "context_usage": {"utilization": 0.02},
            },
        )
        self.assertIsInstance(result["elapsed_seconds"], float)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.0)

    def test_consecutive_calls_do_not_reuse_thread_id(self) -> None:
        bodies: list[dict[str, object]] = []

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            bodies.append(json.loads(req.data.decode("utf-8")))
            idx = len(bodies)
            return _FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": "```cu\n__global__ void k() {}\n```",
                    "message_id": f"msg-{idx}",
                    "thread_id": f"thr-{idx}",
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            first = self.client.generate("First prompt")
            second = self.client.generate("Second prompt")

        self.assertEqual(first["thread_id"], "thr-1")
        self.assertEqual(second["thread_id"], "thr-2")
        self.assertNotIn("thread_id", bodies[0])
        self.assertNotIn("thread_id", bodies[1])

    def test_prefers_cuda_fence_over_bash_and_picks_longest_code_fence(self) -> None:
        content = (
            "Compile:\n"
            "```bash\n"
            "nvcc -o test.out solution.cu\n"
            "```\n"
            "Snippet:\n"
            "```cpp\n"
            "void helper() {}\n"
            "```\n"
            "Full solution:\n"
            "```c++\n"
            "#include <cuda_runtime.h>\n"
            "__global__ void add_one(int* out) {\n"
            "    int idx = threadIdx.x;\n"
            "    out[idx] += 1;\n"
            "}\n"
            "```\n"
        )
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"status": "COMPLETED", "content": content}),
        ):
            result = self.client.generate("Implement add_one")

        self.assertIn("__global__ void add_one(int* out)", result["source"])
        self.assertNotIn("nvcc", result["source"])

    def test_four_backtick_and_tilde_fences_and_crlf(self) -> None:
        content = (
            "````cuda\r\n"
            "// Example: ```nvcc solution.cu```\r\n"
            "__global__ void noop(int* x) { *x = 1; }\r\n"
            "````\r\n"
        )
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"status": "COMPLETED", "content": content}),
        ):
            result = self.client.generate("Implement noop")

        self.assertIn("__global__ void noop(int* x)", result["source"])

        tilde_content = "~~~cuda\n__global__ void tilde_k() {}\n~~~"
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"status": "COMPLETED", "content": tilde_content}),
        ):
            tilde_result = self.client.generate("Implement tilde_k")

        self.assertEqual(tilde_result["source"], "__global__ void tilde_k() {}")

    def test_accepts_unfenced_raw_cuda_source_and_nested_usage(self) -> None:
        raw_code = "#include <cuda_runtime.h>\n__global__ void k(float* a) { a[0] = 0.0f; }"
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {
                    "status": "COMPLETED",
                    "content": raw_code,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
            ),
        ):
            result = self.client.generate("Raw code")

        self.assertEqual(result["source"], raw_code)
        self.assertEqual(result["usage"], {"prompt_tokens": 10, "completion_tokens": 20})
        self.assertIsNone(result["message_id"])
        self.assertIsNone(result["thread_id"])

    def test_rejects_non_completed_statuses(self) -> None:
        for bad_status in ("FAILED", "IN_PROGRESS", "REQUIRES_ACTION", "CANCELLED", None):
            payload: dict[str, object] = {
                "content": "```cuda\n__global__ void k() {}\n```",
                "error": "execution stopped",
            }
            if bad_status is not None:
                payload["status"] = bad_status

            with self.subTest(status=bad_status):
                with patch(
                    "urllib.request.urlopen",
                    return_value=_FakeHTTPResponse(payload),
                ):
                    with self.assertRaises(BackboardError):
                        self.client.generate("Prompt")

    def test_rejects_incomplete_unclosed_fence_and_non_code_content(self) -> None:
        bad_contents = [
            "",
            "   \n\t ",
            "I cannot complete this request due to policy.",
            "Here is the code:\n__global__ void k(int* x) { *x = 1; }",
            "```cuda\n__global__ void truncated(float* a) {\n    a[0] = ",
            "```text\nThis is plain text, not CUDA code.\n```",
            "```bash\nnvcc -o test.out solution.cu\n```",
            '{"error": "not code; {fake}"}',
            "I cannot write void functions in CUDA; sorry {not}.",
        ]
        for content in bad_contents:
            with self.subTest(content=content):
                with patch(
                    "urllib.request.urlopen",
                    return_value=_FakeHTTPResponse({"status": "COMPLETED", "content": content}),
                ):
                    with self.assertRaises(BackboardError):
                        self.client.generate("Prompt")

    def test_http_and_network_errors_raise_without_leaking_api_key(self) -> None:
        http_err = urllib.error.HTTPError(
            BACKBOARD_MESSAGES_URL,
            401,
            "Unauthorized",
            {},
            io.BytesIO(f"invalid key {self.api_key}".encode("utf-8")),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(BackboardError) as ctx:
                self.client.generate("Prompt")
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn(self.api_key, str(ctx.exception))

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("dns failure")):
            with self.assertRaises(BackboardError) as ctx2:
                self.client.generate("Prompt")
        self.assertIn("dns failure", str(ctx2.exception))
        self.assertNotIn(self.api_key, str(ctx2.exception))

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(BackboardError):
                self.client.generate("Prompt")

    def test_invalid_json_raises_backboard_error(self) -> None:
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse("not json at all"),
        ):
            with self.assertRaises(BackboardError):
                self.client.generate("Prompt")

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse('["unexpected", "list"]'),
        ):
            with self.assertRaises(BackboardError):
                self.client.generate("Prompt")

    def test_validation_and_secret_hygiene(self) -> None:
        self.assertNotIn(self.api_key, repr(self.client))

        with self.assertRaises(ValueError):
            BackboardClient("", "openrouter", "model")
        with self.assertRaises(ValueError):
            BackboardClient("key", "", "model")
        with self.assertRaises(ValueError):
            BackboardClient("key", "openrouter", "")
        with self.assertRaises(ValueError):
            BackboardClient("key", "openrouter", "model", timeout=0)
        with self.assertRaises(ValueError):
            BackboardClient("key", "openrouter", "model", timeout=float("nan"))
        with self.assertRaises(ValueError):
            self.client.generate("   ")


if __name__ == "__main__":
    unittest.main()
