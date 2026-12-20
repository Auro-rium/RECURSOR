"""Mocked unit tests for recursor.observability.billing (no live API calls, no real secrets)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recursor.observability.billing import (  # noqa: E402
    BACKBOARD_BILLING_USAGE_URL,
    BackboardError,
    fetch_usage,
    reconcile,
    redact_secrets,
)


class _FakeHTTPResponse:
    def __init__(self, payload: object) -> None:
        if isinstance(payload, (bytes, bytearray)):
            self._raw = bytes(payload)
        elif isinstance(payload, str):
            self._raw = payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _make_billing_row(
    *,
    date: str = "2026-12-20T03:11:27",
    model: str = "claude-haiku-5-5",
    input_tokens: int = 4,
    output_tokens: int = 1921,
    cached_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
    vector_reads: int = 0,
    vector_cost_usd: float = 0.0,
    memory_write_cost_usd: float = 0.0,
    credit_type: str = "free",
    amount_deducted_usd: float = 0.0,
) -> dict[str, object]:
    return {
        "date": date,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "vector_reads": vector_reads,
        "vector_cost_usd": vector_cost_usd,
        "memory_write_cost_usd": memory_write_cost_usd,
        "credit_type": credit_type,
        "amount_deducted_usd": amount_deducted_usd,
    }


def _make_local_row(
    *,
    request_id: str,
    model: str = "claude-haiku-5-5",
    provider: str = "anthropic",
    finished_at: str | None = "2026-12-20T03:11:25+00:00",
    input_tokens: int | None = 4,
    output_tokens: int | None = 1921,
    **extra: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "request_id": request_id,
        "provider": provider,
        "model": model,
    }
    if finished_at is not None:
        row["finished_at"] = finished_at
    if input_tokens is not None:
        row["input_tokens"] = input_tokens
    if output_tokens is not None:
        row["output_tokens"] = output_tokens
    row.update(extra)
    return row


class FetchUsageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api_key = "fake-backboard-billing-key-xyz"

    def test_single_page_request_format_and_headers(self) -> None:
        captured: list[tuple[object, float | None]] = []
        row = _make_billing_row(cached_input_tokens=120, cache_write_input_tokens=45)

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            captured.append((req, timeout))
            return _FakeHTTPResponse(
                {
                    "data": [row],
                    "pagination": {"page": 1, "page_size": 100, "total": 1, "total_pages": 1},
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rows = fetch_usage(
                self.api_key,
                "2026-12-20T00:00:00Z",
                "2026-12-20T23:59:59Z",
                "claude-haiku-5-5",
                timeout=15.0,
            )

        self.assertEqual(rows, [row])
        self.assertEqual(len(captured), 1)
        req, timeout = captured[0]
        self.assertEqual(timeout, 15.0)
        self.assertEqual(req.get_method(), "GET")

        parsed = urllib.parse.urlsplit(req.full_url)
        base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        self.assertEqual(base_url, BACKBOARD_BILLING_USAGE_URL)
        params = dict(urllib.parse.parse_qsl(parsed.query))
        self.assertEqual(
            params,
            {
                "page": "1",
                "page_size": "100",
                "start": "2026-12-20T00:00:00Z",
                "end": "2026-12-20T23:59:59Z",
                "model": "claude-haiku-5-5",
            },
        )
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers.get("x-api-key"), self.api_key)
        self.assertEqual(headers.get("accept"), "application/json")
        self.assertNotIn(self.api_key, req.full_url)

    def test_multi_page_pagination_collects_all_pages(self) -> None:
        pages_requested: list[str] = []
        page_1_rows = [_make_billing_row(output_tokens=1000 + i) for i in range(100)]
        page_2_rows = [_make_billing_row(output_tokens=2000 + i) for i in range(100)]
        page_3_rows = [_make_billing_row(output_tokens=3000 + i) for i in range(25)]

        payloads = {
            "1": {
                "data": page_1_rows,
                "pagination": {"page": 1, "page_size": 100, "total": 225, "total_pages": 3},
            },
            "2": {
                "data": page_2_rows,
                "pagination": {"page": 2, "page_size": 100, "total": 225, "total_pages": 3},
            },
            "3": {
                "data": page_3_rows,
                "pagination": {"page": 3, "page_size": 100, "total": 225, "total_pages": 3},
            },
        }

        def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            params = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(req.full_url).query))
            page_str = params["page"]
            pages_requested.append(page_str)
            return _FakeHTTPResponse(payloads[page_str])

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rows = fetch_usage(
                self.api_key,
                "2026-12-20T00:00:00Z",
                "2026-12-20T23:59:59Z",
                "claude-haiku-5-5",
            )

        self.assertEqual(pages_requested, ["1", "2", "3"])
        self.assertEqual(len(rows), 225)
        self.assertEqual(rows[0]["output_tokens"], 1000)
        self.assertEqual(rows[100]["output_tokens"], 2000)
        self.assertEqual(rows[-1]["output_tokens"], 3024)

    def test_empty_and_fallback_pagination(self) -> None:
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {
                    "data": [],
                    "pagination": {"page": 1, "page_size": 100, "total": 0, "total_pages": 0},
                }
            ),
        ):
            self.assertEqual(
                fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5"),
                [],
            )

        calls = 0

        def fake_fallback(req: object, timeout: float | None = None) -> _FakeHTTPResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return _FakeHTTPResponse(
                    {
                        "data": [_make_billing_row(output_tokens=i) for i in range(2)],
                        "pagination": {"page": 1, "page_size": 2},
                    }
                )
            return _FakeHTTPResponse(
                {
                    "data": [_make_billing_row(output_tokens=99)],
                    "pagination": {"page": 2, "page_size": 2},
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_fallback):
            rows = fetch_usage(
                self.api_key,
                "2026-12-20",
                "2026-12-21",
                "claude-haiku-5-5",
                page_size=2,
            )
        self.assertEqual(calls, 2)
        self.assertEqual([r["output_tokens"] for r in rows], [0, 1, 99])

    def test_rejects_corrupted_pagination_and_payloads(self) -> None:
        bad_payloads = [
            "not json",
            ["not", "an", "object"],
            {"pagination": {"page": 1, "total_pages": 1}},
            {"data": "not-a-list"},
            {"data": ["not-a-dict"]},
            {"data": [], "pagination": "bad"},
            {"data": [], "pagination": {"page": 2, "total_pages": 2}},
            {"data": [], "pagination": {"page": 1, "total_pages": -1}},
            {"data": [], "pagination": {"page": 1, "total_pages": True}},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
                    with self.assertRaises(BackboardError):
                        fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5")

    def test_http_and_network_errors_redact_api_key(self) -> None:
        http_err = urllib.error.HTTPError(
            BACKBOARD_BILLING_USAGE_URL,
            401,
            "Unauthorized",
            {},
            io.BytesIO(f"Invalid X-API-Key: {self.api_key}".encode("utf-8")),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(BackboardError) as ctx:
                fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5")
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn(self.api_key, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

        url_err = urllib.error.URLError(f"proxy rejected {self.api_key}")
        with patch("urllib.request.urlopen", side_effect=url_err):
            with self.assertRaises(BackboardError) as ctx2:
                fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5")
        self.assertNotIn(self.api_key, str(ctx2.exception))
        self.assertIn("[REDACTED]", str(ctx2.exception))

    def test_strips_secret_keys_from_returned_items_and_redacts_env_secrets(self) -> None:
        env_secret = "env-secret-token-987654"
        payload = {
            "data": [
                {
                    **_make_billing_row(),
                    "api_key": self.api_key,
                    "access_token": env_secret,
                    "credit_type": f"promo-{self.api_key}",
                }
            ],
            "pagination": {"page": 1, "page_size": 100, "total": 1, "total_pages": 1},
        }
        with patch.dict(os.environ, {"BACKBOARD_API_KEY": env_secret}):
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
                rows = fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5")

            self.assertEqual(len(rows), 1)
            self.assertNotIn("api_key", rows[0])
            self.assertNotIn("access_token", rows[0])
            self.assertNotIn(self.api_key, json.dumps(rows[0]))
            self.assertIn("[REDACTED]", rows[0]["credit_type"])

            redacted = redact_secrets(
                f"Authorization: Bearer {env_secret} X-API-Key={self.api_key}",
                self.api_key,
            )
            self.assertNotIn(env_secret, redacted)
            self.assertNotIn(self.api_key, redacted)

    def test_fetch_usage_input_validation(self) -> None:
        for bad_key in ("", "   ", None):
            with self.assertRaises(ValueError):
                fetch_usage(bad_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5")  # type: ignore[arg-type]
        for bad_timeout in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5", timeout=bad_timeout)
        for bad_size in (0, -5, True):
            with self.assertRaises(ValueError):
                fetch_usage(self.api_key, "2026-12-20", "2026-12-21", "claude-haiku-5-5", page_size=bad_size)


class ReconcileTests(unittest.TestCase):
    def test_unique_match_preserves_zero_costs_cache_fields_and_timezones(self) -> None:
        rows = [
            _make_local_row(
                request_id="req-utc-z",
                finished_at="2026-12-20T03:11:29Z",
                input_tokens=4,
                output_tokens=1921,
                api_key="local-secret-do-not-expose",
                message_id="msg-local-only",
                prompt="secret prompt",
            ),
            _make_local_row(
                request_id="req-ist-offset",
                finished_at="2026-12-20T08:45:00+05:30",  # 03:15:00Z
                input_tokens=0,
                output_tokens=500,
            ),
            {
                "request_id": "req-time-fallback",
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
                "time": "2026-12-20T03:20:00+00:00",
                "input_tokens": 12,
                "output_tokens": 34,
            },
        ]
        billing_rows = [
            _make_billing_row(
                date="2026-12-20T03:11:27",  # naive UTC, 2s diff
                input_tokens=4,
                output_tokens=1921,
                cached_input_tokens=0,
                cache_write_input_tokens=0,
                vector_reads=0,
                vector_cost_usd=0.0,
                memory_write_cost_usd=0.0,
                credit_type="free",
                amount_deducted_usd=0,  # int zero must be preserved as 0 / 0.0
            ),
            _make_billing_row(
                date="2026-12-20T03:20:00",  # exact 300.0s diff from 03:15:00Z -> matches boundary
                input_tokens=0,
                output_tokens=500,
                cached_input_tokens=256,
                cache_write_input_tokens=128,
                vector_reads=3,
                vector_cost_usd=0.001,
                memory_write_cost_usd=0.002,
                credit_type="paid",
                amount_deducted_usd=0.015,
            ),
            _make_billing_row(
                date="2026-12-20T03:21:00",
                input_tokens=12,
                output_tokens=34,
                cached_input_tokens=0,
                cache_write_input_tokens=64,
                credit_type="included",
                amount_deducted_usd=0.0,
            ),
        ]

        matched = reconcile(rows, billing_rows)
        self.assertEqual(set(matched.keys()), {"req-utc-z", "req-ist-offset", "req-time-fallback"})

        m1 = matched["req-utc-z"]
        self.assertEqual(m1["date"], "2026-12-20T03:11:27")
        self.assertEqual(m1["credit_type"], "free")
        self.assertEqual(m1["amount_deducted_usd"], 0.0)
        self.assertIsInstance(m1["amount_deducted_usd"], float)
        self.assertEqual(m1["cached_input_tokens"], 0)
        self.assertEqual(m1["cache_write_input_tokens"], 0)
        self.assertEqual(m1["vector_reads"], 0)
        self.assertEqual(m1["vector_cost_usd"], 0.0)
        self.assertEqual(m1["memory_write_cost_usd"], 0.0)
        self.assertAlmostEqual(m1["time_delta_seconds"], 2.0)
        for forbidden in ("api_key", "message_id", "prompt", "source", "thread_id"):
            self.assertNotIn(forbidden, m1)
        self.assertNotIn("local-secret-do-not-expose", json.dumps(matched))

        m2 = matched["req-ist-offset"]
        self.assertEqual(m2["input_tokens"], 0)
        self.assertEqual(m2["cached_input_tokens"], 256)
        self.assertEqual(m2["cache_write_input_tokens"], 128)
        self.assertEqual(m2["amount_deducted_usd"], 0.015)
        self.assertAlmostEqual(m2["time_delta_seconds"], 300.0)

        m3 = matched["req-time-fallback"]
        self.assertEqual(m3["cache_write_input_tokens"], 64)
        self.assertEqual(m3["amount_deducted_usd"], 0.0)

    def test_duplicate_and_near_time_ambiguity_returns_absent_keys(self) -> None:
        # Case 1: 1 local request, 2 duplicate/near-time billing rows within 300s -> absent
        # Case 2: 2 local requests within 300s of 1 billing row -> neither matched (no double-assignment)
        # Case 3: 2 local + 2 billing all within 300s of each other -> neither matched (no guessing)
        # Case 4: 2 local + 2 billing with same tokens separated by > 300s -> both match uniquely
        rows = [
            _make_local_row(
                request_id="req-dup-billing",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=10,
                output_tokens=20,
            ),
            _make_local_row(
                request_id="req-dup-local-a",
                finished_at="2026-12-20T03:10:00Z",
                input_tokens=30,
                output_tokens=40,
            ),
            _make_local_row(
                request_id="req-dup-local-b",
                finished_at="2026-12-20T03:10:15Z",
                input_tokens=30,
                output_tokens=40,
            ),
            _make_local_row(
                request_id="req-cross-a",
                finished_at="2026-12-20T03:20:00Z",
                input_tokens=50,
                output_tokens=60,
            ),
            _make_local_row(
                request_id="req-cross-b",
                finished_at="2026-12-20T03:20:30Z",
                input_tokens=50,
                output_tokens=60,
            ),
            _make_local_row(
                request_id="req-far-1",
                finished_at="2026-12-20T04:00:00Z",
                input_tokens=70,
                output_tokens=80,
            ),
            _make_local_row(
                request_id="req-far-2",
                finished_at="2026-12-20T04:15:00Z",
                input_tokens=70,
                output_tokens=80,
            ),
        ]
        billing_rows = [
            _make_billing_row(date="2026-12-20T03:00:01", input_tokens=10, output_tokens=20),
            _make_billing_row(date="2026-12-20T03:00:02", input_tokens=10, output_tokens=20),
            _make_billing_row(date="2026-12-20T03:10:05", input_tokens=30, output_tokens=40),
            _make_billing_row(date="2026-12-20T03:20:01", input_tokens=50, output_tokens=60),
            _make_billing_row(date="2026-12-20T03:20:31", input_tokens=50, output_tokens=60),
            _make_billing_row(date="2026-12-20T04:00:10", input_tokens=70, output_tokens=80),
            _make_billing_row(date="2026-12-20T04:15:10", input_tokens=70, output_tokens=80),
        ]

        matched = reconcile(rows, billing_rows, max_seconds=300)
        self.assertEqual(set(matched.keys()), {"req-far-1", "req-far-2"})
        self.assertEqual(matched["req-far-1"]["date"], "2026-12-20T04:00:10")
        self.assertEqual(matched["req-far-2"]["date"], "2026-12-20T04:15:10")

    def test_missing_fields_out_of_window_and_mismatches_are_absent(self) -> None:
        rows = [
            _make_local_row(
                request_id="req-too-far",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=10,
                output_tokens=20,
            ),
            _make_local_row(
                request_id="req-missing-billing",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=999,
                output_tokens=999,
            ),
            _make_local_row(
                request_id="req-wrong-model",
                model="other-model",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=100,
                output_tokens=200,
            ),
            _make_local_row(
                request_id="req-swapped-tokens",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=200,
                output_tokens=100,
            ),
            _make_local_row(
                request_id="req-no-time",
                finished_at=None,
                input_tokens=100,
                output_tokens=200,
            ),
            _make_local_row(
                request_id="req-bool-tokens",
                finished_at="2026-12-20T03:00:00Z",
                input_tokens=True,  # type: ignore[arg-type]
                output_tokens=200,
            ),
            # Duplicate request_id must be excluded and must block competing row
            _make_local_row(
                request_id="req-dup-id",
                finished_at="2026-12-20T05:00:00Z",
                input_tokens=300,
                output_tokens=400,
            ),
            _make_local_row(
                request_id="req-dup-id",
                finished_at="2026-12-20T05:10:00Z",
                input_tokens=301,
                output_tokens=401,
            ),
            _make_local_row(
                request_id="req-competing",
                finished_at="2026-12-20T05:00:05Z",
                input_tokens=300,
                output_tokens=400,
            ),
        ]
        billing_rows = [
            _make_billing_row(date="2026-12-20T03:05:01", input_tokens=10, output_tokens=20),  # 301s
            _make_billing_row(date="2026-12-20T03:00:00", input_tokens=100, output_tokens=200),
            _make_billing_row(date="2026-12-20T05:00:02", input_tokens=300, output_tokens=400),
            _make_billing_row(date="", input_tokens=500, output_tokens=600),
        ]

        matched = reconcile(rows, billing_rows, max_seconds=300)
        self.assertEqual(matched, {})

    def test_38_local_requests_match_uniquely(self) -> None:
        local_rows: list[dict[str, object]] = []
        billing_rows: list[dict[str, object]] = []
        for idx in range(38):
            minute = idx % 60
            second = (idx * 3) % 60
            in_tok = 4
            out_tok = 500 + idx * 73
            rid = f"req-{idx:02d}"
            local_rows.append(
                _make_local_row(
                    request_id=rid,
                    model="claude-haiku-5-5",
                    finished_at=f"2026-12-20T03:{minute:02d}:{second:02d}+00:00",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
            )
            billing_rows.append(
                _make_billing_row(
                    date=f"2026-12-20T03:{minute:02d}:{second:02d}",
                    model="claude-haiku-5-5",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=0,
                    cache_write_input_tokens=0,
                    credit_type="free",
                    amount_deducted_usd=0.0,
                )
            )

        matched = reconcile(local_rows, list(reversed(billing_rows)))
        self.assertEqual(len(matched), 38)
        for idx in range(38):
            rid = f"req-{idx:02d}"
            self.assertIn(rid, matched)
            self.assertEqual(matched[rid]["output_tokens"], 500 + idx * 73)
            self.assertEqual(matched[rid]["amount_deducted_usd"], 0.0)
            self.assertEqual(matched[rid]["credit_type"], "free")

    def test_reconcile_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            reconcile("not-a-list", [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reconcile([], "not-a-list")  # type: ignore[arg-type]
        for bad_max in (-1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                reconcile([], [], max_seconds=bad_max)


if __name__ == "__main__":
    unittest.main()
