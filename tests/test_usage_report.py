"""Unit tests for recursor.observability.reporting summarization and HTML report rendering."""

from __future__ import annotations

from contextlib import redirect_stdout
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

from recursor.observability import reporting as usage_report  # noqa: E402


def _make_row(**overrides: object) -> dict:
    row = {
        "request_id": "req-1",
        "run_id": "day2-baseline",
        "stage": "generation",
        "generation": 0,
        "task_id": "CUDA/185",
        "strategy": "direct",
        "attempt_id": 1,
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "started_at": "2026-12-20T01:00:00+00:00",
        "finished_at": "2026-12-20T01:00:02+00:00",
        "status": "completed",
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cached_input_tokens": 20,
        "cache_write_input_tokens": 10,
        "reasoning_tokens": 5,
        "cost_usd": 0.01,
        "cost_source": "provider",
        "billed_cost_usd": None,
        "billing_date": None,
        "credit_type": None,
        "elapsed_seconds": 2.0,
        "error_type": None,
        "message_id": "msg-1",
        "thread_id": "thr-1",
        "prompt_sha256": "a" * 64,
    }
    row.update(overrides)
    return row


class _HtmlInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str | None]] = []
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        if tag == "a":
            self.links.append(dict(attrs))


class UsageReportTests(unittest.TestCase):
    def test_empty_rows_no_fabricated_zeros(self) -> None:
        summary = usage_report.summarize([])
        self.assertEqual(summary["total_calls"], 0)
        ov = summary["overall"]
        self.assertEqual(ov["calls"], 0)
        self.assertEqual(ov["failure_count"], 0)
        self.assertIsNone(ov["elapsed"]["total_seconds"])
        self.assertIsNone(ov["tokens"]["input"]["total"])
        self.assertIsNone(ov["tokens"]["output"]["total"])
        self.assertIsNone(ov["tokens"]["cache"]["total"])
        self.assertIsNone(ov["costs"]["provider_reported"]["total_usd"])
        self.assertIsNone(ov["costs"]["reconciled_billed"]["total_usd"])
        self.assertIsNone(ov["costs"]["effective"]["total_usd"])
        for group_name in (
            "by_run",
            "by_stage",
            "by_generation",
            "by_task",
            "by_strategy",
            "by_provider_model",
            "by_status",
        ):
            self.assertEqual(summary["groups"][group_name], {})

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "usage-report.html"
            res = usage_report.render_report([], out)
            self.assertTrue(res["ok"])
            self.assertTrue(out.is_file())
            json.dumps(res, allow_nan=False)

    def test_billed_zero_legitimate_and_no_double_counting(self) -> None:
        rows = [
            # Both cost_usd and billed_cost_usd=0.0 -> effective MUST pick billed 0.0 (not falsy fallback!)
            _make_row(
                request_id="req-billed-zero",
                task_id="CUDA/185",
                cost_usd=0.05,
                cost_source="provider_estimate",
                billed_cost_usd=0.0,
                billing_date="2026-12-20",
                credit_type="free_tier",
            ),
            # Both present non-zero -> effective MUST pick billed 0.08 (no double count!)
            _make_row(
                request_id="req-both",
                task_id="CUDA/185",
                cost_usd=0.10,
                cost_source="provider_estimate",
                billed_cost_usd=0.08,
                billing_date="2026-12-20",
                credit_type="paid",
            ),
            # Only provider cost_usd -> effective falls back to 0.04; billed missing
            _make_row(
                request_id="req-provider-only",
                task_id="CUDA/168",
                cost_usd=0.04,
                cost_source="provider_estimate",
                billed_cost_usd=None,
            ),
            # Both missing -> null everywhere for this task, no fabricated zero
            _make_row(
                request_id="req-missing",
                task_id="CUDA/14",
                status="started",
                elapsed_seconds=None,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                cache_write_input_tokens=None,
                reasoning_tokens=None,
                cost_usd=None,
                cost_source=None,
                billed_cost_usd=None,
            ),
        ]

        summary = usage_report.summarize(rows)
        costs = summary["overall"]["costs"]

        # Provider reported: 0.05 + 0.10 + 0.04 = 0.19 (3 known, 1 missing)
        self.assertAlmostEqual(costs["provider_reported"]["total_usd"], 0.19)
        self.assertEqual(costs["provider_reported"]["known_calls"], 3)
        self.assertEqual(costs["provider_reported"]["missing_calls"], 1)
        self.assertEqual(costs["provider_reported"]["zero_calls"], 0)

        # Reconciled billed: 0.0 + 0.08 = 0.08 (2 known, 2 missing, 1 zero)
        self.assertAlmostEqual(costs["reconciled_billed"]["total_usd"], 0.08)
        self.assertEqual(costs["reconciled_billed"]["known_calls"], 2)
        self.assertEqual(costs["reconciled_billed"]["missing_calls"], 2)
        self.assertEqual(costs["reconciled_billed"]["zero_calls"], 1)

        # Effective (billed preferred, no double count): 0.0 + 0.08 + 0.04 = 0.12
        self.assertAlmostEqual(costs["effective"]["total_usd"], 0.12)
        self.assertEqual(costs["effective"]["known_calls"], 3)
        self.assertEqual(costs["effective"]["missing_calls"], 1)
        self.assertEqual(costs["effective"]["billed_calls"], 2)
        self.assertEqual(costs["effective"]["provider_fallback_calls"], 1)
        self.assertEqual(costs["effective"]["zero_calls"], 1)

        # Task CUDA/14 has all costs and tokens missing -> must stay None (no fabricated zero)
        t14 = summary["groups"]["by_task"]["CUDA/14"]
        self.assertIsNone(t14["costs"]["provider_reported"]["total_usd"])
        self.assertIsNone(t14["costs"]["reconciled_billed"]["total_usd"])
        self.assertIsNone(t14["costs"]["effective"]["total_usd"])
        self.assertIsNone(t14["elapsed"]["total_seconds"])
        self.assertIsNone(t14["tokens"]["input"]["total"])
        self.assertIsNone(t14["tokens"]["cache"]["total"])
        self.assertEqual(t14["tokens"]["input"]["unknown_calls"], 1)

    def test_groupings_tokens_unknown_and_failures(self) -> None:
        rows = [
            _make_row(
                request_id="r1",
                run_id="day1-haiku",
                stage="smoke",
                generation=None,
                task_id="CUDA/102",
                strategy=None,
                provider="anthropic",
                model="claude-haiku-5-5",
                status="completed",
                input_tokens=200,
                output_tokens=100,
                total_tokens=300,
                cached_input_tokens=50,
                cache_write_input_tokens=None,
                reasoning_tokens=None,
                elapsed_seconds=1.5,
                cost_usd=0.002,
                billed_cost_usd=0.002,
            ),
            _make_row(
                request_id="r2",
                run_id="day2-baseline",
                stage="baseline",
                generation=0,
                task_id="CUDA/185",
                strategy="memory",
                provider="anthropic",
                model="claude-haiku-5-5",
                status="error",
                error_type="BackboardTimeout",
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cached_input_tokens=0,
                cache_write_input_tokens=0,
                reasoning_tokens=0,
                elapsed_seconds=3.0,
                cost_usd=0.0,
                billed_cost_usd=0.0,
            ),
            _make_row(
                request_id="r3",
                run_id="day2-baseline",
                stage="evolution",
                generation=1,
                task_id="CUDA/185",
                strategy="parallel",
                provider="openai",
                model="gpt-4o",
                status="started",
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                cache_write_input_tokens=None,
                reasoning_tokens=None,
                elapsed_seconds=None,
                cost_usd=None,
                billed_cost_usd=None,
            ),
        ]

        summary = usage_report.summarize(rows)
        ov = summary["overall"]
        self.assertEqual(ov["calls"], 3)
        self.assertEqual(ov["completed_count"], 1)
        self.assertEqual(ov["started_count"], 1)
        self.assertEqual(ov["failure_count"], 1)
        self.assertEqual(ov["status_counts"], {"completed": 1, "error": 1, "started": 1})
        self.assertAlmostEqual(ov["elapsed"]["total_seconds"], 4.5)
        self.assertAlmostEqual(ov["elapsed"]["avg_seconds"], 2.25)
        self.assertEqual(ov["elapsed"]["missing_calls"], 1)

        # Tokens: r1 has known values, r2 has legitimate 0, r3 has unknown None
        self.assertEqual(ov["tokens"]["input"]["total"], 200)
        self.assertEqual(ov["tokens"]["input"]["known_calls"], 2)
        self.assertEqual(ov["tokens"]["input"]["unknown_calls"], 1)
        self.assertEqual(ov["tokens"]["output"]["total"], 100)
        self.assertEqual(ov["tokens"]["cache"]["total"], 50)
        self.assertEqual(ov["tokens"]["cache"]["known_calls"], 2)
        self.assertEqual(ov["tokens"]["cache"]["unknown_calls"], 1)
        self.assertEqual(ov["tokens"]["cache"]["cached_input_tokens"]["total"], 50)
        self.assertEqual(ov["tokens"]["cache"]["cache_write_input_tokens"]["total"], 0)
        self.assertEqual(ov["tokens"]["cache"]["cache_write_input_tokens"]["unknown_calls"], 2)
        self.assertEqual(ov["tokens"]["reasoning"]["total"], 0)
        self.assertEqual(ov["tokens"]["reasoning"]["known_calls"], 1)

        groups = summary["groups"]
        self.assertEqual(set(groups["by_run"]), {"day1-haiku", "day2-baseline"})
        self.assertEqual(set(groups["by_stage"]), {"smoke", "baseline", "evolution"})
        # Generation 0 must NOT collapse into unspecified!
        self.assertEqual(list(groups["by_generation"].keys()), ["0", "1", "(unspecified)"])
        self.assertEqual(set(groups["by_task"]), {"CUDA/102", "CUDA/185"})
        self.assertEqual(set(groups["by_strategy"]), {"memory", "parallel", "(unspecified)"})
        self.assertEqual(
            set(groups["by_provider_model"]),
            {"anthropic / claude-haiku-5-5", "openai / gpt-4o"},
        )
        self.assertEqual(list(groups["by_status"].keys()), ["completed", "started", "error"])
        self.assertEqual(groups["by_status"]["error"]["failure_count"], 1)
        self.assertEqual(groups["by_run"]["day2-baseline"]["failure_count"], 1)

    def test_html_escaping_no_raw_secrets_prompts_sources_and_nav_links(self) -> None:
        secret = "bb-super-secret-value-98765"
        rows = [
            _make_row(
                request_id="req-xss-<script>",
                run_id="run-safe",
                error_type=f"</script><img onerror=alert(1)> Bearer {secret} Authorization: tok999",
                # Simulate dirty input dict carrying extra non-ledger fields that must NEVER leak
                prompt="RAW_PROMPT_MUST_NOT_LEAK",
                source="__global__ void RAW_SOURCE_MUST_NOT_LEAK() {}",
                candidate_source="CANDIDATE_SOURCE_MUST_NOT_LEAK",
                api_key=secret,
                cost_usd=float("nan"),
                billed_cost_usd=0.0,
            )
        ]

        with patch.dict(os.environ, {"BACKBOARD_API_KEY": secret}):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                # Case 1: no Day1/Day2 reports exist -> no Day1/Day2 navigation links
                isolated_out = tmp_path / "isolated" / "usage-report.html"
                res1 = usage_report.render_report(rows, isolated_out)
                self.assertEqual(res1["navigation_links"], [])
                html_isolated = isolated_out.read_text(encoding="utf-8")

                # Case 2: Day1 and Day2 exist alongside output -> relative links included
                artifacts_dir = tmp_path / "artifacts"
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                (artifacts_dir / "day1-report.html").write_text("<html></html>", encoding="utf-8")
                (artifacts_dir / "day2-report.html").write_text("<html></html>", encoding="utf-8")
                art_out = artifacts_dir / "usage-report.html"
                res2 = usage_report.render_report(rows, art_out)
                self.assertEqual(
                    res2["navigation_links"],
                    [
                        {"label": "Day 1 Report", "href": "day1-report.html"},
                        {"label": "Day 2 Arena", "href": "day2-report.html"},
                    ],
                )
                html_art = art_out.read_text(encoding="utf-8")

        for serialized in (json.dumps(res1, allow_nan=False), html_isolated, html_art):
            self.assertNotIn(secret, serialized)
            self.assertNotIn("tok999", serialized)
            self.assertNotIn("RAW_PROMPT_MUST_NOT_LEAK", serialized)
            self.assertNotIn("RAW_SOURCE_MUST_NOT_LEAK", serialized)
            self.assertNotIn("CANDIDATE_SOURCE_MUST_NOT_LEAK", serialized)

        # Ensure XSS tags were escaped and not parsed as real HTML elements
        self.assertNotIn("<img onerror", html_art)
        self.assertIn("&lt;script&gt;", html_art)
        self.assertIn("[REDACTED]", html_art)

        inspector_isolated = _HtmlInspector()
        inspector_isolated.feed(html_isolated)
        self.assertNotIn("img", inspector_isolated.tags)
        self.assertNotIn("script", inspector_isolated.tags)
        self.assertEqual(inspector_isolated.links, [])

        inspector_art = _HtmlInspector()
        inspector_art.feed(html_art)
        self.assertEqual(
            [lnk.get("href") for lnk in inspector_art.links],
            ["day1-report.html", "day2-report.html"],
        )

    def test_cli_sqlite_ledger_writes_json_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "recursor.sqlite"
            html_out = root / "usage.html"

            with sqlite3.connect(str(db_path)) as conn:
                conn.execute(
                    """
                    CREATE TABLE usage_ledger (
                        request_id TEXT,
                        run_id TEXT,
                        stage TEXT,
                        generation INTEGER,
                        task_id TEXT,
                        strategy TEXT,
                        attempt_id INTEGER,
                        provider TEXT,
                        model TEXT,
                        started_at TEXT,
                        finished_at TEXT,
                        status TEXT,
                        input_tokens INTEGER,
                        output_tokens INTEGER,
                        total_tokens INTEGER,
                        cached_input_tokens INTEGER,
                        cache_write_input_tokens INTEGER,
                        reasoning_tokens INTEGER,
                        cost_usd REAL,
                        cost_source TEXT,
                        billed_cost_usd REAL,
                        billing_date TEXT,
                        credit_type TEXT,
                        elapsed_seconds REAL,
                        error_type TEXT,
                        message_id TEXT,
                        thread_id TEXT,
                        prompt_sha256 TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO usage_ledger VALUES (
                        'req-sql-1', 'day2-baseline', 'generation', 0, 'CUDA/185', 'direct', 1,
                        'anthropic', 'claude-haiku-5-5', '2026-12-20T00:00:00Z', '2026-12-20T00:00:02Z',
                        'completed', 120, 80, 200, 10, 0, NULL,
                        0.025, 'provider', 0.0, '2026-12-20', 'promo',
                        2.0, NULL, 'm1', 't1', 'deadbeef'
                    )
                    """
                )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = usage_report.main(
                    ["--db", str(db_path), "--table", "usage_ledger", "--output", str(html_out)]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["total_calls"], 1)
            self.assertEqual(payload["overall"]["costs"]["reconciled_billed"]["total_usd"], 0.0)
            self.assertEqual(payload["overall"]["costs"]["effective"]["total_usd"], 0.0)
            self.assertAlmostEqual(payload["overall"]["costs"]["provider_reported"]["total_usd"], 0.025)
            self.assertTrue(html_out.is_file())


if __name__ == "__main__":
    unittest.main()
