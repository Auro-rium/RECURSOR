import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from recursor.inference import BackboardClient, BackboardError
from recursor.observability.ledger import UsageLedger, inference_context


class UsageLedgerTests(unittest.TestCase):
    def test_provider_metrics_and_errors_are_recorded_for_each_request(self):
        with TemporaryDirectory() as tmp:
            ledger = UsageLedger(Path(tmp) / "usage.sqlite")
            client = BackboardClient("private-api-key", "anthropic", "model", telemetry=ledger)
            payload = {"status": "COMPLETED", "content": "__global__ void f() {}", "input_tokens": 4,
                       "output_tokens": 7, "cached_input_tokens": 20, "cache_write_input_tokens": 5,
                       "cost_usd": 0.002, "message_id": "m1", "thread_id": "t1"}
            with patch("urllib.request.urlopen") as urlopen:
                urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
                with inference_context(run_id="run", stage="reflection", generation=1, task_id="CUDA/14"):
                    result = client.generate("private prompt")
                self.assertEqual(result["usage"]["cost_usd"], 0.002)
                payload["content"] = "This response is not source code."
                payload["message_id"] = "m2"
                urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
                with inference_context(run_id="run", stage="mutation", generation=1):
                    with self.assertRaises(BackboardError):
                        client.generate("another private prompt")
            rows = ledger.rows()
            self.assertEqual([r["status"] for r in rows], ["completed", "error"])
            self.assertEqual([r["stage"] for r in rows], ["reflection", "mutation"])
            self.assertEqual([r["cost_usd"] for r in rows], [0.002, 0.002])
            self.assertEqual(rows[1]["total_tokens"], 11)
            self.assertNotIn("private prompt", json.dumps(rows))
            self.assertNotIn("private-api-key", json.dumps(rows))
            ledger.record_billing(rows[0]["request_id"], {"amount_deducted_usd": 0.0, "date": "2026-12-20", "cached_input_tokens": 20})
            self.assertEqual(ledger.rows()[0]["billed_cost_usd"], 0.0)

    def test_historical_import_is_idempotent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runs").mkdir()
            (root / "runs/generated.json").write_text(json.dumps({"provider": "anthropic", "model": "m", "message_id": "id",
                "source": "source", "usage": {"input_tokens": 5, "output_tokens": 10}, "elapsed_seconds": 2}))
            ledger = UsageLedger(root / "runs/usage.sqlite")
            self.assertEqual(ledger.import_history(root), 1)
            self.assertEqual(ledger.import_history(root), 0)
            self.assertEqual(ledger.rows()[0]["total_tokens"], 15)
