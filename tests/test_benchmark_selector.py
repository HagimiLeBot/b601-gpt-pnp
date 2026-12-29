"""No live requests. Every test replaces the optional network-capable planner boundary."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import benchmark_selector as benchmark


class SelectorBenchmarkTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.out = Path(sandbox.name) / "replay.json"
        stub = patch.object(benchmark.planner, "propose", side_effect=AssertionError("unexpected call"))
        self.addCleanup(stub.stop)
        self.propose = stub.start()

    def command(self, *args):
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            benchmark.main(args)
        return json.loads(output.getvalue()), errors.getvalue()

    def test_default_reads_both_without_submitting(self):
        result, _ = self.command()
        self.assertEqual(result["source"], "archive")
        self.assertEqual(result["model_requested"], "gpt-6.3-astra")
        self.assertEqual([r["correct"] for r in result["selection"].values()], [8, 8])
        single, _ = self.command("--version", "v1")
        self.assertEqual(list(single["selection"]), ["v1"])
        self.propose.assert_not_called()

    def test_missing_opt_in_and_abbreviated_flags(self):
        for args in (("--live",), ("--output", str(self.out)), ("--li", "--output", str(self.out))):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.command(*args)
        self.propose.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_existing_or_unwritable_path_prevents_all_calls(self):
        self.out.write_text("keep", encoding="utf-8")
        for path in (self.out, self.out.parent / "absent" / "file.json"):
            with self.assertRaises(SystemExit):
                self.command("--live", "--output", str(path))
        self.propose.assert_not_called()
        self.assertEqual(self.out.read_text(encoding="utf-8"), "keep")

    def test_paired_prompts_are_counterbalanced_and_label_free(self):
        inputs, _, _ = benchmark.load_study()
        self.propose.side_effect = None
        self.propose.return_value = dict(model=benchmark.MODEL, decision="pick_blue",
                                         latency_ms=208, secret="discard")
        summary, err = self.command("--live", "--output", str(self.out))
        self.assertIn("charges", err)
        self.assertEqual(self.propose.call_count, 16)
        self.assertEqual(summary["source"], "live")
        for i, call in enumerate(self.propose.call_args_list):
            sample = inputs[i // 2]
            self.assertEqual(call.args, (sample["instruction"], sample["order"]))
            self.assertEqual(call.kwargs, dict(live=True, timeout=25, model=benchmark.MODEL,
                                              lower_row=(i // 2) % 2 == i % 2))
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertTrue(data["complete"])
        self.assertEqual(len(data["rows"]), 16)
        for row in data["rows"]:
            self.assertEqual(set(row), {"id", "prompt", "model_requested", "prompt_sha256",
                                        "order", "instruction", "decision", "latency_ms"})

    def test_errors_are_counted_once_and_sanitized(self):
        self.propose.side_effect = RuntimeError("sensitive log detail")
        result, err = self.command("--live", "--output", str(self.out), "--version", "v2")
        self.assertEqual(self.propose.call_count, 8)
        raw = self.out.read_text(encoding="utf-8")
        self.assertNotIn("sensitive log detail", err + raw)
        self.assertTrue(all(x["decision"] is None for x in json.loads(raw)["rows"]))
        self.assertEqual(result["selection"]["v2"]["no_valid_decision"], 8)
        self.assertEqual(result["selection"]["v2"]["correct"], 0)

    def test_interrupted_run_keeps_the_completed_prefix(self):
        self.propose.side_effect = [dict(model=benchmark.MODEL, decision="clarify", latency_ms=15),
                                    KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            self.command("--version", "v1", "--live", "--output", str(self.out))
        saved = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertFalse(saved["complete"])
        self.assertEqual(len(saved["rows"]), 1)
        self.assertEqual(self.propose.call_count, 2)

    def test_archive_integrity_check_precedes_live_access(self):
        read = benchmark._read
        def tamper(path):
            obj = read(path)
            if path.name == "astra.json":
                obj["rows"][0]["prompt_sha256"] = "0" * 64
            return obj
        with patch.object(benchmark, "_read", side_effect=tamper), self.assertRaises(SystemExit):
            self.command("--live", "--output", str(self.out))
        self.propose.assert_not_called()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
