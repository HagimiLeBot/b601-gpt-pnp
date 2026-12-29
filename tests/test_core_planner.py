"""Standard-library tests. The CLI and clock are replaced by test doubles."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from b601_gpt_pnp import planner, rule_baseline


DATA = Path(__file__).resolve().parents[1] / "data"
DONE = {"type": "turn.completed"}


def answer(text):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


def events(*rows):
    return "\n".join(json.dumps(row) for row in rows)


class PlannerTests(unittest.TestCase):
    def test_prompt_integrity(self):
        batches = json.loads((DATA / "guided.json").read_text(encoding="utf-8"))["batches"]
        self.assertEqual([b["id"] for b in batches], ["act", "smol"])
        for batch in batches:
            for row in batch["rows"]:
                use_row = batch["id"] == "smol" or row["case_id"] == "C05"
                text = planner.LOWER_ROW_PROMPT if use_row else planner.PROMPT
                self.assertEqual(sha256(text.encode("utf-8")).hexdigest(), row["prompt_sha256"])

    def test_rule_actually_matches_archived_predictions(self):
        batches = json.loads((DATA / "guided.json").read_text(encoding="utf-8"))["batches"]
        for batch in batches:
            for row in batch["rows"]:
                got = rule_baseline.decide(row["instruction"], {
                    "order": row["observed_colors"], "uncertain": False})
                self.assertEqual(got, row["rule_decision"], row["case_id"])

    def test_opt_in_and_strict_pair(self):
        with patch.object(planner, "_codex_once") as classifier:
            with self.assertRaises(RuntimeError):
                planner.propose("test", ["blue", "orange"])
            for colors in ([], ["blue"], ["red", "blue"], ["blue", "blue"]):
                with self.assertRaises(ValueError):
                    planner.propose("test", colors, live=True)
            classifier.assert_not_called()

    def test_only_text_and_measured_colors_are_serialized(self):
        calls = []
        def inspect(command, **kwargs):
            self.assertIn("read-only", command)
            self.assertIn("--ephemeral", command)
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotIn("PRIVATE_TOKEN", kwargs["env"])
            self.assertEqual(kwargs["timeout"], 25)
            self.assertEqual(command[command.index("--model")+1], "gpt-6.1-terra")
            prefix, body = kwargs["input"].rsplit("\n", 1)
            self.assertEqual(prefix, planner.LOWER_ROW_PROMPT)
            self.assertEqual(json.loads(body), {"instruction": "test", "colors": ["blue", "orange"]})
            schema = Path(command[command.index("--output-schema")+1])
            self.assertEqual(schema.parent, Path(kwargs["cwd"]))
            calls.append(command)
            return SimpleNamespace(returncode=0, stdout=events(answer('{"decision":"pick_blue"}'), DONE))

        with patch.object(planner.shutil, "which", return_value="codex"), \
                patch.object(planner.subprocess, "run", side_effect=inspect):
            result = planner.propose("test", ["blue", "orange"], live=True)
        self.assertEqual(result["decision"], "pick_blue")
        self.assertEqual(len(calls), 1)

    def test_fail_closed_on_extra_events_or_unknown_keys(self):
        good = answer('{"decision":"pick_blue"}')
        for msg in (events(good), events(good, DONE, good), events(good, good, DONE),
                    events({"type": "item.started"}, good, DONE),
                    events(answer('{"decision":"pick_blue","other":1}'), DONE),
                    events(answer('{"decision":"pick_orange","decision":"pick_blue"}'), DONE),
                    events(answer('{"decision":"guess"}'), DONE)):
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                planner.parse_events(msg)

    def test_no_rule_fallback(self):
        for decision in ("unsupported", "absent", "clarify", None):
            with self.assertRaises(ValueError):
                planner.selected_color(decision)

    def test_expired_reply_is_rejected(self):
        with patch.object(planner, "_codex_once", return_value={"decision":"pick_orange"}), \
                patch.object(planner.time, "monotonic", side_effect=[0, 25]), \
                self.assertRaises(RuntimeError):
            planner.propose("test", ["orange", "blue"], live=True)
