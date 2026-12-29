"""Regression checks for the published denominators and the offline audit."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from b601_gpt_pnp.results import DATA, describe, recompute, verify


class ResultTests(unittest.TestCase):
    def test_cli_uses_only_the_standard_library(self):
        cmd = [sys.executable, "-B", "-S", "-m", "b601_gpt_pnp", "--json"]
        raw = subprocess.check_output(cmd, cwd=DATA.parent, encoding="utf-8")
        self.assertEqual(json.loads(raw), verify())

    def test_one_selected_execution_per_layout(self):
        report = verify()
        self.assertEqual(report["scope"], "one_selected_final_record_per_policy_and_layout")
        self.assertEqual(list(report["batches"]), ["act", "smol"])
        for group in report["batches"].values():
            self.assertEqual((group["gpt_correct"], group["rule_correct"], group["layouts"]), (8, 3, 8))
            observed = group["operator_success_ids"] + group["operator_failure_ids"]
            self.assertEqual(sorted(observed), [f"C{i:02d}" for i in range(1, 9)])
        self.assertIn("7/8 (87.5%)", describe(report))
        self.assertIn("3/8 (37.5%)", describe(report))
        self.assertIn("one selected execution", describe(report))

    def test_downloadable_results_match_the_selected_records(self):
        with (DATA / "final_results.csv").open(encoding="utf-8-sig", newline="") as stream:
            published = list(csv.DictReader(stream))
        cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
        groups = json.loads((DATA / "guided.json").read_text(encoding="utf-8"))["batches"]
        report = verify()
        self.assertEqual(len(published), len(cases))
        for row, case, act, smol in zip(published, cases, *(g["rows"] for g in groups), strict=True):
            key = f"C{case['ordinal']:02d}"
            for record in (act, smol):
                self.assertEqual(record["case_id"], key)
                for method in ("gpt", "rule"):
                    self.assertEqual(row[method + "_choice"],
                                     record[method + "_decision"].removeprefix("pick_"))
            self.assertEqual(row["case_id"], key)
            self.assertEqual(row["layout"], case["sheet_code"])
            self.assertEqual([row["left"], row["right"]], case["colors"])
            self.assertEqual(row["target"], case["target"])
            for name, record in (("ACT", act), ("SmolVLA", smol)):
                self.assertEqual(row[f"gpt_{name.lower()}_v3"], record["review"])
                placed = key in report["v5"][name]["placed_ids"]
                self.assertEqual(row[f"v5_{name.lower()}"], "success" if placed else "failure")

    def test_act_layout_results_and_timing(self):
        act = verify()["batches"]["act"]
        self.assertEqual((act["placed"], act["layouts"], act["placement_pct"]), (7, 8, 87.5))
        self.assertEqual(act["by_target"]["blue"], {"placed": 4, "layouts": 4})
        self.assertEqual(act["by_target"]["orange"], {"placed": 3, "layouts": 4})
        self.assertEqual(act["median_gpt_ms"], 8839.3)
        self.assertEqual(act["operator_failure_ids"], ["C06"])
        self.assertEqual(act["no_transfer_ids"], ["C06"])
        self.assertEqual(act["release_other_ids"], [])
        self.assertEqual(act["prediction_chunks"], 43)
        self.assertEqual(act["stable_inside_ids"], ["C01", "C02", "C04", "C05", "C07", "C08"])

    def test_smol_layout_results_and_timing(self):
        smol = verify()["batches"]["smol"]
        self.assertEqual((smol["placed"], smol["layouts"], smol["placement_pct"]), (3, 8, 37.5))
        self.assertEqual(smol["by_target"]["blue"], {"placed": 3, "layouts": 4})
        self.assertEqual(smol["by_target"]["orange"], {"placed": 0, "layouts": 4})
        self.assertEqual(smol["operator_success_ids"], ["C01", "C05", "C08"])
        self.assertEqual(smol["release_other_ids"], ["C06"])
        self.assertEqual(smol["prediction_chunks"], 95)
        self.assertEqual(smol["median_gpt_ms"], 6877.25)
        self.assertEqual(smol["stable_inside_ids"], ["C08"])

    def test_verdict_must_match_selected_source(self):
        def edit(data):
            data["rows"][0]["source_sha256"] = data["rows"][1]["source_sha256"]
        self.corrupt("operator_review.json", edit, "review source")

    def test_final_review_must_match_recorded_failure(self):
        def edit(data):
            data["rows"][5]["review"] = "success"
        self.corrupt("operator_review.json", edit, "review conflict")

    def test_final_review_requires_every_case_once(self):
        def edit(data):
            data["rows"][1] = data["rows"][0]
        self.corrupt("operator_review.json", edit, "review order")

    def test_v5_first_choice_and_placement(self):
        v5 = verify()["v5"]
        self.assertEqual(v5["ACT"]["first_choice_unclear"], 1)
        self.assertEqual(v5["ACT"]["placed_ids"], ["C04", "C08"])
        self.assertEqual(v5["SmolVLA"]["placed_ids"], ["C05", "C06", "C08"])
        self.assertEqual(v5["SmolVLA"]["first_choice_correct"], 4)

    def corrupt(self, name, mutate, message, check=recompute):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in DATA.glob("*.json"):
                shutil.copyfile(f, root / f.name)
            path = root / name
            payload = json.loads(path.read_text(encoding="utf-8"))
            mutate(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                check(root)

    def test_only_one_record_per_layout(self):
        def duplicate(data):
            data["batches"][0]["rows"].append(data["batches"][0]["rows"][0])
        self.corrupt("guided.json", duplicate, "trial order")

    def test_cannot_replace_model_alias(self):
        def rename(data):
            data["batches"][0]["rows"][0]["gpt_model"] = "unlogged"
        self.corrupt("guided.json", rename, "provenance")

    def test_wrong_color_token_is_detected(self):
        def swap(data):
            data["smol/C06"][3]["token"] = 4461
        self.corrupt("chunks.json", swap, "color token")

    def test_blocked_trial_cannot_be_an_execution(self):
        def pretend(data):
            data["batches"][1]["rows"][7]["outcome"] = "blocked"
        self.corrupt("guided.json", pretend, "dispatch")

    def test_inconsistent_summary_is_detected(self):
        def edit(data):
            data["batches"]["act"]["placed"] = 8
        self.corrupt("summary.json", edit, "summary.json", check=verify)


if __name__ == "__main__":
    unittest.main()
