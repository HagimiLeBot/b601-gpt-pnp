"""Offline audit of the paired appearance and cue comparisons."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from b601_gpt_pnp.appearance import DATA, recompute


class AppearanceTests(unittest.TestCase):
    def test_replay_without_site_packages(self):
        command = [sys.executable, "-B", "-S", "-m", "b601_gpt_pnp.appearance", "--json"]
        actual = json.loads(subprocess.check_output(command, cwd=DATA.parent))
        self.assertEqual(actual, recompute())
        self.assertEqual((actual["scores"], actual["direction_matches"]), (312, 56))
        self.assertEqual((actual["smol_cue_crossings"], actual["smol_cue_pairs"]), (0, 24))

    def test_counts_follow_physical_orange_site(self):
        conditions = recompute()["conditions"]
        for policy, cue, expected in (
            ("act", "none", [(1, 3), (4, 8), (4, 8)]),
            ("smol", "blue", [(8, 4), (8, 4), (7, 5)]),
            ("smol", "orange", [(8, 4), (8, 4), (7, 5)]),
        ):
            rows = [conditions[policy][view][cue] for view in ("raw", "hidden", "normalized")]
            self.assertEqual([(r["right"], r["orange"]) for r in rows], expected)
            self.assertTrue(all(r["starts"] == len(r["means"]) == 8 for r in rows))

    def modified(self, edit):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(DATA / "direction.json", folder / "direction.json")
            archive = json.loads((DATA / "appearance.json").read_text(encoding="utf-8"))
            edit(archive["smol"]["rows"][0])
            (folder / "appearance.json").write_text(json.dumps(archive), encoding="utf-8")
            return recompute(folder)

    def test_mean_before_threshold_and_no_crossing_on_tie(self):
        def change(row):
            row["raw"]["orange"] = [0.0] * 4 + [1.5] * 2
            row["hidden"]["orange"] = [0.25] * 6
        report = self.modified(change)
        self.assertEqual(report["smol_cue_crossings"], 1)
        raw = report["conditions"]["smol"]["raw"]["orange"]
        self.assertEqual((raw["right"], raw["orange"]), (7, 4))

    def test_normalized_scores_must_match_the_shared_branch(self):
        def change(row):
            row["normalized"]["blue"][0] += 0.001
        with self.assertRaisesRegex(ValueError, "direction.json"):
            self.modified(change)

    def test_no_dropped_or_nonfinite_draws(self):
        for draws in ([0.0] * 5, [float("nan")] * 6):
            with self.assertRaisesRegex(ValueError, "Invalid projections"):
                self.modified(lambda row: row["raw"].update(orange=draws))
