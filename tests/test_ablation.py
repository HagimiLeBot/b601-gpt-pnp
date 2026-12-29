import unittest
from b601_gpt_pnp.ablation import replay


class ProjectionChecks(unittest.TestCase):
    def test_offline_results(self):
        r = replay()
        self.assertEqual([x["correct"] for x in r["selection"].values()], [8, 8])
        for name, expected in (("act", (8, 8, 8, 35)), ("smol", (8, 2, 4, 24))):
            row = r["policy"][name]
            self.assertEqual((row["rightward"], row["straddled"], row["v2_target_side_match"],
                              row["historical_straddled"]), expected)
