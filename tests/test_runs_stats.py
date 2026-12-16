import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import runs, stats


class RunsTests(unittest.TestCase):
    def test_beaten_definitions(self):
        df = pd.DataFrame({
            "blind_angle": [120, 30, 100],
            "rx0": [0, 0, 5], "mx0": [2, 2, 3], "rx1": [5, 1, 8], "mx1": [3, 3, 6],
            "sep0": [2.0, 2.0, 2.0], "sep1": [4.5, 2.5, 8.0],
        })
        out = runs.add_outcomes(df)
        self.assertEqual(out["blind"].tolist(), [True, False, True])
        self.assertEqual(out["marker_goal_side0"].tolist(), [True, True, False])
        self.assertEqual(out["beaten_goal_side"].tolist(), [True, False, False])
        self.assertEqual(out["beaten_sep2"].tolist(), [True, False, True])
        self.assertEqual(out["beaten_free3"].tolist(), [True, False, True])


class StatsTests(unittest.TestCase):
    def test_split_half_by_match_recovers_stable_trait(self):
        rng = np.random.default_rng(0)
        rows = []
        for p in range(60):
            skill = rng.normal()
            for m in range(4):
                for _ in range(50):
                    rows.append((p, f"m{m}", skill + rng.normal(scale=1.0)))
        df = pd.DataFrame(rows, columns=["player_id", "match_id", "v"])
        res = stats.split_half_by_match(df, "player_id", "v", 20)
        self.assertEqual(res["units"], 60)
        self.assertGreater(res["spearman_brown"], 0.9)

    def test_split_half_noise_is_near_zero(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"player_id": np.repeat(np.arange(80), 200), "match_id": np.tile(np.repeat(["a", "b"], 100), 80), "v": rng.normal(size=16000)})
        self.assertLess(abs(stats.split_half_by_match(df, "player_id", "v", 20)["r"]), 0.3)

    def test_logit_effect_detects_known_effect(self):
        rng = np.random.default_rng(2)
        x = rng.integers(0, 2, 4000)
        z = rng.normal(size=4000)
        p = 1 / (1 + np.exp(-(-1 + 0.7 * x + 0.3 * z)))
        df = pd.DataFrame({"y": rng.random(4000) < p, "x": x, "z": z})
        res = stats.logit_effect(df, "y", "x", "z")
        self.assertAlmostEqual(np.log(res["odds_ratio"]), 0.7, delta=0.2)
        self.assertLess(res["p"], 1e-6)


if __name__ == "__main__":
    unittest.main()
