import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import pose


def joint(x, y, err=8.0):
    return {"xyz": [x, y, 1.6], "p90_mae_cm": err}


class PoseTests(unittest.TestCase):
    def test_head_facing_plus_x(self):
        j = {"nose": joint(0.10, 0.0), "lEar": joint(0.0, 0.08), "rEar": joint(0.0, -0.08)}
        self.assertAlmostEqual(pose.head_heading(j), 0.0, places=6)

    def test_head_facing_plus_y(self):
        j = {"nose": joint(0.0, 0.10), "lEar": joint(-0.08, 0.0), "rEar": joint(0.08, 0.0)}
        self.assertAlmostEqual(pose.head_heading(j), 90.0, places=6)

    def test_head_gates(self):
        self.assertIsNone(pose.head_heading(None))
        self.assertIsNone(pose.head_heading({"nose": joint(0.1, 0), "lEar": joint(0, 0.08)}))
        noisy = {"nose": joint(0.10, 0.0, err=40), "lEar": joint(0.0, 0.08), "rEar": joint(0.0, -0.08)}
        self.assertIsNone(pose.head_heading(noisy))
        collapsed = {"nose": joint(0.0, 0.0), "lEar": joint(0.0, 0.01), "rEar": joint(0.0, -0.01)}
        self.assertIsNone(pose.head_heading(collapsed))

    def test_shoulders_facing_plus_x(self):
        j = {"lShoulder": joint(0.0, 0.2), "rShoulder": joint(0.0, -0.2)}
        self.assertAlmostEqual(pose.shoulder_heading(j), 0.0, places=6)

    def test_shoulder_width_gate(self):
        j = {"lShoulder": joint(0.0, 0.5), "rShoulder": joint(0.0, -0.5)}
        self.assertIsNone(pose.shoulder_heading(j))

    def test_in_view_and_lean(self):
        self.assertTrue(pose.in_view(10, 60))
        self.assertFalse(pose.in_view(10, 80))
        self.assertTrue(pose.in_view(170, -170))
        self.assertTrue(pose.leans_toward(20, 50))
        self.assertFalse(pose.leans_toward(80, 50))


if __name__ == "__main__":
    unittest.main()
