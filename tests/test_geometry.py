import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import geometry as g


class GeometryTests(unittest.TestCase):
    def test_side_sign(self):
        self.assertEqual(g.side_sign("left_to_right"), 1.0)
        self.assertEqual(g.side_sign("right_to_left"), -1.0)

    def test_wrap(self):
        self.assertAlmostEqual(g.wrap_deg(190), -170)
        self.assertAlmostEqual(g.wrap_deg(-190), 170)
        self.assertAlmostEqual(g.wrap_deg(45), 45)

    def test_vertex_angle(self):
        self.assertAlmostEqual(g.vertex_angle((0, 0), (1, 0), (0, 1)), 90)
        self.assertAlmostEqual(g.vertex_angle((0, 0), (1, 0), (-1, 0)), 180)
        self.assertAlmostEqual(g.vertex_angle((0, 0), (1, 0), (2, 0)), 0)

    def test_blind_side_example(self):
        defender, ball, runner_behind, runner_front = (0, 0), (-10, 0), (3, 1), (-5, 2)
        self.assertGreater(g.vertex_angle(defender, ball, runner_behind), 90)
        self.assertLess(g.vertex_angle(defender, ball, runner_front), 90)

    def test_frame_conversion(self):
        self.assertEqual(g.tracking_to_pose_frame(10000), 25000)
        self.assertEqual(g.pose_to_tracking_frame(25000), 10000)
        for f in range(1000, 1100):
            self.assertEqual(g.pose_to_tracking_frame(g.tracking_to_pose_frame(f)), f)

    def test_box(self):
        self.assertTrue(g.in_attacking_box(45.0, 5.0, 105))
        self.assertFalse(g.in_attacking_box(30.0, 5.0, 105))
        self.assertFalse(g.in_attacking_box(45.0, 25.0, 105))


if __name__ == "__main__":
    unittest.main()
