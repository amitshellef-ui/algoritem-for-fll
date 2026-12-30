"""בדיקות עם תנועות מדומות: python -m unittest -v"""
import unittest

from alert_logic import ApproachDetector

# הכביש בתחתית התמונה (y גדול), השוליים מעליו
ROAD = [(0, 400), (640, 400), (640, 480), (0, 480)]
SHOULDER = [(0, 200), (640, 200), (640, 400), (0, 400)]


def run(ys, x=300):
    detector = ApproachDetector(ROAD, SHOULDER)
    return [detector.update({1: (x, y)})[1] for y in ys]


class AlertLogicTest(unittest.TestCase):
    def test_approaching_alerts_before_road(self):
        states = run(range(250, 450, 10))
        self.assertLess(states.index("APPROACHING"), states.index("ON_ROAD"))

    def test_moving_away_no_alert(self):
        self.assertNotIn("APPROACHING", run(range(390, 210, -10)))

    def test_standing_with_jitter_no_alert(self):
        self.assertEqual(set(run([300, 303, 298, 302, 299, 301] * 3)), {"NEAR"})

    def test_single_jump_no_alert(self):
        self.assertNotIn("APPROACHING", run([300, 300, 300, 300, 312, 300, 300, 300]))

    def test_walking_along_road_no_alert(self):
        detector = ApproachDetector(ROAD, SHOULDER)
        states = [detector.update({1: (x, 300)})[1] for x in range(0, 600, 30)]
        self.assertEqual(set(states), {"NEAR"})

    def test_fast_animal_alerts_before_window_is_full(self):
        detector = ApproachDetector(ROAD, SHOULDER, window=10, min_points=6)
        states = [detector.update({1: (300, y)})[1] for y in range(320, 420, 10)]
        self.assertEqual(states.index("APPROACHING"), 5)

    def test_old_position_after_gap_does_not_count(self):
        # החיה נעלמה, חזרה קרוב יותר ועומדת. התנועה הישנה לא אמורה ליצור התראה
        detector = ApproachDetector(ROAD, SHOULDER, max_gap=20)
        for _ in range(4):
            detector.update({1: (300, 250)})
        for _ in range(8):
            detector.update({})
        self.assertEqual({detector.update({1: (300, 350)})[1] for _ in range(6)}, {"NEAR"})

    def test_far_animal_is_safe(self):
        self.assertEqual(set(run(range(50, 190, 10))), {"SAFE"})


if __name__ == "__main__":
    unittest.main()
