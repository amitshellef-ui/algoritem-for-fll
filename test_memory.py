import unittest

import numpy as np

from alert_logic import ApproachDetector
from memory import Memory
from predictor import features


def box(x, sure=0.9, size=50):
    return (x, 100, x + size, 100 + size, sure)


class MemoryTest(unittest.TestCase):
    def test_weak_detections_become_the_past(self):
        memory = Memory(fps=10)
        for x in (0, 10, 20):
            self.assertEqual(memory.update([box(x, 0.15)], {}), {})
        past = memory.update([box(30)], {1: box(30)[:4]})
        self.assertEqual([(ago, b[0]) for ago, b in past[1]], [(3, 0), (2, 10), (1, 20)])
        self.assertEqual(memory.update([box(40)], {1: box(40)[:4]}), {})  # כבר לא חדשה

    def test_other_animals_are_not_the_past(self):
        memory = Memory(fps=10)
        memory.update([box(500), box(30, size=200), box(30, 0.05)], {})  # רחוקה, גדולה מדי, חלשה מדי
        self.assertEqual(memory.update([box(30)], {1: box(30)[:4]}), {1: []})

    def test_old_sightings_are_forgotten(self):
        memory = Memory(fps=10)
        memory.update([box(30)], {})
        for _ in range(6):
            memory.update([], {})
        self.assertEqual(memory.update([box(30)], {1: box(30)[:4]}), {1: []})

    def test_logic_decides_at_once_with_a_past(self):
        seen = []
        logic = ApproachDetector([(0, 0), (10, 0), (10, 100), (0, 100)], [(0, 0), (100, 0), (100, 100), (0, 100)], window=20,
                                 risk=lambda history, size: seen.append(history) or False)
        logic.update({1: (40, 50, 10)}, {1: [(2, (60, 50)), (1, (50, 50))]})
        self.assertEqual(seen, [[(-1, 50.0), (0, 40.0), (1, 30.0)]])

    def test_many_roads_at_once_equal_one_by_one(self):
        times, roads = np.arange(12) / 10, np.random.default_rng(0).random((3, 12))
        np.testing.assert_allclose(features(times, roads, 0.1), [features(times, road, 0.1) for road in roads])


if __name__ == "__main__":
    unittest.main()
