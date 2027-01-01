import unittest

from still import Still
from wide import input_size


def box(x, sure=0.3, jitter=0):
    return (x + jitter, 100, x + 100 + jitter, 200, sure)


def last(boxes):
    still = Still(fps=10)
    for b in boxes:
        fixed = still.update([b], {1: b[:4]})
    return fixed


class StillTest(unittest.TestCase):
    def test_shaking_stem_is_fixed(self):
        self.assertEqual(last([box(50, jitter=n % 3 * 5) for n in range(40)]), {1})

    def test_sure_animal_that_stands_is_not(self):
        self.assertEqual(last([box(50, 0.9 if n == 5 else 0.3) for n in range(40)]), set())

    def test_walking_animal_is_not(self):
        self.assertEqual(last([box(10 * n) for n in range(40)]), set())

    def test_animal_that_starts_walking_is_released(self):
        self.assertEqual(last([box(50)] * 40 + [box(50 + 10 * n) for n in range(5)]), set())

    def test_new_animal_is_not(self):
        self.assertEqual(last([box(50)] * 15), set())


class WideTest(unittest.TestCase):
    def test_size_follows_the_video(self):
        self.assertEqual(input_size(1920, 1080), (896, 512))
        self.assertEqual(input_size(1080, 1920), (512, 896))
        for width, height in ((640, 480), (1000, 300), (2304, 1296)):
            self.assertTrue(all(n % 32 == 0 for n in input_size(width, height)))


if __name__ == "__main__":
    unittest.main()
