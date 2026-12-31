"""בדיקת כל השרשרת חוץ מ-MegaDetector: סרטון מצויר, זיהוי לפי צבע, מעקב אמיתי."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from background import learn, without_background
from run_video import IN_ISRAEL, SpeciesVoter, best_in_israel, brightened, new_species_name, run, species_name, tiled, without_blur
from zoom import Zoom, places

ZONES = Path(__file__).with_name("zones.json")  # בתמונה בגובה 480: כביש מ-y=398, שוליים מ-y=202
FPS, SECONDS = 30, 5


def find_brown(frame):
    mask = cv2.inRange(frame, (20, 50, 100), (60, 100, 180))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 100]
    return [(x, y, x + w, y + h, 0.9) for x, y, w, h in boxes]


def simulate(*animals, blind=lambda n: False, find=find_brown, **options):
    """animals: פונקציות שמקבלות זמן בשניות ומחזירות את נקודת הרגליים."""
    with tempfile.TemporaryDirectory() as folder:
        video = str(Path(folder) / "v.mp4")
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
        for n in range(FPS * SECONDS):
            frame = np.full((480, 640, 3), (90, 140, 90), np.uint8)
            for animal in animals:
                x, y = map(int, animal(n / FPS))
                cv2.rectangle(frame, (x - 25, y - 30), (x + 25, y), (40, 75, 140), -1)
            writer.write(frame)
        writer.release()
        calls = iter(range(10 ** 6))
        rows, _ = run(video, ZONES, lambda f: [] if blind(next(calls)) else find(f), Path(folder) / "out", **options)
        return rows


class PipelineTest(unittest.TestCase):
    def one(self, *args, **kwargs):
        rows = simulate(*args, **kwargs)
        self.assertEqual(len(rows), 1, rows)
        return rows[0]

    def test_slow_walk_alerts_before_road(self):
        row = self.one(lambda t: (300, 220 + 45 * t))
        self.assertEqual(row["result"], "alerted_before_road")
        self.assertGreater(row["lead_seconds"], 2)

    def test_fast_run_alerts_before_road(self):
        row = self.one(lambda t: (300, min(470, 60 + 200 * t)))
        self.assertEqual(row["result"], "alerted_before_road")
        self.assertGreater(row["lead_seconds"], 0.5)

    def test_fast_sideways_keeps_one_id_and_no_alert(self):
        self.assertEqual(self.one(lambda t: (40 + 110 * t, 300))["result"], "no_alert")

    def test_very_slow_walk_alerts_before_road(self):
        # 20 פיקסלים בשנייה (4% מגובה התמונה). הכלל הפשוט מתקשה כאן
        row = self.one(lambda t: (300, 330 + 20 * t))
        self.assertEqual(row["result"], "alerted_before_road")

    def test_simple_rule_still_works(self):
        row = self.one(lambda t: (300, 220 + 45 * t), predict=False)
        self.assertEqual(row["result"], "alerted_before_road")

    def test_yellow_warning_comes_before_red(self):
        row = self.one(lambda t: (300, 220 + 45 * t))
        self.assertLessEqual(row["near"], row["alert"])
        self.assertGreaterEqual(row["near_seconds"], row["lead_seconds"])

    def test_walking_away_no_alert(self):
        self.assertEqual(self.one(lambda t: (300, 380 - 40 * t))["result"], "no_alert")

    def test_short_detection_gap_keeps_same_animal(self):
        row = self.one(lambda t: (300, 220 + 45 * t), blind=lambda n: 10 <= n < 15)
        self.assertEqual(row["result"], "alerted_before_road")

    def test_two_animals_only_one_alerts(self):
        rows = simulate(lambda t: (150, 220 + 45 * t), lambda t: (480, 300))
        self.assertEqual(sorted(r["result"] for r in rows), ["alerted_before_road", "no_alert"])

    def test_unsure_box_over_whole_image_is_dropped(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        clean = lambda *boxes: without_blur(lambda f: list(boxes))(frame)
        self.assertEqual(clean((0, 0, 200, 100, 0.5)), [])
        self.assertEqual(len(clean((0, 0, 200, 100, 0.9), (10, 10, 50, 50, 0.3))), 2)

    def test_night_mode_finds_each_animal_once(self):
        dark = np.full((100, 200, 3), 20, np.uint8)
        seen = brightened(lambda f: [(10, 10, 50, 50, 0.4)] if f is dark else [(11, 10, 50, 50, 0.6), (120, 20, 160, 60, 0.5)])(dark)
        self.assertEqual(sorted(round(d[4], 1) for d in seen), [0.5, 0.6])

    def test_tiles_find_each_animal_once(self):
        row = self.one(lambda t: (300, 220 + 45 * t), find=tiled(find_brown))
        self.assertEqual(row["result"], "alerted_before_road")

    def test_zoom_finds_far_animal_and_stays_on_it(self):
        zones = {"road": [[0, 60], [100, 60], [100, 70], [0, 70]], "shoulder": [[0, 40], [100, 40], [100, 60], [0, 60]]}
        frame, crops = np.zeros((1080, 1920, 3), np.uint8), []
        frame[500:520, 1500:1530] = 255

        def only_close(image):  # רואה את החיה רק בתמונה מוגדלת
            if image.shape[1] == 1920:
                return [(100, 100, 300, 300, 0.9)]
            ys, xs = np.nonzero(image[..., 0])
            crops.append(bool(len(xs)))
            return [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.8)] if len(xs) else []

        zoom = Zoom(only_close, zones)
        seen = [zoom(frame) for _ in range(20)]
        self.assertIn((1500, 500, 1530, 520, 0.8), seen[-1] + seen[-2])
        first = crops.index(True)
        self.assertLess(first, len(zoom.places))
        self.assertGreaterEqual(np.mean(crops[first:]), 0.6)
        self.assertTrue(all(len(f) <= 2 and (100, 100, 300, 300, 0.9) in f for f in seen))

    def test_zoom_does_not_duplicate_or_cut_animals(self):
        zones = {"road": [[0, 0], [100, 0], [100, 100], [0, 100]], "shoulder": [[0, 0], [1, 0], [1, 1]]}
        big = lambda im: [(600, 300, 900, 700, 0.5)] if im.shape[1] == 1920 else [(0, 100, 200, 400, 0.9), (50, 50, 639, 600, 0.9)]
        zoom, frame = Zoom(big, zones), np.zeros((1080, 1920, 3), np.uint8)
        zoom(frame)
        self.assertEqual(len(places(1920, 1080, [[(0, 0), (1920, 0), (1920, 1080), (0, 1080)]])), 8)
        zoom.next, zoom.target = 1, None  # ריבוע באמצע: שני המלבנים נחתכו בגבול
        self.assertEqual(zoom(frame), [(600, 300, 900, 700, 0.5)])
        small = np.zeros((480, 640, 3), np.uint8)
        self.assertEqual(len(Zoom(lambda im: [(1, 1, 9, 9, 0.9)], zones)(small)), 1)

    def test_birds_do_not_alert(self):
        row = self.one(lambda t: (300, 220 + 45 * t), classify=lambda crop: ("bird", 0.9))
        self.assertEqual((row["species"], row["result"]), ("bird", "no_alert"))

    def test_jackal_and_wolf_share_a_name(self):
        self.assertEqual({species_name(n) for n in ("wolf", "golden jackal", "golden_jackal")}, {"jackal/wolf"})
        self.assertEqual([species_name(n) for n in ("fox", "wolverine")], ["fox", "wolverine"])

    def test_only_animals_from_israel(self):
        self.assertEqual(best_in_israel([("moose", 0.6), ("roe deer", 0.3), ("cow", 0.1)]), ("roe deer", 0.3))
        self.assertEqual(best_in_israel([("fox", 0.9), ("moose", 0.1)]), ("fox", 0.9))
        self.assertEqual(best_in_israel([("moose", 0.5), ("bird", 0.3), ("cow", 0.2)]), ("cow", 0.2))
        self.assertEqual(best_in_israel([("bird", 0.5), ("moose", 0.3)]), ("bird", 0.5))
        self.assertEqual(best_in_israel([("moose", 0.9), ("bear", 0.1)]), ("unknown", 0.0))
        self.assertLessEqual({"dog", "wild boar", "golden jackal", "fox", "cow", "equid"}, IN_ISRAEL)

    def test_our_model_only_names_gazelle_and_camel(self):
        sure = {"gazelle": 0.5, "camel": 0.5}
        model = {"mean": np.zeros(3), "scale": 1.0, "classes": np.array(["camel", "cow", "gazelle"]),
                 "weights": np.vstack([np.eye(3) * 20, np.zeros(3)])}
        name = lambda *vector: new_species_name(np.array(vector, float), model, sure)
        self.assertEqual([name(1, 0, 0), name(0, 1, 0), name(0, 0, 1)], ["camel", None, "gazelle"])
        model["weights"] = model["weights"] / 1000  # לא בטוח
        self.assertEqual(new_species_name(np.array([0, 0, 1.0]), model, sure), None)

    def test_learns_tree_but_not_animal_that_stands(self):
        tree, deer = (10, 10, 30, 50, 0.5), (60, 60, 90, 95, 0.9)
        self.assertEqual(learn([[[tree, deer]] * 5] * 3), [tree[:4]])
        self.assertEqual(learn([[[tree]] * 50, []]), [])  # רק יום אחד: אולי זו חיה שעמדה הרבה זמן
        with tempfile.TemporaryDirectory() as folder:
            zones = Path(folder) / "zones.json"
            zones.write_text(json.dumps({"ignore": [tree[:4]]}))
            found = [tree, (10, 10, 30, 50, 0.9), (20, 20, 60, 50, 0.4)]
            detect = without_background(lambda frame: found, zones)
            self.assertEqual(detect(np.zeros((100, 100, 3), np.uint8)), found[1:])

    def test_crow_that_looks_like_cow_waits(self):
        frame, box = np.zeros((50, 50, 3), np.uint8), {1: (0, 0, 20, 20)}

        def waits(*answers):
            answers = iter(answers)
            voter, result = SpeciesVoter(lambda crop: next(answers)), []
            for _ in range(17):
                voter.update(frame, box)
                result.append(voter.maybe_bird(1))
            return result.count(True)

        self.assertEqual(waits(*[("cow", 0.9)] * 5), 2)  # פרה אמיתית: מחכים רק לתמונה השנייה
        self.assertEqual(waits(("cow", 0.9), ("bird", 0.5), *[("cow", 0.9)] * 3), 15)  # גם אז לא נחסמת לתמיד
        self.assertEqual(waits(*[("fox", 0.9)] * 5), 0)

    def test_species_by_majority(self):
        answers = iter([("fox", 0.9), ("cat", 0.5), ("fox", 0.8)] + [("cat", 1.0)] * 50)
        voter = SpeciesVoter(lambda crop: next(answers), looks=(1, 6, 11))
        for _ in range(40):
            voter.update(np.zeros((50, 50, 3), np.uint8), {7: (5, 5, 20, 20)})
        self.assertEqual((voter.name(7), round(sum(voter.scores[7].values()), 1), voter.name(8)), ("fox", 2.2, ""))


if __name__ == "__main__":
    unittest.main()
