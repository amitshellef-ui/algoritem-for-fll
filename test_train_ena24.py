"""בודק הכנת נתונים, מדידה ואימון על תמונות מצוירות (עיגול מול ריבוע)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import train_ena24 as t


class TrainTest(unittest.TestCase):
    def test_whole_flow(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "source"
            (source / "images").mkdir(parents=True)
            images, annotations = [], []
            for i in range(160):
                kind, x, y = i % 2, 20 + i % 90, 20 + i % 60
                picture = Image.new("RGB", (240, 180), (90, 140, i))
                draw = ImageDraw.Draw(picture)
                (draw.ellipse if kind else draw.rectangle)((x, y, x + 60, y + 60), fill=(200, 60, 40))
                picture.save(source / "images" / f"{i}.png")
                images.append({"id": i, "file_name": f"{i}.png", "location": i // 8})
                annotations.append({"image_id": i, "category_id": kind, "bbox": [x, y, 60, 60]})
            (source / "images" / "3.png").write_bytes(b"broken")
            (source / "images" / "5.png").write_bytes((source / "images" / "7.png").read_bytes())
            (source / "ena24_public.json").write_text(json.dumps({
                "images": images, "annotations": annotations,
                "categories": [{"id": 0, "name": "Square"}, {"id": 1, "name": "Circle"}]}))

            old_root, t.ROOT = t.ROOT, folder / "raw"
            self.addCleanup(setattr, t, "ROOT", old_root)
            t.prepare(source.as_uri(), per_class=1000)
            rows = t.load()
            self.assertEqual(len(rows), 158)  # בלי הפגומה ובלי הכפולה
            split_by_camera = {}
            for row in rows:
                split_by_camera.setdefault(int(Path(row["path"]).stem) // 8, set()).add(row["split"])
            self.assertTrue(all(len(s) == 1 for s in split_by_camera.values()))

            truth = {}
            for row in t.load():
                truth[row["path"]] = row["box"]
            perfect = iter([truth[p] for p in self.order(truth)])
            result = t.check(lambda frame: [(*next(perfect), 0.9), (0, 0, 5, 5, 0.3)], limit=50)
            self.assertEqual((result["recall"], result["extra_boxes_per_100_images"]), (1.0, 100.0))

            def tiny(paths):  # במקום BioCLIP: התמונה עצמה, מוקטנת
                return np.stack([np.asarray(Image.open(p).convert("L").resize((12, 12)), float).ravel() for p in paths])

            score = t.train(tiny, {"Square": "square", "Circle": "circle"}, out=folder / "out")
            self.assertGreater(score, 0.9)

    @staticmethod
    def order(truth):
        import random
        paths = sorted(truth)
        random.Random(0).shuffle(paths)
        return paths


if __name__ == "__main__":
    unittest.main()
