"""זכוכית מגדלת ליד הכביש: מוצא חיות רחוקות וקטנות בלי לבדוק את כל התמונה בהגדלה.

בכל פעם בודקים את התמונה המלאה, ועוד ריבוע מוגדל אחד מאזור הכביש והשוליים. הריבוע עובר ממקום למקום.
אם הוא מצא חיה שלא רואים בתמונה המלאה, הוא נשאר עליה, ורק כל פעם שלישית ממשיך לחפש במקום אחר.
"""
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 640  # המודל מקטין כל תמונה ל-640 פיקסלים, ולכן ריבוע כזה נבדק בלי הקטנה
STEP = 0.8  # הריבועים חופפים ב-20%, כדי שחיה על הגבול תופיע שלמה באחד מהם


def places(width, height, polygons, size=SIZE):
    """הפינות (שמאל, למעלה) של הריבועים שנוגעים באזור הכביש והשוליים. polygons בפיקסלים."""
    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 1)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return []

    def starts(first, last, limit):
        first, last = min(first, max(0, limit - size)), max(0, min(last + 1, limit) - size)
        count = int(np.ceil(max(0, last - first) / (size * STEP))) + 1
        return sorted({round(p) for p in np.linspace(first, max(first, last), count)})

    return [(x, y) for y in starts(ys.min(), ys.max(), height) for x in starts(xs.min(), xs.max(), width)
            if mask[y:y + size, x:x + size].any()]


def inside(a, b):
    """איזה חלק מהמלבן הקטן מבין השניים נמצא בתוך השני."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((q[2] - q[0]) * (q[3] - q[1]) for q in (a, b))
    return max(w, 0) * max(h, 0) / max(small, 1e-9)


class Zoom:
    """עוטף את detect. זוכר איפה חיפש, ולכן צריך אחד חדש לכל סרטון. איטי פי 2 בערך."""

    def __init__(self, detect, zones, size=SIZE):
        self.detect, self.size = detect, size
        zones = zones if isinstance(zones, dict) else json.loads(Path(zones).read_text(encoding="utf-8"))
        self.zones = [zones["road"], zones["shoulder"]]
        self.places, self.next, self.turn, self.target = None, 0, 0, None

    def __call__(self, frame):
        found = [tuple(d) for d in self.detect(frame)]
        height, width = frame.shape[:2]
        if self.places is None:
            self.places = places(width, height, [[(x * width / 100, y * height / 100) for x, y in z] for z in self.zones], self.size)
        if not self.places or (width <= self.size and height <= self.size):
            return found  # התמונה קטנה, אין מה להגדיל
        self.turn += 1
        following = self.target is not None and self.turn % 3
        if following:
            left, top = (int(np.clip(c - self.size / 2, 0, max(0, limit - self.size))) for c, limit in zip(self.target, (width, height)))
        else:
            left, top = self.places[self.next % len(self.places)]
            self.next += 1
        crop = frame[top:top + self.size, left:left + self.size]
        h, w = crop.shape[:2]
        new = []
        for x1, y1, x2, y2, c in self.detect(crop.copy()):
            # מלבן שנוגע בקו החיתוך הוא כנראה רק חלק מחיה
            if (left and x1 < 3) or (top and y1 < 3) or (left + w < width and x2 > w - 3) or (top + h < height and y2 > h - 3):
                continue
            box = (x1 + left, y1 + top, x2 + left, y2 + top, c)
            same = next((k for k, d in enumerate(found) if inside(d, box) > 0.5), None)
            if same is None:
                new.append(box)
            else:  # כבר נמצאה בתמונה המלאה: משאירים את המלבן שלה, עם הביטחון הגבוה מבין השניים
                found[same] = (*found[same][:4], max(found[same][4], c))
        if new:
            best = max(new, key=lambda d: d[4])
            self.target = ((best[0] + best[2]) / 2, (best[1] + best[3]) / 2)
        elif following:
            self.target = None
        return found + new
