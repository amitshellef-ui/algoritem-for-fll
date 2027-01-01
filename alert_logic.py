"""לוגיקת ההתראה: האם חיה מתקרבת לכביש.

לא תלוי בשום מודל זיהוי. מקבל לכל פריים: מזהה מעקב ונקודת הרגליים של החיה.
קואורדינטות בפיקסלים.
"""
from collections import defaultdict, deque
from math import hypot


def inside(point, polygon):
    """האם הנקודה בתוך הפוליגון (ray casting)."""
    x, y = point
    result = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


def distance_to_polygon(point, polygon):
    """מרחק מהנקודה לקצה הקרוב של הפוליגון, 0 אם היא בתוכו."""
    if inside(point, polygon):
        return 0.0
    px, py = point
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = x2 - x1, y2 - y1
        length = dx * dx + dy * dy
        t = 0.0 if length == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length))
        best = min(best, hypot(px - x1 - t * dx, py - y1 - t * dy))
    return best


class ApproachDetector:
    """מחזיר לכל חיה: SAFE, NEAR, APPROACHING (להתריע) או ON_ROAD (להתריע)."""

    def __init__(self, road, shoulder, window=5, min_approach=10.0, max_gap=10, min_points=None, risk=None):
        self.road, self.shoulder = list(road), list(shoulder)
        self.window = window              # כמה פריימים אחורה מסתכלים
        self.min_points = min_points or window  # כמה תצפיות צריך כדי להחליט. פחות = התראה מוקדמת יותר
        self.min_approach = min_approach  # בכמה פיקסלים המרחק צריך לקטון (מסנן רעידות)
        self.max_gap = max_gap            # אחרי כמה פריימים בלי החיה שוכחים אותה
        # פונקציה שמחזירה אם החיה עומדת להיכנס לכביש: risk([(פריים, מרחק)], גובה החיה). בלעדיה משתמשים בכלל הפשוט
        self.risk = risk
        self.history = defaultdict(deque)  # לכל חיה: (מספר פריים, מרחק מהכביש)
        self.last_seen = {}
        self.frame = 0

    def update(self, animals, past=None):
        """animals: {track_id: (x, y)} או (x, y, גובה החיה), של הפריים הנוכחי.

        past: {track_id: [(לפני כמה פריימים, (x, y)), ...]} לחיות חדשות שמצאנו להן עבר (memory.py).
        """
        self.frame += 1
        for track_id, seen in list(self.last_seen.items()):
            if self.frame - seen > self.max_gap:
                del self.last_seen[track_id], self.history[track_id]

        states = {}
        for track_id, (*point, size) in ((i, (*p, 0) if len(p) == 2 else p) for i, p in animals.items()):
            self.last_seen[track_id] = self.frame
            history = self.history[track_id]
            if not history and past:
                history.extend((self.frame - ago, distance_to_polygon(before, self.road)) for ago, before in past.get(track_id, ()))
            history.append((self.frame, distance_to_polygon(point, self.road)))
            while self.frame - history[0][0] >= self.window:  # לפי זמן, כי לא בכל פריים החיה נמצאת
                history.popleft()
            if inside(point, self.road):
                states[track_id] = "ON_ROAD"
            elif not inside(point, self.shoulder):
                states[track_id] = "SAFE"
            elif self.risk(list(history), size) if self.risk else len(history) >= self.min_points and self._approaching([d for _, d in history]):
                states[track_id] = "APPROACHING"
            else:
                states[track_id] = "NEAR"
        return states

    def _approaching(self, distances):
        # השוואת ממוצע המחצית הראשונה לשנייה, כדי שקפיצה של פריים אחד לא תקבע
        half = len(distances) // 2
        old = sum(distances[:half]) / half
        new = sum(distances[-half:]) / half
        return old - new >= self.min_approach
