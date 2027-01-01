"""זיכרון קצר: כשחיה "חדשה" מופיעה, מחפשים אותה בשנייה וחצי שלפני, ומחברים לה את העבר.

חיה נראית חדשה כשהמודל עוד לא היה בטוח בה (זיהוי חלש), או כשהמעקב נשבר והיא קיבלה מספר חדש.
עם העבר אפשר להחליט מיד אם להתריע, במקום לחכות שתצטבר תנועה.
"""
from collections import deque

import numpy as np

SECONDS = 1.5
WEAKEST = 0.1  # זיהוי חלש כזה לא מתחיל מעקב, אבל מספיק כדי להיות חלק מהעבר
MAX_GAP = 5    # כמה תמונות ברצף מותר בלי החיה


class Memory:
    def __init__(self, fps):
        self.frames, self.known = deque(maxlen=max(1, int(SECONDS * fps))), set()

    def update(self, boxes, animals):
        """boxes: כל הזיהויים בתמונה, גם החלשים. animals: {מספר: מלבן} מהמעקב.

        מחזיר {מספר: [(לפני כמה תמונות, מלבן), ...]} לחיות שהופיעו עכשיו, מהישן לחדש.
        """
        past = {i: self.look_back(box) for i, box in animals.items() if i not in self.known}
        self.known.update(animals)
        self.frames.append([tuple(map(float, b[:5])) for b in boxes if b[4] >= WEAKEST])
        return past

    def look_back(self, box):
        found, gap, now = [], 0, box
        for ago, boxes in enumerate(reversed(self.frames), 1):
            best = min(boxes, key=lambda b: distance(now, b), default=None)
            if best is not None and distance(now, best) < 0.5 + 0.25 * gap:
                found.append((ago, best[:4]))
                now, gap = best, 0
            else:
                gap += 1
                if gap > MAX_GAP:
                    break
        return found[::-1]


def distance(a, b):
    """מרחק בין מרכזי המלבנים, ביחס לגודל החיה. אינסוף אם הגדלים שונים מאוד: זו לא אותה חיה."""
    (w, h), (w2, h2) = (a[2] - a[0], a[3] - a[1]), (b[2] - b[0], b[3] - b[1])
    first, second = max(w * h, 1e-9), max(w2 * h2, 1e-9)
    if max(first / second, second / first) >= 2.5:
        return float("inf")
    return float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2 / max(w, h))
