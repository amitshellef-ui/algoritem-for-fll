"""לומד אילו "חיות" הן בעצם עץ או מתקן: הן חוזרות באותו מקום בימים שונים, והמודל אף פעם לא בטוח בהן.

python background.py zones.json out/scan/day1 out/scan/day2 out/scan/day3   # תיקייה של scan_videos.py לכל יום
כותב ל-zones.json את "ignore", ו-run_video.py מתעלם מזיהויים לא בטוחים שם.

לא מספיק לבדוק שמשהו לא זז: ב-SOCRATES איילים אמיתיים עמדו בלי לזוז 25 שניות.
"""
import json
import sys
from pathlib import Path

DAYS = 3        # בכמה ימים שונים זה צריך להופיע באותו מקום
FRAMES = 3      # כמה תמונות לפחות בכל יום
SURE = 0.8      # אם המודל היה בטוח כל כך פעם אחת, זו כנראה חיה, ולא מתעלמים מהמקום
OVERLAP = 0.7


def iou(a, b):
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(width, 0) * max(height, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


def learn(days):
    """days: לכל יום רשימת פריימים, ובכל פריים מלבנים (x1, y1, x2, y2, ביטחון). מחזיר את המלבנים שמתעלמים מהם."""
    places = []  # [מלבן, {יום: כמה תמונות}, הביטחון הגבוה ביותר]
    for day, frames in enumerate(days):
        for box in (box for frame in frames for box in frame):
            place = max(places, key=lambda p: iou(p[0], box), default=None)
            if place is None or iou(place[0], box) <= OVERLAP:
                place = [box[:4], {}, 0]
                places.append(place)
            place[1][day] = place[1].get(day, 0) + 1
            place[2] = max(place[2], box[4])
    return [place[0] for place in places if sum(n >= FRAMES for n in place[1].values()) >= DAYS and place[2] < SURE]


def without_background(detect, zones):
    """מוחק זיהוי לא בטוח שיושב בדיוק על מקום מ-"ignore" (באחוזים מהתמונה). חיה שעוברת לפני העץ תופסת מלבן אחר."""
    ignore = json.loads(Path(zones).read_text(encoding="utf-8")).get("ignore", [])

    def detect_animals(frame):
        height, width = frame.shape[:2]
        places = [(x1 * width / 100, y1 * height / 100, x2 * width / 100, y2 * height / 100) for x1, y1, x2, y2 in ignore]
        return [d for d in detect(frame) if d[4] >= SURE or all(iou(d, p) <= OVERLAP for p in places)]

    return detect_animals


if __name__ == "__main__":
    path, days, size = Path(sys.argv[1]), [], None
    for folder in sys.argv[2:]:
        scans = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]
        size = size or scans[0]["size"]
        days.append([frame for scan in scans for frame in scan["frames"]])
    percent = [100 / size[0], 100 / size[1]] * 2
    zones = json.loads(path.read_text(encoding="utf-8"))
    zones["ignore"] = [[round(v * p, 2) for v, p in zip(box, percent)] for box in learn(days)]
    path.write_text(json.dumps(zones, ensure_ascii=False, indent=2), encoding="utf-8")
    print("מתעלמים מ:", zones["ignore"] or "כלום")
