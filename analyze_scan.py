"""בודק מעקב, התראות וזיהוי מין על סרטונים שכבר נסרקו עם scan_videos.py.

python analyze_scan.py out/scan/jackals
python analyze_scan.py out/scan/jackals --species   # גם מזהה את המין (איטי יותר)

אין בסרטונים האלה כביש, ולכן מציירים כביש דמיוני בכל אחד מארבעת צידי התמונה ובודקים כל צד בנפרד.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from memory import Memory
from run_video import SpeciesVoter, deepfaune, feet, feet_before, make_logic, make_predictor_logic, make_tracker, summarize
from still import Still

# (כביש, שוליים) באחוזים מהתמונה
ROADS = {
    "left": ([[0, 0], [30, 0], [30, 100], [0, 100]], [[30, 0], [70, 0], [70, 100], [30, 100]]),
    "right": ([[70, 0], [100, 0], [100, 100], [70, 100]], [[30, 0], [70, 0], [70, 100], [30, 100]]),
    "bottom": ([[0, 75], [100, 75], [100, 100], [0, 100]], [[0, 35], [100, 35], [100, 75], [0, 75]]),
    "top": ([[0, 0], [100, 0], [100, 45], [0, 45]], [[0, 45], [100, 45], [100, 85], [0, 85]]),
}


def track(scan, confidence=0.2):
    """מחזיר לכל פריים: {מזהה: מלבן}."""
    tracker, result = make_tracker(scan["fps"]), []
    for frame in scan["frames"]:
        boxes = np.array([d for d in frame if d[4] >= confidence], dtype=np.float32).reshape(-1, 5)
        found = tracker.update(sv.Detections(xyxy=boxes[:, :4], confidence=boxes[:, 4], class_id=np.zeros(len(boxes), dtype=int)))
        result.append({int(i): box for i, box in zip(found.tracker_id, found.xyxy) if i >= 0})
    return result


def remember(scan, frames):
    """העבר של כל חיה חדשה, לכל פריים (memory.py)."""
    memory = Memory(scan["fps"])
    return [feet_before(memory.update(boxes, animals)) for boxes, animals in zip(scan["frames"], frames)]


def not_moving(scan, frames):
    """המספרים של מה שלא זז, לכל פריים (still.py)."""
    still = Still(scan["fps"])
    return [still.update(boxes, animals) for boxes, animals in zip(scan["frames"], frames)]


def alerts(scan, frames, road, shoulder, window_seconds=1.0, approach=1 / 48, predict=False, past=None, fixed=None):
    width, height = scan["size"]
    fps = scan["fps"]
    pixels = lambda polygon: [(x * width / 100, y * height / 100) for x, y in polygon]
    logic = (make_predictor_logic(pixels(road), pixels(shoulder), height, fps) if predict
             else make_logic(pixels(road), pixels(shoulder), height, fps, window_seconds, approach * height))
    tracks = {}
    for n, animals in enumerate(frames):
        for i, state in logic.update({i: (*feet(b), b[3] - b[1]) for i, b in animals.items()}, past and past[n]).items():
            if state == "APPROACHING" and fixed and i in fixed[n]:
                state = "NEAR"
            t = tracks.setdefault(i, {"first_seen": n / fps, "first_state": state, "near": None, "alert": None, "road": None})
            if state in ("NEAR", "APPROACHING") and t["near"] is None:
                t["near"] = n / fps
            if state == "APPROACHING" and t["alert"] is None:
                t["alert"] = n / fps
            if state == "ON_ROAD" and t["road"] is None:
                t["road"] = n / fps
    # חיה שהופיעה לראשונה כבר על הכביש לא יכולה לקבל התראה מוקדמת, ולא נספרת
    return [r for r in summarize(tracks) if r["first_state"] != "ON_ROAD"]


def show(name, rows):
    leads = sorted(r["lead_seconds"] for r in rows if r["lead_seconds"] != "")
    print(f"{name}:", dict(Counter(r["result"] for r in rows)),
          "| שניות לפני הכביש, חציון:", leads[len(leads) // 2] if leads else None,
          f"| אזהרה צהובה: לפני {sum(r['near_seconds'] != '' for r in rows)} מתוך {sum(r['road'] is not None for r in rows)} כניסות, "
          f"בלי כניסה: {sum(r['near'] is not None and r['road'] is None for r in rows)}")


def main(folder, with_species):
    scans = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]
    tracked = [track(scan) for scan in scans]
    seen = [sum(map(bool, frames)) for frames in tracked]
    print(f"{len(scans)} סרטונים, חיה נמצאה ב-{sum(s > 0 for s in seen)}. "
          f"מסלולים: {sum(len({i for f in frames for i in f}) for frames in tracked)}")
    pasts = [remember(scan, frames) for scan, frames in zip(scans, tracked)]
    stills = [not_moving(scan, frames) for scan, frames in zip(scans, tracked)]
    show("מודל החיזוי", [r for scan, frames, past, fixed in zip(scans, tracked, pasts, stills) for road, shoulder in ROADS.values()
                        for r in alerts(scan, frames, road, shoulder, predict=True, past=past, fixed=fixed)])
    for window, approach in ((0.5, 1 / 48), (1.0, 1 / 96), (1.0, 1 / 48), (1.0, 1 / 24), (2.0, 1 / 48)):
        rows = [r for scan, frames in zip(scans, tracked) for road, shoulder in ROADS.values()
                for r in alerts(scan, frames, road, shoulder, window, approach)]
        show(f"חלון {window} שניות, התקרבות {approach * 100:.1f}% מהגובה", rows)
    if with_species:
        classify, total = deepfaune(), Counter()
        for scan, frames in zip(scans, tracked):
            voter, capture = SpeciesVoter(classify, looks=range(1, 42, 10)), cv2.VideoCapture(scan["video"])
            step = max(1, round(capture.get(cv2.CAP_PROP_FPS) / scan["fps"]))
            for animals in frames:
                ok, image = capture.read()
                for _ in range(step - 1):
                    capture.grab()
                if ok and animals:
                    voter.update(image, animals)
            lengths = Counter(i for f in frames for i in f)
            names = defaultdict(int)
            for i, length in lengths.items():
                if length >= 10:  # מסלול של שנייה לפחות
                    names[voter.name(i)] += 1
            total.update(names)
            print(Path(scan["video"]).stem, dict(names), flush=True)
        print("סך הכול:", dict(total.most_common()))


if __name__ == "__main__":
    main(sys.argv[1], "--species" in sys.argv)
