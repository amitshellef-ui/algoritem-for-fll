"""אוסף תמונות שהמערכת זיהתה נכון: גם מצאה את החיה וגם קראה לה בשם הנכון.

python collect_images.py ena24                   # תמונות ENA24, אחרי train_ena24.py prepare
python collect_images.py nacti                   # פרה, חזיר בר ועוד, אחרי fetch_nacti.py
python collect_images.py videos out/scan/foxes fox   # תמונה אחת מכל מעקב, אחרי scan_videos.py

התמונות נשמרות ב-out/correct/<חיה>/, וכל הבדיקות (גם הטעויות) ב-out/correct/<מקור>.csv.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from run_video import deepfaune, megadetector, species_name

OUT = Path("out/correct")
# שם ב-ENA24 -> (שם אצלנו, תשובות נכונות של Deepfaune). אייל לבן-זנב לא קיים במודל, ולכן כל סוג של אייל נחשב
ENA24 = {"Dog": ("dog", {"dog"}), "Red Fox": ("fox", {"fox"}), "Grey Fox": ("fox", {"fox"}), "Horse": ("horse", {"equid"}),
         "White_Tailed_Deer": ("deer", {"red deer", "roe deer", "fallow deer"})}


def save(frame, box, folder, name, text):
    x1, y1, x2, y2 = map(int, box)
    scale = frame.shape[0] / 700
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), max(2, round(3 * scale)))
    cv2.putText(frame, text, (x1, max(round(25 * scale), y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 200, 0), max(1, round(2 * scale)))
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{name}.jpg"), frame)


def crop(frame, box):
    x1, y1, x2, y2 = map(int, box)
    return frame[max(0, y1):y2, max(0, x1):x2]


def from_ena24(detect, classify):
    from train_ena24 import load, overlap

    truth = defaultdict(list)
    for row in load():
        if row["animal"] in ENA24:
            truth[row["path"]].append(row)
    for path, animals in truth.items():
        frame = cv2.imread(path)
        found = detect(frame)
        row = animals[0]  # חיה אחת מכל תמונה
        folder, right = ENA24[row["animal"]]
        best = max(found, key=lambda d: overlap(d, row["box"]), default=None)
        if best is None or overlap(best, row["box"]) < 0.5:
            yield row["animal"], path, "", "", "not_found"
            continue
        label, confidence = classify(crop(frame, best[:4]))
        good = label in right
        if good:
            save(frame, best[:4], OUT / folder, f"ena24_{Path(path).stem}", f"{label} {confidence:.0%}")
        yield row["animal"], path, label, round(confidence, 2), "correct" if good else "wrong_name"


def from_nacti(detect, classify):
    """ב-NACTI אין מלבנים, ולכן בודקים רק את הזיהוי הבטוח ביותר בתמונה. בתמונה ריקה כל זיהוי הוא טעות."""
    names = {"horse": "equid"}
    with open("data/raw/nacti/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        animal, frame = row["animal"], cv2.imread(row["path"])
        best = max(detect(frame), key=lambda d: d[4], default=None)
        if best is None:
            yield animal, row["path"], "", "", "correct" if animal == "empty" else "not_found"
            continue
        label, confidence = classify(crop(frame, best[:4]))
        good = label == names.get(animal, animal)
        if good:
            save(frame, best[:4], OUT / animal.replace(" ", "_"), f"nacti_{Path(row['path']).stem}", f"{label} {confidence:.0%}")
        yield animal, row["path"], label, round(confidence, 2), "false_detection" if animal == "empty" else "correct" if good else "wrong_name"


def from_videos(folder, animal, classify):
    from analyze_scan import track

    for scan_path in sorted(Path(folder).glob("*.json")):
        scan = json.loads(scan_path.read_text())
        frames = track(scan)
        lengths = Counter(i for f in frames for i in f)
        capture = cv2.VideoCapture(scan["video"])
        step = max(1, round(capture.get(cv2.CAP_PROP_FPS) / scan["fps"]))
        # לכל מעקב של שנייה לפחות: התמונה שבה החיה הכי גדולה
        area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
        wanted = defaultdict(list)
        for i, length in lengths.items():
            if length >= 10:
                wanted[max((n for n, f in enumerate(frames) if i in f), key=lambda n: area(frames[n][i]))].append(i)
        # קוראים ברצף ולא קופצים: קפיצה לאמצע סרטון MOV מחזירה תמונה לא מדויקת, והמלבן לא יושב על החיה
        images = {}
        for index in range(max(wanted, default=-1) * step + 1):
            capture.grab()
            if index % step == 0 and index // step in wanted:
                images[index // step] = capture.retrieve()[1]
        for n, i in ((n, i) for n, ids in sorted(wanted.items()) for i in ids):
            frame = images[n].copy()
            label, confidence = classify(crop(frame, frames[n][i]))
            good = species_name(label) == animal
            if good:
                save(frame, frames[n][i], OUT / animal.replace("/", "_"), f"{scan_path.stem}_{i}", f"{label} {confidence:.0%}")
            yield animal, f"{scan['video']}#{n / scan['fps']:.1f}s", label, round(confidence, 2), "correct" if good else "wrong_name"


if __name__ == "__main__":
    source = sys.argv[1]
    if source == "videos":
        rows = from_videos(*sys.argv[2:4], deepfaune())
    else:
        rows = {"ena24": from_ena24, "nacti": from_nacti}[source](megadetector(), deepfaune())
    OUT.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(Counter)
    name = Path(sys.argv[2]).name if source == "videos" else source
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["animal", "image", "answer", "confidence", "result"])
        for row in rows:
            table.writerow(row)
            totals[row[0]][row[4]] += 1
    for animal, counts in totals.items():
        print(animal, dict(counts))
