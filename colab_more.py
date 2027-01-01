"""העבודות של colab_safari.ipynb: עוד סרטוני SA-FARI, עוד תמונות, והשוואת מודלים בלילה.

כל תוצאה נשמרת מיד ב-FLL_STORE (תיקייה ב-Google Drive), ולכן אפשר להריץ שוב גם על מחשב חדש: ממשיכים מהמקום שנעצר.

python colab_more.py videos 3   # חלק 3 מתוך 6: 500 סרטונים. הסרטון עצמו נמחק אחרי הסריקה
python colab_more.py photos     # תמונות של חיות שיש לנו מהן מעט: הורדה, גזירה, השם של Deepfaune ו-768 מספרים
python colab_more.py night      # שלושה מודלים שמוצאים חיות, על אותן תמונות לילה
python colab_more.py pack       # הכול לקובץ אחד, results_for_claude.zip
"""
import base64
import hashlib
import io
import json
import os
import queue
import sys
import threading
import time
import urllib.parse
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from colab_job import BUCKET

LIST, DONE, PART = Path("results/sa_fari_videos_2.txt"), Path("results/sa_fari_done.txt"), 500
STORE = Path(os.environ.get("FLL_STORE", "out/more"))  # כאן נשמר הכול
SCANS, PHOTO_OUT = STORE / "videos", STORE / "photos"  # בתיקיית הסרטונים: קובץ zip קטן לכל סרטון
VIDEOS, WORK = Path("data/raw/sa_fari"), Path("data/more")  # זמני, על המחשב של Colab
AHEAD = 12  # כמה סרטונים מורידים מראש
DETECTORS = ["MDV6-mit-yolov9-c", "MDV6-mit-yolov9-e", "MDV6-apa-rtdetr-e"]  # הראשון הוא מה שיש היום. רישיונות MIT, MIT, Apache
NIGHT_LIMIT, LOOKS = 700, 3
OLD_WORLD = {"place_id": "97391,97395"}  # אירופה ואסיה
MORE = [  # מין, השם אצלנו, כמה תצפיות לכל היותר, תנאים. חיות משק ובית כמעט אף פעם לא מקבלות "research"
    ("Vulpes vulpes", "fox", 2400, {**OLD_WORLD, "quality_grade": "research"}), ("Sus scrofa", "wild boar", 2400, {**OLD_WORLD, "quality_grade": "research"}),
    ("Felis catus", "cat", 2000, {}), ("Canis familiaris", "dog", 1600, {}), ("Bos taurus", "cow", 1600, {}),
    ("Equus caballus", "horse", 1600, {}), ("Equus asinus", "donkey", 800, {}), ("Capra hircus", "goat", 800, {}), ("Ovis aries", "sheep", 800, {}),
    ("Hystrix indica", "porcupine", 800, {}), ("Meles meles", "badger", 800, {"quality_grade": "research"}),
    ("Herpestes ichneumon", "mongoose", 800, {"quality_grade": "research"})]


def save(path, data):
    """כותב קובץ שלם או כלום: אם המחשב נעלם באמצע, לא נשאר חצי קובץ בשם האמיתי."""
    partial = path.with_suffix(".part")
    for attempt in range(4):
        try:
            partial.write_bytes(data)
            partial.replace(path)
            return
        except OSError as error:  # Drive לפעמים לא עונה לרגע
            if attempt == 3:
                raise
            print("השמירה נכשלה, מנסים שוב:", error, flush=True)
            time.sleep(10 * (attempt + 1))


def packed(files):
    """{שם: תוכן} -> קובץ zip."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def jpg(image, quality=90):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def npz(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def get(line):
    name, md5 = line.split("\t")
    path = VIDEOS / f"{name.split('/')[-1]}.mp4"
    from fetch_inaturalist import read
    try:
        data = read(BUCKET + urllib.parse.quote(name), tries=4)
    except Exception as error:
        print("לא ירד:", path.stem, error, flush=True)
        return None
    if base64.b64encode(hashlib.md5(data).digest()).decode() != md5 or data[4:8] != b"ftyp":
        print("קובץ לא תקין, מדלגים:", path.stem, flush=True)
        return None
    path.write_bytes(data)
    return path


def decode(path, fps=10):
    """פותח סרטון ברקע. מחזיר (פרטים, תור של תמונות). אותן תמונות כמו scan_videos.py."""
    frames = queue.Queue(60)
    capture = cv2.VideoCapture(str(path))
    source = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source / fps))
    info = {"video": path.as_posix(), "size": [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))],
            "fps": source / step}

    def work():
        index = 0
        try:
            while capture.grab():
                if index % step == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                    frames.put(frame)
                index += 1
        finally:
            frames.put(None)

    threading.Thread(target=work, daemon=True).start()
    return info, frames


def name_of(crop_file):
    import sparrow_engine as spe
    from run_video import SPECIES_MODEL, best_in_israel, ensure_model

    ensure_model(SPECIES_MODEL)
    answers = [(a.label, float(a.confidence)) for a in spe.classify(str(crop_file), model=SPECIES_MODEL)[0].classifications]
    return answers[0], best_in_israel(answers)


def videos(part):
    from run_video import megadetector
    from train_ena24 import bioclip

    for folder in (VIDEOS, SCANS, WORK):
        folder.mkdir(parents=True, exist_ok=True)
    saved = {p.stem for p in SCANS.glob("*.zip")} | (set(DONE.read_text().split()) if DONE.exists() else set())
    everything = LIST.read_text().splitlines()[(part - 1) * PART:part * PART]
    lines = [line for line in everything if line.split("\t")[0].split("/")[-1] not in saved]
    print(f"חלק {part}: {len(everything) - len(lines)} כבר שמורים, נשארו {len(lines)}", flush=True)
    detect, start, failed = megadetector(0.1), time.time(), 0
    with ThreadPoolExecutor(4) as pool:
        waiting, rest, following = deque(), iter(lines), None
        for n in range(1, len(lines) + 1):
            while len(waiting) < AHEAD and (line := next(rest, None)):
                waiting.append(pool.submit(get, line))
            path = waiting.popleft().result()
            info, frames = (following or decode(path)) if path else (None, None)
            following = None
            if waiting and waiting[0].done() and waiting[0].result():
                following = decode(waiting[0].result())  # הסרטון הבא נפתח כבר עכשיו
            if path:
                try:
                    one(path, info, frames, detect, bioclip)
                    failed = 0
                except Exception as error:  # סרטון אחד פגום לא עוצר הכול
                    print("לא נסרק:", path.stem, str(error)[:200], flush=True)
                    failed += 1
                    if failed == 5:
                        raise  # 5 ברצף: הבעיה היא לא בסרטון
                path.unlink(missing_ok=True)
            if n % 10 == 0 or n == len(lines):
                left = (time.time() - start) / n * (len(lines) - n) / 60
                print(f"חלק {part}: {len(everything) - len(lines) + n} מתוך {len(everything)} סרטונים, "
                      f"נשארו בערך {left:.0f} דקות לחלק הזה", flush=True)


def one(path, info, frames, detect, bioclip):
    """סורק סרטון אחד, ושומר קובץ אחד: scan.json, ואם יש חיה או שזה לילה גם animals.npz, animal.jpg ו-night.jpg."""
    found, best, gray, keep = [], [], [], None
    pick = int(hashlib.md5(path.stem.encode()).hexdigest(), 16) % 50  # תמונה קבועה מראש, כדי שגם תמונות בלי זיהוי ייבדקו
    while (frame := frames.get()) is not None:
        n = len(found)
        boxes = [[*map(int, d[:4]), round(float(d[4]), 3)] for d in detect(frame)]
        found.append(boxes)
        if n % 10 == 0:
            small = cv2.resize(frame, (160, 90)).astype(int)
            gray.append(np.abs(small.max(2) - small.min(2)).mean() < 6)
        if n == pick or keep is None:
            keep = frame
        for x1, y1, x2, y2, sure in boxes:
            if sure >= 0.5 and min(x2 - x1, y2 - y1) >= 40:
                best.append((sure * np.sqrt((x2 - x1) * (y2 - y1)), n, frame[max(0, y1):y2, max(0, x1):x2].copy()))
        best = spread_looks(best, info["fps"])
    files, answers, vectors, crop_file = {"scan.json": json.dumps({**info, "frames": found})}, [], [], WORK / "crop.jpg"
    for _, n, crop in best:
        cv2.imwrite(str(crop_file), crop)
        first, israel = name_of(crop_file)
        answers.append([n, *first, *israel])
        vectors.append(np.asarray(bioclip([str(crop_file)])[0], np.float16))
    if answers:
        files["animals.npz"] = npz(x=np.array(vectors), answers=np.array(json.dumps(answers)))
        files["animal.jpg"] = jpg(fit_in(best[0][2], 200))
    if gray and np.mean(gray) > 0.8:
        files["night.jpg"] = jpg(fit_in(keep, 1280), 85)
    save(SCANS / f"{path.stem}.zip", packed(files))


def spread_looks(best, fps):
    """עד 3 תמונות טובות של חיות, לפחות שנייה וחצי זו מזו."""
    chosen = []
    for item in sorted(best, key=lambda b: -b[0]):
        if len(chosen) < LOOKS and all(abs(item[1] - c[1]) >= 1.5 * fps for c in chosen):
            chosen.append(item)
    return chosen


def fit_in(image, longest):
    scale = min(1, longest / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def photos():
    """256 תמונות בכל פעם: הורדה, גזירה, מספרים, שמירה. התמונות עצמן לא נשמרות, רק הקישור, הצלם והרישיון."""
    from fetch_inaturalist import read
    from run_video import megadetector, without_blur
    from train_ena24 import bioclip

    def download(row):
        path = WORK / f"{row['animal']}__{row['id']}.jpg"
        try:
            path.write_bytes(read(row["url"], tries=3))
            return path
        except Exception as error:
            print("לא ירדה:", row["id"], str(error)[:100], flush=True)

    parts = PHOTO_OUT / "parts"
    for folder in (WORK, parts):
        folder.mkdir(parents=True, exist_ok=True)
    todo, total = [], 0
    for entry in MORE:
        rows = list({row["id"]: row for row in listed(*entry)}.values())  # iNaturalist מחזיר לפעמים אותה תצפית בשני דפים
        total += len(rows)
        print(entry[0], len(rows), "תמונות ברשימה", flush=True)
        for start in range(0, len(rows), 256):
            target = parts / f"{entry[0].replace(' ', '_')}_{start:05d}.npz"
            if not target.exists():
                todo.append((target, rows[start:start + 256]))
    left_photos = sum(len(rows) for _, rows in todo)
    print(f"{total - left_photos} תמונות כבר שמורות, נשארו {left_photos}", flush=True)
    detect, begin = without_blur(megadetector(0.5)), time.time()
    with ThreadPoolExecutor(6) as pool:
        for k, (target, rows) in enumerate(todo, 1):
            found, names = [], []
            for path in filter(None, pool.map(download, rows)):
                frame = cv2.imread(str(path))
                path.unlink(missing_ok=True)
                best = None if frame is None else max(detect(frame), key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), default=None)
                if best:
                    x1, y1, x2, y2 = map(int, best[:4])
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if min(crop.shape[:2], default=0) >= 30:
                        file = WORK / f"crop_{path.name}"
                        cv2.imwrite(str(file), crop)
                        found.append(file)
                        names.append(name_of(file)[1])
            x = [bioclip([str(p) for p in found[i:i + 16]]) for i in range(0, len(found), 16)]
            save(target, npz(name=np.array([p.stem.removeprefix("crop_") for p in found], dtype=str),
                             ready=np.array([n[0] for n in names], dtype=str), sure=np.array([n[1] for n in names], np.float32),
                             x=np.concatenate(x).astype(np.float16) if x else np.zeros((0, 768), np.float16)))
            for file in found:
                file.unlink()
            left = (time.time() - begin) / k * (len(todo) - k) / 60
            print(f"תמונות: נשמרה קבוצה {k} מתוך {len(todo)}, נשארו בערך {left:.0f} דקות", flush=True)


def listed(species, animal, limit, extra):
    """רשימת התמונות של מין אחד. נשמרת, כדי שהרצה נוספת תמשיך עם אותה רשימה."""
    from fetch_inaturalist import NON_COMMERCIAL, api, free_photo

    index, rows = PHOTO_OUT / f"photos_{species.replace(' ', '_')}.json", []
    if index.exists():
        return json.loads(index.read_text(encoding="utf-8"))
    taxon = next(t for t in api("taxa", q=species, per_page=30) if t["name"] == species)
    for page in range(1, limit // 200 + 1):
        found = api("observations", taxon_id=taxon["id"], photo_license=",".join(sorted(NON_COMMERCIAL)), photos="true",
                    per_page=200, page=page, order_by="votes", **extra)
        for o in found:
            photo = free_photo(o, NON_COMMERCIAL)
            if photo:
                rows.append({"animal": animal, "species": species, "id": o["id"], "observer": o["user"]["id"],
                             "url": photo["url"].replace("/square.", "/large."), "place": o.get("place_guess") or "",
                             "license": photo["license_code"], "attribution": photo["attribution"]})
        if len(found) < 200:
            break
    save(index, json.dumps(rows, ensure_ascii=False).encode())
    return rows


def night():
    import sparrow_engine as spe
    from run_video import ensure_model

    frames = {}
    for file in sorted(SCANS.glob("*.zip")):
        if len(frames) < NIGHT_LIMIT:
            with zipfile.ZipFile(file) as z:
                if "night.jpg" in z.namelist():
                    frames[file.stem] = z.read("night.jpg")
    target = STORE / "detectors.json"
    result = json.loads(target.read_text()) if target.exists() else {}
    for model in DETECTORS:
        if set(result.get(model, {}).get("found", {})) == set(frames):
            print(model, "כבר נבדק", flush=True)
            continue
        try:
            ensure_model(model)
            seconds, answers = 0.0, {}
            for name, data in frames.items():
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                height, width = frame.shape[:2]
                start = time.time()
                found = spe.detect(frame, model=model, threshold=0.1, channel_order="bgr")[0].detections
                seconds += time.time() - start
                answers[name] = [[*map(round, d.bbox.to_pixels(width, height)), round(float(d.confidence), 3)]
                                 for d in found if d.label.lower() == "animal"]
        except Exception as error:  # מודל אחד שלא עובד לא עוצר את השאר
            print(model, "לא עבד:", str(error)[:300], flush=True)
            continue
        result[model] = {"seconds": seconds / max(1, len(frames)), "found": answers}
        save(target, json.dumps(result).encode())
        print(f"{model}: חיה ב-{sum(any(b[4] >= 0.2 for b in a) for a in answers.values())} מתוך {len(frames)} תמונות לילה, "
              f"{seconds / max(1, len(frames)):.3f} שניות לתמונה", flush=True)


def pack():
    """הכול לקובץ אחד. נבנה על המחשב של Colab, ורק אז מועתק."""
    WORK.mkdir(parents=True, exist_ok=True)
    local = WORK / "results_for_claude.zip"
    files = [p for p in sorted(STORE.rglob("*")) if p.suffix in (".zip", ".npz", ".json") and p.name != local.name]
    with zipfile.ZipFile(local, "w") as z:
        for path in files:
            z.write(path, path.relative_to(STORE).as_posix())
    save(STORE / local.name, local.read_bytes())
    print(f"{len(list(SCANS.glob('*.zip')))} סרטונים, {len(list((PHOTO_OUT / 'parts').glob('*.npz')))} קבוצות תמונות, "
          f"{local.stat().st_size / 1e6:.0f} מגה", flush=True)


if __name__ == "__main__":
    job = sys.argv[1]
    videos(int(sys.argv[2])) if job == "videos" else {"photos": photos, "night": night, "pack": pack}[job]()
