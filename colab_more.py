"""העבודות של colab_safari.ipynb: עוד 3,000 סרטוני SA-FARI, עוד תמונות, והשוואת מודלים בלילה. אפשר להריץ שוב: ממשיכים מהמקום שנעצר.

python colab_more.py videos 1   # חלק 1 מתוך 6: 500 סרטונים. הסרטון נמחק אחרי הסריקה
python colab_more.py photos     # הורדת תמונות של חיות שיש לנו מהן מעט
python colab_more.py features   # גזירת החיה מכל תמונה, השם ש-Deepfaune נותן, ו-768 מספרים
python colab_more.py night      # שלושה מודלים שמוצאים חיות, על אותן תמונות לילה
"""
import base64
import hashlib
import json
import queue
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from colab_job import BUCKET

LIST, DONE, PART = Path("results/sa_fari_videos_2.txt"), Path("results/sa_fari_done.txt"), 500
VIDEOS, SCANS, ANIMALS, NIGHT = Path("data/raw/sa_fari"), Path("out/more/scan"), Path("out/more/animals"), Path("out/more/night")
PHOTOS, PHOTO_OUT = Path("data/more_photos"), Path("out/more/photos")
DETECTORS = ["MDV6-mit-yolov9-c", "MDV6-mit-yolov9-e", "MDV6-apa-rtdetr-e"]  # הראשון הוא מה שיש היום. רישיונות MIT, MIT, Apache
NIGHT_LIMIT, LOOKS = 700, 3
OLD_WORLD = {"place_id": "97391,97395"}  # אירופה ואסיה
MORE = [  # מין, השם אצלנו, כמה תצפיות לכל היותר, תנאים. חיות משק ובית כמעט אף פעם לא מקבלות "research"
    ("Vulpes vulpes", "fox", 2400, {**OLD_WORLD, "quality_grade": "research"}), ("Sus scrofa", "wild boar", 2400, {**OLD_WORLD, "quality_grade": "research"}),
    ("Felis catus", "cat", 2000, {}), ("Canis familiaris", "dog", 1600, {}), ("Bos taurus", "cow", 1600, {}),
    ("Equus caballus", "horse", 1600, {}), ("Equus asinus", "donkey", 800, {}), ("Capra hircus", "goat", 800, {}), ("Ovis aries", "sheep", 800, {}),
    ("Hystrix indica", "porcupine", 800, {}), ("Meles meles", "badger", 800, {"quality_grade": "research"}),
    ("Herpestes ichneumon", "mongoose", 800, {"quality_grade": "research"})]


def get(line):
    name, md5 = line.split("\t")
    path = VIDEOS / f"{name.split('/')[-1]}.mp4"
    if (SCANS / f"{path.stem}.json").exists():
        return path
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

    for folder in (VIDEOS, SCANS, ANIMALS, NIGHT):
        folder.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    lines = [line for line in LIST.read_text().splitlines()[(part - 1) * PART:part * PART] if line.split("\t")[0].split("/")[-1] not in done]
    lines = [line for line in lines if not (SCANS / f"{line.split(chr(9))[0].split('/')[-1]}.json").exists()]
    detect, start, crop_file = megadetector(0.1), time.time(), Path(f"data/more_crop_{part}.jpg")
    with ThreadPoolExecutor(6) as pool, ThreadPoolExecutor(1) as opener:
        waiting = [pool.submit(get, line) for line in lines]
        following, failed = None, 0
        for n in range(len(lines)):
            path = waiting[n].result()
            if path:
                info, frames = following.result() if following else decode(path)
            following = None
            if n + 1 < len(lines) and waiting[n + 1].done() and waiting[n + 1].result():
                following = opener.submit(decode, waiting[n + 1].result())  # הסרטון הבא נפתח כבר עכשיו
            if path:
                try:
                    one(path, info, frames, detect, bioclip, crop_file)
                    failed = 0
                except Exception as error:  # סרטון אחד פגום לא עוצר הכול
                    print("לא נסרק:", path.stem, str(error)[:200], flush=True)
                    failed += 1
                    if failed == 5:
                        raise  # 5 ברצף: הבעיה היא לא בסרטון
                path.unlink(missing_ok=True)
            if (n + 1) % 20 == 0 or n + 1 == len(lines):
                left = (time.time() - start) / (n + 1) * (len(lines) - n - 1) / 60
                print(f"חלק {part}: {n + 1} מתוך {len(lines)} סרטונים, נשארו בערך {left:.0f} דקות לחלק הזה", flush=True)


def one(path, info, frames, detect, bioclip, crop_file):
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
            keep = (n, frame)
        for x1, y1, x2, y2, sure in boxes:
            if sure >= 0.5 and min(x2 - x1, y2 - y1) >= 40:
                best.append((sure * np.sqrt((x2 - x1) * (y2 - y1)), n, frame[max(0, y1):y2, max(0, x1):x2].copy()))
        best = spread_looks(best, info["fps"])
    answers, vectors = [], []
    for _, n, crop in best:
        cv2.imwrite(str(crop_file), crop)
        first, israel = name_of(crop_file)
        answers.append([n, *first, *israel])
        vectors.append(np.asarray(bioclip([str(crop_file)])[0], np.float16))
    if answers:
        np.savez(ANIMALS / f"{path.stem}.npz", x=np.array(vectors), answers=np.array(json.dumps(answers)))
        cv2.imwrite(str(ANIMALS / f"{path.stem}.jpg"), fit_in(best[0][2], 200))
    if gray and np.mean(gray) > 0.8 and keep and len(list(NIGHT.glob("*.jpg"))) < NIGHT_LIMIT:
        cv2.imwrite(str(NIGHT / f"{path.stem}.jpg"), fit_in(keep[1], 1280), [cv2.IMWRITE_JPEG_QUALITY, 85])
    target = SCANS / f"{path.stem}.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps({**info, "frames": found}))
    partial.rename(target)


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
    from fetch_inaturalist import NON_COMMERCIAL, api, free_photo, read

    def one_photo(row):
        path = PHOTOS / f"{row['animal']}__{row['id']}.jpg"
        if not path.exists():
            try:
                path.write_bytes(read(row["url"], tries=3))
            except Exception as error:
                print("לא ירדה:", row["id"], error, flush=True)

    PHOTOS.mkdir(parents=True, exist_ok=True)
    PHOTO_OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        for species, animal, limit, extra in MORE:
            index = PHOTO_OUT / f"photos_{species.replace(' ', '_')}.json"
            if index.exists():
                rows = json.loads(index.read_text(encoding="utf-8"))
            else:
                taxon = next((t for t in api("taxa", q=species, per_page=30) if t["name"] == species), None)
                if taxon is None:
                    print("לא נמצא:", species, flush=True)
                    continue
                rows = []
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
                index.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            list(pool.map(one_photo, rows))
            print(species, len(rows), "תמונות", flush=True)
    (PHOTO_OUT / "photos.done").touch()


def features():
    from run_video import megadetector, without_blur
    from train_ena24 import bioclip

    detect, crops, parts = without_blur(megadetector(0.5)), Path("data/more_crops"), PHOTO_OUT / "parts"
    crops.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    files, start_time = sorted(PHOTOS.glob("*.jpg")), time.time()
    todo = [s for s in range(0, len(files), 256) if not (parts / f"{files[s].stem}.npz").exists()]
    for k, start in enumerate(todo, 1):
        found, names = [], []
        for path in files[start:start + 256]:
            frame = cv2.imread(str(path))
            best = None if frame is None else max(detect(frame), key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), default=None)
            if best:
                x1, y1, x2, y2 = map(int, best[:4])
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if min(crop.shape[:2], default=0) >= 30:
                    cv2.imwrite(str(crops / path.name), crop)
                    found.append(crops / path.name)
                    names.append(name_of(found[-1])[1])
        x = [bioclip([str(p) for p in found[i:i + 16]]) for i in range(0, len(found), 16)]
        np.savez(parts / f"{files[start].stem}.npz", name=np.array([p.stem for p in found], dtype=str), ready=np.array([n[0] for n in names], dtype=str),
                 sure=np.array([n[1] for n in names], np.float32),
                 x=np.concatenate(x).astype(np.float16) if x else np.zeros((0, 768), np.float16))
        left = (time.time() - start_time) / k * (len(todo) - k) / 60
        print(f"{min(start + 256, len(files))} מתוך {len(files)} תמונות, נשארו בערך {left:.0f} דקות", flush=True)
    data = [np.load(p) for p in sorted(parts.glob("*.npz"))]
    np.savez(PHOTO_OUT / "photo_features.npz", **{key: np.concatenate([d[key] for d in data]) for key in ("name", "ready", "sure", "x")})


def night():
    import sparrow_engine as spe
    from run_video import ensure_model

    files, result = sorted(NIGHT.glob("*.jpg")), {}
    for model in DETECTORS:
        try:
            ensure_model(model)
            seconds, answers = 0.0, {}
            for path in files:
                frame = cv2.imread(str(path))
                height, width = frame.shape[:2]
                start = time.time()
                found = spe.detect(frame, model=model, threshold=0.1, channel_order="bgr")[0].detections
                seconds += time.time() - start
                answers[path.stem] = [[*map(round, d.bbox.to_pixels(width, height)), round(float(d.confidence), 3)]
                                      for d in found if d.label.lower() == "animal"]
            result[model] = {"seconds": seconds / max(1, len(files)), "found": answers}
            print(f"{model}: חיה ב-{sum(any(b[4] >= 0.2 for b in a) for a in answers.values())} מתוך {len(files)} תמונות לילה, "
                  f"{seconds / max(1, len(files)):.3f} שניות לתמונה", flush=True)
        except Exception as error:  # מודל אחד שלא עובד לא עוצר את השאר
            print(model, "לא עבד:", str(error)[:300], flush=True)
        (NIGHT / "detectors.json").write_text(json.dumps(result))


if __name__ == "__main__":
    job = sys.argv[1]
    videos(int(sys.argv[2])) if job == "videos" else {"photos": photos, "features": features, "night": night}[job]()
