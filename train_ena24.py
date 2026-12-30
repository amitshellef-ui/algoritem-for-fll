"""בדיקת MegaDetector ואימון מסווג מינים ראשון על ENA24 (LILA, רישיון CDLA-Permissive-1.0).

python train_ena24.py prepare   # מוריד תמונות נבחרות (לא את כל 3.6GB) ובונה manifest.csv
python train_ena24.py check     # כמה חיות MegaDetector מוצא, ובאיזו מהירות
python train_ena24.py train     # מאמן מסווג: איזו חיה מופיעה במלבן
python train_ena24.py ready     # בודק מסווגים מוכנים, בלי אימון
"""
import argparse
import csv
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = "https://storage.googleapis.com/public-datasets-lila/ena24"
ROOT = Path("data/raw/ena24")
ENCODER = "bioclip-2-fp16"  # רישיון MIT
READY = ("deepfaune-europe-v1-5", "iran")  # CC-BY-SA-4.0, CC-BY-NC-SA-4.0 (לא מסחרי)
WANTED = {"Dog": "dog", "Red Fox": "fox", "Grey Fox": "fox", "Coyote": "coyote", "Horse": "horse", "White_Tailed_Deer": "deer"}
NOT_ANIMALS = {"empty", "human", "person", "vehicle"}


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    return path


def camera_groups(images):
    """תמונות מאותה מצלמה או מאותו רצף חייבות להישאר יחד, אחרת הבדיקה "מרמה"."""
    for key in ("location", "seq_id"):
        if all(image.get(key) is not None for image in images):
            print(f"חלוקה לפי {key}")
            return {image["id"]: str(image[key]) for image in images}
    print("אזהרה: אין מידע על מצלמה. מחלקים לגושים של 50 תמונות עוקבות, וייתכן שהתוצאות יהיו אופטימיות מדי")
    ordered = sorted(images, key=lambda image: (len(image["file_name"]), image["file_name"]))
    return {image["id"]: f"block{i // 50}" for i, image in enumerate(ordered)}


def split_of(group):
    """חלוקה קבועה: 70% אימון, 15% אימות, 15% בדיקה."""
    value = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "train" if value < 70 else "val" if value < 85 else "test"


def prepare(source, per_class):
    data = json.loads(fetch(f"{source}/ena24_public.json", ROOT / "ena24_public.json").read_text())
    (ROOT / "SOURCE.txt").write_text("https://lila.science/datasets/ena24detection\nCDLA-Permissive-1.0\n")
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = {image["id"]: image for image in data["images"]}
    groups = camera_groups(data["images"])
    boxes = defaultdict(list)
    for a in data["annotations"]:
        if a.get("bbox") and names[a["category_id"]].lower() not in NOT_ANIMALS:
            boxes[a["image_id"]].append((names[a["category_id"]], a["bbox"]))

    by_class = defaultdict(list)
    for image_id, items in boxes.items():
        for name in {name for name, _ in items}:
            by_class[name].append(image_id)
    print("תמונות לפי חיה:", {name: len(ids) for name, ids in sorted(by_class.items())})
    rng, chosen = random.Random(0), set()
    for name, ids in sorted(by_class.items()):
        chosen.update(rng.sample(sorted(ids), min(per_class, len(ids))))

    def download(image_id):
        file_name = images[image_id]["file_name"]
        try:
            path = fetch(f"{source}/images/{urllib.parse.quote(file_name)}", ROOT / "images" / file_name)
            with Image.open(path) as image:
                image.convert("RGB")
            return image_id, path, hashlib.md5(path.read_bytes()).hexdigest()
        except Exception as error:
            return image_id, None, f"{file_name}: {error}"

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(download, sorted(chosen, key=str)))
    seen, rows, bad, copies = set(), [], [], 0
    for image_id, path, info in results:
        if path is None:
            bad.append(info)
        elif info in seen:
            copies += 1
        else:
            seen.add(info)
            for name, (x, y, w, h) in boxes[image_id]:
                rows.append({"path": path.as_posix(), "source": "ENA24", "animal": name, "camera_type": "unknown",
                             "day_night": "unknown", "has_labels": "yes", "split": split_of(groups[image_id]),
                             "x1": x, "y1": y, "x2": x + w, "y2": y + h})
    if not rows:
        raise SystemExit(f"לא ירדה אף תמונה תקינה. שגיאה ראשונה: {bad[:1]}")
    with open(ROOT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    print(f"{len(seen)} תמונות, {len(rows)} חיות מסומנות, {len(bad)} פגומות או שלא ירדו, {copies} כפולות")
    print("חלוקה:", dict(Counter(row["split"] for row in rows)))


def load(split=None):
    with open(ROOT / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if split in (None, r["split"])]
    for r in rows:
        r["box"] = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    return rows


def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return width * height / (area(a) + area(b) - width * height)


def check(detect, limit):
    """משווה את הזיהויים לסימון האנושי. זיהוי נכון = חפיפה של 50% לפחות."""
    import cv2

    truth = defaultdict(list)
    for row in load():
        truth[row["path"]].append(row)
    paths = sorted(truth)
    random.Random(0).shuffle(paths)
    found, total, extra, seconds = Counter(), Counter(), 0, 0.0
    for path in paths[:limit]:
        frame = cv2.imread(path)
        start = time.perf_counter()
        detections = sorted(detect(frame), key=lambda d: -d[4])
        seconds += time.perf_counter() - start
        waiting = list(truth[path])
        total.update(row["animal"] for row in waiting)
        for d in detections:
            best = max(waiting, key=lambda row: overlap(d, row["box"]), default=None)
            if best is not None and overlap(d, best["box"]) >= 0.5:
                found[best["animal"]] += 1
                waiting.remove(best)
            else:
                extra += 1
    images = min(limit, len(paths))
    for name in sorted(total):
        print(f"{name}: נמצאו {found[name]} מתוך {total[name]}")
    summary = {"images": images, "recall": round(sum(found.values()) / sum(total.values()), 3),
               "extra_boxes_per_100_images": round(100 * extra / images, 1), "images_per_second": round(images / seconds, 2)}
    print(summary)
    return summary


def bioclip(paths):
    """הופך כל תמונה לרשימת 768 מספרים שמתארת אותה. המודל מוכן מראש ואנחנו לא משנים אותו."""
    import sparrow_engine as spe
    from run_video import ensure_model

    ensure_model(ENCODER)
    return spe.embed(paths, model=ENCODER)


def features(rows, encode, folder, batch=16):
    """גוזר כל חיה מהתמונה ושומר את המספרים שלה, כדי שהרצה חוזרת תמשיך מאיפה שנעצרה."""
    folder.mkdir(parents=True, exist_ok=True)
    names = [folder / (hashlib.md5(f"{r['path']}{r['box']}".encode()).hexdigest() + ".npy") for r in rows]
    missing = [i for i, name in enumerate(names) if not name.exists()]
    for start in range(0, len(missing), batch):
        part = missing[start:start + batch]
        crops = []
        for i in part:
            crops.append(str(names[i].with_suffix(".jpg")))
            with Image.open(rows[i]["path"]) as image:
                image.convert("RGB").crop(tuple(map(int, rows[i]["box"]))).save(crops[-1])
        for i, vector in zip(part, encode(crops)):
            np.save(names[i], vector)
        for crop in crops:
            Path(crop).unlink()
        print(f"עובדו {start + len(part)} מתוך {len(missing)}", flush=True)
    return np.stack([np.load(name) for name in names])


def fit(x, y, classes, steps=500, rate=1.0, decay=1e-4):
    """רגרסיה לוגיסטית. כל מין מקבל אותו משקל, גם אם יש לו מעט תמונות."""
    x, answers = np.c_[x, np.ones(len(x))], np.eye(classes)[y]
    importance = (1 / np.bincount(y, minlength=classes))[y][:, None] / classes
    weights = np.zeros((x.shape[1], classes))
    for _ in range(steps):
        weights -= rate * (x.T @ ((softmax(x @ weights) - answers) * importance) + decay * weights)
    return weights


def softmax(scores):
    scores = np.exp(scores - scores.max(1, keepdims=True))
    return scores / scores.sum(1, keepdims=True)


def train(encode=bioclip, wanted=WANTED, per_other=25, out="out"):
    rng, rows, others = random.Random(0), [], defaultdict(list)
    for row in load():
        row["label"] = wanted.get(row["animal"], "other")
        (others[row["animal"]] if row["label"] == "other" else rows).append(row)
    for name in sorted(others):
        rows += rng.sample(others[name], min(per_other, len(others[name])))
    classes = sorted({row["label"] for row in rows})
    x = features(rows, encode, ROOT / "features")
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = np.array([classes.index(row["label"]) for row in rows])
    split = np.array([row["split"] for row in rows])

    learn = split == "train"
    mean, scale = x[learn].mean(0), x[learn].std() + 1e-9
    x = (x - mean) / scale / np.sqrt(x.shape[1])
    # בוחרים את עוצמת הריסון לפי קבוצת האימות, ונוגעים בקבוצת הבדיקה רק פעם אחת בסוף
    options = [fit(x[learn], y[learn], len(classes), decay=d) for d in (1e-2, 1e-3, 1e-4)]
    val = split == "val"
    weights = max(options, key=lambda w: balanced(guess(x[val], w), y[val])[0])
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "species.npz", weights=weights, mean=mean, scale=scale, classes=classes)

    test = split == "test"
    answers = guess(x[test], weights)
    score, per_class = balanced(answers, y[test])
    print("אימון / אימות / בדיקה:", learn.sum(), val.sum(), test.sum())
    for c, (right, total) in per_class.items():
        mistakes = Counter(classes[a] for a in answers[y[test] == c] if a != c)
        print(f"{classes[c]}: {right} נכונים מתוך {total}", f"(טעויות: {dict(mistakes)})" if mistakes else "")
    print(f"דיוק ממוצע בבדיקה: {score:.0%} (ניחוש אקראי: {1 / len(classes):.0%})")
    return score


def ready(limit=60):
    """בודק מסווגים מוכנים על אותן חיות, בלי אימון. מראה רק חיות שגם אנחנו צריכים."""
    import tempfile

    import sparrow_engine as spe
    from run_video import ensure_model

    rows = defaultdict(list)
    for row in load():
        if WANTED.get(row["animal"]) in ("dog", "fox", "horse"):
            rows[row["animal"]].append(row)
    with tempfile.TemporaryDirectory() as folder:
        for name, items in sorted(rows.items()):
            paths = []
            for i, row in enumerate(random.Random(0).sample(items, min(limit, len(items)))):
                paths.append(f"{folder}/{name}{i}.jpg")
                with Image.open(row["path"]) as image:
                    image.convert("RGB").crop(tuple(map(int, row["box"]))).save(paths[-1])
            for model in READY:
                ensure_model(model)
                answers = Counter(r.top1.label for r in spe.classify(paths, model=model))
                print(f"{name} ({len(paths)}) | {model}: {dict(answers.most_common(4))}", flush=True)


def guess(x, weights):
    return (np.c_[x, np.ones(len(x))] @ weights).argmax(1)


def balanced(answers, truth):
    """ממוצע בין המינים, כדי שמין נפוץ לא יסתיר כישלון במין נדיר."""
    per_class = {int(c): (int((answers[truth == c] == c).sum()), int((truth == c).sum())) for c in np.unique(truth)}
    return float(np.mean([right / total for right, total in per_class.values()])), per_class


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("--per-class", type=int, default=150)
    commands.add_parser("check").add_argument("--limit", type=int, default=300)
    commands.add_parser("train")
    commands.add_parser("ready").add_argument("--limit", type=int, default=60)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(SOURCE, args.per_class)
    elif args.command == "check":
        from run_video import megadetector
        check(megadetector(), args.limit)
    elif args.command == "ready":
        ready(args.limit)
    else:
        train()
