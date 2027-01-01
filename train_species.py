"""מאמן מסווג על חיות שקיימות בישראל בלבד, ומשווה אותו ל-Deepfaune על אותן תמונות.

python train_species.py crops    # גוזר את החיות מ-ENA24, NACTI, NESTLER ו-iNaturalist (רק מה שכבר ירד)
python train_species.py embed    # הופך כל חיה למספרים בעזרת BioCLIP-2, ושומר את התשובה של Deepfaune
python train_species.py photos תיקייה   # מוסיף את התמונות שהגיעו מ-colab_safari.ipynb (התיקייה photos מתוך ה-zip)
python train_species.py train    # אימון ובדיקה: מצלמה או סרטון שהיו באימון לא מופיעים בבדיקה

צבי, יעל וגמל מגיעים מ-iNaturalist (fetch_inaturalist.py). המודל מחובר למערכת בשביל צבי, גמל, צבוע, תן וזאב (OURS ב-run_video.py).
"""
import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from run_video import new_species_name
from train_ena24 import guess

CROPS, FEATURES, OUT = Path("data/crops"), Path("data/crop_features"), Path("out/species_israel.npz")
ENA24 = {"Dog": "dog", "Red Fox": "fox", "Horse": "horse", "Domestic Cat": "cat", "American Crow": "bird", "Bird": "bird"}
DEEPFAUNE = {"equid": "horse", "golden jackal": "jackal"}  # שמות של Deepfaune ששונים משלנו
PER_SOURCE = 10 ** 6  # בלי הגבלה: כל התמונות של כל חיה


def save(frame, box, animal, source, group, number):
    x1, y1, x2, y2 = map(int, box)
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if min(crop.shape[:2], default=0) >= 30:
        folder = CROPS / animal
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / f"{source}__{re.sub(r'[^A-Za-z0-9-]+', '-', group)}__{number}.jpg"), crop)


def spread(items, group_of, limit):
    """עד limit פריטים, מכמה שיותר מצלמות שונות."""
    groups = defaultdict(list)
    for item in items:
        groups[group_of(item)].append(item)
    rng, chosen = random.Random(0), []
    for members in groups.values():
        rng.shuffle(members)
    while len(chosen) < limit and any(groups.values()):
        chosen += [members.pop() for members in groups.values() if members]
    return chosen[:limit]


def crops():
    from analyze_scan import track
    from run_video import megadetector, without_blur
    from train_ena24 import load

    by_animal = defaultdict(list)
    for row in load():
        if row["animal"] in ENA24:
            by_animal[row["animal"]].append(row)
    block = lambda row: f"block{int(re.sub(r'[^0-9]', '', Path(row['path']).stem) or 0) // 50}"
    for name, rows in by_animal.items():
        for n, row in enumerate(spread(rows, block, PER_SOURCE)):
            save(cv2.imread(row["path"]), row["box"], ENA24[name], "ena24", block(row), f"{name.replace(' ', '')}{n}")

    for scans, animal in (("results/scan/foxes", "fox"), ("results/scan/jackals", "jackal")):
        for path in sorted(Path(scans).glob("*.json")):
            scan = json.loads(path.read_text())
            if not Path(scan["video"]).exists():
                print("חסר סרטון:", scan["video"])
                continue
            if animal == "jackal" and re.search(r"\((1|9|1\d)\)", path.stem):
                continue  # סרטוני יום: רוב הזיהויים בהם הם פגר ועורבים, ולא תנים
            frames = track(scan)
            lengths = Counter(i for f in frames for i in f)
            wanted = [n for n, f in enumerate(frames) if any(lengths[i] >= 10 for i in f)][::12]
            capture, step, index = cv2.VideoCapture(scan["video"]), round(30 / scan["fps"]), 0
            while capture.grab():  # קריאה ברצף, כי קפיצה בסרטוני MOV לא מדויקת
                if index % step == 0 and index // step in wanted:
                    n = index // step
                    for i, box in frames[n].items():
                        if lengths[i] >= 10:
                            save(capture.retrieve()[1], box, animal, "nestler", path.stem, f"{n}-{i}")
                index += 1

    detect = megadetector(0.5)
    photos = Path("data/raw/inaturalist/manifest.csv")
    for row in csv.DictReader(open(photos, encoding="utf-8")) if photos.exists() else ():
        frame = cv2.imread(row["path"])
        biggest = max(without_blur(detect)(frame), key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), default=None)
        if biggest:
            save(frame, biggest[:4], row["animal"], "inaturalist", f"user{row['observer']}", Path(row["path"]).stem)

    farm()
    camera = lambda row: re.sub(r"[_-]?(img|IMG|JPG)?_?\d+$", "", Path(row["path"]).stem)
    by_animal = defaultdict(list)
    with open("data/raw/nacti/manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["animal"] != "empty":
                by_animal[row["animal"]].append(row)
    for animal, rows in by_animal.items():
        for n, row in enumerate(spread(rows, camera, PER_SOURCE)):
            frame = cv2.imread(row["path"])
            best = max(detect(frame), key=lambda d: d[4], default=None)
            if best:
                save(frame, best[:4], animal, "nacti", camera(row), n)
    print({d.name: len(list(d.glob("*.jpg"))) for d in sorted(CROPS.iterdir())})


def farm():
    """גמלים, פרות, עזים וכבשים מ-Mendeley (yolo.zip). אדם סימן את החיות, ולכן לא צריך MegaDetector."""
    archive, animals, seen = Path("data/raw/herbivores/yolo.zip"), {"1": "camel", "2": "cow", "3": "goat", "4": "sheep"}, set()
    if not archive.exists():
        return
    with zipfile.ZipFile(archive) as z:
        for n, label in enumerate(sorted(i for i in z.namelist() if "/labels/" in i and i.endswith(".txt"))):
            boxes = [b for b in map(str.split, z.read(label).decode().splitlines()) if len(b) == 5 and b[0] in animals]
            original = Path(label).name.split("_")[0]  # לרוב התמונות יש גם עותקים מסובבים
            if not boxes or original in seen:
                continue
            seen.add(original)
            best = max(boxes, key=lambda b: float(b[3]) * float(b[4]))
            frame = cv2.imdecode(np.frombuffer(z.read(label.replace("/labels/", "/images/")[:-3] + "jpg"), np.uint8), cv2.IMREAD_COLOR)
            x, y, w, h = (float(v) * size for v, size in zip(best[1:], (*frame.shape[1::-1], *frame.shape[1::-1])))
            save(frame, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), animals[best[0]], "herbivores", original, n)


def embed():
    import sparrow_engine as spe
    from run_video import SPECIES_MODEL, best_in_israel, ensure_model
    from train_ena24 import bioclip

    ensure_model(SPECIES_MODEL)
    FEATURES.mkdir(parents=True, exist_ok=True)
    target = lambda p: FEATURES / f"{p.parent.name}__{p.stem}.npz"
    waiting = [p for p in sorted(CROPS.rglob("*.jpg")) if not target(p).exists()]
    random.Random(0).shuffle(waiting)
    for start in range(0, len(waiting), 16):
        part = waiting[start:start + 16]
        vectors = bioclip([str(p) for p in part])
        for path, vector in zip(part, vectors):
            answers = spe.classify(str(path), model=SPECIES_MODEL)[0].classifications
            name, _ = best_in_israel([(a.label, a.confidence) for a in answers])
            np.savez(target(path), x=vector, deepfaune=DEEPFAUNE.get(name, name))
        print(f"{start + len(part)} מתוך {len(waiting)}", flush=True)


def photos(folder):
    """התמונות של Colab כבר הפכו למספרים. חמור נחשב סוס, כמו ב-Deepfaune."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    rows = [r for p in Path(folder).rglob("photos_*.json") for r in json.loads(p.read_text(encoding="utf-8"))]
    people, count = {f"{r['animal']}__{r['id']}": r["observer"] for r in rows}, Counter()
    for part in sorted(Path(folder).rglob("*.npz")):
        data = np.load(part)
        for name, vector, answer in zip(data["name"], data["x"], data["ready"]):
            (animal, number), answer = str(name).split("__"), str(answer)
            if answer in ("bird", "micromammal") and animal != "porcupine":
                continue  # לרוב אלה גללים, עקבות או חיה אחרת
            animal = "horse" if animal == "donkey" else animal
            np.savez(FEATURES / f"{animal}__inaturalist__user{people[str(name)]}__{number}.npz", x=vector.astype(np.float32),
                     deepfaune=DEEPFAUNE.get(answer, answer))
            count[animal] += 1
    print(dict(count))


def train():
    from sklearn.linear_model import LogisticRegression  # pip install scikit-learn, רק לאימון

    from run_video import OURS

    files = sorted(FEATURES.glob("*.npz"))
    data = []
    for file in files:
        with np.load(file) as one:  # נסגר מיד: יש יותר קבצים ממה שמותר לפתוח ביחד
            data.append({"x": one["x"], "deepfaune": one["deepfaune"]})
    x = np.stack([d["x"] for d in data])
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    names, sources, groups = zip(*[f.stem.split("__")[:3] for f in files])
    ready, truth = np.array([str(d["deepfaune"]) for d in data], dtype=object), np.array(names)
    classes = sorted(set(names))
    y = np.array([classes.index(n) for n in names])
    fold = np.array([int(hashlib.md5(f"{s}{g}".encode()).hexdigest(), 16) % 5 for s, g in zip(sources, groups)])

    def learn(chosen):
        mean, scale = x[chosen].mean(0), x[chosen].std() + 1e-9
        weight = np.zeros(chosen.sum())  # לכל חיה אותו משקל, ובתוך החיה לכל מאגר אותו משקל
        name, source = np.array(names)[chosen], np.array(sources)[chosen]
        for animal in set(name):
            for origin in set(source[name == animal]):
                same = (name == animal) & (source == origin)
                weight[same] = 1 / same.sum() / len(set(source[name == animal]))
        model = LogisticRegression(C=10, max_iter=400).fit((x[chosen] - mean) / scale / np.sqrt(x.shape[1]), y[chosen],
                                                           sample_weight=weight * len(weight) / len(set(name)))
        return {"mean": mean, "scale": scale, "classes": np.array(classes), "weights": np.r_[model.coef_.T, model.intercept_[None]]}

    ours, both = np.empty(len(y), dtype=object), ready.copy()
    rules = {DEEPFAUNE.get(n, n): allowed for n, allowed in OURS.items()}
    for f in range(5):
        model, mine = learn(fold != f), np.flatnonzero(fold == f)
        ours[mine] = [classes[a] for a in guess((x[mine] - model["mean"]) / model["scale"] / np.sqrt(x.shape[1]), model["weights"])]
        for i in mine:
            if ready[i] in rules:
                name = new_species_name(x[i], model, rules[ready[i]]) or ready[i]
                both[i] = DEEPFAUNE.get(name, name)
    print(f"{'חיה':10} כמות | Deepfaune עם סינון | האימון שלנו | ביחד (מה שמחובר)")
    for name in classes:
        mine = (truth == name) & (ready != "")  # תמונות שנוספו רק לאימון נשמרו בלי התשובה של Deepfaune
        if not mine.any():
            continue
        print(f"{name:10} {mine.sum():4} | " + " | ".join(f"{(a[mine] == name).mean():.0%}" for a in (ready, ours, both)),
              " טעויות ביחד:", {str(k): v for k, v in Counter(both[mine & (both != name)]).most_common(3)})
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, **learn(np.ones(len(y), bool)))


if __name__ == "__main__":
    {"crops": crops, "embed": embed, "train": train, "photos": photos}[sys.argv[1]](*sys.argv[2:])
