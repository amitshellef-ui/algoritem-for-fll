"""מאמן מסווג על חיות שקיימות בישראל בלבד, ומשווה אותו ל-Deepfaune על אותן תמונות.

python train_species.py crops    # גוזר את החיות מ-ENA24, NACTI, NESTLER ו-iNaturalist (רק מה שכבר ירד)
python train_species.py embed    # הופך כל חיה למספרים בעזרת BioCLIP-2, ושומר את התשובה של Deepfaune
python train_species.py train    # אימון ובדיקה: מצלמה או סרטון שהיו באימון לא מופיעים בבדיקה

צבי, יעל וגמל מגיעים מ-iNaturalist (fetch_inaturalist.py). המודל מחובר למערכת רק בשביל צבי וגמל.
"""
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from run_video import new_species_name
from train_ena24 import fit, guess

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


def train():
    from run_video import HOOFED

    files = sorted(FEATURES.glob("*.npz"))
    data = [np.load(f) for f in files]
    x = np.stack([d["x"] for d in data])
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    names, sources, groups = zip(*[f.stem.split("__")[:3] for f in files])
    ready, truth = np.array([str(d["deepfaune"]) for d in data], dtype=object), np.array(names)
    classes = sorted(set(names))
    y = np.array([classes.index(n) for n in names])
    fold = np.array([int(hashlib.md5(f"{s}{g}".encode()).hexdigest(), 16) % 5 for s, g in zip(sources, groups)])

    def learn(chosen):
        mean, scale = x[chosen].mean(0), x[chosen].std() + 1e-9
        return {"mean": mean, "scale": scale, "classes": np.array(classes),
                "weights": fit((x[chosen] - mean) / scale / np.sqrt(x.shape[1]), y[chosen], len(classes))}

    ours, both = np.empty(len(y), dtype=object), ready.copy()
    hoofed = {DEEPFAUNE.get(n, n) for n in HOOFED}
    for f in range(5):
        model, mine = learn(fold != f), np.flatnonzero(fold == f)
        ours[mine] = [classes[a] for a in guess((x[mine] - model["mean"]) / model["scale"] / np.sqrt(x.shape[1]), model["weights"])]
        for i in mine:
            if ready[i] in hoofed:
                both[i] = new_species_name(x[i], model) or ready[i]
    print(f"{'חיה':10} כמות | Deepfaune עם סינון | האימון שלנו | ביחד (שלנו רק לצבי וגמל)")
    for name in classes:
        mine = truth == name
        print(f"{name:10} {mine.sum():4} | " + " | ".join(f"{(a[mine] == name).mean():.0%}" for a in (ready, ours, both)),
              " טעויות ביחד:", {str(k): v for k, v in Counter(both[mine & (both != name)]).most_common(3)})
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, **learn(np.ones(len(y), bool)))


if __name__ == "__main__":
    {"crops": crops, "embed": embed, "train": train}[sys.argv[1]]()
