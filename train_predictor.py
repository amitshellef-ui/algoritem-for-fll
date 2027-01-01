"""מאמן ובודק את מודל החיזוי (predictor.py) על מסלולים מתוך סריקות של סרטונים.

python train_predictor.py cv    a.json b.json ...   # בדיקה הוגנת: כל סרטון נבדק במודל שלא ראה אותו
python train_predictor.py train a.json b.json ...   # אימון ושמירה ל-predictor.json
python train_predictor.py test  c.json d.json ...   # בדיקת predictor.json על סרטונים שלא היו באימון

אין כביש בסרטונים, ולכן מציירים על כל מסלול 144 כבישים דמיוניים: 16 כיוונים, 9 מרחקים.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_scan import remember, track
from predictor import AHEAD, MAX_DISTANCE, SECONDS, WEIGHTS, features, should_alert

THRESHOLD = 0.18  # נבחר כך שיהיו בערך אותן התראות סתם כמו לפני memory.py (סף 0.13)


def pairs(files):
    """כל זוג של מסלול וכביש דמיוני שהחיה התחילה מחוץ לו."""
    result = []
    for path in files:
        scan = json.loads(Path(path).read_text())
        width, height = scan["size"]
        ratio, tracks, before, tracked = width / height, defaultdict(list), {}, track(scan)
        for n, (animals, past) in enumerate(zip(tracked, remember(scan, tracked))):
            for i, boxes in past.items():
                before[i] = np.array([((n - ago) / scan["fps"], x / height, y / height) for ago, (x, y) in boxes]).reshape(-1, 3)
            for i, b in animals.items():
                tracks[i].append((n / scan["fps"], (b[0] + b[2]) / 2 / height, b[3] / height, (b[3] - b[1]) / height))
        for i, points in tracks.items():
            points, old, roads = np.array(points), before[i], []
            if len(points) < 6:
                continue
            for angle in np.arange(16) * np.pi / 8:
                side = np.array([np.cos(angle), np.sin(angle)])
                corners = np.array([(0, 0), (ratio, 0), (0, 1), (ratio, 1)]) @ side
                for share in np.linspace(0.1, 0.9, 9):
                    line = corners.min() + share * (corners.max() - corners.min())
                    d = line - points[:, 1:3] @ side
                    if d[0] > 0 and d.min() <= MAX_DISTANCE:
                        roads.append((d, line - old[:, 1:] @ side))
            result += samples(Path(path).stem, points[:, 0], points[:, 3], old[:, 0], roads) if roads else []
    return result


def samples(video, times, sizes, old_times, roads):
    """מסלול אחד מול כל הכבישים. roads: [(המרחקים במסלול, המרחקים בעבר שמצא memory.py)]."""
    result = []
    for distances, _ in roads:
        # כניסה = לפחות 2 מתוך 3 תצפיות רצופות על הכביש, כדי שקפיצה של פריים אחד לא תיחשב
        on = distances <= 0
        entry = next((k for k in np.flatnonzero(on) if on[k:k + 3].sum() >= 2), None)
        result.append({"video": video, "times": times, "distances": distances, "entry": entry,
                       "enters": None if entry is None else times[entry], "x": [], "when": []})
    all_times, every = np.r_[old_times, times], np.array([np.r_[old, now] for now, old in roads])
    for k in range(len(times)):
        end = len(old_times) + k + 1
        mine = [i for i, p in enumerate(result) if (p["entry"] is None or k < p["entry"]) and 0 < every[i, end - 1] <= MAX_DISTANCE]
        start = np.searchsorted(all_times, times[k] - SECONDS + 1e-6)
        rows = features(all_times[start:end], every[mine, start:end], sizes[k]) if mine else None
        for i, row in zip(mine, [] if rows is None else rows):
            result[i]["x"].append(row)
            result[i]["when"].append(times[k])
    for p in result:
        p["x"], p["when"] = np.array(p["x"], np.float32).reshape(-1, 12), np.array(p["when"])
        p["y"] = np.zeros(len(p["when"]), bool) if p["enters"] is None else p["enters"] - p["when"] <= AHEAD
        p["known"] = p["y"] | (times[-1] - p["when"] >= AHEAD)  # אם החיה נעלמה קודם, אין תשובה ולא לומדים מזה
    return result


def source(video):
    """מאיזה מאגר הסרטון. לכל מאגר יש אותו משקל באימון, כדי שהמאגר הגדול לא יקבע לבד."""
    if video.startswith("sa_fari"):
        return "SA-FARI"
    return video.split("_")[0] if "estler" in video or video.startswith("SOCRATES") else "MammAlps" if re.match(r"S\d_C", video) else "CVB"


def fit(data, threshold=THRESHOLD, strength=1e-4, rounds=25):
    """רגרסיה לוגיסטית בשיטת ניוטון."""
    x = np.concatenate([p["x"][p["known"]] for p in data])
    y = np.concatenate([p["y"][p["known"]] for p in data]).astype(float)
    names = np.concatenate([np.full(p["known"].sum(), source(p["video"]), dtype="U12") for p in data])
    share = np.zeros(len(x))
    for name in set(names):
        share[names == name] = 1 / (names == name).sum()
    share /= share.sum()
    mean = share @ x
    scale = np.sqrt(share @ (x - mean) ** 2) + 1e-9
    a, w = np.c_[(x - mean) / scale, np.ones(len(x))], np.zeros(x.shape[1] + 1)
    keep = strength * np.eye(len(w))
    keep[-1, -1] = 0
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(a @ w, -30, 30)))
        w -= np.linalg.solve((a * (share * p * (1 - p))[:, None]).T @ a + keep, a.T @ (share * (p - y)) + keep @ w)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": w[:-1].tolist(), "bias": float(w[-1]), "threshold": threshold}


def model_alert(p, model):
    if not len(p["x"]):
        return None
    hits = np.flatnonzero(should_alert(p["x"], model))
    return p["when"][hits[0]] if len(hits) else None


def rule_alert(p):
    """הכלל הקודם: ממוצע המרחק ירד ב-1/48 מגובה התמונה בתוך השנייה האחרונה."""
    times, distances = p["times"], p["distances"]
    for k in range(5, len(times)):
        if p["enters"] is not None and times[k] >= p["enters"]:
            return None
        last = distances[:k + 1][times[:k + 1] > times[k] - 1 + 1e-6]
        half = len(last) // 2
        if 0 < distances[k] <= MAX_DISTANCE and len(last) >= 6 and last[:half].mean() - last[-half:].mean() >= 1 / 48:
            return times[k]
    return None


def report(name, data, alerts):
    leads = [p["enters"] - a if a is not None else 0 for p, a in zip(data, alerts) if p["enters"] is not None]
    false = [a is not None for p, a in zip(data, alerts) if p["enters"] is None]
    print(f"{name}: התריע לפני {np.mean(np.array(leads) > 0):.0%} מתוך {len(leads)} כניסות, "
          f"לפחות חצי שנייה לפני: {np.mean(np.array(leads) >= 0.5):.0%}, חציון {np.median(leads):.1f} שניות. "
          f"התריע בלי כניסה: {np.mean(false):.0%} מתוך {len(false)}")


if __name__ == "__main__":
    command, data = sys.argv[1], pairs(sys.argv[2:])
    videos = sorted({p["video"] for p in data})
    print(f"{len(videos)} סרטונים, {len(data)} זוגות של מסלול וכביש")
    if command == "train":
        WEIGHTS.write_text(json.dumps({**fit(data), "trained_on": videos}, indent=1))
    else:
        report("הכלל הקודם", data, [rule_alert(p) for p in data])
        if command == "cv":
            folds = [fit([p for p in data if videos.index(p["video"]) % 5 != f]) for f in range(5)]
            report("מודל", data, [model_alert(p, folds[videos.index(p["video"]) % 5]) for p in data])
        else:
            seen = set(json.loads(WEIGHTS.read_text())["trained_on"]) & set(videos)
            if seen:
                print("אזהרה: הסרטונים האלה היו באימון:", sorted(seen))
            report("מודל", data, [model_alert(p, json.loads(WEIGHTS.read_text())) for p in data])
