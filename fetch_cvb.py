"""מוריד את קובצי הסימון של CVB (פרות במרעה, בלי התמונות) וממיר אותם לפורמט של scan_videos.py.

python fetch_cvb.py     # -> data/raw/cvb, ואז out/scan/cvb

רישיון: CC BY-NC-SA 4.0, לשימוש לא מסחרי בלבד. https://doi.org/10.25919/3g3t-p068
Sharma et al. 2023, CVB: A Video Dataset of Cattle Visual Behaviors, CSIRO.
רשימת הקבצים של המאגר שוקלת 785MB, ולכן היא נקראת בחלקים ולא נשמרת. הקבצים נפתחים כ-JSON בלבד.
"""
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT, OUT = Path("data/raw/cvb"), Path("out/scan/cvb")
SITE = "https://data.csiro.au/dap/ws/v2/collections/58916/data"
STEP = 3  # 30 פריימים בשנייה -> 10, כמו במערכת


def ask(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-script", "Accept": "application/json"}), timeout=120)


def listing():
    found, rest = {}, b""
    with ask(SITE) as answer:
        while part := answer.read(1 << 22):
            rest += part
            for m in re.finditer(rb'"id":(\d+),"filename":"annotations/([^"/]+)[^"]*\.json"', rest):
                found[m[2].decode()] = m[1].decode()
            rest = rest[-2000:]
    return found


def download(item, tries=5):
    name, number = item
    target = ROOT / f"{name.removesuffix('.json')}.json"
    for n in range(0 if target.exists() else tries):
        try:
            with ask(f"{SITE}/{number}") as answer:
                content = answer.read()
            json.loads(content)
            target.write_bytes(content)
            return
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(10 * (n + 1))


def convert(annotation, video):
    """המלבנים תוקנו בידי אדם, ולכן הביטחון שלהם 0.9."""
    size, boxes = annotation["images"][0], {}
    for a in annotation["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append([int(x), int(y), int(x + w), int(y + h), 0.9])
    numbers = sorted(i["id"] for i in annotation["images"])
    return {"video": video, "size": [size["width"], size["height"]], "fps": 30 / STEP, "species": ["cow"],
            "frames": [boxes.get(n, []) for n in numbers[::STEP]]}


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "SOURCE.txt").write_text(__doc__, encoding="utf-8")
    if len(list(ROOT.glob("*.json"))) < 502:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(download, listing().items()))
    for path in sorted(ROOT.glob("*.json")):
        annotation = json.loads(path.read_text())
        if annotation.get("images") and annotation.get("annotations"):
            (OUT / path.name).write_text(json.dumps(convert(annotation, path.stem)))
    print(len(list(OUT.glob("*.json"))), "סרטונים")
