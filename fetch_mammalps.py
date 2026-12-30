"""מוריד את המסלולים המסומנים של MammAlps (בלי הסרטונים) וממיר אותם לפורמט של scan_videos.py.

python fetch_mammalps.py     # -> data/raw/mammalps, ואז out/scan/mammalps/{train,test}

רישיון: CC BY-NC 4.0, לשימוש לא מסחרי בלבד. https://huggingface.co/datasets/amathislab/Prompting-MammAlps
הקבצים נפתחים כ-JSON בלבד, ושום דבר מתוכם לא מורץ.
"""
import csv
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT, OUT = Path("data/raw/mammalps"), Path("out/scan/mammalps")
SITE = "https://huggingface.co/datasets/amathislab/Prompting-MammAlps/resolve/main/"
WIDTH, HEIGHT, STEP = 1920, 1080, 3  # 30 פריימים בשנייה -> 10, כמו במערכת


def download(name, tries=8):
    target = ROOT / name
    if target.exists() or ".." in name:
        return
    for n in range(tries):
        try:
            request = urllib.request.Request(SITE + name, headers={"User-Agent": "python-script"})
            with urllib.request.urlopen(request, timeout=40) as answer:
                content = answer.read()
            if name.endswith(".json"):
                json.loads(content)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return
        except (OSError, http.client.HTTPException):
            if n == tries - 1:
                raise
            time.sleep(10 * (n + 1))


def convert(annotation, video):
    """המלבנים סומנו בידי אדם, ולכן הביטחון שלהם 0.9."""
    frames, species = [], set()
    for frame in annotation["frames"]:
        if frame["frame_id"] % STEP == 0:
            while len(frames) < frame["frame_id"] // STEP:
                frames.append([])
            frames.append([[*map(int, d["bbox"]), 0.9] for d in frame["detections"]])
            species |= {d["attributes"].get("Species") for d in frame["detections"]}
    return {"video": video, "size": [WIDTH, HEIGHT], "fps": 30 / STEP, "species": sorted(filter(None, species)), "frames": frames}


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "SOURCE.txt").write_text("https://huggingface.co/datasets/amathislab/Prompting-MammAlps\nCC BY-NC 4.0 (non-commercial only)\n")
    for part in ("train", "test"):
        download(f"metadata/{part}.csv")
        rows = list(csv.DictReader(open(ROOT / f"metadata/{part}.csv", encoding="utf-8")))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(download, [f"annotations/{r['annotation_file_path']}" for r in rows]))
        (OUT / part).mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = ROOT / "annotations" / row["annotation_file_path"]
            (OUT / part / path.name).write_text(json.dumps(convert(json.loads(path.read_text()), row["video_file_path"])))
        print(part, len(rows), "סרטונים", flush=True)
