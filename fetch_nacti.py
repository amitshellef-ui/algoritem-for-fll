"""מוריד תמונות נבחרות מ-LILA NACTI (רישיון CDLA-Permissive-1.0) לבדיקת חיות שלא היו לנו: פרה וחזיר בר.

python fetch_nacti.py 150    # עד 150 תמונות לכל חיה, וגם תמונות ריקות לבדיקת זיהויי שווא

הסט המלא הוא 1.4TB, ולכן לוקחים תמונה אחת לכל היותר מכל 40 תמונות עוקבות.
"""
import csv
import io
import random
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_ena24 import fetch

SOURCE = "https://storage.googleapis.com/public-datasets-lila"
ROOT = Path("data/raw/nacti")
WANTED = {"domestic cow": "cow", "wild boar": "wild boar", "domestic dog": "dog", "red fox": "fox", "horse": "horse", "empty": "empty", "wolf": "wolf"}


def main(count):
    archive = fetch(f"{SOURCE}/nacti/nacti_metadata.csv.1.12.zip", ROOT / "nacti_metadata.csv.1.12.zip")
    (ROOT / "SOURCE.txt").write_text("https://lila.science/datasets/nacti\nCDLA-Permissive-1.0\n")
    blocks = defaultdict(lambda: defaultdict(list))  # (חיה, אזור) -> גוש -> תמונות
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as raw:
        for n, row in enumerate(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))):
            if row["common_name"] in WANTED:
                blocks[row["common_name"], row["location"]][n // 40].append(row["filename"])
    rng, chosen = random.Random(0), []
    for name, animal in WANTED.items():
        places = [groups for (n, _), groups in sorted(blocks.items()) if n == name]
        for groups in places:  # מספר שווה מכל אזור
            keys = rng.sample(sorted(groups), min(count // len(places), len(groups)))
            chosen += [(animal, rng.choice(groups[k])) for k in keys]

    def download(item):
        try:
            return item[0], fetch(f"{SOURCE}/nacti-unzipped/{urllib.parse.quote(item[1])}", ROOT / "images" / item[1]).as_posix()
        except Exception as error:
            print(item[1], error)

    with ThreadPoolExecutor(8) as pool:
        rows = [r for r in pool.map(download, chosen) if r]
    with open(ROOT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("animal", "path"), *rows])
    print(Counter(animal for animal, _ in rows))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
