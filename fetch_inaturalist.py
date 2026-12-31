"""מוריד מ-iNaturalist תמונות של חיות שחסרות לנו.

python fetch_inaturalist.py          # מכל העולם, רישיון חופשי בלבד (CC0, CC BY, CC BY-SA), עד 200 תצפיות לכל מין
python fetch_inaturalist.py israel   # רק מישראל, גם ברישיון לא מסחרי (CC BY-NC, CC BY-NC-SA), עד 300 תמונות לכל חיה
python fetch_inaturalist.py world    # כל התמונות של צבוע, זאב, תן, צבי וגמל בעולם, גם ברישיון לא מסחרי, בלי הגבלת כמות

הרצה שנייה מוסיפה לתמונות שכבר ירדו.

תמונה אחת מכל תצפית. הצלם, הרישיון והקישור של כל תמונה נשמרים ב-data/raw/inaturalist/manifest.csv.
"""
import csv
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path("data/raw/inaturalist")
LICENSES = {"cc0", "cc-by", "cc-by-sa"}
NON_COMMERCIAL = LICENSES | {"cc-by-nc", "cc-by-nc-sa"}  # אושר על ידי המשתמש 30.12.2026
ISRAEL, PER_ANIMAL, PER_OBSERVER = 6815, 300, 10
EUROPE_AND_ASIA = "97391,97395"
WORLD = {"hyena": {}, "camel": {}, "gazelle": {}, "wolf": {"place_id": EUROPE_AND_ASIA}, "jackal": {"place_id": EUROPE_AND_ASIA}}  # אושר 31.12.2026
PHOTOS = "https://inaturalist-open-data.s3.amazonaws.com/photos/"
SPECIES = {"Gazella gazella": "gazelle", "Gazella dorcas": "gazelle", "Capra nubiana": "ibex", "Camelus dromedarius": "camel",
           "Canis aureus": "jackal", "Canis lupus": "wolf", "Sus scrofa": "wild boar", "Hyaena hyaena": "hyena"}
COLUMNS = ["animal", "species", "path", "observation", "observer", "place", "license", "attribution"]


def read(url, tries=6):
    for n in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "python-script"})
            with urllib.request.urlopen(request, timeout=30) as answer:
                return answer.read()
        except (OSError, http.client.HTTPException) as error:
            if getattr(error, "code", 429) not in (429, 500, 502, 503) or n == tries - 1:
                raise
            time.sleep(20 * (n + 1))  # האתר ביקש להאט


def api(path, **query):
    time.sleep(3)  # לא להעמיס על האתר
    return json.loads(read(f"https://api.inaturalist.org/v1/{path}?{urllib.parse.urlencode(query)}"))["results"]


def free_photo(observation, licenses=LICENSES):
    """התמונה הראשונה בתצפית שהרישיון שלה מותר."""
    return next((p for p in observation["photos"] if p.get("license_code") in licenses and p["url"].startswith(PHOTOS)), None)


if __name__ == "__main__":
    israel, world = "israel" in sys.argv[1:], "world" in sys.argv[1:]
    licenses = NON_COMMERCIAL if israel or world else LICENSES
    manifest = ROOT / "manifest.csv"
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "SOURCE.txt").write_text("https://www.inaturalist.org\nLicence per photo, some non-commercial only: see manifest.csv\n")
    rows = list(csv.reader(open(manifest, encoding="utf-8")))[1:] if manifest.exists() else []
    have, taken, per_observer = {r[3] for r in rows}, Counter(), Counter()
    for species, animal in SPECIES.items():
        if world and animal not in WORLD:
            continue
        taxon = next(t for t in api("taxa", q=species, rank="species", per_page=30) if t["name"] == species)
        extra = {} if animal == "camel" else {"quality_grade": "research"}
        if israel:
            extra["place_id"] = ISRAEL
        if world:
            extra.update(WORLD[animal])
        for page in range(1, 51) if world else (1, 2, 3) if israel else (1,):
            found = api("observations", taxon_id=taxon["id"], photo_license=",".join(sorted(licenses)), photos="true",
                        per_page=200, page=page, order_by="votes", **extra)
            for observation in found:
                photo, link = free_photo(observation, licenses), f"https://www.inaturalist.org/observations/{observation['id']}"
                who = (animal, observation["user"]["id"])
                if not photo or link in have or israel and (taken[animal] >= PER_ANIMAL or per_observer[who] >= PER_OBSERVER):
                    continue
                path = ROOT / "images" / animal / f"{observation['id']}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(read(photo["url"].replace("/square.", "/large.")))
                rows.append([animal, species, path.as_posix(), link, observation["user"]["id"],
                             observation.get("place_guess") or "", photo["license_code"], photo["attribution"]])
                have.add(link)
                taken[animal] += 1
                per_observer[who] += 1
            with open(manifest, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([COLUMNS, *rows])
            if len(found) < 200 or israel and taken[animal] >= PER_ANIMAL:
                break
        print(species, "|", animal, "|", taken[animal], "תמונות חדשות", flush=True)
