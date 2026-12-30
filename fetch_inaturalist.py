"""מוריד מ-iNaturalist תמונות ברישיון חופשי בלבד (CC0, CC BY, CC BY-SA) של חיות שחסרות לנו.

python fetch_inaturalist.py          # עד 200 תצפיות לכל מין
python fetch_inaturalist.py 50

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
from pathlib import Path

ROOT = Path("data/raw/inaturalist")
LICENSES = {"cc0", "cc-by", "cc-by-sa"}
PHOTOS = "https://inaturalist-open-data.s3.amazonaws.com/photos/"
SPECIES = {"Gazella gazella": "gazelle", "Gazella dorcas": "gazelle", "Capra nubiana": "ibex", "Camelus dromedarius": "camel",
           "Canis aureus": "jackal", "Canis lupus": "wolf", "Sus scrofa": "wild boar"}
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


def free_photo(observation):
    """התמונה הראשונה בתצפית שהרישיון שלה חופשי."""
    return next((p for p in observation["photos"] if p.get("license_code") in LICENSES and p["url"].startswith(PHOTOS)), None)


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "SOURCE.txt").write_text("https://www.inaturalist.org\nCC0 / CC BY / CC BY-SA, per photo: see manifest.csv\n")
    rows = []
    for species, animal in SPECIES.items():
        taxon = next(t for t in api("taxa", q=species, rank="species", per_page=30) if t["name"] == species)
        found = api("observations", taxon_id=taxon["id"], photo_license=",".join(sorted(LICENSES)), photos="true",
                    per_page=min(200, limit), order_by="votes", **({} if animal == "camel" else {"quality_grade": "research"}))
        for observation in found:
            photo = free_photo(observation)
            if not photo:
                continue
            path = ROOT / "images" / animal / f"{observation['id']}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(read(photo["url"].replace("/square.", "/large.")))
            rows.append([animal, species, path.as_posix(), f"https://www.inaturalist.org/observations/{observation['id']}",
                         observation["user"]["id"], observation.get("place_guess") or "", photo["license_code"], photo["attribution"]])
        with open(ROOT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([COLUMNS, *rows])
        print(species, "|", animal, "|", len(found), "תצפיות |", sum(r[1] == species for r in rows), "תמונות", flush=True)
