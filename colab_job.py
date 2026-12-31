"""העבודות הכבדות, ל-Colab עם GPU (colab_train.ipynb). אפשר להריץ שוב: ממשיכים מהמקום שנעצר.

python colab_job.py check     # בדיקה שהמודלים באמת רצים על ה-GPU
python colab_job.py photos    # רשימה והורדה של תמונות מ-iNaturalist
python colab_job.py scan      # הורדה וסריקה של 248 סרטוני SA-FARI (רק ללימוד תנועה)
python colab_job.py features  # גזירת החיה מכל תמונה והפיכתה ל-768 מספרים
python colab_job.py facing    # אימון רשת שמזהה לאן החיה פונה
"""
import json
import sys
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PHOTOS, OUT = Path("data/colab_photos"), Path("out/colab")
VIDEOS, SCANS = Path("data/raw/sa_fari"), Path("out/scan/sa_fari")
BUCKET = "https://storage.googleapis.com/cxl-public-camera-trap/"
SIZE = (192, 128)


def check():
    """מריץ את שני המודלים על תמונת רעש, ומוודא שזה מהיר כמו GPU."""
    import time

    import sparrow_engine as spe
    from run_video import megadetector
    from train_ena24 import bioclip

    spe.init("cuda")
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    file = Path("data/check.jpg")
    file.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(file), noise)
    detect = megadetector(0.1)
    for name, work in (("מציאת חיות", lambda: detect(noise)), ("תמונה למספרים", lambda: bioclip([str(file)]))):
        work()  # הפעם הראשונה איטית
        start = time.time()
        for _ in range(10):
            work()
        seconds = (time.time() - start) / 10
        print(f"{name}: {seconds:.3f} שניות לתמונה, {spe.active_device()}", flush=True)
        assert seconds < 0.3, "איטי מדי: כנראה לא רץ על ה-GPU"


def photos():
    from fetch_inaturalist import NON_COMMERCIAL, SPECIES, WORLD, api, free_photo, read

    def get(row):
        path = PHOTOS / f"{row['animal']}__{row['id']}.jpg"
        if not path.exists():
            try:
                path.write_bytes(read(row["url"], tries=3))
            except Exception as error:
                print("לא ירדה:", row["id"], error)

    PHOTOS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for species, animal in SPECIES.items():
            if animal not in WORLD:
                continue
            index = OUT / f"photos_{species.replace(' ', '_')}.json"
            if index.exists():
                rows = json.loads(index.read_text(encoding="utf-8"))
            else:
                taxon = next(t for t in api("taxa", q=species, rank="species", per_page=30) if t["name"] == species)
                extra = {**({} if animal == "camel" else {"quality_grade": "research"}), **WORLD[animal]}
                rows = []
                for page in range(1, 51):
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
            list(pool.map(get, rows))
            print(species, len(rows), "תמונות", flush=True)
    (OUT / "photos.done").touch()


def scan():
    from fetch_inaturalist import read
    from run_video import megadetector
    from scan_videos import scan as scan_one

    VIDEOS.mkdir(parents=True, exist_ok=True)
    SCANS.mkdir(parents=True, exist_ok=True)

    def get(name):
        path = VIDEOS / f"{name.split('/')[-1]}.mp4"
        if not path.exists():
            data = read(BUCKET + urllib.parse.quote(name), tries=4)
            path.write_bytes(data)
        return path

    detect, names = megadetector(0.1), Path("results/sa_fari_videos.txt").read_text().split()
    with ThreadPoolExecutor(4) as pool:
        for n, path in enumerate(pool.map(get, names), 1):
            result = SCANS / f"{path.stem}.json"
            if not result.exists():
                result.write_text(json.dumps(scan_one(path, detect)))
            if n % 20 == 0 or n == len(names):
                print(n, "מתוך", len(names), "סרטונים", flush=True)


def features():
    from run_video import megadetector, without_blur
    from train_ena24 import bioclip

    detect, crops, parts = without_blur(megadetector(0.5)), Path("data/colab_crops"), OUT / "parts"
    crops.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    files = sorted(PHOTOS.glob("*.jpg"))
    for start in range(0, len(files), 256):
        part = parts / f"{files[start].stem}.npz"
        if part.exists():
            continue
        found = []
        for path in files[start:start + 256]:
            frame = cv2.imread(str(path))
            best = None if frame is None else max(detect(frame), key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), default=None)
            if best:
                x1, y1, x2, y2 = map(int, best[:4])
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if min(crop.shape[:2], default=0) >= 30:
                    cv2.imwrite(str(crops / path.name), crop)
                    found.append(crops / path.name)
        x = [bioclip([str(p) for p in found[i:i + 16]]) for i in range(0, len(found), 16)]
        np.savez(part, name=np.array([p.stem for p in found]), x=np.concatenate(x).astype(np.float16) if x else np.zeros((0, 768), np.float16))
        print(min(start + 256, len(files)), "מתוך", len(files), "תמונות", flush=True)
    data = [np.load(p) for p in sorted(parts.glob("*.npz"))]
    np.savez(OUT / "photo_features.npz", name=np.concatenate([d["name"] for d in data]), x=np.concatenate([d["x"] for d in data]))


def walking(path):
    """תמונות של חיות שהולכות, והכיוון שאליו הן הולכות: ההנחה היא שחיה הולכת עם הפנים קדימה."""
    from analyze_scan import track

    data = json.loads(path.read_text())
    fps, (width, height), tracks, wanted = data["fps"], data["size"], defaultdict(dict), defaultdict(list)
    for n, animals in enumerate(track(data)):
        for i, box in animals.items():
            tracks[i][n] = np.array(box, float)
    half = max(2, round(fps / 2))
    for boxes in tracks.values():
        for n in sorted(boxes)[::2] if len(boxes) >= 8 else ():
            x1, y1, x2, y2 = boxes[n]
            near = [k for k in range(n - half, n + half + 1) if k in boxes]
            if y2 - y1 < 40 or x1 < 4 or x2 > width - 4 or len(near) < half + 1:
                continue
            feet = np.array([((boxes[k][0] + boxes[k][2]) / 2, boxes[k][3]) for k in near])
            speed = np.polyfit(np.array(near) / fps, feet, 1)[0] / (y2 - y1)
            if np.hypot(*speed) >= 0.35:  # לפחות שליש מגובה החיה בשנייה
                wanted[n].append(((x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, (x2 - x1) / 1.5) * 1.15, speed / np.hypot(*speed)))
    images, ways, capture, index = [], [], cv2.VideoCapture(data["video"]), 0
    step = max(1, round((capture.get(cv2.CAP_PROP_FPS) or 30) / fps))
    while wanted and capture.grab():
        if index % step == 0 and index // step in wanted:
            gray = cv2.cvtColor(capture.retrieve()[1], cv2.COLOR_BGR2GRAY)
            for cx, cy, h, way in wanted[index // step]:
                s = SIZE[1] / h
                images.append(cv2.warpAffine(gray, np.array([[s, 0, SIZE[0] / 2 - s * cx], [0, s, SIZE[1] / 2 - s * cy]]), SIZE))
                ways.append(way)
        index += 1
    return images, ways


def shrink(path):
    """שומר את המשקולות בחצי מהגודל, כדי שיהיה אפשר לשלוח את הקובץ."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model, casts = onnx.load(path), []
    for tensor in model.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and np.prod(tensor.dims) > 1000:
            name, small = tensor.name, numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), tensor.name + "_half")
            tensor.CopyFrom(small)
            casts.append(helper.make_node("Cast", [small.name], [name], to=TensorProto.FLOAT))
    for n, node in enumerate(casts):
        model.graph.node.insert(n, node)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def facing(rounds=12):
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    images, ways, video = [], [], []
    for n, path in enumerate(sorted(SCANS.glob("*.json"))):
        a, b = walking(path)
        images, ways, video = images + a, ways + b, video + [n] * len(a)
    x, y, video = torch.tensor(np.array(images)), torch.tensor(np.array(ways), dtype=torch.float32), np.array(video)
    print(len(x), "תמונות של חיות הולכות, מתוך", len(set(video)), "סרטונים", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = torch.tensor(1 / np.sqrt(np.bincount(video)[video]), dtype=torch.float64)

    class Net(nn.Module):
        """תמונה אפורה (0 עד 255) -> כיוון: ימינה, למטה. האורך אומר כמה הרשת בטוחה."""
        def __init__(self):
            super().__init__()
            self.body = resnet18(weights=ResNet18_Weights.DEFAULT)
            self.body.fc = nn.Linear(512, 2)

        def forward(self, image):
            low, mean = image.amin((2, 3), keepdim=True), image.mean((2, 3), keepdim=True)
            image = (image - mean) / (0.25 * (image.amax((2, 3), keepdim=True) - low) + 4)
            return self.body(image.expand(-1, 3, -1, -1))

    def learn(chosen):
        torch.manual_seed(0)
        net, chosen = Net().to(device), torch.tensor(np.flatnonzero(chosen))
        steps = max(1, rounds * min(len(chosen), 6000) // 64)
        optimizer = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
        plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-4, total_steps=steps)
        net.train()
        for _ in range(steps):
            pick = chosen[torch.multinomial(weight[chosen], 64, replacement=True)]
            image, way = x[pick].to(device).float()[:, None], y[pick].to(device).clone()
            flip = torch.rand(64, device=device) < 0.5
            image[flip], way[flip, 0] = image[flip].flip(3), -way[flip, 0]
            image = image * (0.4 + 0.8 * torch.rand(64, 1, 1, 1, device=device)) + 6 * torch.randn_like(image)
            image = torch.roll(image, tuple(np.random.randint(-10, 11, 2)), (2, 3))
            loss = ((net(image) - way) ** 2).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            plan.step()
        return net.eval()

    @torch.no_grad()
    def run(net, pick):
        return torch.cat([net(x[p].to(device).float()[:, None]).cpu() for p in torch.tensor(pick).split(128)]).numpy()

    guess = np.zeros((len(x), 2))
    for part in range(4):  # כל סרטון נבדק ברשת שלא ראתה אותו
        mine = video % 4 == part
        if mine.any() and not mine.all():
            net = learn(~mine)
            guess[mine] = run(net, np.flatnonzero(mine))
            print("בדיקה", part + 1, "מתוך 4", flush=True)
    way = y.numpy()
    side = np.abs(way[:, 0]) > 0.85
    right = (guess[side, 0] > 0) == (way[side, 0] > 0)
    each = [right[video[side] == v].mean() for v in set(video[side])]
    print(f"ימינה או שמאלה: צדק ב-{right.mean():.0%} מ-{len(right)} תמונות, ממוצע לסרטון {np.mean(each):.0%} ({len(each)} סרטונים)")
    net = learn(np.ones(len(x), bool)).cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.zeros(1, 1, SIZE[1], SIZE[0]), str(OUT / "facing.onnx"), input_names=["image"], output_names=["way"],
                      dynamic_axes={"image": {0: "n"}, "way": {0: "n"}}, dynamo=False)
    shrink(OUT / "facing.onnx")
    np.savez(OUT / "facing_test.npz", guess=guess, way=way, video=video)


if __name__ == "__main__":
    {"check": check, "photos": photos, "scan": scan, "features": features, "facing": facing}[sys.argv[1]]()
