"""אימון של הגלאי עצמו (MegaDetector), ל-Colab עם GPU: colab_detector.ipynb. הכול נשמר ב-FLL_STORE, ואפשר להריץ שוב ולהמשיך.

python train_detector.py test        # בדיקה קצרה
python train_detector.py photos      # תמונות של חיות מישראל, ותמונות של כבישים בלי חיות
python train_detector.py train       # האימון
python train_detector.py check       # החדש מול הישן, על תמונות שלא היו באימון
python train_detector.py pack        # הכול לקובץ אחד, detector_for_claude.zip
python train_detector.py onnx detector_3000.pt 0.5 out/new.onnx   # לקובץ שהמערכת מריצה: scan_videos.py ... --detector out/new.onnx

הרעיון: בתמונה ברורה הגלאי כבר בטוח איפה החיה. מקטינים ומחשיכים את התמונה, ומלמדים אותו למצוא את אותה חיה גם כך.
תמונות בלי חיה מלמדות אותו מה לא לסמן. אף סרטון מהמבחנים שלנו (NESTLER, SOCRATES) לא נמצא באימון.
"""
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from colab_more import MORE, save
from wide import model_path, reshape

STORE = Path(os.environ.get("FLL_STORE", "out/detector"))
WIDTH, HEIGHT, BATCH, STEPS, RATE = 896, 512, 16, 3000, 1e-4
SURE, UNSURE = 0.7, 0.35  # מעל 0.7 זו חיה. בין 0.35 ל-0.7 לא לומדים כלום. מתחת ל-0.35 זה רקע
PART, SAVE_EVERY, KEEP = 128, 500, (1000, 3000)
EMPTY = 0.35  # כמה מהחלקים בתמונה הם בלי חיה
OLD_WORLD = {"place_id": "97391,97395", "quality_grade": "research"}  # אירופה ואסיה
ANIMALS = [  # מין, השם אצלנו, כמה תצפיות לכל היותר, תנאים. רק חיות שקיימות בישראל, וכולן אושרו (HANDOFF.md)
    ("Canis aureus", "jackal", 4400, OLD_WORLD), ("Canis lupus", "wolf", 4200, OLD_WORLD), ("Camelus dromedarius", "camel", 3600, {}),
    ("Gazella gazella", "gazelle", 1200, {}), ("Gazella dorcas", "gazelle", 1000, {}), ("Hyaena hyaena", "hyena", 800, {}),
    ("Capra nubiana", "ibex", 800, {}), *MORE]
PLANTS_APPROVED = False  # צילומי צמחים בלי חיות, מ-iNaturalist. עוד לא אושר. בלעדיהם הרקעים באים מסביב לחיות ומסרטוני כביש
PLANTS = [(name, "plant", 600, {}) for name in ("Quercus coccifera", "Ceratonia siliqua", "Pinus halepensis", "Olea europaea",
                                                "Hyparrhenia hirta", "Arundo donax", "Sarcopoterium spinosum", "Opuntia ficus-indica")]
ROADS = ("https://data.mendeley.com/public-files/datasets/zdgmdg7p25/files/27f999f6-8c95-4aa8-8955-1071808ff681/file_downloaded",  # HVSD, CC BY 4.0
         "e32476f77547bf3498835e74b78317794ab1ba78f78023b647f2d02f9a89e9c0")
NIGHT, FAINT = 0.55, 4  # כמה מהתמונות הן לילה, וכמה הבדלי אור צריך בתוך המלבן כדי שהחיה תיראה


# ---------- המודל ----------

def network():
    """קובץ הגלאי כרשת שאפשר לאמן. מחזירה לכל נקודה בתמונה (ציונים, מלבן בפיקסלים)."""
    import onnx
    from onnx import numpy_helper
    from onnx2torch import convert

    model = reshape(onnx.load(model_path("MDV6-mit-yolov9-c")), WIDTH, HEIGHT, 0.05)
    model = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(["images"], ["logits", "boxes"])
    same = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "Identity"}
    nodes = [n for n in model.graph.node if n.op_type != "Identity"]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = same.get(name, name)
        if node.op_type == "Constant" and node.attribute[0].HasField("t"):
            value = numpy_helper.to_array(node.attribute[0].t)
            if value.ndim == 1 and value.dtype == np.int64 and value.size >= 3 and value[0] == 1 and (value[1:] > 0).all() and value.max() > 3:
                value = value.copy()
                value[0] = -1  # כמה תמונות שרוצים ביחד, ולא רק אחת
                node.attribute[0].t.CopyFrom(numpy_helper.from_array(value, node.attribute[0].t.name))
    return convert(model)


def overlap(a, b):
    import torch

    both = (torch.min(a[..., 2:], b[..., 2:]) - torch.max(a[..., :2], b[..., :2])).clamp(0).prod(-1)
    size_a, size_b = (a[..., 2:] - a[..., :2]).clamp(1e-3), b[..., 2:] - b[..., :2]
    iou = both / (size_a.prod(-1) + size_b.prod(-1) - both + 1e-7)
    around = ((torch.max(a[..., 2:], b[..., 2:]) - torch.min(a[..., :2], b[..., :2])) ** 2).sum(-1) + 1e-7
    apart = ((a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) ** 2).sum(-1) / 4
    shape = (torch.atan(size_b[..., 0] / size_b[..., 1]) - torch.atan(size_a[..., 0] / size_a[..., 1])) ** 2 * 4 / np.pi ** 2
    return iou, iou - apart / around - (shape / (1 - iou + shape + 1e-7)).detach() * shape  # CIoU


def loss(scores, boxes, animals, unsure, centers):
    """כמו ב-YOLOv9: כל חיה מקבלת את 10 הנקודות שמתאימות לה הכי טוב, וכל השאר הן רקע."""
    import torch

    target, counts, box_loss = torch.zeros_like(scores), torch.ones_like(scores), 0
    chance = scores.sigmoid().detach()
    for i, (animal, skip) in enumerate(zip(animals, unsure)):
        if len(skip):
            counts[i][((centers[:, None] > skip[None, :, :2]) & (centers[:, None] < skip[None, :, 2:])).all(-1).any(1)] = 0
        if not len(animal):
            continue
        inside = ((centers[None] > animal[:, None, :2]) & (centers[None] < animal[:, None, 2:])).all(-1)
        iou = overlap(boxes[i].detach()[None], animal[:, None])[0]
        fit = chance[i][None].clamp(1e-4) ** 0.5 * iou.clamp(0) ** 6 * inside + inside * 1e-9
        top = fit.topk(10, 1)
        best, owner = torch.zeros_like(fit).scatter_(1, top.indices, top.values).max(0)
        chosen = (best > 0).nonzero()[:, 0]
        if not len(chosen):
            continue
        owner, best = owner[chosen], best[chosen]
        most = lambda values: torch.zeros(len(animal), device=values.device, dtype=values.dtype).scatter_reduce(0, owner, values, "amax")[owner]
        quality = best / most(best).clamp(1e-12) * most(iou[owner, chosen]).clamp(0.3)
        target[i][chosen], counts[i][chosen] = quality, 1
        box_loss = box_loss + ((1 - overlap(boxes[i][chosen], animal[owner])[1]) * quality).sum()
    total = target.sum().clamp(1)
    score_loss = (torch.nn.functional.binary_cross_entropy_with_logits(scores, target, reduction="none") * counts).sum()
    return 0.5 * score_loss / total, 1.5 * box_loss / total


def find(net, images, device, weakest=0.05):
    """תמונות (BGR, בכל גודל) -> לכל אחת טבלה של x1, y1, x2, y2, ביטחון."""
    import torch
    from torchvision.ops import nms

    places, batch = [], np.full((len(images), HEIGHT, WIDTH, 3), 114, np.uint8)
    for target, image in zip(batch, images):
        h, w = image.shape[:2]
        scale = min(WIDTH / w, HEIGHT / h)
        nw, nh = round(w * scale), round(h * scale)
        left, top = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
        target[top:top + nh, left:left + nw] = resized(image, nw, nh)
        places.append((scale, left, top))
    with torch.no_grad():
        logits, boxes = net(torch.tensor(batch[..., ::-1].transpose(0, 3, 1, 2).copy(), device=device).float() / 255)
    result = []
    for score, box, (scale, left, top) in zip(logits.sigmoid().cpu(), boxes.cpu(), places):
        keep = (score.argmax(1) == 0) & (score[:, 0] >= weakest)
        score, box = score[keep, 0], box[keep]
        best = nms(box, score, 0.45)
        corners = (box[best].numpy() - [left, top, left, top]) / scale
        result.append(np.c_[corners, score[best].numpy()])
    return result


# ---------- התמונות ----------

def photos():
    """כל 128 תמונות נשמרות יחד ב-Drive, עם המלבנים שהגלאי של היום מצא בהן."""
    import colab_more
    import torch
    from fetch_inaturalist import read

    def download(row):
        try:
            return row, read(row["url"].replace("/large.", "/medium."), tries=3)
        except Exception as error:
            print("לא ירדה:", row["id"], str(error)[:80], flush=True)
            return row, None

    parts = STORE / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    colab_more.PHOTO_OUT = STORE
    roads()
    todo = []
    for entry in ANIMALS + (PLANTS if PLANTS_APPROVED else []):
        rows = list({row["id"]: row for row in colab_more.listed(*entry)}.values())
        print(entry[0], len(rows), flush=True)
        for start in range(0, len(rows), PART):
            target = parts / f"{'empty' if entry[1] == 'plant' else 'animal'}_{entry[0].replace(' ', '_')}_{start:05d}.zip"
            if not target.exists():
                todo.append((target, rows[start:start + PART]))
    print(f"{len(list(parts.glob('*.zip')))} קבוצות כבר שמורות, נשארו {len(todo)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, begin = network().to(device).eval(), time.time()
    with ThreadPoolExecutor(6) as pool:
        for k, (target, rows) in enumerate(todo, 1):
            images = []
            for row, data in pool.map(download, rows):
                image = None if data is None else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is not None and min(image.shape[:2]) >= 100:
                    images.append((f"{row['animal']}__{row['id']}.jpg", data, image))
            files, boxes = {name: data for name, data, _ in images}, {}
            for i in range(0, len(images), 16):
                group = images[i:i + 16]
                for (name, _, _), found in zip(group, find(net, [image for *_, image in group], device)):
                    boxes[name] = np.round(found, 3).tolist()
            save(target, colab_more.packed({**files, "boxes.json": json.dumps(boxes)}))
            if k % 5 == 0 or k == len(todo):
                print(f"תמונות: קבוצה {k} מתוך {len(todo)}, נשארו בערך {(time.time() - begin) / k * (len(todo) - k) / 60:.0f} דקות", flush=True)


def roads():
    """120 תמונות מסרטוני כביש עם מכוניות: יום, לילה וגשם. אם האתר לא עונה, ממשיכים בלעדיהן."""
    import colab_more
    from fetch_inaturalist import read

    target = STORE / "parts" / "empty_roads.zip"
    if target.exists():
        return
    try:
        data = read(ROADS[0], tries=3)
    except Exception as error:
        print("סרטוני הכביש לא ירדו, ממשיכים בלעדיהם:", str(error)[:80], flush=True)
        return
    if hashlib.sha256(data).hexdigest() != ROADS[1]:
        print("סרטוני הכביש השתנו, לא משתמשים בהם", flush=True)
        return
    files, work = {}, Path("data/roads")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in ("day.mp4", "night.mp4", "rain.mp4"):
            (work / name).write_bytes(z.read(f"Dataset/{name}"))
            capture = cv2.VideoCapture(str(work / name))
            step = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 40)
            for n in range(40 * step):
                if not capture.grab():
                    break
                if n % step == 0:
                    files[f"road__{name[:-4]}_{n}.jpg"] = colab_more.jpg(colab_more.fit_in(capture.retrieve()[1], 1280))
    boxes = {name: [] for name in files}
    save(target, colab_more.packed({**files, "boxes.json": json.dumps(boxes)}))


class Photos:
    """כל התמונות בזיכרון, כקובצי jpg. test: אחת מכל 20, שלא נמצאת באימון."""

    def __init__(self, test=False):
        self.animals, self.empty = [], []
        for path in sorted((STORE / "parts").glob("*.zip")):
            with zipfile.ZipFile(path) as z:
                for name, found in json.loads(z.read("boxes.json")).items():
                    if (int(hashlib.md5(name.encode()).hexdigest(), 16) % 20 == 0) != test:
                        continue
                    found = np.array(found, np.float32).reshape(-1, 5)
                    item = (z.read(name), found[found[:, 4] >= SURE, :4], found[(found[:, 4] >= UNSURE) & (found[:, 4] < SURE), :4],
                            found[found[:, 4] >= 0.1, :4])
                    if path.name.startswith("empty"):
                        self.empty.append(item)
                    elif len(item[1]):
                        self.animals.append(item)

    def piece(self, r, w, h):
        """חלק בלי חיה: כביש, או הרקע של תמונה של חיה."""
        for _ in range(12):
            pool = self.empty if self.empty and r.random() < (0.6 if PLANTS_APPROVED else 0.25) else self.animals
            data, *_, every = pool[r.integers(len(pool))]
            image = decode(data)
            height, width = image.shape[:2]
            for _ in range(8):
                a = r.uniform(0.35, 1) * min(width, height * w / h)
                b = a * h / w
                x, y = r.uniform(0, width - a), r.uniform(0, height - b)
                if not any(e[0] < x + a and e[2] > x and e[1] < y + b and e[3] > y for e in every):
                    return resized(image[int(y):max(int(y) + 1, int(y + b)), int(x):max(int(x) + 1, int(x + a))], w, h)
        return np.full((h, w, 3), 114, np.uint8)

    def picture(self, r):
        """כמה תמונות זו ליד זו, כדי שהחיות יהיו קטנות. חצי מהפעמים כמו במצלמת לילה."""
        image = np.full((HEIGHT, WIDTH, 3), 114, np.uint8)
        columns = int(r.choice([1, 2, 3, 4], p=[0.15, 0.3, 0.35, 0.2]))
        rows = max(1, round(columns * HEIGHT / WIDTH * r.uniform(0.8, 1.6)))
        xs, ys, animals, unsure = np.linspace(0, WIDTH, columns + 1).astype(int), np.linspace(0, HEIGHT, rows + 1).astype(int), [], []
        for x0, x1 in zip(xs, xs[1:]):
            for y0, y1 in zip(ys, ys[1:]):
                if r.random() < EMPTY:
                    image[y0:y1, x0:x1] = self.piece(r, x1 - x0, y1 - y0)
                    continue
                data, good, maybe, _ = self.animals[r.integers(len(self.animals))]
                photo = decode(data)
                h, w = photo.shape[:2]
                scale = min((x1 - x0) / w, (y1 - y0) / h) if columns == 1 else max((x1 - x0) / w, (y1 - y0) / h) * r.uniform(1, 1.25)
                photo = resized(photo, max(1, round(w * scale)), max(1, round(h * scale)))
                h, w = photo.shape[:2]
                cw, ch = min(w, x1 - x0), min(h, y1 - y0)
                left, top, flip = int(r.integers(0, w - cw + 1)), int(r.integers(0, h - ch + 1)), r.random() < 0.5
                photo = photo[top:top + ch, left:left + cw]
                image[y0:y0 + ch, x0:x0 + cw] = photo[:, ::-1] if flip else photo
                for boxes, is_good in ((good, True), (maybe, False)):
                    for box in boxes * scale - [left, top, left, top]:
                        whole = (box[2] - box[0]) * (box[3] - box[1])
                        box = np.clip(box, 0, [cw, ch, cw, ch])
                        bw, bh = box[2] - box[0], box[3] - box[1]
                        if bw < 4 or bh < 4:
                            continue
                        if flip:
                            box = np.array([cw - box[2], box[1], cw - box[0], box[3]])
                        (animals if is_good and bw * bh > 0.4 * whole else unsure).append(box + [x0, y0, x0, y0])
        if r.random() < NIGHT:
            image = night(image, r)
        elif r.random() < 0.5:
            image = cv2.convertScaleAbs(image, alpha=r.uniform(0.4, 1.1))
        if r.random() < 0.7:
            image = decode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(25, 90))])[1])
        smooth, visible = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 2), []
        for box in animals:  # חיה שנעלמה בחושך: לא ללמד אותו להמציא חיה במקום שחור
            x0, y0, x1, y1 = box.astype(int)
            (visible if smooth[y0:y1 + 1, x0:x1 + 1].std() >= FAINT else unsure).append(box)
        return image, np.array(visible, np.float32).reshape(-1, 4), np.array(unsure, np.float32).reshape(-1, 4)


def resized(image, w, h):
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if w < image.shape[1] else cv2.INTER_LINEAR)


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def night(image, r):
    """כמו מצלמת אינפרה-אדום: שחור-לבן, מואר במקום אחד וחשוך מסביב, מטושטש ועם רעש."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = gray.shape
    if r.random() < 0.6:
        x = np.exp(-((np.arange(w) - r.uniform(0.2, 0.8) * w) / (w * r.uniform(0.3, 0.8))) ** 2)
        y = np.exp(-((np.arange(h) - r.uniform(0.4, 1.1) * h) / (h * r.uniform(0.4, 0.9))) ** 2)
        gray = gray * np.outer(y, x).astype(np.float32)
    gray = gray ** r.uniform(1, 2.2) * r.uniform(0.25, 1.1)
    if r.random() < 0.6:
        gray = cv2.GaussianBlur(gray, (0, 0), r.uniform(0.5, 1.6))
    gray = gray + r.normal(0, r.uniform(0.003, 0.04), gray.shape) + r.uniform(0, 0.06)
    return cv2.cvtColor((gray.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ---------- האימון ----------

def feeder(data, seed, out):
    cv2.setNumThreads(1)
    r = np.random.default_rng(seed)
    while True:
        group = [data.picture(r) for _ in range(BATCH)]
        out.put((np.stack([g[0][:, :, ::-1].transpose(2, 0, 1) for g in group]), [g[1] for g in group], [g[2] for g in group]))


def train(steps=STEPS):
    import multiprocessing

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, saved = Photos(), STORE / "training.pt"
    if not data.animals:
        raise SystemExit("אין תמונות. קודם להריץ את שלב התמונות")
    context = multiprocessing.get_context("fork")
    ready = context.Queue(8)
    for k in range(max(2, os.cpu_count() or 2)):  # לפני שנוגעים ב-GPU
        context.Process(target=feeder, args=(data, time.time_ns() + k, ready), daemon=True).start()
    net = network().to(device)
    print(f"{len(data.animals)} תמונות עם חיה, {len(data.empty)} בלי, {device}", flush=True)
    for name, parameter in net.named_parameters():
        parameter.requires_grad = "anc2vec" not in name or parameter.numel() != 16  # המספרים 0 עד 15, לא לומדים אותם
    weights = [p for p in net.parameters() if p.requires_grad and p.numel() > 1]
    optimizer = torch.optim.AdamW([{"params": [p for p in weights if p.dim() > 1], "weight_decay": 1e-3},
                                   {"params": [p for p in weights if p.dim() <= 1], "weight_decay": 0}], lr=RATE)
    average, done = {k: v.clone() for k, v in net.state_dict().items()}, 0
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        average, done = state["average"], state["done"]
        print("ממשיכים מצעד", done, flush=True)
    points = np.concatenate([np.stack(np.meshgrid(np.arange(WIDTH // s) * s + s / 2, np.arange(HEIGHT // s) * s + s / 2), -1).reshape(-1, 2)
                             for s in (8, 16, 32)])
    centers = torch.tensor(points, dtype=torch.float32, device=device)
    begin, first, recent = time.time(), done, []
    while done < steps:
        done += 1
        for group in optimizer.param_groups:
            group["lr"] = float(RATE * min(1, done / 50) * (0.05 + 0.475 * (1 + np.cos(np.pi * done / steps))))
        images, animals, unsure = ready.get(timeout=300)
        for half in (slice(0, BATCH // 2), slice(BATCH // 2, BATCH)):  # בשני חלקים, כדי להיכנס בזיכרון של ה-GPU
            logits, boxes = net(torch.tensor(images[half], device=device).float() / 255)
            parts = loss(logits[..., 0], boxes, [torch.tensor(a, device=device) for a in animals[half]],
                         [torch.tensor(u, device=device) for u in unsure[half]], centers)
            (sum(parts) / 2).backward()
            recent.append([float(p) for p in parts])
        if not np.isfinite(recent[-2:]).all():
            raise SystemExit(f"האימון השתבש בצעד {done}. להריץ שוב: ממשיכים מהשמירה האחרונה")
        torch.nn.utils.clip_grad_norm_(weights, 10)
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            keep = min(0.998, done / (done + 20))
            for name, value in net.state_dict().items():
                if value.dtype.is_floating_point:
                    average[name].mul_(keep).add_(value, alpha=1 - keep)
        if done % 50 == 0 or done == steps:
            left = (time.time() - begin) / (done - first) * (steps - done) / 60
            print(f"צעד {done} מתוך {steps}, שגיאה {np.mean(recent[-100:], 0).round(3)}, נשארו בערך {left:.0f} דקות", flush=True)
        if done % SAVE_EVERY == 0 or done == steps:
            write(saved, {"net": net.state_dict(), "optimizer": optimizer.state_dict(), "average": average, "done": done})
        if done in KEEP or done == steps:
            write(STORE / f"detector_{done}.pt", {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in average.items()})


def write(path, state):
    import torch

    buffer = io.BytesIO()
    torch.save(state, buffer)
    save(path, buffer.getvalue())


def test():
    """בדיקה קצרה לפני הכול: שהרשת נותנת אותן תשובות כמו הקובץ המקורי, ושצעד אימון נכנס בזיכרון."""
    import onnx
    import onnxruntime
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    noise = np.random.default_rng(0).random((1, 3, HEIGHT, WIDTH), np.float32)
    original = reshape(onnx.load(model_path("MDV6-mit-yolov9-c")), WIDTH, HEIGHT, 0.05)
    original = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(original)).extract_model(["images"], ["logits", "boxes"])
    expected = onnxruntime.InferenceSession(original.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"images": noise})
    net = network().to(device)
    with torch.no_grad():
        got = net(torch.tensor(noise, device=device))
    apart = max(float(np.abs(g.cpu().numpy() - e).max()) for g, e in zip(got, expected))
    assert apart < 0.5, f"הרשת לא זהה לקובץ המקורי: {apart}"
    start = time.time()
    logits, boxes = net(torch.zeros((BATCH // 2, 3, HEIGHT, WIDTH), device=device))
    (logits.sum() + boxes.sum()).backward()
    memory = f", {torch.cuda.max_memory_allocated() / 1e9:.1f} ג'יגה זיכרון" if device == "cuda" else ""
    print(f"הגלאי תקין (הבדל {apart:.4f}), {device}, {time.time() - start:.1f} שניות{memory}", flush=True)


def check():
    """הגלאי של היום מול החדש, על תמונות שלא היו באימון. זו רק בדיקה מהירה: המבחן האמיתי הוא על סרטונים."""
    import torch
    from background import iou

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, r = Photos(test=True), np.random.default_rng(0)
    pictures = [data.picture(r) for _ in range(300 if device == "cuda" else 8)]
    net, result = network().to(device).eval(), {}
    start = {k: v.clone() for k, v in net.state_dict().items()}
    options = [("היום", None, 0)] + [(f"{p.stem} {share}", p, share) for p in sorted(STORE.glob("detector_*.pt")) for share in (0.5, 1.0)]
    for name, path, share in options:
        if path:
            new = torch.load(path, map_location=device, weights_only=True)
            net.load_state_dict({k: v * (1 - share) + new[k].float() * share if v.dtype.is_floating_point else v for k, v in start.items()})
        hits, extra = [], 0
        for i in range(0, len(pictures), 16):
            group = pictures[i:i + 16]
            for (_, animals, unsure), found in zip(group, find(net, [g[0] for g in group], device)):
                found = [f for f in found if f[4] >= 0.2]
                hits += [(a[3] - a[1], any(iou(a, f) >= 0.4 for f in found)) for a in animals]
                extra += sum(all(iou(a, f) < 0.4 for a in [*animals, *unsure]) for f in found)
        small = [hit for size, hit in hits if size < 60]
        result[name] = {"all": float(np.mean([h for _, h in hits])), "small": float(np.mean(small)) if small else None, "extra": extra}
        print(f"{name}: נמצאו {result[name]['all']:.0%} מהחיות, "
              + (f"{result[name]['small']:.0%} מהקטנות, " if small else "") + f"{extra} סימונים מיותרים", flush=True)
    (STORE / "check.json").write_text(json.dumps(result, ensure_ascii=False))


def onnx_file(trained, share, target):
    """מכניס את המשקולות שאומנו לקובץ הגלאי המקורי. share: כמה מהחדש (0.5 = חצי חדש, חצי ישן)."""
    import onnx
    import torch
    from onnx import numpy_helper

    model, new = onnx.load(model_path("MDV6-mit-yolov9-c")), torch.load(trained, map_location="cpu", weights_only=True)
    places = {(tuple(v.shape), v.numpy().tobytes()): (k, v) for k, v in network().state_dict().items() if v.dtype.is_floating_point and v.numel() > 3}
    changed = 0
    for weight in model.graph.initializer:
        old = numpy_helper.to_array(weight)
        name, start = places.get((old.shape, old.tobytes()), (None, None))
        if name:
            mixed = (start * (1 - float(share)) + new[name].float() * float(share)).numpy().astype(old.dtype)
            weight.CopyFrom(numpy_helper.from_array(mixed.copy(), weight.name))
            changed += 1
    assert changed > 400, f"רק {changed} משקולות הוחלפו"
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, target)
    print(f"{target}: {changed} משקולות הוחלפו")


def pack():
    """רק מה ש-Claude צריך: המודלים והבדיקה. התמונות נשארות ב-Drive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*sorted(STORE.glob("detector_*.pt")), *STORE.glob("check.json"), *STORE.glob("photos_*.json")]:
            z.writestr(path.name, path.read_bytes())
    save(STORE / "detector_for_claude.zip", buffer.getvalue())
    print(f"detector_for_claude.zip: {len(buffer.getvalue()) / 1e6:.0f} מגה", flush=True)


if __name__ == "__main__":
    {"test": test, "photos": photos, "train": train, "check": check, "pack": pack, "onnx": onnx_file}[sys.argv[1]](*sys.argv[2:])
