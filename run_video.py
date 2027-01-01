"""סרטון ממצלמה קבועה -> זיהוי חיה -> מעקב -> התראה לפני הכביש.

python run_video.py grid video.mp4                 # תמונה עם רשת אחוזים, לסימון האזורים
python run_video.py run video.mp4 --zones zones.json
"""
import argparse
import csv
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker, DIoU

from alert_logic import ApproachDetector
from background import without_background
from memory import WEAKEST, Memory
from predictor import MAX_DISTANCE, SECONDS, Predictor
from still import Still
from wide import model_path, wide_detector
from zoom import Zoom

MODEL = "MDV6-mit-yolov9-c"  # MegaDetector V6, רישיון MIT. מזהה "חיה", לא את המין
SPECIES_MODEL = "deepfaune-europe-v1-5"  # רישיון CC-BY-SA-4.0
IGNORED = {"bird"}  # לא מתריעים עליהן
# השמות של Deepfaune שקיימים בישראל, בטבע או כחיות משק ובית. תשובה אחרת (מוז, דוב, דביבון) נמחקת.
# צבי לא קיים במודל, ולכן הוא יקבל שם של חיה דומה
IN_ISRAEL = {"badger", "bird", "cat", "cow", "dog", "equid", "fallow deer", "fox", "genet", "goat", "golden jackal", "hedgehog",
             "ibex", "lagomorph", "micromammal", "mongoose", "mustelid", "nutria", "otter", "porcupine", "roe deer", "sheep",
             "wild boar", "wolf"}
DECIDE_SECONDS = 0.6  # אחרי כמה זמן שרואים חיה כבר מותר להתריע עליה
NEW_MODEL = Path(__file__).with_name("out") / "species_israel.npz"  # נוצר ב-train_species.py
HOOFED = {"fallow deer", "roe deer", "ibex", "cow", "equid", "sheep", "goat", "unknown"}  # כך Deepfaune קורא לצבי ולגמל
ASK_OURS = HOOFED - {"sheep"}  # כש-Deepfaune אומר כבשה מאמינים לו: המודל שלנו מתבלבל בין כבשה חומה לצבי
OURS = {**dict.fromkeys(ASK_OURS, {"gazelle": 0.5, "camel": 0.5}),  # מה Deepfaune אמר -> אילו שמות שלנו מתקנים אותו, ומאיזה סיכוי
        **dict.fromkeys(("dog", "wolf", "golden jackal"), {"hyena": 0.7, "golden jackal": 0.7, "wolf": 0.7})}
MISTAKES = HOOFED | {"wild boar", "dog", "gazelle", "camel"}  # כך Deepfaune קורא לפעמים לעורב בתמונה הראשונה
LOOKS = (1, 3, 6, 11, 16)  # באילו פעמים שרואים את החיה בודקים איזו חיה זו (10 פעמים בשנייה)
HOLD_SECONDS = 2  # הפס האדום נשאר דלוק לפחות 2 שניות, כדי שלא יהבהב
COLORS = {"IGNORED": (160, 160, 160), "SAFE": (0, 180, 0), "NEAR": (0, 200, 255), "APPROACHING": (0, 0, 255), "ON_ROAD": (255, 0, 255)}


def ensure_model(name):
    """מוריד את המודל רק אם הוא עוד לא במחשב, כדי שהמערכת תעבוד גם בלי אינטרנט."""
    import sparrow_engine as spe

    folder = Path(os.environ.get("SPARROW_ENGINE_MODEL_DIR", Path.home() / ".sparrow-engine/models"))
    if not (folder / name / "manifest.toml").exists():
        spe.download_model(name)


def megadetector(min_confidence=0.2, wide=False):
    """מחזיר פונקציה: תמונה -> [(x1, y1, x2, y2, ביטחון)] של חיות בלבד. wide: התמונה בצורת הסרטון (wide.py)."""
    import sparrow_engine as spe

    ensure_model(MODEL)
    if wide:
        return wide_detector(model_path(MODEL), min_confidence)

    def detect(frame):
        height, width = frame.shape[:2]
        result = spe.detect(frame, model=MODEL, threshold=min_confidence, channel_order="bgr")[0]
        return [(*d.bbox.to_pixels(width, height), d.confidence)
                for d in result.detections if d.label.lower() == "animal"]

    return detect


def keep_best(found, overlap=0.5):
    """אותה חיה נמצאה כמה פעמים: משאירים את המלבן הבטוח ביותר."""
    if not found:
        return []
    merged = sv.Detections(xyxy=np.array([d[:4] for d in found], dtype=np.float32),
                           confidence=np.array([d[4] for d in found], dtype=np.float32),
                           class_id=np.zeros(len(found), dtype=int)).with_nms(overlap, overlap_metric=sv.OverlapMetric.IOS)
    return [(*map(float, box), float(c)) for box, c in zip(merged.xyxy, merged.confidence)]


def without_blur(detect, share=0.95, sure=0.7):
    """מוחק מלבן לא בטוח שמכסה כמעט את כל התמונה: לרוב זה טשטוש, ערפל או לכלוך על העדשה, ולא חיה."""
    def detect_animals(frame):
        area = frame.shape[0] * frame.shape[1]
        return [d for d in detect(frame) if d[4] >= sure or (d[2] - d[0]) * (d[3] - d[1]) <= share * area]

    return detect_animals


def brightened(detect):
    """מחפש גם בתמונה מובהרת, כדי למצוא חיות כהות בלילה (למשל חזיר בר). איטי פי 2."""
    clahe = cv2.createCLAHE(3.0, (8, 8))

    def detect_both(frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        return keep_best([*detect(frame), *detect(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))])

    return detect_both


def tiled(detect, share=0.6, overlap=0.5):
    """בודק את כל התמונה וגם 4 חלקים מוגדלים שלה, כדי למצוא חיות רחוקות וקטנות. איטי פי 5."""
    def detect_tiles(frame):
        height, width = frame.shape[:2]
        h, w = int(height * share), int(width * share)
        found = list(detect(frame))
        for top in (0, height - h):
            for left in (0, width - w):
                for x1, y1, x2, y2, c in detect(frame[top:top + h, left:left + w].copy()):
                    # מלבן שנוגע בקו החיתוך הוא כנראה חצי חיה. היא תופיע שלמה בחלק אחר או בתמונה המלאה
                    cut = (left and x1 < 3) or (top and y1 < 3) or (not left and x2 > w - 3) or (not top and y2 > h - 3)
                    if not cut:
                        found.append((x1 + left, y1 + top, x2 + left, y2 + top, c))
        return keep_best(found, overlap)

    return detect_tiles


class SpeciesVoter:
    """אומר איזו חיה זו. בודק כמה תמונות שונות של אותה חיה ומחליט לפי רוב, כי תמונה אחת יכולה להטעות."""

    def __init__(self, classify, looks=LOOKS):
        self.classify, self.looks = classify, looks
        self.scores, self.seen = defaultdict(Counter), Counter()

    def update(self, frame, animals):
        for i, (x1, y1, x2, y2) in animals.items():
            self.seen[i] += 1
            if self.seen[i] not in self.looks:
                continue
            crop = frame[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if crop.size:
                name, confidence = self.classify(crop)
                self.scores[i][species_name(name)] += confidence

    def name(self, i):
        return self.scores[i].most_common(1)[0][0] if self.scores.get(i) else ""

    def maybe_bird(self, i):
        """אולי זו ציפור: השם הוא אחד מהטעויות הנפוצות, ועוד אין תמונה שנייה, או שאחת התמונות נראתה כמו ציפור.

        נגמר אחרי 16 תצפיות (1.6 שניות), כדי שחיה גדולה אמיתית לא תיחסם.
        """
        until = self.looks[-1] if IGNORED & set(self.scores[i]) else self.looks[1]
        return self.name(i) in MISTAKES and self.seen[i] < until


def best_in_israel(answers):
    """answers: [(שם, ביטחון)] מהסביר לפחות סביר. מחזיר את הראשון שקיים בישראל.

    אם התשובה הראשונה נמחקה (למשל מוז), לא עוברים ל"ציפור": על ציפור לא מתריעים, וזו כנראה חיה גדולה.
    הביטחון נשאר כמו שהמודל נתן, כדי שתשובה שנבחרה במקום אחרת תשפיע פחות בהצבעה.
    """
    if answers and answers[0][0] in IN_ISRAEL:
        return answers[0]
    return next(((name, confidence) for name, confidence in answers if name in IN_ISRAEL - IGNORED), ("unknown", 0.0))


def new_species_name(vector, model, allowed):
    """השם שהמודל שלנו בחר, אם הוא ב-allowed ({שם: סיכוי מינימלי}) ובטוח מספיק. אחרת None."""
    vector = vector / np.linalg.norm(vector)
    x = (vector - model["mean"]) / model["scale"] / np.sqrt(len(vector))
    scores = np.append(x, 1) @ model["weights"]
    chances = np.exp(scores - scores.max())
    chances /= chances.sum()
    name = str(model["classes"][chances.argmax()]).replace("jackal", "golden jackal")
    return name if chances.max() >= allowed.get(name, 2) else None


def deepfaune():
    """מחזיר פונקציה: תמונה גזורה של חיה -> (שם המין, ביטחון). רק חיות שקיימות בישראל.

    Deepfaune לא מכיר צבי, גמל וצבוע. אם יש את המודל שלנו (NEW_MODEL), הוא נשאל כש-Deepfaune אומר חיה עם פרסות
    (חוץ מכבשה), כלב, זאב או תן.
    """
    import sparrow_engine as spe

    ensure_model(SPECIES_MODEL)
    path = Path(tempfile.mkdtemp()) / "crop.jpg"
    ours = dict(np.load(NEW_MODEL)) if NEW_MODEL.exists() else None

    def classify(crop):
        cv2.imwrite(str(path), crop)
        answers = spe.classify(str(path), model=SPECIES_MODEL)[0].classifications
        name, confidence = best_in_israel([(a.label, a.confidence) for a in answers])
        if ours and name in OURS:
            from train_ena24 import bioclip
            name = new_species_name(np.asarray(bioclip([str(path)])[0], dtype=float), ours, OURS[name]) or name
        return name, confidence

    return classify


def load_zones(path, width, height):
    """קורא את האזורים (באחוזים מהתמונה, 0 עד 100) וממיר לפיקסלים."""
    zones = json.loads(Path(path).read_text(encoding="utf-8"))
    return [[(x * width / 100, y * height / 100) for x, y in zones[name]] for name in ("road", "shoulder")]


def species_name(label):
    """Deepfaune קורא לרוב התנים "זאב", ולכן שניהם מקבלים שם אחד."""
    return "jackal/wolf" if {"jackal", "wolf"} & set(label.lower().replace("_", " ").split()) else label


def feet(box):
    """נקודת הרגליים: אמצע התחתית של המלבן."""
    return (box[0] + box[2]) / 2, box[3]


def feet_before(past):
    return {i: [(ago, feet(box)) for ago, box in boxes] for i, boxes in past.items()}


def make_logic(road, shoulder, height, fps, window_seconds=1.0, min_approach=None):
    window = max(4, round(window_seconds * fps))
    return ApproachDetector(road, shoulder, window=window,
                            min_points=min(window, max(4, round(DECIDE_SECONDS * fps))),
                            min_approach=min_approach or height / 48,  # 10 פיקסלים בתמונה בגובה 480
                            max_gap=round(2 * fps))


def make_predictor_logic(road, shoulder, height, fps):
    """כמו make_logic, אבל מחליט לפי החיזוי של predictor.py."""
    predictor = Predictor()

    def risk(history, size):
        times, distances = [n / fps for n, _ in history], [d / height for _, d in history]
        return distances[-1] <= MAX_DISTANCE and predictor.alert(times, distances, size / height)

    return ApproachDetector(road, shoulder, window=round(SECONDS * fps), max_gap=round(2 * fps), risk=risk)


def make_tracker(fps):
    # DIoU מתחשב גם במרחק בין המלבנים, ולכן לא מאבד חיה מהירה שהמלבנים שלה כבר לא חופפים
    return ByteTrackTracker(frame_rate=fps, track_activation_threshold=0.3, high_conf_det_threshold=0.3,
                            minimum_iou_threshold=-0.6, iou=DIoU())


def summarize(tracks):
    """tracks: {id: {"first_seen", "near", "alert", "road"}} בשניות (None = לא קרה). near = אזהרה צהובה, alert = אדומה."""
    rows = []
    for track_id, t in sorted(tracks.items()):
        warned = t["alert"] is not None and (t["road"] is None or t["alert"] < t["road"])
        if t["road"] == t["first_seen"]:
            result = "started_on_road"  # כבר הייתה על הכביש כשהופיעה, אי אפשר היה להתריע קודם
        elif t["road"] is not None:
            result = "alerted_before_road" if warned else "missed"
        else:
            result = "alert_no_entry" if warned else "no_alert"
        lead = round(t["road"] - t["alert"], 2) if result == "alerted_before_road" else ""
        early = t["near"] is not None and t["road"] is not None and t["near"] < t["road"]
        rows.append({"track_id": track_id, **t, "near_seconds": round(t["road"] - t["near"], 2) if early else "",
                     "lead_seconds": lead, "result": result})
    return rows


def run(video, zones, detect, out_dir="out", fps=10, window_seconds=1.0, min_approach=None, classify=None, predict=True,
        confidence=0.2):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"לא הצלחתי לפתוח את הסרטון: {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / fps))  # מעבדים רק חלק מהפריימים, בקצב קבוע
    fps = source_fps / step
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = logic = None
    tracker, memory, still = make_tracker(fps), Memory(fps), Still(fps)
    species = SpeciesVoter(classify) if classify else None
    tracks, trails, processed, index, detect_time, danger_until = {}, {}, 0, -1, 0.0, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        index += 1
        if index % step:
            continue
        height, width = frame.shape[:2]
        if logic is None:
            road, shoulder = load_zones(zones, width, height)
            logic = (make_predictor_logic(road, shoulder, height, fps) if predict
                     else make_logic(road, shoulder, height, fps, window_seconds, min_approach))
            writer = cv2.VideoWriter(str(out_dir / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        start = time.perf_counter()
        boxes = np.array(detect(frame), dtype=np.float32).reshape(-1, 5)
        detect_time += time.perf_counter() - start
        sure = boxes[boxes[:, 4] >= confidence]  # הזיהויים החלשים הולכים רק לזיכרון
        tracked = tracker.update(sv.Detections(xyxy=sure[:, :4], confidence=sure[:, 4], class_id=np.zeros(len(sure), dtype=int)))
        animals = {int(i): box for i, box in zip(tracked.tracker_id, tracked.xyxy) if i >= 0}
        past = memory.update(boxes, animals) if predict else {}
        states = logic.update({i: (*feet(b), b[3] - b[1]) for i, b in animals.items()}, feet_before(past))
        if predict:  # על דבר שלא זז לא מתריעים באדום
            fixed = still.update(boxes, animals)
            states = {i: "NEAR" if state == "APPROACHING" and i in fixed else state for i, state in states.items()}

        if species:
            species.update(frame, animals)
        names = {i: species.name(i) if species else "" for i in animals}

        states = {i: "IGNORED" if names[i] in IGNORED else state for i, state in states.items()}
        if species:  # בינתיים רק אזהרה צהובה
            states = {i: "NEAR" if state == "APPROACHING" and species.maybe_bird(i) else state for i, state in states.items()}

        now = round(index / source_fps, 2)
        for i, state in states.items():
            t = tracks.setdefault(i, {"first_seen": now, "near": None, "alert": None, "road": None})
            if state in ("NEAR", "APPROACHING") and t["near"] is None:
                t["near"] = now  # אזהרה צהובה
            if state == "APPROACHING" and t["alert"] is None:
                t["alert"] = now
            if state == "ON_ROAD" and t["road"] is None:
                t["road"] = now
        for i, b in animals.items():
            trails[i] = [(n, p) for n, p in trails.get(i, []) if processed - n < fps] + [(processed, ((b[0] + b[2]) / 2, b[3]))]
        headings = {i: heading(trails[i], fps) for i in animals}
        if {"APPROACHING", "ON_ROAD"} & set(states.values()):
            danger_until = processed + HOLD_SECONDS * fps
        writer.write(draw(frame, road, shoulder, animals, states, names, headings, processed < danger_until))
        processed += 1

    capture.release()
    if writer is None:
        raise SystemExit("אין פריימים בסרטון")
    writer.release()

    rows = [{"species": species.name(row["track_id"]) if species else "", **row} for row in summarize(tracks)]
    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, ["species", "track_id", "first_seen", "near", "alert", "road", "near_seconds", "lead_seconds", "result"])
        table.writeheader()
        table.writerows(rows)
    return rows, {"frames": processed, "analysis_fps": round(fps, 1),
                  "detector_fps": round(processed / max(detect_time, 1e-9), 1)}


def heading(trail, fps):
    """לאן החיה הולכת: כמה פיקסלים בשנייה היא זזה לכל כיוון, לפי נקודות הרגליים בשנייה האחרונה."""
    if len(trail) < 4:
        return None
    frames, points = np.array([n for n, _ in trail]) / fps, np.array([p for _, p in trail])
    return np.polyfit(frames - frames[-1], points, 1)[0]


def draw(frame, road, shoulder, animals, states, names, headings=None, danger=False):
    """מצייר את האזורים, החיות, חץ למקום הצפוי בעוד שנייה וחצי, ופס למעלה: צהוב = חיה ליד הכביש, אדום = סכנה.
    danger: להשאיר את הפס אדום גם אם ההתראה כבר נגמרה."""
    height, width = frame.shape[:2]
    scale = max(0.5, height / 900)
    line = max(1, round(2 * scale))
    shade = frame.copy()
    for polygon, color in ((shoulder, COLORS["NEAR"]), (road, COLORS["APPROACHING"])):
        cv2.fillPoly(shade, [np.array(polygon, dtype=np.int32)], color)
    cv2.addWeighted(shade, 0.15, frame, 0.85, 0, dst=frame)
    for i, box in animals.items():
        x1, y1, x2, y2 = map(int, box)
        color, feet = COLORS[states[i]], ((x1 + x2) // 2, y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, line)
        cv2.putText(frame, f"#{i} {names[i]}", (x1, max(round(75 * scale), y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, color, line)
        move = (headings or {}).get(i)
        if move is not None and np.hypot(*move) * 1.5 >= height / 48:  # חיה שכמעט עומדת לא מקבלת חץ
            cv2.arrowedLine(frame, feet, tuple(int(p + 1.5 * m) for p, m in zip(feet, move)), color, line * 2, tipLength=0.25)
    now = set(states.values())
    text = ("DANGER: animal on road" if "ON_ROAD" in now else "DANGER: animal entering road" if danger or "APPROACHING" in now
            else "SLOW DOWN: animal near road" if "NEAR" in now else None)
    if text:
        cv2.rectangle(frame, (0, 0), (width, round(50 * scale)), COLORS["APPROACHING" if text.startswith("DANGER") else "NEAR"], -1)
        cv2.putText(frame, text, (round(12 * scale), round(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale, (0, 0, 0), line)
    return frame


def grid(video, out="grid.jpg"):
    """שומר את הפריים הראשון עם קווי אחוזים, כדי לקרוא ממנו את הנקודות ל-zones.json."""
    ok, frame = cv2.VideoCapture(str(video)).read()
    if not ok:
        raise SystemExit(f"לא הצלחתי לפתוח את הסרטון: {video}")
    height, width = frame.shape[:2]
    scale = max(0.45, height / 1100)
    for p in range(0, 100, 10):
        x, y = width * p // 100, height * p // 100
        cv2.line(frame, (x, 0), (x, height), (255, 255, 0), 1)
        cv2.line(frame, (0, y), (width, y), (255, 255, 0), 1)
        for text, place in ((f"x{p}", (x + 3, int(18 * scale) + 4)), (f"y{p}", (3, y - 4))):
            if p:
                cv2.putText(frame, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
                cv2.putText(frame, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 0), 1)
    cv2.imwrite(str(out), frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("grid").add_argument("video")
    p = commands.add_parser("run")
    p.add_argument("video")
    p.add_argument("--zones", default="zones.json")
    p.add_argument("--out", default="out")
    p.add_argument("--fps", type=float, default=10, help="כמה פריימים בשנייה לבדוק")
    p.add_argument("--window-seconds", type=float, default=1.0)
    p.add_argument("--min-approach", type=float, help="פיקסלים (ברירת מחדל: גובה התמונה חלקי 48)")
    p.add_argument("--simple-rule", action="store_true", help="הכלל הקודם במקום מודל החיזוי")
    p.add_argument("--tiles", action="store_true", help="מוצא גם חיות רחוקות וקטנות, אבל איטי פי 5")
    p.add_argument("--zoom", action="store_true", help="מגדיל כל פעם חלק אחר מאזור הכביש, למציאת חיות רחוקות. לא מומלץ: יותר התראות שווא, ראה HANDOFF.md")
    p.add_argument("--night", action="store_true", help="מחפש גם בתמונה מובהרת, לחיות כהות בלילה. איטי פי 2")
    p.add_argument("--square", action="store_true", help="הגלאי הקודם, על תמונה ריבועית של 640")
    p.add_argument("--no-species", action="store_true", help="בלי זיהוי המין (מהיר יותר)")
    p.add_argument("--confidence", type=float, default=0.2)
    args = parser.parse_args()
    if args.command == "grid":
        grid(args.video)
        print("נשמר grid.jpg")
    else:
        detect = without_blur(megadetector(min(args.confidence, WEAKEST), wide=not args.square))
        if args.night:
            detect = brightened(detect)
        if args.zoom:
            detect = Zoom(detect, args.zones)
        elif args.tiles:
            detect = tiled(detect)
        detect = without_background(detect, args.zones)
        rows, speed = run(args.video, args.zones, detect, args.out,
                          args.fps, args.window_seconds, args.min_approach,
                          None if args.no_species else deepfaune(), not args.simple_rule, args.confidence)
        for row in rows:
            print(row)
        print(speed)
