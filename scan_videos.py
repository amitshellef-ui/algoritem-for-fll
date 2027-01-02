"""מריץ MegaDetector על תיקיית סרטונים ושומר את הזיהויים ל-JSON, כדי לכייל ספים בלי להריץ את המודל שוב.

python scan_videos.py data/raw/nestler/Jackals out/scan/jackals            # הגלאי הרחב, כמו במערכת
python scan_videos.py data/raw/nestler/Jackals out/scan/jackals --square   # הגלאי הקודם, 640 על 640
python scan_videos.py data/raw/nestler/Jackals out/scan/new --detector out/new.onnx   # גלאי שאימנו (train_detector.py)
"""
import json
import sys
from pathlib import Path

import cv2

from run_video import megadetector
from wide import wide_detector


def scan(video, detect, fps=10):
    capture = cv2.VideoCapture(str(video))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step, frames, index = max(1, round(source_fps / fps)), [], 0
    size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    while capture.grab():
        if index % step == 0:
            frames.append([[*map(int, d[:4]), round(float(d[4]), 3)] for d in detect(capture.retrieve()[1])])
        index += 1
    return {"video": Path(video).as_posix(), "size": size, "fps": source_fps / step, "frames": frames}


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:3])
    target.mkdir(parents=True, exist_ok=True)
    if "--detector" in sys.argv:
        detect = wide_detector(sys.argv[sys.argv.index("--detector") + 1], 0.1)
    else:
        detect = megadetector(0.1, wide="--square" not in sys.argv)
    for video in sorted(p for p in source.rglob("*") if p.suffix.lower() in (".mov", ".mp4", ".avi")):
        result = target / f"{video.stem}.json"
        if not result.exists():
            data = scan(video, detect)
            result.write_text(json.dumps(data))
            seen = sum(any(d[4] >= 0.2 for d in frame) for frame in data["frames"])
            print(f"{video.stem}: חיה ב-{seen} מתוך {len(data['frames'])} פריימים", flush=True)
