"""אותו גלאי חיות, אבל על תמונה ברוחב 896 במקום 640, כמעט באותו זמן חישוב.

הגלאי מקבל תמיד ריבוע של 640 על 640. סרטון הוא מלבן רחב, ולכן 44% מהריבוע הם פס ריק למעלה ולמטה.
כאן בונים מאותו קובץ בדיוק (אותם משקולות, בלי אימון) גרסה בצורה של הסרטון, למשל 896 על 512, והחיות גדולות פי 1.4.
"""
import os
from pathlib import Path

import cv2
import numpy as np

AREA = 896 * 512  # כמה פיקסלים הגלאי מקבל
STRIDES = (8, 16, 32)  # הגלאי מחלק את התמונה לריבועים בשלושה גדלים


def input_size(width, height, area=AREA):
    """(רוחב, גובה) לגלאי, בצורה של הסרטון. חייב להתחלק ב-32."""
    h = max(2, round((area * height / width) ** 0.5 / 32)) * 32
    return max(2, round(h * width / height / 32)) * 32, h


def reshape(model, width, height, weakest):
    """משנה במודל את המספרים הקבועים שתלויים בגודל התמונה. המשקולות לא משתנים."""
    from onnx import numpy_helper

    old = [(640 // s) ** 2 for s in STRIDES]
    new = [(width // s) * (height // s) for s in STRIDES]
    sizes = np.concatenate([np.full(n, s) for n, s in zip(new, STRIDES)])
    centers = np.concatenate([np.stack(np.meshgrid(np.arange(width // s) * s + s / 2, np.arange(height // s) * s + s / 2), -1)
                              .reshape(-1, 2) for s in STRIDES])
    changed = 0
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.attribute[0].HasField("t"):
            continue
        tensor = node.attribute[0].t
        value = numpy_helper.to_array(tensor)
        shape = value.ndim == 1 and value.dtype == np.int64
        if shape and value.size >= 3 and value[1] in old:
            value = value.copy()
            value[1] = new[old.index(value[1])]
        elif shape and value.size >= 4 and value[-1] == value[-2] and value[-1] in (80, 40, 20):
            stride = 640 // value[-1]
            value = value.copy()
            value[-2:] = height // stride, width // stride
        elif sum(old) in value.shape:
            full = sizes if value.size == sum(old) else centers
            value = full.reshape([sum(new) if n == sum(old) else n for n in value.shape]).astype(value.dtype)
        else:
            continue
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
        changed += 1
    for first in model.graph.initializer:
        if first.name in ("nms_score_threshold", "clip_max_xyxy"):
            number = weakest if first.name == "nms_score_threshold" else max(width, height)
            old_value = numpy_helper.to_array(first)
            first.CopyFrom(numpy_helper.from_array(np.full_like(old_value, number), first.name))
            changed += 1
    if changed != 14:  # 12 קבועים ושני מספרים. אחרת זה קובץ אחר ממה שבדקנו
        raise ValueError(f"קובץ הגלאי השתנה: {changed} שינויים במקום 14")
    side = model.graph.input[0].type.tensor_type.shape.dim
    side[2].dim_value, side[3].dim_value = height, width
    del model.graph.value_info[:]
    return model


def wide_detector(path, min_confidence=0.2, threads=0):
    """path: קובץ ה-onnx המקורי. מחזיר פונקציה: תמונה -> [(x1, y1, x2, y2, ביטחון)] של חיות בלבד."""
    import onnx
    import onnxruntime

    sessions = {}

    def session(size):
        if size not in sessions:
            while len(sessions) >= 3:  # בתמונות בכל מיני צורות, מודל לכל צורה ממלא את הזיכרון
                sessions.pop(next(iter(sessions)))
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = threads
            model = reshape(onnx.load(path), *size, min_confidence)
            sessions[size] = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        return sessions[size]

    def detect(frame):
        height, width = frame.shape[:2]
        size = input_size(width, height)
        scale = min(size[0] / width, size[1] / height)
        w, h = round(width * scale), round(height * scale)
        left, top = (size[0] - w) // 2, (size[1] - h) // 2
        image = np.full((size[1], size[0], 3), 114, np.uint8)
        image[top:top + h, left:left + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        image = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        found = session(size).run(None, {"images": image})[0][0]
        return [(*(float(v) for v in (np.array([x1, y1, x2, y2]) - (left, top, left, top)) / scale), float(c))
                for x1, y1, x2, y2, c, kind in found if kind == 0]  # 0 = חיה

    return detect


def model_path(name):
    folder = Path(os.environ.get("SPARROW_ENGINE_MODEL_DIR", Path.home() / ".sparrow-engine/models"))
    return folder / name / "1" / "model.onnx"
