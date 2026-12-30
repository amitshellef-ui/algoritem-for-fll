"""חיזוי: מה הסיכוי שהחיה תיכנס לכביש ב-3 השניות הבאות, לפי התנועה שלה ב-2 השניות האחרונות.

מודל קטן מאוד (רגרסיה לוגיסטית, 13 מספרים ב-predictor.json). מאומן ב-train_predictor.py.
כל המרחקים הם חלק מגובה התמונה: 0.1 = עשירית מהגובה.
"""
import json
from pathlib import Path

import numpy as np

SECONDS = 2.0    # כמה זמן אחורה מסתכלים
AHEAD = 3.0      # כמה זמן קדימה חוזים
STEADY_AHEAD = 4.0  # חיה שהולכת ישר ובקצב קבוע: מתריעים כשנשארו לה פחות מ-4 שניות
MIN_POINTS = 4   # כמה פעמים צריך לראות את החיה בשנייה האחרונה כדי לחזות
MAX_DISTANCE = 0.6  # המודל לא אומן על חיות רחוקות יותר מהכביש
WEIGHTS = Path(__file__).with_name("predictor.json")


def speed(times, distances):
    """כמה מהר המרחק מהכביש קטן. חיובי = מתקרבת. מתאים קו ישר, ולכן רעידה של המלבן משפיעה מעט."""
    t = times - times.mean()
    spread = (t * t).sum()
    return -(t * distances).sum() / spread if spread > 0 else 0.0


def features(times, distances, size):
    """times בשניות, מהישן לחדש. None אם ראינו את החיה מעט מדי."""
    times, distances = np.asarray(times, float), np.asarray(distances, float)
    times = times - times[-1]
    recent, latest = times > -1 + 1e-6, times > -0.5 + 1e-6
    if recent.sum() < MIN_POINTS:
        return None
    t, d = times[recent], distances[recent]
    now = max(d[-3:].mean(), 0.005)
    slow, fast = speed(t, d), speed(times[latest], distances[latest]) if latest.sum() >= 3 else speed(t, d)
    wobble = np.std(d - np.polyval(np.polyfit(t, d, 1), t))
    return np.array([now, np.log(now), slow, fast, speed(times, distances), min(max(slow, 0) / now, 5),
                     min(max(fast, 0) / now, 5), -t[0], len(t) / 10, wobble, size, now / size])


def walks_straight(x):
    """האם החיה מתקדמת לכביש בקצב קבוע ותגיע אליו בקרוב. x: שורה או טבלה של features."""
    x = np.atleast_2d(x)
    now, slow, seen, wobble = x[:, 0], x[:, 2], x[:, 7], x[:, 9]
    moved = slow * seen
    return (slow * STEADY_AHEAD >= now) & (moved >= 12 * wobble) & (moved >= 1 / 48)


def chances(x, model):
    """הסיכוי לכניסה, לכל שורה בטבלה של features."""
    score = (np.atleast_2d(x) - model["mean"]) / model["scale"] @ np.array(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-score))


def should_alert(x, model):
    return walks_straight(x) | (chances(x, model) >= model["threshold"])


class Predictor:
    def __init__(self, path=WEIGHTS):
        self.model = json.loads(Path(path).read_text())

    def alert(self, times, distances, size):
        """האם להתריע עכשיו."""
        x = features(times, distances, size)
        return x is not None and bool(should_alert(x, self.model)[0])
