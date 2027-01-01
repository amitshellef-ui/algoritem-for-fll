"""דבר שלא זז: גבעול, ספסל, גזע או פגר שהגלאי חושב בטעות שהוא חיה.

המלבן שלו רועד קצת, והחיזוי עלול לחשוב שזו הליכה. לכן לא מתריעים באדום על מלבן שכבר היה באותו מקום
2 שניות מתוך 10 השניות האחרונות, והגלאי אף פעם לא היה בטוח בו. ברגע שחיה אמיתית זזה, המלבן שלה במקום אחר.
"""
from collections import deque

from background import iou

SECONDS = 10   # כמה זמן אחורה בודקים
RECENT = 1     # השנייה האחרונה לא נחשבת: בה גם חיה שהולכת לאט נמצאת באותו מקום
THERE = 2      # כמה שניות, יחד, זה צריך להיות באותו מקום
OVERLAP = 0.7
SURE = 0.6     # אם הגלאי היה בטוח כל כך, זו כנראה חיה שעומדת


class Still:
    def __init__(self, fps):
        self.frames = deque(maxlen=round(SECONDS * fps))
        self.recent, self.enough = round(RECENT * fps), round(THERE * fps)

    def update(self, boxes, animals):
        """boxes: כל הזיהויים בתמונה, גם החלשים. animals: {מספר: מלבן}. מחזיר את המספרים של מה שלא זז."""
        self.frames.append([tuple(map(float, b[:5])) for b in boxes])
        old = list(self.frames)[:-self.recent]
        return {i for i, box in animals.items() if self.fixed(box, old)}

    def fixed(self, box, old):
        seen = [max((b[4] for b in boxes if iou(box, b) > OVERLAP), default=None) for boxes in old]
        seen = [sure for sure in seen if sure is not None]
        return len(seen) >= self.enough and max(seen) < SURE
