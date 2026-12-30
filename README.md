# התרעה על חיות לפני כניסה לכביש (פרויקט FLL)

מצלמה קבועה בצד הכביש ← זיהוי חיה ← מעקב ← "האם היא מתקרבת?" ← התראה.

## קבצים
- `alert_logic.py` - לוגיקת ההתראה (Python בלבד, בלי ספריות).
- `run_video.py` - מריץ את כל השרשרת על סרטון.
- `scan_videos.py`, `analyze_scan.py` - סריקת תיקיית סרטונים, וכיול הספים על התוצאות.
- `train_ena24.py` - בדיקה ואימון על תמונות ENA24.
- `results/scan` - תוצאות הסריקה של סרטוני NESTLER, כדי לא להריץ שוב.
- `HANDOFF.md` - מצב הפרויקט, על מה אומן ומה הצעד הבא. `sources.csv` - מקורות הנתונים.
- `zones.json` - אזורי הכביש והשוליים, באחוזים מהתמונה (`[0, 0]` שמאל למעלה, `[100, 100]` ימין למטה).
- `test_*.py` - בדיקות: תנועות מדומות וסרטונים מצוירים.

## הרצה (Python 3.11 ומעלה)
```
pip install -r requirements.txt
python -m unittest -v
python run_video.py grid video.mp4   # יוצר grid.jpg, ממנו קוראים את הנקודות ל-zones.json
python run_video.py run video.mp4    # יוצר out/result.mp4 ו-out/events.csv
```

## התוצאות ב-events.csv
- `alerted_before_road` - התרענו לפני הכביש. `lead_seconds` הוא כמה שניות לפני.
- `missed` - החיה הגיעה לכביש בלי התראה קודמת.
- `started_on_road` - החיה כבר הייתה על הכביש כשהופיעה.
- `alert_no_entry` - התרענו והחיה לא נכנסה. לא תמיד טעות: אולי היא עצרה ברגע האחרון.
- `no_alert` - לא התרענו והיא לא נכנסה.

חיה שהמודל לא זיהה בכלל לא מופיעה בטבלה, ולכן צריך גם לצפות בסרטון ולהשוות.

## מה עדיין לא נבדק
- אין עדיין סרטון של חיה שנכנסת לכביש אמיתי. נבדק על סרטוני שועלים ותנים עם כביש דמיוני (פירוט ב-HANDOFF.md).
- הספים (`--fps`, `--window-seconds`, `--min-approach`, `--confidence`) הם ניחוש וצריך לכייל על וידאו אמיתי.
- MegaDetector מזהה "חיה". את המין מזהה Deepfaune, שמבלבל בין תן לזאב, ולכן שניהם נקראים `jackal/wolf`.

## רכיבים ורישיונות
- [MegaDetector V6](https://github.com/microsoft/MegaDetector), גרסה `MDV6-mit-yolov9-c`: MIT.
- [SPARROW-Engine](https://github.com/microsoft/SPARROW-Engine), מריץ את המודל: MIT.
- [trackers](https://github.com/roboflow/trackers), מעקב: Apache-2.0. [supervision](https://github.com/roboflow/supervision): MIT.

## תוצאות על נתונים אמיתיים (ENA24, 30.12.2026)
```
python train_ena24.py prepare   # מוריד עד 150 תמונות לכל חיה ובונה data/raw/ena24/manifest.csv
python train_ena24.py check     # כמה חיות MegaDetector מוצא
python train_ena24.py train     # מאמן מסווג מינים על BioCLIP-2 ושומר out/species.npz
python train_ena24.py ready     # בודק מסווגים מוכנים, בלי אימון
```
**MegaDetector** (500 תמונות): מצא 87% מכל החיות, עם 5.6 מלבנים מיותרים ל-100 תמונות. כלב 18/19, שועל אדום 32/32,
קויוט 24/24, סוס 10/10, אייל 26/27. מהירות: 8 תמונות בשנייה על 2 ליבות CPU.

**זיהוי המין:**

| חיה | Deepfaune (מוכן) | האימון שלנו |
|---|---|---|
| כלב | 59/60 | 10/15 |
| שועל אדום | 60/60 | 28/43 (שועל אדום ואפור יחד) |
| שועל אפור (לא חי בישראל) | 31/60 | |
| סוס | 60/60 | לא נבדק, לא היו סוסים בקבוצת הבדיקה |

הבדיקות לא נעשו על אותן תמונות בדיוק. הדיוק הממוצע של האימון שלנו היה 75%, וזה מספר אופטימי: ל-ENA24 אין מידע על המצלמות,
ולכשליש מתמונות הבדיקה יש תמונה כמעט זהה באימון. לא ידוע אם המודלים המוכנים אומנו גם הם על ENA24.

**מודלים מוכנים שמכסים את החיות שלנו:** `deepfaune-europe-v1-5` (CC-BY-SA-4.0): כלב, תן זהוב, שועל, חזיר בר, פרה, סוס.
`iran` (CC-BY-NC-SA-4.0, לא מסחרי): אנטילופה, גמל, סוס, שועל, זאב/תן. הוא לא מכיר כלב וקורא לו בשמות אחרים.
חזיר בר, פרה, גמל וצבי עוד לא נבדקו. Deepfaune מחובר ל-`run_video.py`.

ב-`third_party/megadetector` יש העתק של קוד MegaDetector, בלי משקולות.
