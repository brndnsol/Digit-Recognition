"""
onosokki_reader.py
────────────────────────────────────────────────────────────
OnoSokki FM-3100 Flow Meter — Lap Avg Flow Reader
Thesis: Microcontroller-Based Datalogger with Cloud Database
        for Internal Combustion Engine Testing

Target value: Lap Avg Flow [L/h]

Pipeline:
    1. Grayscale
    2. Otsu threshold      — adapts to ambient lighting at AMTEC,
                             no hardcoded threshold value needed
    3. Crop right to 83%   — removes unit labels [L/h], [g], [s]
                             without clipping any digits
    4. Crop left 50%       — removes label column (S1 badges,
                             "Instant Flow", "Lap Avg Flow", etc.)
                             leaving only the numbers column
    5. PSM 4 OCR           — single column of variable-size text;
                             preserves top-to-bottom row order
    6. Extract index [2]   — display always shows 4 rows in fixed order:
                             [0] Instant Flow
                             [1] Total Flow
                             [2] Lap Avg Flow  ← target
                             [3] Lap Time
    7. Plausibility check  — validates against VALUE_MIN / VALUE_MAX

Design notes:
    - No keyword anchoring needed — label column is cropped out entirely
    - Decimal point is read directly by Tesseract; no manual insertion
    - Camera does not need to be fixed to an exact position;
      Otsu and full-column OCR tolerate reasonable framing variation
    - Crop fractions are horizontal only; full height is always preserved

Calibrated from:
    onosokki1.jpg   (1775x883)
    onocropped2.jpg (1465x741)

Usage:
    python onosokki_reader.py <image_path> [--debug]

Requires:
    pip install pytesseract opencv-python
    apt install tesseract-ocr
────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
import sys
import re

try:
    import pytesseract
except ImportError:
    print("[ERROR] pytesseract not installed. Run: pip install pytesseract")
    sys.exit(1)


# ─────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────
INSTRUMENT   = "onosokki"
TARGET_LABEL = "lap_avg_flow_lph"

# Index of Lap Avg Flow in the numbers column (0-based, top to bottom):
#   [0] Instant Flow
#   [1] Total Flow
#   [2] Lap Avg Flow  ← target
#   [3] Lap Time
LAP_AVG_INDEX = 2

# Horizontal crop fractions (applied sequentially):
#   Step 1 — keep left 83%: removes unit labels on the right
#   Step 2 — keep right 50%: removes label column on the left
CROP_RIGHT_FRAC = 0.83
CROP_LEFT_FRAC  = 0.50

# Plausibility bounds for Lap Avg Flow [L/h].
# Values outside this range are rejected as OCR errors.
VALUE_MIN =   0.0
VALUE_MAX = 999.99


# ─────────────────────────────────────────────────────────
#  PREPROCESSING
#  Grayscale → Otsu threshold → double crop
# ─────────────────────────────────────────────────────────
def preprocess(img, debug):
    """
    1. Grayscale + Otsu threshold — adaptive, no hardcoded value.
    2. Crop right to CROP_RIGHT_FRAC — strips unit labels.
    3. Crop left CROP_LEFT_FRAC  — strips label column,
       leaves numbers column only.
    Returns binary image ready for Tesseract.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Step 1 — remove unit labels from the right
    h, w = binary.shape
    binary = binary[:, :int(w * CROP_RIGHT_FRAC)]

    # Step 2 — remove label column from the left
    h, w = binary.shape
    binary = binary[:, int(w * CROP_LEFT_FRAC):]

    if debug:
        path = f"debug_{INSTRUMENT}_preprocessed.png"
        cv2.imwrite(path, binary)
        print(f"  [DEBUG] Saved {path}  "
              f"(final size: {binary.shape[1]}x{binary.shape[0]})")

    return binary


# ─────────────────────────────────────────────────────────
#  OCR — Numbers column, PSM 4
# ─────────────────────────────────────────────────────────
def run_ocr(binary, debug):
    """
    PSM 4: single column of variable-size text.
    Preserves top-to-bottom row order — no keyword anchoring needed.
    No character whitelist: Tesseract reads digits and decimal freely.
    """
    config = "--psm 4 --oem 3"
    raw = pytesseract.image_to_string(binary, lang="eng", config=config).strip()
    if debug:
        print(f"  [DEBUG] Full OCR output:\n{'-'*40}")
        print(raw)
        print(f"{'-'*40}")
    return raw


# ─────────────────────────────────────────────────────────
#  PARSING — positional index extraction
# ─────────────────────────────────────────────────────────
def extract_lap_avg_flow(raw, debug):
    """
    1. Split OCR output into non-empty lines.
    2. Extract first valid float from each line.
    3. Return the float at LAP_AVG_INDEX.
    4. Validate against VALUE_MIN / VALUE_MAX.
    Returns value as string, or '?' on failure.
    """
    lines = [l.strip() for l in raw.split('\n') if l.strip()]

    if debug:
        print(f"  [DEBUG] OCR lines:")
        for i, line in enumerate(lines):
            print(f"    [{i}] '{line}'")

    float_pattern = re.compile(r'-?\d+\.\d+|-?\d+')

    # Extract first valid float from each line
    values = []
    for line in lines:
        line = line.replace(" ", "")   # collapse spaced digits e.g. "2 . 2 6" → "2.26"
        match = float_pattern.search(line)
        if match:
            values.append(match.group())

    if debug:
        print(f"  [DEBUG] Extracted values: {values}")

    if len(values) <= LAP_AVG_INDEX:
        print(f"[WARN] Expected at least {LAP_AVG_INDEX + 1} values, "
              f"got {len(values)}.")
        print(f"[WARN] Possible causes: camera framing too tight, "
              f"poor contrast, or a display row was missed by Tesseract.")
        return '?'

    raw_val = values[LAP_AVG_INDEX]

    try:
        val = float(raw_val)
        if not (VALUE_MIN <= val <= VALUE_MAX):
            print(f"[WARN] Value {val} outside plausibility range "
                  f"[{VALUE_MIN}, {VALUE_MAX}] — rejected.")
            return '?'
        return str(round(val, 4))
    except ValueError:
        print(f"[WARN] Could not convert '{raw_val}' to float.")
        return '?'


# ─────────────────────────────────────────────────────────
#  SANITY CHECK
# ─────────────────────────────────────────────────────────
def _sanity_check(value, label):
    if value == '?':
        print(f"[WARN] '{label}' could not be parsed.")
        print(f"[WARN] Check: camera framing, lighting, "
              f"Tesseract installation, or VALUE_MIN/VALUE_MAX bounds.")
        return False
    return True


# ─────────────────────────────────────────────────────────
#  MAIN — READ DISPLAY
# ─────────────────────────────────────────────────────────
def read_display(image_path, debug=False):
    """
    Full pipeline:
      load image → Otsu threshold → double crop (right 83%, left 50%)
      → PSM 4 OCR → extract index [2] → validate
    Returns dict {TARGET_LABEL: value}.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    orig_h, orig_w = img.shape[:2]
    print(f"[INFO] Loaded '{image_path}' ({orig_w}x{orig_h})")

    binary = preprocess(img, debug)
    raw    = run_ocr(binary, debug)
    value  = extract_lap_avg_flow(raw, debug)

    _sanity_check(value, TARGET_LABEL)
    print(f"[RESULT] {INSTRUMENT} / {TARGET_LABEL}: {value}")

    return {TARGET_LABEL: value}


# ─────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python onosokki_reader.py <image_path> [--debug]")
        sys.exit(1)

    path       = sys.argv[1]
    debug_mode = "--debug" in sys.argv

    readings = read_display(path, debug_mode)

    print("\n── FINAL READINGS ──────────────────────────")
    for label, value in readings.items():
        valid = "✓" if value != '?' else "✗ INVALID"
        print(f"  {label:25s}: {value}  {valid}")
    print("────────────────────────────────────────────")
