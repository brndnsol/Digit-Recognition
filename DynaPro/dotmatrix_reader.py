"""
dotmatrix_reader.py
────────────────────────────────────────────────────────────
Dot-Matrix / Proportional-Font Display Reader using Tesseract OCR
Thesis: Microcontroller-Based Datalogger with Cloud Database
        for Internal Combustion Engine Testing

Instruments handled:
    Onosokki FM-3100  — proportional font LCD, high contrast
    DynaPro 2100SXT   — 5×7 dot-matrix LCD

Two preprocessing pipelines are used depending on font type:

  UPSCALE pipeline (Onosokki — proportional font):
    1. Grayscale + binary threshold
    2. Upscale full image 3x (INTER_CUBIC)
       Keeps characters large and sharp for Tesseract
    3. Crop each value region by calibrated fractions
    4. PSM 13 per region, whitelist digits + minus
    5. Insert decimal manually at fixed position

  DOWNSCALE pipeline (DynaPro — dot-matrix font):
    Source: Hermann12, https://stackoverflow.com/a/75741680
            CC BY-SA 4.0, Retrieved 2026-03-08
    1. Grayscale + binary threshold
    2. Downscale full image to scale_pct% (INTER_AREA)
       Merges individual dot-matrix pixels into solid characters
       that Tesseract can recognise
    3. PSM 6 on full downscaled image (no region cropping)
       Tesseract handles multi-row layout automatically
    4. Parse each output line as a separate value
    5. Strip excess characters, insert decimal manually

Design principle:
    All coordinates stored as fractions of image dimensions.
    Same calibration philosophy as seven_seg_reader.py —
    one careful session per instrument with camera locked,
    fractions valid for all future readings.

Accuracy considerations:
    1. binary_thresh  — grayscale cutoff for text/background
    2. scale_pct      — (downscale only) controls dot merging;
                        too low loses detail, too high keeps dots
                        separate and OCR fails
    3. Region fracs   — (upscale only) tightness and alignment
    4. Skewness       — camera angle; system assumes perpendicular

Calibration workflow (one-time per instrument):
    1. Mount camera, use webapp guide box to frame display
    2. Lock camera physically
    3. Take calibration photo
    4. Run: python dotmatrix_reader.py <image> <instrument> --debug
    5. Verify all values decode correctly
    6. Fractions are valid for all future readings

Usage:
    python dotmatrix_reader.py <image_path> <instrument> [--debug]
    Instruments: onosokki, dynapro

Requires:
    pip install pytesseract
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
#  INSTRUMENT CONFIGURATIONS
#
#  pipeline       — "upscale" or "downscale" (selects preprocessing)
#
#  UPSCALE instruments (proportional font):
#    binary_thresh — grayscale cutoff
#    inv           — True  = dark text on light background
#                    False = light text on dark background
#    upscale_factor — integer scale multiplier (typically 3)
#    regions       — list of value regions, each with:
#        y1_frac, y2_frac  — vertical bounds as fraction of image height
#        x1_frac, x2_frac  — horizontal bounds as fraction of image width
#        label             — name for this reading
#        decimal_after     — digits from right to insert decimal point
#
#  DOWNSCALE instruments (dot-matrix font):
#    binary_thresh — grayscale cutoff
#    inv           — True  = dark text on light background
#                    False = light text on dark background
#    scale_pct     — integer downscale percentage (e.g. 15 = 15%)
#    values        — ordered list of values in display top-to-bottom:
#        label         — name for this reading
#        decimal_after — digits from right to insert decimal point
# ─────────────────────────────────────────────────────────
INSTRUMENT_CONFIGS = {

    "onosokki": {
        # Onosokki FM-3100 Flow Meter
        # Proportional font, black text on white/grey background
        # Calibrated from: fmcropped1.jpg (700×725)
        #   — unit labels ([L/h], [g], [s]) cropped out on right
        #   — left side open to accommodate future larger values
        #
        # NOTE: confirm with AMTEC which values are needed for logging
        # NOTE: confirm whether negative flow readings occur during testing
        "pipeline":      "upscale",
        "binary_thresh": 140,
        "inv":           True,
        "upscale_factor": 3,
        "regions": [
            {
                "y1_frac":       0.066, "y2_frac": 0.255,
                "x1_frac":       0.000, "x2_frac": 1.000,
                "label":         "instant_flow_lph",
                "decimal_after": 2,
            },
            {
                "y1_frac":       0.331, "y2_frac": 0.503,
                "x1_frac":       0.000, "x2_frac": 1.000,
                "label":         "total_flow_g",
                "decimal_after": 2,
            },
            {
                "y1_frac":       0.567, "y2_frac": 0.750,
                "x1_frac":       0.000, "x2_frac": 1.000,
                "label":         "lap_avg_flow_lph",
                "decimal_after": 2,
            },
            {
                "y1_frac":       0.817, "y2_frac": 1.000,
                "x1_frac":       0.000, "x2_frac": 1.000,
                "label":         "lap_time_s",
                "decimal_after": 2,
            },
        ],
    },

    "dynapro": {
        # DynaPro 2100SXT Dynamometer Controller
        # 5×7 dot-matrix font, light text on grey background
        # Calibrated from: Dynacropped6.jpg (755×248)
        #   — crop contains RPM:, Torque:, Power: rows only
        #   — labels left in frame; Tesseract reads number columns
        #     correctly once dots merge via downscaling
        #
        # Downscale approach adapted from:
        #   Hermann12, https://stackoverflow.com/a/75741680
        #   CC BY-SA 4.0, Retrieved 2026-03-08
        #
        # NOTE: confirm with AMTEC whether RS-232/USB port available —
        #       direct data extraction preferred over screen reading
        # NOTE: confirm units for Torque and Power channels
        "pipeline":      "downscale",
        "binary_thresh": 219,
        "inv":           False,
        "scale_pct":     15,
        "values": [
            {"label": "rpm",       "decimal_after": 0},
            {"label": "torque",    "decimal_after": 1},
            {"label": "power",     "decimal_after": 1},
        ],
    },

}


# ─────────────────────────────────────────────────────────
#  DECIMAL INSERTION
#
#  Decimal point is never read by Tesseract — inserted
#  manually at a fixed position from the config.
#
#  Examples (decimal_after=2):
#    '1849'  → '18.49'
#    '-010'  → '-0.10'
#    '--0'   → '-0.0'   (extra minus stripped, digits padded)
#  Examples (decimal_after=0):
#    '1040'  → '1040'
# ─────────────────────────────────────────────────────────
def insert_decimal(raw, decimal_after):
    sign   = '-' if raw.startswith('-') else ''
    digits = re.sub(r'[^0-9]', '', raw)
    if not digits:
        return '?'
    if decimal_after == 0:
        return f"{sign}{digits}"
    if len(digits) <= decimal_after:
        digits = digits.zfill(decimal_after + 1)
    return f"{sign}{digits[:-decimal_after]}.{digits[-decimal_after:]}"


# ─────────────────────────────────────────────────────────
#  UPSCALE PIPELINE — Onosokki (proportional font)
# ─────────────────────────────────────────────────────────

def preprocess_upscale(img, thresh, inv, factor):
    """
    Grayscale → binary threshold → upscale full image.
    Returns upscaled image: dark text on white background.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if inv:
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
        binary    = cv2.bitwise_not(binary)
    else:
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    h, w = binary.shape
    return cv2.resize(binary, (w * factor, h * factor),
                      interpolation=cv2.INTER_CUBIC)


def read_upscale(img, cfg, debug, instrument):
    """
    Upscale pipeline: crop each region, run PSM 13, insert decimal.
    Returns dict of {label: value}.
    """
    orig_h, orig_w = img.shape[:2]
    tess_ready     = preprocess_upscale(
        img, cfg["binary_thresh"], cfg["inv"], cfg["upscale_factor"]
    )
    up_h, up_w = tess_ready.shape

    if debug:
        path = f"debug_{instrument}_binary.png"
        cv2.imwrite(path, tess_ready)
        print(f"  [DEBUG] Saved {path}")

    config  = "--psm 13 -c tessedit_char_whitelist=0123456789-"
    results = {}

    for region in cfg["regions"]:
        label = region["label"]
        ry1 = int(region["y1_frac"] * up_h)
        ry2 = int(region["y2_frac"] * up_h)
        rx1 = int(region["x1_frac"] * up_w)
        rx2 = int(region["x2_frac"] * up_w)
        crop = tess_ready[ry1:ry2, rx1:rx2]

        raw    = pytesseract.image_to_string(
            crop, lang="eng", config=config
        ).strip()
        parsed = insert_decimal(raw, region["decimal_after"])

        print(f"[INFO] '{instrument}' / '{label}': "
              f"image={orig_w}x{orig_h}  "
              f"region=y({ry1},{ry2}) x({rx1},{rx2})  "
              f"raw='{raw}'")

        if debug:
            _save_debug_region_upscale(
                img, (ry1, ry2, rx1, rx2), up_h, up_w, instrument, label
            )
            _save_debug_crop(crop, parsed, instrument, label)

        _sanity_check(parsed, label)
        results[label] = parsed
        print(f"[RESULT] {instrument} / {label}: {parsed}")

    return results


# ─────────────────────────────────────────────────────────
#  DOWNSCALE PIPELINE — DynaPro (dot-matrix font)
#
#  Downscaling merges individual dot-matrix pixels into
#  solid characters readable by Tesseract.
#  Approach adapted from Hermann12:
#    https://stackoverflow.com/a/75741680, CC BY-SA 4.0
# ─────────────────────────────────────────────────────────

def preprocess_downscale(img, thresh, inv, scale_pct):
    """
    Grayscale → binary threshold → downscale full image.
    Returns downscaled image: dark text on white background.
    Downscaling merges dot-matrix pixel grid into solid chars.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if inv:
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
        binary    = cv2.bitwise_not(binary)
    else:
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    h, w = binary.shape
    sw   = int(w * scale_pct / 100)
    sh   = int(h * scale_pct / 100)
    return cv2.resize(binary, (sw, sh), interpolation=cv2.INTER_AREA)


def read_downscale(img, cfg, debug, instrument):
    """
    Downscale pipeline: run PSM 6 on full image, parse each
    output line as a separate value, insert decimal.
    Returns dict of {label: value}.
    """
    orig_h, orig_w = img.shape[:2]
    tess_ready     = preprocess_downscale(
        img, cfg["binary_thresh"], cfg["inv"], cfg["scale_pct"]
    )

    if debug:
        path = f"debug_{instrument}_binary.png"
        cv2.imwrite(path, tess_ready)
        print(f"  [DEBUG] Saved {path}")

    config = "--psm 6 --oem 3 -c tessedit_char_whitelist=0123456789.-"
    raw    = pytesseract.image_to_string(tess_ready, config=config).strip()
    lines  = [l.strip() for l in raw.split('\n') if l.strip()]

    print(f"[INFO] '{instrument}': "
          f"image={orig_w}x{orig_h}  "
          f"raw='{raw.replace(chr(10), ' / ')}'")

    results = {}
    for i, val_cfg in enumerate(cfg["values"]):
        label = val_cfg["label"]
        if i < len(lines):
            parsed = insert_decimal(lines[i], val_cfg["decimal_after"])
        else:
            parsed = '?'
        _sanity_check(parsed, label)
        results[label] = parsed
        print(f"[RESULT] {instrument} / {label}: {parsed}")

    return results


# ─────────────────────────────────────────────────────────
#  SANITY CHECK
# ─────────────────────────────────────────────────────────

def _sanity_check(value, label):
    if value == '?':
        print(f"[WARN] '{label}' could not be parsed.")
        print(f"[WARN] Possible causes: camera moved, poor lighting, "
              f"or calibration needs updating.")
        return False
    return True


# ─────────────────────────────────────────────────────────
#  DEBUG HELPERS
# ─────────────────────────────────────────────────────────

def _save_debug_region_upscale(img, bounds, up_h, up_w, instrument, label):
    """Draw region box on original image scaled back from upscaled coords."""
    ry1, ry2, rx1, rx2 = bounds
    orig_h, orig_w = img.shape[:2]
    ox1 = int(rx1 / up_w * orig_w)
    ox2 = int(rx2 / up_w * orig_w)
    oy1 = int(ry1 / up_h * orig_h)
    oy2 = int(ry2 / up_h * orig_h)
    dbg = img.copy()
    cv2.rectangle(dbg, (ox1, oy1), (ox2, oy2), (0, 255, 0), 2)
    cv2.putText(dbg, label, (ox1+4, oy1+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    path = f"debug_{instrument}_{label}_region.png"
    cv2.imwrite(path, dbg)
    print(f"  [DEBUG] Saved {path}")

def _save_debug_crop(crop, parsed, instrument, label):
    """Save the preprocessed crop fed to Tesseract."""
    dbg = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    cv2.putText(dbg, f"-> '{parsed}'", (4, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 200, 0) if parsed != '?' else (0, 0, 255), 2)
    path = f"debug_{instrument}_{label}_crop.png"
    cv2.imwrite(path, dbg)
    print(f"  [DEBUG] Saved {path}")


# ─────────────────────────────────────────────────────────
#  MAIN — READ DISPLAY
# ─────────────────────────────────────────────────────────

def read_display(image_path, instrument, debug=False):
    """
    Runtime pipeline:
      load image → select pipeline from config
      → upscale:   crop regions → PSM 13 per region
      → downscale: full image   → PSM 6, parse lines
      → insert decimal, sanity check
      → return dict of {label: value}
    """
    if instrument not in INSTRUMENT_CONFIGS:
        raise ValueError(
            f"Unknown instrument '{instrument}'. "
            f"Available: {list(INSTRUMENT_CONFIGS.keys())}"
        )

    cfg = INSTRUMENT_CONFIGS[instrument]

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    pipeline = cfg["pipeline"]

    if pipeline == "upscale":
        return read_upscale(img, cfg, debug, instrument)
    elif pipeline == "downscale":
        return read_downscale(img, cfg, debug, instrument)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}' for '{instrument}'.")


# ─────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python dotmatrix_reader.py <image_path> <instrument> [--debug]")
        print(f"       Instruments: {list(INSTRUMENT_CONFIGS.keys())}")
        sys.exit(1)

    path       = sys.argv[1]
    instrument = sys.argv[2]
    debug_mode = "--debug" in sys.argv

    readings = read_display(path, instrument, debug_mode)

    print("\n── FINAL READINGS ──────────────────────────")
    for label, value in readings.items():
        valid = "✓" if value != '?' else "✗ INVALID"
        print(f"  {label:25s}: {value}  {valid}")
    print("────────────────────────────────────────────")
