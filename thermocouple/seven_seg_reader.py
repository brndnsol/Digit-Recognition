"""
seven_seg_reader.py
────────────────────────────────────────────────────────────
Universal 7-Segment Bitmap Decoder
Thesis: Microcontroller-Based Datalogger with Cloud Database
        for Internal Combustion Engine Testing

Design principle:
    All coordinates are stored as fractions of image dimensions,
    not absolute pixel values. This makes the config valid for
    any image size as long as the crop is consistently framed
    around the digit area — which the calibration guide box
    in the webapp enforces.

    At runtime, fractions are converted to pixels once using
    the actual image dimensions, then digit cells are decoded
    directly at those locations. No projection, no gap detection,
    no dynamic column finding.

Calibration workflow (one-time per instrument):
    1. Mount camera, open webapp calibration mode
    2. Position instrument until digits fill the guide box
    3. Lock camera physically
    4. Take calibration photo, crop to digit area only
    5. Run: python seven_seg_reader.py <image> <instrument> --debug
    6. Verify all digits decode correctly
    7. Fractions are now valid for all future readings

Usage:
    python seven_seg_reader.py <image_path> <instrument> [--debug]
────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
import sys

# ─────────────────────────────────────────────────────────
#  SEGMENT LOOKUP TABLE
#
#   ─ a ─
#  |     |
#  f     b
#  |     |
#   ─ g ─
#  |     |
#  e     c
#  |     |
#   ─ d ─
#
#  Pattern order: (a, b, c, d, e, f, g)
# ─────────────────────────────────────────────────────────
SEGMENT_MAP = {
    (1,1,1,1,1,1,0): '0',
    (0,1,1,0,0,0,0): '1',
    (1,1,0,1,1,0,1): '2',
    (1,1,1,1,0,0,1): '3',
    (0,1,1,0,0,1,1): '4',
    (1,0,1,1,0,1,1): '5',
    (1,0,1,1,1,1,1): '6',
    (1,1,1,0,0,0,0): '7',
    (1,1,1,1,1,1,1): '8',
    (1,1,1,1,0,1,1): '9',
}

# ─────────────────────────────────────────────────────────
#  ROI DEFINITIONS
#  (y_start, y_end, x_start, x_end) — fractions of digit cell
#  These never change regardless of instrument or image size.
# ─────────────────────────────────────────────────────────
ROI_DEFS = {
    'a': (0.00, 0.14, 0.10, 0.90),   # top bar
    'b': (0.05, 0.50, 0.60, 1.00),   # top-right
    'c': (0.50, 0.95, 0.60, 1.00),   # bottom-right
    'd': (0.86, 1.00, 0.10, 0.90),   # bottom bar
    'e': (0.50, 0.95, 0.00, 0.40),   # bottom-left
    'f': (0.05, 0.50, 0.00, 0.40),   # top-left
    'g': (0.43, 0.57, 0.10, 0.90),   # middle bar
}

# ─────────────────────────────────────────────────────────
#  INSTRUMENT CONFIGURATIONS
#
#  All coordinates are fractions of image dimensions.
#  Converted to pixels at runtime using actual image size.
#
#  Each instrument defines one or more ROWS.
#  Each row specifies:
#    y1_frac, y2_frac  : top and bottom of digit row
#                        as fractions of image height
#    label             : name for this reading
#    decimal_after     : insert '.' after digit index N (0-based). -1 = none.
#    digit_fractions   : list of (x1, x2) per digit
#                        as fractions of image width
#
#  Shared per instrument:
#    binary_thresh     : grayscale cutoff for segment detection
#    inv               : True  = dark segments on light background
#                        False = light segments on dark background
#    segment_thresh    : lit-pixel ratio to call a segment ON
#
#  Input image must be cropped to the digit area only —
#  no labels, no bezel, no unit text.
# ─────────────────────────────────────────────────────────
INSTRUMENT_CONFIGS = {

    "fluke_971": {
        # Fluke 971 Temperature & Humidity Meter
        # Tight crop — digit area only, no bezel
        # Calibrated from: fcropped1.jpg (684x635)
        # Expected: 83.6 %RH, 25.4 °C
        # ROIs defined explicitly for Fluke 971 font geometry:
        #   a, d: do not own right corner — x2 trimmed to 0.70
        #   b, f: upper half shorter than lower — y1/y2 shifted up
        #   g:    middle bar sits above centre — shifted up
        #   e:    lower half shorter — y2 trimmed
        "binary_thresh":  None,   # Otsu auto-detection
        "inv":            True,
        "segment_thresh": 0.33,
        "rois": {
            'a': (0.00, 0.14, 0.10, 0.70),
            'b': (0.01, 0.44, 0.60, 1.00),
            'c': (0.50, 0.95, 0.60, 1.00),
            'd': (0.86, 1.00, 0.10, 0.70),
            'e': (0.50, 0.89, 0.00, 0.40),
            'f': (0.01, 0.44, 0.00, 0.40),
            'g': (0.40, 0.54, 0.10, 0.90),
        },
        "rows": [
            {
                "y1_frac": 0.02, "y2_frac": 0.50,
                "label": "humidity_pct",
                "decimal_after": 1,
                "digit_fractions": [(0.02, 0.25), (0.30, 0.51), (0.56, 0.78)],
            },
            {
                "y1_frac": 0.52, "y2_frac": 0.98,
                "label": "temperature_c",
                "decimal_after": 1,
                "digit_fractions": [(0.21, 0.44), (0.48, 0.71), (0.75, 0.98)],
            },
        ],
    },

    "sound_meter": {
        # Fluke 945 Sound Meter
        # Single row, 3 digits, format: XX.X dBA
        # Glare blotch between digits 2 and 3 — excluded by fraction spacing
        # Calibrated from: smcropped.jpg (718x495)
        "binary_thresh":  None,   # Otsu auto-detection (manual: 25)
        "inv":            True,
        "segment_thresh": 0.27,
        "rows": [
            {
                "y1_frac": 0.030, "y2_frac": 0.960,
                "label": "sound_dBA",
                "decimal_after": 1,
                "digit_fractions": [(0.028, 0.286), (0.362, 0.641), (0.710, 0.975)],
            },
        ],
    },

    "thermocouple": {
        # Fluke 52 II Thermometer
        # Two rows: T2 (top, larger digits), T1 (bottom, smaller digits)
        # Key calibration note: y1_frac for each row must be tight to
        # the top of the digits — loose headspace shifts all 7 ROI
        # fractions down, causing segment 'a' to sample empty space.
        # Calibrated from: tccropped1.jpg (809x835)
        "binary_thresh":  None,   # Otsu auto-detection (manual: 40)
        "inv":            True,
        "segment_thresh": 0.33,
        "rois": {
            'a': (0.00, 0.14, 0.10, 0.70),
            'b': (0.01, 0.44, 0.60, 1.00),
            'c': (0.50, 0.95, 0.60, 1.00),
            'd': (0.86, 1.00, 0.10, 0.70),
            'e': (0.50, 0.89, 0.00, 0.40),
            'f': (0.01, 0.44, 0.00, 0.40),
            'g': (0.40, 0.54, 0.10, 0.90),
        },
        "rows": [
            {
                "y1_frac": 0.000, "y2_frac": 0.527,
                "label": "T2_degC",
                "decimal_after": 1,
                "digit_fractions": [(0.017, 0.277), (0.346, 0.606), (0.679, 0.938)],
            },
            {
                "y1_frac": 0.656, "y2_frac": 1.000,
                "label": "T1_degC",
                "decimal_after": 1,
                "digit_fractions": [(0.377, 0.556), (0.587, 0.766), (0.810, 0.989)],
            },
        ],
    },
}


# ─────────────────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────────────────

def preprocess(img, thresh, inv):
    """
    Grayscale + binary threshold.
    If thresh is None, Otsu's method is used to find the optimal
    threshold automatically from the image histogram.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flag = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
    if thresh is None:
        otsu_val, binary = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        return binary, otsu_val
    _, binary = cv2.threshold(gray, thresh, 255, flag)
    return binary, thresh


# ─────────────────────────────────────────────────────────
#  DECODE A SINGLE DIGIT CELL
# ─────────────────────────────────────────────────────────

def decode_digit(binary, segment_thresh, rois=None):
    """
    Sample 7 ROI regions within the digit cell binary image.
    rois: dict of segment → (y1,y2,x1,x2). If None, uses global ROI_DEFS.
    Returns (character, ratios dict, pattern tuple).
    """
    h, w    = binary.shape
    rois    = rois or ROI_DEFS
    ratios  = {}
    for seg, (y1, y2, x1, x2) in rois.items():
        roi = binary[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
        ratios[seg] = np.sum(roi > 127) / roi.size if roi.size > 0 else 0.0

    pattern = tuple(1 if ratios[s] > segment_thresh else 0 for s in 'abcdefg')
    ch      = SEGMENT_MAP.get(pattern, '?')
    return ch, ratios, pattern


# ─────────────────────────────────────────────────────────
#  SANITY CHECK
# ─────────────────────────────────────────────────────────

def sanity_check(value, label):
    """
    Flag any reading containing '?' as invalid.
    In production this triggers an alert to the operator
    indicating possible calibration drift or image quality issue.
    """
    if '?' in str(value):
        print(f"[WARN] '{label}' contains unrecognized digit(s): '{value}'")
        print(f"[WARN] Possible causes: camera moved, poor lighting, "
              f"or digit_fractions need recalibration.")
        return False
    return True


# ─────────────────────────────────────────────────────────
#  MAIN — READ DISPLAY
# ─────────────────────────────────────────────────────────

def read_display(image_path, instrument, debug=False):
    """
    Runtime pipeline:
      load image → threshold
      → for each row:
          convert y fractions → pixel row bounds
          convert digit fractions → pixel column bounds
          decode each digit cell
          insert decimal point
      → sanity check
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

    h, w            = img.shape[:2]
    binary, thresh_used = preprocess(img, cfg["binary_thresh"], cfg["inv"])
    if cfg["binary_thresh"] is None:
        print(f"[INFO] '{instrument}': Otsu binary_thresh={thresh_used:.0f}")

    results = {}

    for row_cfg in cfg["rows"]:
        label = row_cfg["label"]
        dec   = row_cfg["decimal_after"]
        fracs = row_cfg.get("digit_fractions")

        if not fracs:
            raise ValueError(
                f"'{instrument}' / '{label}' has no digit_fractions defined. "
                f"Run calibration first."
            )

        # Convert fractions to pixels using actual image dimensions
        ry1  = int(row_cfg["y1_frac"] * h)
        ry2  = int(row_cfg["y2_frac"] * h)
        cols = [(int(x1 * w), int(x2 * w)) for x1, x2 in fracs]

        row_bin = binary[ry1:ry2, :]

        print(f"[INFO] '{instrument}' / '{label}': "
              f"image={w}x{h}  row=({ry1},{ry2})  cols={cols}")

        if debug:
            _save_binary_debug(row_bin, instrument, label)
            _save_detection_debug(img[ry1:ry2, :], cols, instrument, label)

        inst_rois = cfg.get("rois", ROI_DEFS)
        digits = ""
        for i, (cx1, cx2) in enumerate(cols):
            dig_bin         = row_bin[:, cx1:cx2]
            ch, ratios, pat = decode_digit(dig_bin, cfg["segment_thresh"], inst_rois)
            digits         += ch

            if debug:
                _save_roi_debug(dig_bin, i, ratios, pat, instrument, label, inst_rois)
                print(f"  Digit {i}: ({cx1},{cx2}) pattern={pat} → '{ch}'")
                for s in 'abcdefg':
                    state = "ON " if pat['abcdefg'.index(s)] else "off"
                    print(f"    {s}: {state}  ratio={ratios[s]:.3f}")

        value = (digits[:dec+1] + '.' + digits[dec+1:]) if dec >= 0 else digits
        sanity_check(value, label)
        results[label] = value
        print(f"[RESULT] {instrument} / {label}: {value}")

    return results


# ─────────────────────────────────────────────────────────
#  DEBUG HELPERS
# ─────────────────────────────────────────────────────────

COLORS = {
    'a': (255, 80,  80), 'b': (80,  255, 80), 'c': (80,  80,  255),
    'd': (255, 255, 0),  'e': (0,   255, 255), 'f': (255, 0,   255),
    'g': (200, 200, 200),
}

def _save_binary_debug(binary_row, instrument, label):
    """Save the full preprocessed binary row before digit cropping."""
    path = f"debug_{instrument}_{label}_binary.png"
    cv2.imwrite(path, binary_row)
    print(f"  [DEBUG] Saved {path}")

def _save_detection_debug(color_row, cols, instrument, label):
    """Save image showing digit column boxes on the row."""
    dbg = color_row.copy()
    h   = color_row.shape[0]
    for i, (cx1, cx2) in enumerate(cols):
        cv2.rectangle(dbg, (cx1, 0), (cx2, h), (0, 255, 0), 2)
        cv2.putText(dbg, f"D{i}", (cx1+4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    path = f"debug_{instrument}_{label}_detection.png"
    cv2.imwrite(path, dbg)
    print(f"  [DEBUG] Saved {path}")

def _save_roi_debug(binary, index, ratios, pattern, instrument, label, rois=None):
    """Save scaled digit cell with each segment ROI box labelled."""
    rois  = rois or ROI_DEFS
    h, w  = binary.shape
    scale = 4
    dbg   = cv2.resize(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
                       (w*scale, h*scale), interpolation=cv2.INTER_NEAREST)
    for seg, (y1, y2, x1, x2) in rois.items():
        on       = pattern['abcdefg'.index(seg)]
        ry1, ry2 = int(y1*h*scale), int(y2*h*scale)
        rx1, rx2 = int(x1*w*scale), int(x2*w*scale)
        cv2.rectangle(dbg, (rx1, ry1), (rx2, ry2), COLORS[seg], 2 if on else 1)
        cv2.putText(dbg, f"{seg}={'ON' if on else 'of'} {ratios[seg]:.2f}",
                    (rx1+2, ry1+14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, COLORS[seg], 1)
    path = f"debug_{instrument}_{label}_digit_{index}.png"
    cv2.imwrite(path, dbg)
    print(f"  [DEBUG] Saved {path}")


# ─────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python seven_seg_reader.py <image_path> <instrument> [--debug]")
        print(f"       Instruments: {list(INSTRUMENT_CONFIGS.keys())}")
        sys.exit(1)

    path       = sys.argv[1]
    instrument = sys.argv[2]
    debug_mode = "--debug" in sys.argv

    readings = read_display(path, instrument, debug_mode)

    print("\n── FINAL READINGS ──────────────────────────")
    for label, value in readings.items():
        valid = "✓" if '?' not in str(value) else "✗ INVALID"
        print(f"  {label:20s}: {value}  {valid}")
    print("────────────────────────────────────────────")
