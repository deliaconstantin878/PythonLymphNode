from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# -------------------------
# Shape features
# -------------------------

@dataclass
class ShapeFeatures:
    area_px: float
    long_axis_px: float
    short_axis_px: float
    solbiati_index: float          # long/short
    short_long_ratio: float        # short/long
    circularity: float
    shape_variability: float       # 0..1 (1-IOU cu elipsa)
    contour_sharpness: float       # 0..1 aprox


def mask_to_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """Returnează cel mai mare contur extern din mască."""
    if mask is None:
        return None
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def contour_sharpness_metric(gray: np.ndarray, mask: np.ndarray, step: int = 12, band: int = 6) -> float:
    if gray is None or mask is None:
        return 0.0

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    cnt = mask_to_contour(mask)
    if cnt is None or len(cnt) < 20:
        return 0.0

    pts = cnt.squeeze(1)  # Nx2
    h, w = gray.shape[:2]
    vals = []

    for i in range(0, len(pts), step):
        p = pts[i]
        p_prev = pts[(i - 1) % len(pts)]
        p_next = pts[(i + 1) % len(pts)]

        t = (p_next - p_prev).astype(np.float32)
        norm = np.linalg.norm(t) + 1e-6
        t /= norm

        # normal vector
        n = np.array([-t[1], t[0]], dtype=np.float32)

        inside_pts = []
        outside_pts = []
        for d in range(1, band + 1):
            pi = p - n * d
            po = p + n * d
            xi, yi = int(round(pi[0])), int(round(pi[1]))
            xo, yo = int(round(po[0])), int(round(po[1]))
            if 0 <= xi < w and 0 <= yi < h:
                inside_pts.append(gray[yi, xi])
            if 0 <= xo < w and 0 <= yo < h:
                outside_pts.append(gray[yo, xo])

        if inside_pts and outside_pts:
            diff = abs(float(np.mean(inside_pts)) - float(np.mean(outside_pts))) / 255.0
            vals.append(diff)

    return float(np.mean(vals)) if vals else 0.0


def compute_shape_features(gray: np.ndarray, mask: np.ndarray) -> Optional[ShapeFeatures]:
    if gray is None or mask is None:
        return None

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    cnt = mask_to_contour(mask)
    if cnt is None:
        return None

    area = float(cv2.contourArea(cnt))

    rect = cv2.minAreaRect(cnt)
    (rw, rh) = rect[1]
    long_axis = float(max(rw, rh))
    short_axis = float(min(rw, rh))

    solbiati = long_axis / (short_axis + 1e-6)
    short_long = short_axis / (long_axis + 1e-6)

    per = float(cv2.arcLength(cnt, True))
    circularity = float(4.0 * np.pi * area / ((per * per) + 1e-6))

    # 1 - IoU cu elipsa potrivită (cât de mult deviază de la formă eliptică)
    shape_var = 0.0
    if len(cnt) >= 5:
        ellipse = cv2.fitEllipse(cnt)
        ell_mask = np.zeros_like((mask > 0).astype(np.uint8), dtype=np.uint8)
        cv2.ellipse(ell_mask, ellipse, 1, -1)

        m = (mask > 0)
        inter = np.logical_and(m, ell_mask > 0).sum()
        union = np.logical_or(m, ell_mask > 0).sum()
        iou = inter / (union + 1e-6)
        shape_var = float(1.0 - iou)

    sharp = contour_sharpness_metric(gray, mask)

    return ShapeFeatures(
        area_px=area,
        long_axis_px=long_axis,
        short_axis_px=short_axis,
        solbiati_index=solbiati,
        short_long_ratio=short_long,
        circularity=circularity,
        shape_variability=shape_var,
        contour_sharpness=sharp,
    )


def hil_presence_score(gray: np.ndarray, mask: np.ndarray) -> float:

    if gray is None or mask is None:
        return 0.0
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    m = (mask > 0).astype(np.uint8)
    if m.sum() < 50:
        return 0.0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    core = cv2.erode(m, k, iterations=1)
    ring = (m > 0) & (core == 0)

    core_vals = gray[core > 0]
    ring_vals = gray[ring > 0]
    if len(core_vals) < 20 or len(ring_vals) < 20:
        return 0.0

    return float(core_vals.mean() / (ring_vals.mean() + 1e-6))


# -------------------------
# Doppler (Algorithm 2/3 style)
# -------------------------

def doppler_vascularity_ratio(bgr: np.ndarray, mask: np.ndarray) -> float:
    """
    % pixeli colorați în interiorul măștii, conform articolului:
    - conversie HSV
    - considerăm "colorat" orice pixel cu (S>=1, V>=1) (adică nu e gri/negru)
    """
    if bgr is None or mask is None:
        return 0.0

    ln = (mask > 0)
    if ln.sum() == 0:
        return 0.0

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    colored = (s >= 1) & (v >= 1) & ln
    return float(100.0 * colored.sum() / (ln.sum() + 1e-6))


def doppler_vascularity_position(bgr: np.ndarray, mask: np.ndarray) -> float:

    if bgr is None or mask is None:
        return 0.0

    ln = (mask > 0)
    ys, xs = np.where(ln)
    if len(xs) < 50:
        return 0.0
    cx, cy = xs.mean(), ys.mean()

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    colored = (s >= 1) & (v >= 1) & ln

    yc, xc = np.where(colored)
    if len(xc) < 5:
        return 0.0

    dist_color = np.sqrt((xc - cx) ** 2 + (yc - cy) ** 2).mean()

    cnt = mask_to_contour(mask)
    if cnt is None:
        return 0.0
    pts = cnt.squeeze(1).astype(np.float32)
    dist_cont = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2).mean()

    return float(dist_color / (dist_cont + 1e-6))


def doppler_vascularity_pos(bgr: np.ndarray, mask: np.ndarray) -> float:
    return doppler_vascularity_position(bgr, mask)


# -------------------------
# Elastography (split-view) utilities
# -------------------------

def _remove_color_scale_from_colormask(color_mask: np.ndarray) -> np.ndarray:
    """
    Heuristic pentru a elimina bara de culori (color scale) care apare frecvent pe margini.
    Căutăm o bandă îngustă de coloane cu densitate foarte mare de pixeli colorați și o anulăm.
    """
    if color_mask is None:
        return color_mask

    h, w = color_mask.shape[:2]
    col_ratio = (color_mask > 0).mean(axis=0)  # ratio pe coloană
    thr = 0.35  # dacă >35% din pixeli pe o coloană sunt colorați, probabil e colorbar
    hot = col_ratio > thr

    if not hot.any():
        return color_mask

    idx = np.where(hot)[0]

    segments = []
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
        else:
            segments.append((start, prev))
            start = i
            prev = i
    segments.append((start, prev))

    best = None
    best_score = -1
    for a, b in segments:
        width = b - a + 1
        if width > int(0.15 * w):  # colorbar e de obicei îngust
            continue
        score = width
        if score > best_score:
            best_score = score
            best = (a, b)

    if best is None:
        return color_mask

    a, b = best
    cleaned = color_mask.copy()
    cleaned[:, a:b + 1] = 0
    return cleaned


def detect_ultrasound_region(bgr: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Detectează regiunea principală a imaginii US (fără margini negre).
    Returnează (x, y, w, h).
    """
    if bgr is None:
        return (0, 0, 0, 0)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.blur(gray, (5, 5))

    _, bw = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        h, w = gray.shape[:2]
        return (0, 0, w, h)

    areas = stats[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    x = int(stats[i, cv2.CC_STAT_LEFT])
    y = int(stats[i, cv2.CC_STAT_TOP])
    w = int(stats[i, cv2.CC_STAT_WIDTH])
    h = int(stats[i, cv2.CC_STAT_HEIGHT])
    return (x, y, w, h)


def detect_colored_region_side(bgr: np.ndarray, us_bbox: Optional[Tuple[int, int, int, int]] = None) -> str:
    """
    Determină dacă regiunea cu mai mulți pixeli colorați (elastogramă) este în stânga sau dreapta.
    """
    if bgr is None:
        return "right"

    h_img, w_img = bgr.shape[:2]
    if us_bbox is None:
        us_bbox = (0, 0, w_img, h_img)
    x, y, w, h = us_bbox

    crop = bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return "right"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Pixeli "colorați": S/V > 10 (range tipic din descriere)
    color_mask = cv2.inRange(hsv, (0, 10, 10), (180, 255, 255))
    color_mask = _remove_color_scale_from_colormask(color_mask)

    half = w // 2
    left_count = int((color_mask[:, :half] > 0).sum())
    right_count = int((color_mask[:, half:] > 0).sum())

    return "left" if left_count > right_count else "right"


def translate_mask_to_elasto(bgr: np.ndarray, mask_full: np.ndarray):
    """
    Traduce masca LN din partea B-mode în partea elastogramă (split view):
    - detectăm regiunea US (bbox)
    - detectăm pe ce parte este zona colorată (elasto)
    - translatarea măștii cu +/- width/2 (în interiorul bbox US)
    - crop pe jumătatea elasto

    Returnează:
      - elasto_img (BGR): jumătatea colorată (crop)
      - mask_in_elasto (uint8 0/1): masca LN în coordonatele elasto_img
      - meta (dict): info debug
    """
    if bgr is None or mask_full is None:
        return bgr, (mask_full > 0).astype(np.uint8), {"error": "missing input"}

    x, y, w, h = detect_ultrasound_region(bgr)
    side = detect_colored_region_side(bgr, (x, y, w, h))
    half = w // 2

    # bbox-uri în coordonatele imaginii full
    if side == "left":
        el_bbox = (x, y, half, h)
        bm_bbox = (x + half, y, w - half, h)
        shift = -half
    else:
        el_bbox = (x + half, y, w - half, h)
        bm_bbox = (x, y, half, h)
        shift = +half

    mask_u8 = (mask_full > 0).astype(np.uint8) * 255
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    shifted = cv2.warpAffine(
        mask_u8,
        M,
        (mask_u8.shape[1], mask_u8.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )

    ex, ey, ew, eh = el_bbox
    elasto_img = bgr[ey:ey + eh, ex:ex + ew]
    mask_el = shifted[ey:ey + eh, ex:ex + ew]

    meta = {
        "us_bbox": (x, y, w, h),
        "colored_side": side,
        "elasto_bbox": el_bbox,
        "bmode_bbox": bm_bbox,
        "shift_px": shift,
    }
    return elasto_img, (mask_el > 0).astype(np.uint8), meta


def split_elasto_parts(bgr: np.ndarray):
    """
    Heuristic simplă: elastografia e jumătatea cu saturație medie mai mare.
    Returnează (bmode_part, elasto_part).
    (Util dacă NU vrei Alg.4; altfel folosește translate_mask_to_elasto.)
    """
    if bgr is None:
        return None, None
    h, w = bgr.shape[:2]
    left = bgr[:, :w // 2]
    right = bgr[:, w // 2:]

    hsv_l = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    sat_l = float(hsv_l[:, :, 1].mean())
    sat_r = float(hsv_r[:, :, 1].mean())

    if sat_l > sat_r:
        return right, left
    else:
        return left, right


def elasto_color_percentages(bgr_elasto: np.ndarray, mask_in_elasto: np.ndarray) -> Dict[str, float]:
    """
    % red/green/blue în interiorul măștii (HSV ranges).
    Returnează dict cu red_pct/green_pct/blue_pct.
    """
    if bgr_elasto is None or mask_in_elasto is None:
        return {"red_pct": 0.0, "green_pct": 0.0, "blue_pct": 0.0}

    ln = (mask_in_elasto > 0).astype(np.uint8)
    total = int(ln.sum())
    if total == 0:
        return {"red_pct": 0.0, "green_pct": 0.0, "blue_pct": 0.0}

    hsv = cv2.cvtColor(bgr_elasto, cv2.COLOR_BGR2HSV)

    # Red: două intervale (wrap-around)
    red1 = cv2.inRange(hsv, (0, 1, 1), (39, 255, 255))
    red2 = cv2.inRange(hsv, (136, 1, 1), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)

    green = cv2.inRange(hsv, (40, 1, 1), (79, 255, 255))
    blue = cv2.inRange(hsv, (80, 1, 1), (135, 255, 255))

    r = int(((red > 0) & (ln > 0)).sum())
    g = int(((green > 0) & (ln > 0)).sum())
    b = int(((blue > 0) & (ln > 0)).sum())

    return {
        "red_pct": float(100.0 * r / (total + 1e-6)),
        "green_pct": float(100.0 * g / (total + 1e-6)),
        "blue_pct": float(100.0 * b / (total + 1e-6)),
    }
