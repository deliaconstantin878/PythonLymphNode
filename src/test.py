import cv2
import numpy as np
import math

# -------------------------
# Helpers: shape metrics
# -------------------------
def contour_metrics(mask: np.ndarray):
    """
    mask: uint8 binary, 0/255
    Returns dict of morphology metrics.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("Nu am găsit contur în mască.")
    cnt = max(cnts, key=cv2.contourArea)

    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))

    # Major/minor axes from fitted ellipse (needs >= 5 points)
    long_axis = short_axis = None
    if len(cnt) >= 5:
        (cx, cy), (MA, ma), angle = cv2.fitEllipse(cnt)  # MA, ma are diameters
        long_axis = float(max(MA, ma))
        short_axis = float(min(MA, ma))
    else:
        rect = cv2.minAreaRect(cnt)
        (rw, rh) = rect[1]
        long_axis = float(max(rw, rh))
        short_axis = float(min(rw, rh))

    # Convex hull + solidity
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) if hull is not None else 0.0
    solidity = (area / hull_area) if hull_area > 1e-6 else 0.0

    # Ratios & circularity
    short_long_ratio = (short_axis / long_axis) if long_axis > 1e-6 else 0.0
    circularity = (4.0 * math.pi * area / (perim * perim + 1e-9)) if perim > 1e-6 else 0.0

    # Shape variability: std(radial distance)/mean(radial distance)
    M = cv2.moments(cnt)
    if abs(M["m00"]) > 1e-9:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
    else:
        cx, cy = cnt[:, 0, 0].mean(), cnt[:, 0, 1].mean()

    pts = cnt[:, 0, :].astype(np.float32)
    r = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    shape_variability = float(np.std(r) / (np.mean(r) + 1e-9))

    return {
        "area_px": area,
        "long_axis_px": long_axis,
        "short_axis_px": short_axis,
        "solidity": float(solidity),
        "short_long_ratio": float(short_long_ratio),
        "circularity": float(circularity),
        "shape_variability": shape_variability,
        "contour": cnt,
        "hull": hull,
        "centroid": (float(cx), float(cy)),
    }

def contour_sharpness(gray: np.ndarray, contour: np.ndarray, band: int = 3):
    """
    Approx 'contour sharpness' = mean gradient magnitude in a thin ring around boundary.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    h, w = gray.shape
    fill = np.zeros((h, w), np.uint8)
    cv2.drawContours(fill, [contour], -1, 255, thickness=-1)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*band+1, 2*band+1))
    dil = cv2.dilate(fill, k, iterations=1)
    ero = cv2.erode(fill, k, iterations=1)
    ring = cv2.subtract(dil, ero)

    vals = mag[ring > 0]
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals) / 255.0)

def hil_score(gray: np.ndarray, mask: np.ndarray):
    """
    Proxy hil score: mean intensity in central eroded mask / mean intensity in whole lesion.
    """
    lesion_vals = gray[mask > 0]
    if lesion_vals.size == 0:
        return 0.0
    lesion_mean = float(np.mean(lesion_vals))

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    center = cv2.erode(mask, k, iterations=1)
    center_vals = gray[center > 0]
    if center_vals.size == 0:
        return 0.0
    center_mean = float(np.mean(center_vals))

    ratio = center_mean / (lesion_mean + 1e-9)
    return float(np.clip(ratio / 2.0, 0.0, 1.0))

# -------------------------
# Doppler: mask extraction
# -------------------------
def doppler_mask_from_hsv(img_bgr: np.ndarray,
                          sat_thresh: int = 60,
                          val_thresh: int = 50,
                          exclude_green: bool = True):
    """
    Extract Doppler pixels (colored overlay) via HSV thresholds.
    Returns binary mask 0/255.

    sat_thresh/val_thresh: tune if too strict/too permissive.
    exclude_green: remove green contours/text.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # colored pixels
    dop = ((s >= sat_thresh) & (v >= val_thresh)).astype(np.uint8) * 255

    if exclude_green:
        # green-ish annotations often in [35..85] hue
        green = ((h >= 35) & (h <= 85) & (s >= 60) & (v >= 40)).astype(np.uint8) * 255
        dop = cv2.bitwise_and(dop, cv2.bitwise_not(green))

    # cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dop = cv2.morphologyEx(dop, cv2.MORPH_OPEN, k, iterations=1)
    dop = cv2.morphologyEx(dop, cv2.MORPH_CLOSE, k, iterations=2)
    return dop

def vascularity_pct(doppler_mask: np.ndarray, lesion_mask: np.ndarray) -> float:
    """
    % Doppler pixels inside lesion.
    """
    lesion = (lesion_mask > 0)
    if lesion.sum() == 0:
        return 0.0
    dop_in = (doppler_mask > 0) & lesion
    return float(100.0 * dop_in.sum() / lesion.sum())

def vascularity_position(doppler_mask: np.ndarray,
                         lesion_mask: np.ndarray,
                         center_erode_size: int = 21,
                         peripheral_band: int = 7):
    """
    Returns:
      - pos_label: 'absent' / 'central' / 'peripheral' / 'mixed'
      - center_ratio: doppler_in_center / doppler_total_in_lesion
      - peripheral_ratio: doppler_in_peripheral / doppler_total_in_lesion

    Approach:
      - center zone = eroded lesion mask
      - peripheral zone = (dilated - eroded) band around lesion border, intersected with lesion
    """
    lesion = (lesion_mask > 0)
    dop = (doppler_mask > 0) & lesion
    dop_total = int(dop.sum())
    if dop_total == 0:
        return "absent", 0.0, 0.0

    # Center region
    k_center = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (center_erode_size, center_erode_size))
    center = cv2.erode(lesion_mask, k_center, iterations=1) > 0

    # Peripheral ring inside lesion
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*peripheral_band+1, 2*peripheral_band+1))
    dil = cv2.dilate(lesion_mask, k_ring, iterations=1) > 0
    ero = cv2.erode(lesion_mask, k_ring, iterations=1) > 0
    ring = (dil.astype(np.uint8) * 255) - (ero.astype(np.uint8) * 255)
    ring = (ring > 0) & lesion  # keep only inside lesion

    dop_center = int(((doppler_mask > 0) & center).sum())
    dop_periph = int(((doppler_mask > 0) & ring).sum())

    center_ratio = dop_center / (dop_total + 1e-9)
    peripheral_ratio = dop_periph / (dop_total + 1e-9)

    # decision rules (simple + reproducible)
    # if >70% in one zone => that zone, else mixed
    if center_ratio >= 0.70:
        pos = "central"
    elif peripheral_ratio >= 0.70:
        pos = "peripheral"
    else:
        pos = "mixed"

    return pos, float(center_ratio), float(peripheral_ratio)

def vascularity_score_from_pct(v_pct: float):
    """
    Discrete score 0-3 based on vascularity percentage.
    You can tune thresholds to your protocol.
    """
    if v_pct <= 0.2:
        return 0
    elif v_pct <= 2.0:
        return 1
    elif v_pct <= 10.0:
        return 2
    else:
        return 3

def dominant_doppler_color(img_bgr: np.ndarray, doppler_mask: np.ndarray, lesion_mask: np.ndarray):
    """
    Optional: returns which Doppler color dominates inside lesion: 'red', 'blue', 'other/none'
    based on HSV hue bins.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    m = (doppler_mask > 0) & (lesion_mask > 0) & (s > 60) & (v > 50)
    if m.sum() == 0:
        return "none"

    H = h[m]
    red = ((H <= 10) | (H >= 170)).sum()
    blue = ((H >= 90) & (H <= 135)).sum()

    if red > blue * 1.2:
        return "red"
    if blue > red * 1.2:
        return "blue"
    return "other/mixed"

# -------------------------
# Segmentation (ROI + GrabCut)
# -------------------------
def segment_with_grabcut(img_bgr: np.ndarray):
    """
    User selects rectangle around ganglion.
    Returns binary mask 0/255.
    """
    r = cv2.selectROI("Select ROI around ganglion (ENTER=OK, ESC=cancel)", img_bgr, False, False)
    cv2.destroyWindow("Select ROI around ganglion (ENTER=OK, ESC=cancel)")
    x, y, w, h = map(int, r)
    if w <= 0 or h <= 0:
        raise ValueError("ROI invalid/anulat.")

    mask = np.zeros(img_bgr.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    rect = (x, y, w, h)
    cv2.grabCut(img_bgr, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

    fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    out = np.zeros_like(mask, np.uint8)
    out[fg] = 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=2)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=1)

    return out

# -------------------------
# Main
# -------------------------
def analyze(image_path: str, save_overlay_path: str = "overlay.png"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1) Segment lesion
    lesion_mask = segment_with_grabcut(img)

    # 2) Lesion morphology
    m = contour_metrics(lesion_mask)
    sharp = contour_sharpness(gray, m["contour"], band=3)
    hil = hil_score(gray, lesion_mask)

    # 3) Doppler mask (colored pixels) + Doppler features
    dop_mask = doppler_mask_from_hsv(img, sat_thresh=60, val_thresh=50, exclude_green=True)

    v_pct = vascularity_pct(dop_mask, lesion_mask)
    v_pos, v_center_ratio, v_periph_ratio = vascularity_position(
        dop_mask, lesion_mask, center_erode_size=21, peripheral_band=7
    )
    v_score = vascularity_score_from_pct(v_pct)
    v_dom = dominant_doppler_color(img, dop_mask, lesion_mask)

    # 4) Print values
    print("MORFOLOGIE LEZIUNE")
    print(f"Area (px): {m['area_px']:.1f}")
    print(f"Long axis (px): {m['long_axis_px']:.6f}")
    print(f"Short axis (px): {m['short_axis_px']:.6f}")
    print(f"Solidity index: {m['solidity']:.12f}")
    print(f"Short/Long ratio: {m['short_long_ratio']:.12f}")
    print(f"Circularity: {m['circularity']:.12f}")
    print(f"Shape variability: {m['shape_variability']:.12f}")
    print(f"Contour sharpness: {sharp:.12f}")
    print("")
    print("HIL")
    print(f"Hil score: {hil:.12f}")
    print("")
    print("DOPPLER")
    print(f"vascularity_pct: {v_pct:.6f}")
    print(f"vascularity_pos: {v_pos} (center_ratio={v_center_ratio:.3f}, periph_ratio={v_periph_ratio:.3f})")
    print(f"vascularity_score (0-3): {v_score}")
    print(f"dominant_flow_color: {v_dom}")

    # 5) Overlay image with lesion contour + Doppler mask
    overlay = img.copy()
    cv2.drawContours(overlay, [m["contour"]], -1, (0, 255, 0), 2)

    # paint doppler mask on overlay (cyan) for debug
    dop_vis = overlay.copy()
    dop_vis[dop_mask > 0] = (255, 255, 0)

    cv2.imwrite(save_overlay_path, overlay)
    cv2.imwrite("doppler_mask.png", dop_mask)
    cv2.imwrite("overlay_with_doppler.png", dop_vis)

    print(f"\nSalvat overlay: {save_overlay_path}")
    print("Salvat: doppler_mask.png, overlay_with_doppler.png")

if __name__ == "__main__":
    analyze("imagine.png", "overlay_contur.png")
