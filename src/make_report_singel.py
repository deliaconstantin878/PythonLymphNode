from pathlib import Path
import csv
import cv2
import numpy as np

from analysis_modules import (
    compute_shape_features, hil_presence_score,
    doppler_vascularity_ratio,
    translate_mask_to_elasto, elasto_color_percentages,
)

try:
    from analysis_modules import doppler_vascularity_position as _doppler_vasc_pos_fn
except ImportError:
    from analysis_modules import doppler_vascularity_pos as _doppler_vasc_pos_fn


def load_mask_same_name(img_path: Path, mask_dir: Path):
    stem = img_path.stem
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            return (m > 0).astype(np.uint8)
    return None


def infer_modality(img_path: Path):
    p = str(img_path).lower()
    if "elasto" in p:
        return "ELASTO"
    if "doppler" in p:
        return "DOPPLER"
    return "BMODE"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="cale imagine")
    ap.add_argument("--mask_dir", required=True, help="masks_machine")
    ap.add_argument("--out_csv", default="outputs/single_report.csv")
    args = ap.parse_args()

    img_path = Path(args.img)
    mask_dir = Path(args.mask_dir)

    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"Nu pot citi imaginea: {img_path}")

    mask = load_mask_same_name(img_path, mask_dir)
    if mask is None:
        raise SystemExit("Nu exista masca pentru aceasta imagine.")

    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    shape = compute_shape_features(gray, mask)

    modality = infer_modality(img_path)

    hil = vascular_pct = vascular_pos = ""
    el_r = el_g = el_b = ""

    if modality in ["BMODE", "ELASTO"]:
        hil = hil_presence_score(gray, mask)

    if modality == "DOPPLER":
        vascular_pct = doppler_vascularity_ratio(img, mask)
        vascular_pos = _doppler_vasc_pos_fn(img, mask)

    if modality == "ELASTO":
        el_img, mask_el, _ = translate_mask_to_elasto(img, mask)
        perc = elasto_color_percentages(el_img, mask_el)
        el_r, el_g, el_b = perc["red_pct"], perc["green_pct"], perc["blue_pct"]

    header = [
        "image", "modality",
        "area_px", "long_axis_px", "short_axis_px",
        "solbiati_index", "short_long_ratio", "circularity",
        "shape_variability", "contour_sharpness",
        "hil_score",
        "vascularity_pct", "vascularity_position",
        "elasto_red_pct", "elasto_green_pct", "elasto_blue_pct"
    ]

    row = [
        str(img_path), modality,
        shape.area_px, shape.long_axis_px, shape.short_axis_px,
        shape.solbiati_index, shape.short_long_ratio, shape.circularity,
        shape.shape_variability, shape.contour_sharpness,
        hil,
        vascular_pct, vascular_pos,
        el_r, el_g, el_b
    ]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row)

    print("Saved:", out_csv)
    print("Modality:", modality)


if __name__ == "__main__":
    main()
