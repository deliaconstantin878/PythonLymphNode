from pathlib import Path
import csv
import cv2
import numpy as np
from tqdm import tqdm

from analysis_modules import (
    compute_shape_features, hil_presence_score,
    doppler_vascularity_ratio,
    translate_mask_to_elasto, elasto_color_percentages,
)

try:
    from analysis_modules import doppler_vascularity_position as _doppler_vasc_pos_fn
except ImportError:
    from analysis_modules import doppler_vascularity_pos as _doppler_vasc_pos_fn

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            yield p


def load_mask_for_image(img_path: Path, mask_dir: Path, target_hw=None):
    """
    Încarcă mască cu același nume ca imaginea:
      - preferă PNG/JPG/BMP din masks_machine (ex: stem.png)
      - fallback: NPY (ex: name.ext.npy sau stem.npy)
    Return: mask uint8 0/1 sau None
    """
    stem = img_path.stem

    # 1) PNG/JPG/BMP masks_machine (same stem)
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                return None
            m = (m > 0).astype(np.uint8)
            if target_hw is not None and m.shape[:2] != target_hw:
                m = cv2.resize(m, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
            return m

    # 2) NPY (YOLO) – uneori include extensia imaginii în nume
    cand = [
        mask_dir / f"{img_path.name}.npy",  # ex: image.png.npy
        mask_dir / f"{stem}.npy",           # ex: image.npy
    ]
    for p in cand:
        if p.exists():
            m = np.load(str(p))
            m = (m > 0).astype(np.uint8)
            if target_hw is not None and m.shape[:2] != target_hw:
                m = cv2.resize(m, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
            return m

    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sorted_dir", required=True, help="data/sorted")
    ap.add_argument("--masks_dir", required=True, help="Folder cu masti (ex: masks_machine) sau outputs/masks")
    ap.add_argument("--out_csv", required=True, help="outputs/reports/results.csv")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    sorted_dir = Path(args.sorted_dir)
    mask_dir = Path(args.masks_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "image", "modality", "mask_found",
        "area_px", "long_axis_px", "short_axis_px",
        "solbiati_index", "short_long_ratio", "circularity",
        "shape_variability", "contour_sharpness",
        "hil_score",
        "vascularity_pct", "vascularity_position",
        "elasto_red_pct", "elasto_green_pct", "elasto_blue_pct"
    ]

    rows = []

    for modality in ["BMODE", "DOPPLER", "ELASTO"]:
        img_root = sorted_dir / modality / "raw"
        if not img_root.exists():
            continue

        for img_path in tqdm(list(iter_images(img_root)), desc=f"Report {modality}"):

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            # aici folosim masca din masks_machine (png) cu același nume
            mask = load_mask_for_image(img_path, mask_dir, target_hw=(h, w))

            if mask is None or mask.sum() == 0:
                # NU mai facem skip — scriem rând gol ca să știi că lipsește masca
                if args.debug:
                    print(f"[WARN] No mask for {img_path.name}")
                rows.append([str(img_path), modality, 0,
                             "", "", "",
                             "", "", "",
                             "", "",
                             "", "", "",
                             "", "", ""])
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            shape = compute_shape_features(gray, mask)
            if shape is None:
                rows.append([str(img_path), modality, 1,
                             "", "", "",
                             "", "", "",
                             "", "",
                             "", "", "",
                             "", "", ""])
                continue

            hil = ""
            vascular_pct = ""
            vascular_pos = ""
            el_r = el_g = el_b = ""

            if modality in ["BMODE", "ELASTO"]:
                hil = hil_presence_score(gray, mask)

            if modality == "DOPPLER":
                vascular_pct = doppler_vascularity_ratio(img, mask)
                vascular_pos = _doppler_vasc_pos_fn(img, mask)

            if modality == "ELASTO":
                elasto_img, mask_el, _meta = translate_mask_to_elasto(img, mask)
                perc = elasto_color_percentages(elasto_img, mask_el)
                el_r, el_g, el_b = perc["red_pct"], perc["green_pct"], perc["blue_pct"]

            rows.append([
                str(img_path), modality, 1,
                shape.area_px, shape.long_axis_px, shape.short_axis_px,
                shape.solbiati_index, shape.short_long_ratio, shape.circularity,
                shape.shape_variability, shape.contour_sharpness,
                hil,
                vascular_pct, vascular_pos,
                el_r, el_g, el_b
            ])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
