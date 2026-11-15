import os
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def list_images(root: Path):
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in IMG_EXTS:
                yield p


def colored_pixel_ratio(bgr: np.ndarray) -> float:
    """Approx: % pixeli 'colorați' (saturație mare) => doppler/elasto."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    # pixel "color" = saturatie peste un prag
    return float(np.mean(s > 0.25))


def left_right_color_ratio(bgr: np.ndarray) -> float:
    """Dacă multă culoare e concentrată pe o jumătate => frecvent ELASTO (split view)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    h, w = s.shape
    left = np.mean(s[:, : w // 2] > 0.25)
    right = np.mean(s[:, w // 2 :] > 0.25)
    # raport max/min ca să vedem asimetrie puternică
    mn = max(min(left, right), 1e-6)
    mx = max(left, right)
    return float(mx / mn)


def has_overlay_annotations(bgr: np.ndarray) -> bool:
    """
    Detectează linii/contururi puternic roșii/verzi (overlay tipic).
    În PDF apar contururi manuale roșii și contur detectat verde (ex. figurile cu contur). :contentReference[oaicite:2]{index=2}
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # roșu (două intervale în HSV)
    red1 = cv2.inRange(hsv, (0, 120, 80), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 120, 80), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)

    # verde
    green = cv2.inRange(hsv, (35, 80, 80), (85, 255, 255))

    mask = cv2.bitwise_or(red, green)

    # proporția de pixeli overlay
    ratio = float(np.mean(mask > 0))

    # dacă ai chiar contururi, e puțin dar vizibil
    return ratio > 0.0015  # ~0.15% din pixeli


def has_sidecar_json(img_path: Path) -> bool:
    """
    Dacă există un fișier .json cu același nume (Supervisely/export), marcăm ca annotated.
    În PDF se menționează annotare cu poligon (Supervisely). :contentReference[oaicite:3]{index=3}
    """
    sidecar = img_path.with_suffix(".json")
    return sidecar.exists()


def classify_modality(bgr: np.ndarray) -> str:
    """
    Heuristic:
    - puțină culoare => BMODE
    - multă culoare + foarte asimetric stânga/dreapta => ELASTO (split, heatmap pe o zonă mare)
    - multă culoare dar relativ distribuit => DOPPLER
    """
    c = colored_pixel_ratio(bgr)
    lr = left_right_color_ratio(bgr)

    # Praguri inițiale (se pot calibra)
    if c < 0.03:
        return "BMODE"

    # Elastografia are adesea heatmap mare și diferență clară între jumătăți (split view)
    if c >= 0.06 and lr >= 2.2:
        return "ELASTO"

    # Doppler: culoare prezentă, dar de obicei nu ocupă o jumătate întreagă
    if c >= 0.03:
        return "DOPPLER"

    return "UNKNOWN"


def safe_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if not dst.exists():
        shutil.copy2(src, dst)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_dir", required=True, help="Folder cu imaginile amestecate (recursiv).")
    ap.add_argument("--out", dest="output_dir", required=True, help="Folder output (dataset_sorted).")
    ap.add_argument("--copy_json", action="store_true", help="Copiază și fișierul .json dacă există.")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    report_path = out_dir / "report.csv"

    rows = []
    images = list(list_images(in_dir))

    for img_path in tqdm(images, desc="Sorting images"):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            rows.append([str(img_path), "READ_FAIL", "unknown", "unknown"])
            continue

        modality = classify_modality(bgr)

        annotated = has_sidecar_json(img_path) or has_overlay_annotations(bgr)
        ann_folder = "annotated" if annotated else "raw"

        rel_name = img_path.name
        dst = out_dir / modality / ann_folder / rel_name
        safe_copy(img_path, dst)

        # Copiem și json (dacă există și user vrea)
        if args.copy_json:
            json_path = img_path.with_suffix(".json")
            if json_path.exists():
                safe_copy(json_path, dst.with_suffix(".json"))

        rows.append([str(img_path), modality, ann_folder, str(dst)])

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "modality", "annotated_flag", "dest"])
        w.writerows(rows)

    print(f"\nDone. Report: {report_path}")


if __name__ == "__main__":
    main()
