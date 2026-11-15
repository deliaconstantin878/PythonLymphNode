from pathlib import Path
import shutil
import random
import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            yield p


def extract_pink_mask(bgr: np.ndarray) -> np.ndarray:
    """
    Extrage masca ganglionului din overlay-ul roz (annotated).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # praguri robuste pentru roz/magenta
    mask = (
        ((h < 20) | (h > 160)) &
        (s > 60) &
        (v > 40)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def mask_to_yolo_polygon(mask: np.ndarray, w: int, h: int, max_points=200):
    """
    Converteste masca binara in poligon YOLO (segmentare).
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []

    for c in cnts:
        if cv2.contourArea(c) < 300:
            continue

        eps = 0.002 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        pts = approx.squeeze(1)

        if len(pts) < 3:
            continue

        if len(pts) > max_points:
            pts = pts[:: len(pts) // max_points]

        poly = []
        for x, y in pts:
            poly.append(float(x) / w)
            poly.append(float(y) / h)

        polygons.append(poly)

    return polygons


def write_label(label_path: Path, polygons, cls_id=0):
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for poly in polygons:
        line = str(cls_id) + " " + " ".join(f"{v:.6f}" for v in poly)
        lines.append(line)
    label_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sorted_dir", default="data/sorted", help="Folder data/sorted")
    ap.add_argument("--out", default="data/yolo_ln_all", help="Output YOLO dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sorted_dir = Path(args.sorted_dir)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    annotated_images = []

    for modality in ["BMODE", "DOPPLER", "ELASTO"]:
        p = sorted_dir / modality / "annotated"
        if p.exists():
            annotated_images.extend(list(iter_images(p)))

    if not annotated_images:
        raise RuntimeError("Nu am găsit imagini annotated!")

    random.seed(args.seed)
    random.shuffle(annotated_images)

    n = len(annotated_images)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    splits = {
        "train": annotated_images[:n_train],
        "val": annotated_images[n_train:n_train + n_val],
        "test": annotated_images[n_train + n_val:]
    }

    for split, images in splits.items():
        print(f"Building {split} ({len(images)} images)")
        for img_path in tqdm(images):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            mask = extract_pink_mask(img)
            polygons = mask_to_yolo_polygon(mask, w, h)

            if not polygons:
                continue

            modality = img_path.parents[1].name
            out_name = f"{modality}__{img_path.name}"

            out_img = out_root / "images" / split / out_name
            out_lbl = out_root / "labels" / split / (Path(out_name).stem + ".txt")

            out_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, out_img)
            write_label(out_lbl, polygons, cls_id=0)

    yaml_text = f"""path: {out_root.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: lymph_node
"""
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("DONE")
    print("Dataset:", out_root)
    print("YAML:", out_root / "data.yaml")


if __name__ == "__main__":
    main()
