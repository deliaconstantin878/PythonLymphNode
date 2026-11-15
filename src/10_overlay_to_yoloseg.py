import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            yield p

def split_list(items, seed=42):
    items = list(items)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    return items[:n_train], items[n_train:n_train+n_val], items[n_train+n_val:]

def find_colored_mask(bgr: np.ndarray) -> np.ndarray:
    """
    Detectează overlay-ul color (roz/albastru) din imagine.
    Heuristic robust: pixeli cu saturație mare (HSV S ridicat) și value suficient.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # praguri "generale" pt overlay (merge bine la umpleri color)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = ((s > 60) & (v > 40)).astype(np.uint8) * 255

    # curățare (elimină puncte mici)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    return mask

def mask_to_yolo_polygons(mask: np.ndarray, img_w: int, img_h: int, max_points=200):
    """
    YOLO-seg cere poligoane normalizate. Extragem contururi din mască.
    Returnează listă de poligoane, fiecare ca listă [x1,y1,x2,y2,...] normalizate.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 200:  # ignoră pete mici
            continue

        # aproximare contur ca să nu fie prea multe puncte
        eps = 0.002 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)

        pts = approx.squeeze(1)
        if len(pts) < 3:
            continue

        # limităm punctele dacă sunt prea multe
        if len(pts) > max_points:
            pts = pts[:: max(1, len(pts) // max_points)]

        flat = []
        for x, y in pts:
            flat.append(float(x) / (img_w + 1e-9))
            flat.append(float(y) / (img_h + 1e-9))
        polys.append(flat)
    return polys

def write_label(lbl_path: Path, polygons, class_id=0):
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for poly in polygons:
        lines.append(str(class_id) + " " + " ".join(f"{v:.6f}" for v in poly))
    lbl_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="Folder cu imagini annotated (overlay color)")
    ap.add_argument("--out", required=True, help="Folder output YOLO (ex: data/yolo_ln_overlay)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images_dir = Path(args.images)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    imgs = list(iter_images(images_dir))
    if not imgs:
        raise SystemExit("Nu am găsit imagini în folderul dat.")

    train, val, test = split_list(imgs, seed=args.seed)

    for split_name, items in [("train", train), ("val", val), ("test", test)]:
        for img_path in tqdm(items, desc=f"Processing {split_name}"):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]

            mask = find_colored_mask(bgr)
            polys = mask_to_yolo_polygons(mask, w, h)

            # Copiem imaginea în YOLO/images/...
            out_img = out_root / "images" / split_name / img_path.name
            out_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, out_img)

            # Scriem label în YOLO/labels/...
            out_lbl = out_root / "labels" / split_name / (img_path.stem + ".txt")
            # Dacă n-a găsit poligon, scriem fișier gol (YOLO acceptă)
            write_label(out_lbl, polys, class_id=0)

    # data.yaml
    yaml = f"""path: {out_root.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: lymph_node
"""
    (out_root / "data.yaml").write_text(yaml, encoding="utf-8")
    print(f"\nGata. Dataset YOLO: {out_root}")
    print(f"YAML: {out_root / 'data.yaml'}")

if __name__ == "__main__":
    main()
