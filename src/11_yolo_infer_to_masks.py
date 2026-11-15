from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            yield p


def save_overlay(img_bgr, mask, out_path: Path):
    h, w = img_bgr.shape[:2]
    if mask.shape[0] != h or mask.shape[1] != w:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = img_bgr.copy()

    # culoare roz (BGR) + alpha
    color = (180, 80, 160)
    alpha = 0.45

    colored = np.zeros_like(img_bgr, dtype=np.uint8)
    colored[:] = color

    m = (mask.astype(bool))
    overlay[m] = (overlay[m] * (1 - alpha) + colored[m] * alpha).astype(np.uint8)

    # contur verde peste
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="Folder imagini (ex: data/sorted/BMODE/raw)")
    ap.add_argument("--weights", required=True, help="Calea către best.pt")
    ap.add_argument("--out_masks", required=True, help="Folder output masks .npy")
    ap.add_argument("--out_overlays", required=True, help="Folder output overlay imagini")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.weights)

    images_dir = Path(args.images)
    out_masks = Path(args.out_masks); out_masks.mkdir(parents=True, exist_ok=True)
    out_overlays = Path(args.out_overlays); out_overlays.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(list(iter_images(images_dir)), desc="YOLO inference"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        res = model.predict(source=img, conf=args.conf, verbose=False)[0]

        if res.masks is None:
            continue

        masks = res.masks.data.cpu().numpy()  # (N,H,W) float 0..1
        if masks.shape[0] == 0:
            continue

        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        best = int(areas.argmax())
        mask = (masks[best] > 0.5).astype(np.uint8)
        h, w = img.shape[:2]
        if mask.shape[0] != h or mask.shape[1] != w:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        modality = str(images_dir).upper()

        if ("DOPPLER" in modality) or ("ELASTO" in modality):
            bmode_mask_path = Path("outputs/masks/BMODE") / (img_path.name + ".npy")
            if bmode_mask_path.exists():
                bmode_mask = np.load(str(bmode_mask_path))

                # adu masca la dimensiunea curentă a imaginii (Doppler/Elasto pot avea altă rezoluție)
                hh, ww = img.shape[:2]
                if bmode_mask.shape[0] != hh or bmode_mask.shape[1] != ww:
                    bmode_mask = cv2.resize(bmode_mask.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST)

                mask = bmode_mask.astype(np.uint8)


        np.save(str(out_masks / (img_path.name + ".npy")), mask)
        save_overlay(img, mask, out_overlays / img_path.name)

    print("Done.")

if __name__ == "__main__":
    main()
