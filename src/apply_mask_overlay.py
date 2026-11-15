from pathlib import Path
import argparse
import cv2
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="Cale imagine (ELASTO/DOPPLER/BMODE)")
    ap.add_argument("--mask_dir", required=True, help="Folder cu mastile .png (same name)")
    ap.add_argument("--out", required=True, help="Cale output overlay .png")
    args = ap.parse_args()

    img_path = Path(args.img)
    mask_dir = Path(args.mask_dir)

    # Masca are acelasi nume (stem + .png)
    mask_path = mask_dir / f"{img_path.stem}.png"

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Nu pot citi imaginea: {img_path}")

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise SystemExit(f"Nu pot citi masca: {mask_path}")

    mask01 = (mask > 0).astype(np.uint8)

    # Resize daca e nevoie
    if mask01.shape[:2] != img.shape[:2]:
        mask01 = cv2.resize(mask01, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Contur verde
    overlay = img.copy()
    cnts, _ = cv2.findContours(mask01, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        cv2.drawContours(overlay, [cnt], -1, (0, 255, 0), 2)
    else:
        print("ATENTIE: masca este goala (nu are contur).")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

    print("Image:", img_path)
    print("Mask :", mask_path)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
