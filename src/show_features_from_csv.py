from pathlib import Path
import csv

def show_features_from_csv(csv_path: str, image_name: str):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    found = False

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if image_name in row["image"]:
                found = True
                print("=" * 60)
                print("IMAGINE :", row["image"])
                print("MODALITY:", row["modality"])
                print("-" * 60)

                print("🔹 MORFOLOGIE")
                print(f"  Area (px):            {row['area_px']}")
                print(f"  Long axis (px):       {row['long_axis_px']}")
                print(f"  Short axis (px):      {row['short_axis_px']}")
                print(f"  Solbiati index:       {row['solbiati_index']}")
                print(f"  Short/Long ratio:     {row['short_long_ratio']}")
                print(f"  Circularity:          {row['circularity']}")
                print(f"  Shape variability:    {row['shape_variability']}")
                print(f"  Contour sharpness:    {row['contour_sharpness']}")

                print("\n🔹 HIL")
                print(f"  Hil score:            {row['hil_score']}")

                if row["modality"] == "DOPPLER":
                    print("\n🔹 VASCULARIZATIE (DOPPLER)")
                    print(f"  Vascularity %:        {row['vascularity_pct']}")
                    print(f"  Vascularity position:{row['vascularity_position']}")

                if row["modality"] == "ELASTO":
                    print("\n🔹 ELASTOGRAFIE")
                    print(f"  Red %:                {row['elasto_red_pct']}")
                    print(f"  Green %:              {row['elasto_green_pct']}")
                    print(f"  Blue %:               {row['elasto_blue_pct']}")

                print("=" * 60)
                break

    if not found:
        print(f"[WARN] Imaginea '{image_name}' nu a fost gasita in CSV.")
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image", required=True, help="TU_SMD_DR_20120615100535.bmp")
    args = ap.parse_args()

    show_features_from_csv(args.csv, args.image)
