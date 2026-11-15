from pathlib import Path
import pandas as pd
import numpy as np


def safe_float(x):
    try:
        if x == "" or pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def diagnose_row(r, px_per_mm=None):
    """
    Returnează (label, risk_score_0_100, reasons, extra_fields_dict)
    px_per_mm: dacă ai (pixeli / mm). Dacă None -> thickness_mm = NA.
    """
    reasons = []
    score = 0

    # --- Shape
    short_long = safe_float(r.get("short_long_ratio"))
    if not np.isnan(short_long):
        if short_long > 0.60:
            score += 25
            reasons.append(f"shape_spherical(short/long={short_long:.2f}>0.60)")
        else:
            reasons.append(f"shape_elliptical(short/long={short_long:.2f}<=0.60)")

    # --- Thickness (short axis) in mm (optional)
    short_axis_px = safe_float(r.get("short_axis_px"))
    thickness_mm = np.nan
    if px_per_mm and (not np.isnan(short_axis_px)):
        thickness_mm = short_axis_px / float(px_per_mm)
        if thickness_mm > 7.0:
            score += 25
            reasons.append(f"thickness_mm({thickness_mm:.1f}>7)")
        else:
            reasons.append(f"thickness_mm({thickness_mm:.1f}<=7)")
    else:
        reasons.append("thickness_mm(NA_no_scale)")

    # --- Shape variability (deformare de la elipsa)
    shape_var = safe_float(r.get("shape_variability"))
    # prag heuristic: >0.25 = destul de diferit de elipsă (poți regla)
    if not np.isnan(shape_var) and shape_var > 0.25:
        score += 10
        reasons.append(f"shape_variability_high({shape_var:.2f}>0.25)")

    # --- HIL presence (score mare = prezent)
    hil = safe_float(r.get("hil_score"))
    # prag heuristic: <1.05 sugera hil slab/absent (depinde de imagini; poți regla)
    if not np.isnan(hil) and hil < 1.05:
        score += 15
        reasons.append(f"hil_absent_or_low(score={hil:.2f}<1.05)")
    elif not np.isnan(hil):
        reasons.append(f"hil_present(score={hil:.2f}>=1.05)")

    # --- Contour sharpness (mic = contur slab definit)
    sharp = safe_float(r.get("contour_sharpness"))
    # prag heuristic: <0.10 = contur slab definit
    if not np.isnan(sharp) and sharp < 0.10:
        score += 10
        reasons.append(f"contour_poor(sharp={sharp:.2f}<0.10)")
    elif not np.isnan(sharp):
        reasons.append(f"contour_good(sharp={sharp:.2f}>=0.10)")

    modality = str(r.get("modality", "")).upper()

    # --- Doppler vascularity ratio
    if modality == "DOPPLER":
        vas = safe_float(r.get("vascularity_pct"))
        # prag heuristic: >5% considerăm "high" (ajustezi după setul tău)
        if not np.isnan(vas) and vas > 5.0:
            score += 15
            reasons.append(f"doppler_vascularity_high({vas:.1f}%>5)")
        elif not np.isnan(vas):
            reasons.append(f"doppler_vascularity_low({vas:.1f}%)")

    # --- Elastography blue coverage
    if modality == "ELASTO":
        blue = safe_float(r.get("elasto_blue_pct"))
        if not np.isnan(blue) and blue > 45.0:
            score += 25
            reasons.append(f"elasto_blue_high({blue:.1f}%>45)")
        elif not np.isnan(blue):
            reasons.append(f"elasto_blue_ok({blue:.1f}%)")

    # clamp
    score = max(0, min(100, int(round(score))))

    label = "MALIGNANT" if score >= 50 else "BENIGN"

    extra = {
        "risk_score": score,
        "thickness_mm": ("" if np.isnan(thickness_mm) else round(float(thickness_mm), 2)),
        "reasons": ";".join(reasons)
    }
    return label, score, reasons, extra


def run(input_csv: Path, output_csv: Path, px_per_mm=None):
    df = pd.read_csv(input_csv)
    out_rows = []

    for _, r in df.iterrows():
        label, score, reasons, extra = diagnose_row(r, px_per_mm=px_per_mm)
        row = dict(r)
        row["diagnosis"] = label
        row["risk_score"] = extra["risk_score"]
        row["thickness_mm"] = extra["thickness_mm"]
        row["reasons"] = extra["reasons"]
        out_rows.append(row)

    out = pd.DataFrame(out_rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}  (rows={len(out)})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="ex: outputs/reports/results.csv")
    ap.add_argument("--out_csv", required=True, help="ex: outputs/reports/diagnosis.csv")
    ap.add_argument("--px_per_mm", type=float, default=None, help="Optional: pixels per mm (for thickness>7mm rule)")
    args = ap.parse_args()

    run(Path(args.in_csv), Path(args.out_csv), px_per_mm=args.px_per_mm)
