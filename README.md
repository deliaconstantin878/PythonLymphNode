# Lymph Node Segmentation and Analysis in Ultrasound Images

**Python | YOLOv8 | OpenCV | Computer Vision | Medical Image Processing**

An experimental computer vision project for lymph node segmentation and quantitative analysis in ultrasound images. The project combines YOLOv8 instance segmentation with classical image processing and feature extraction across B-mode, color Doppler and elastography images.

The goal is to explore how morphological, vascular and elastographic characteristics can be extracted from segmented lymph nodes and used in an interpretable, rule-based classification workflow.

## Project objectives

- Automatically organize ultrasound images by modality and annotation status.
- Convert colored annotations into YOLO segmentation labels.
- Prepare single-modality and combined datasets for lymph node segmentation.
- Generate binary masks and visual overlays using YOLOv8.
- Extract quantitative features from segmented lymph nodes.
- Generate CSV reports and experimental benign/malignant labels with an explanation of the contributing rules.

## Processing pipeline

```mermaid
flowchart TD
    A[Ultrasound images] --> B[Modality and annotation sorting]
    B --> C[Annotated images]
    B --> D[Raw images]
    C --> E[HSV mask extraction and YOLO polygon labels]
    E --> F[YOLOv8 segmentation training]
    F --> G[Trained weights]
    D --> H[YOLO inference]
    G --> H
    H --> I[Binary masks and contour overlays]
    D --> J[Feature extraction]
    I --> J
    J --> K[CSV feature reports]
    K --> L[Rule-based experimental classification]
```

## Methodology

### 1. Dataset preparation

Images are sorted into `BMODE`, `DOPPLER` and `ELASTO` categories using color-pixel ratios and left/right color distribution. Colored overlays or JSON sidecar files are used to identify annotated images.

The dataset generation scripts use HSV color thresholding, morphological opening and closing, contour extraction and polygon approximation to generate normalized YOLO segmentation labels for a single class: `lymph_node`.

| Dataset builder | Training | Validation | Testing |
| --- | ---: | ---: | ---: |
| Single-modality overlay conversion | 60% | 20% | 20% |
| Combined B-mode, Doppler and elastography | 70% | 15% | 15% |

Both builders use a default random seed of 42. The combined builder skips images without valid polygons, so the final saved proportions may differ slightly.

### 2. YOLOv8 segmentation

The project uses the Ultralytics YOLO segmentation interface with the YOLOv8n-seg architecture. The inference script loads a trained checkpoint, selects the largest predicted mask and resizes the binary mask to the original image dimensions.

Generated masks are stored as NumPy `.npy` files and visualized using a colored overlay and green contour. The default inference confidence threshold is 0.25.

For Doppler and elastography inputs, the script can reuse a B-mode mask with the same filename when available, after a prediction has been detected. This assumes the corresponding views are spatially compatible; resizing alone does not provide image registration.

### 3. Quantitative feature extraction

| Modality | Extracted characteristics |
| --- | --- |
| All modalities | Contour area, long and short axes, Solbiati index, short-to-long axis ratio, circularity, shape variability and contour sharpness |
| B-mode | Morphological features and a HIL (hilum) intensity score |
| Color Doppler | Vascularity percentage and relative vascularity position |
| Elastography | HIL score and percentages of red, green and blue pixels inside the translated lymph node mask |

The morphology module uses the largest external contour, a minimum-area rectangle and a fitted ellipse. Shape variability is calculated as one minus the intersection over union (IoU) with the fitted ellipse. The HIL score compares the average grayscale intensity of an eroded central region with its surrounding ring.

For split-view elastography images, the algorithm detects the ultrasound region, identifies the colored half and translates the mask horizontally to estimate the corresponding elastogram region. HSV thresholding is then used to quantify color coverage.

### 4. Rule-based classification

An interpretable scoring module combines available features such as shape, short-axis thickness (when calibrated), shape variability, HIL score, contour sharpness, Doppler vascularity and elastography color coverage.

The implementation generates a bounded score from 0 to 100 and assigns experimental `BENIGN` or `MALIGNANT` labels using a threshold of 50. The CSV output also records the reasons contributing to each score.

These scores are heuristic, not calibrated malignancy probabilities. The module operates on individual report rows rather than performing patient-level multimodal fusion.

### 5. Classical image processing experiment

The project also includes a separate interactive GrabCut experiment (`test.py`). It allows the user to select a rectangular region of interest and explores segmentation, contour measurements, HIL estimation and Doppler vascularity without requiring a trained YOLO model.

## Technologies

- **Python** – data processing and command-line scripts
- **Ultralytics YOLOv8** – instance segmentation
- **OpenCV** – image processing, HSV thresholding, morphology, contours and GrabCut
- **NumPy** – numerical operations and mask processing
- **Pandas** – rule-based classification and CSV data handling
- **tqdm** – progress reporting

## Repository structure

```text
PythonLymphNode/
├── src/
│   ├── 00_sort_dataset.py
│   ├── 10_overlay_to_yoloseg.py
│   ├── 11_yolo_infer_to_masks.py
│   ├── analysis_modules.py
│   ├── apply_mask_overlay.py
│   ├── build_yolo_all.py
│   ├── diagnose_rules.py
│   ├── make_report.py
│   ├── make_report_singel.py
│   ├── show_features_from_csv.py
│   ├── test.py
│   └── __init__.py
├── .gitignore
├── requirements.txt
└── README.md
```

Local datasets, trained weights and generated outputs are intentionally excluded from the public repository. Optional documentation and approved performance figures can be added separately.

## Installation

Clone the repository:

```bash
git clone https://github.com/deliaconstantin878/PythonLymphNode.git
cd PythonLymphNode
```

Create a virtual environment and activate it (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The source code imports `ultralytics`, `opencv-python`, `numpy`, `pandas` and `tqdm` (using their corresponding Python module names). A GUI-enabled OpenCV installation is required for the interactive GrabCut experiment.

## Usage

Run the following examples from the repository root. Supply your own authorized ultrasound images and trained weights. Adjust paths to match your local dataset.

### Step 1: Sort ultrasound images

Place local input images in `data/raw/`.

```bash
python src/00_sort_dataset.py --in data/raw --out data/sorted
```

The script generates modality-specific `raw/` and `annotated/` folders and a sorting report. Use `--copy_json` if annotation sidecar files should also be copied locally.

### Step 2: Generate YOLO segmentation datasets

For B-mode images only:

```bash
python src/10_overlay_to_yoloseg.py --images data/sorted/BMODE/annotated --out data/yolo_ln_bmode
```

For the combined dataset:

```bash
python src/build_yolo_all.py --sorted_dir data/sorted --out data/yolo_ln_all
```

The same single-modality converter can be applied to Doppler or elastography annotations. The generated dataset includes `images/`, `labels/` and `data.yaml`. If Ultralytics cannot resolve the generated dataset path, set the `path` field in `data.yaml` to the absolute path of the dataset folder.

### Step 3: Train a segmentation model

Example Ultralytics training command (illustrative settings, not reported experimental parameters):

```bash
yolo segment train model=yolov8n-seg.pt data=data/yolo_ln_all/data.yaml epochs=50 imgsz=640
```

Adjust the image size, batch size and number of epochs to the available hardware and dataset. Use a trained `best.pt` checkpoint for inference. The scripts supplied in this repository implement dataset preparation and inference; training is performed through Ultralytics.

### Step 4: Generate masks and overlays

Example for B-mode images:

```bash
python src/11_yolo_infer_to_masks.py --images data/sorted/BMODE/raw --weights runs/segment/train/weights/best.pt --out_masks outputs/masks/BMODE --out_overlays outputs/overlays/BMODE
```

Replace the checkpoint path with the actual location of your trained weights. Repeat with the corresponding modality folders and weights for Doppler and elastography, as needed.

### Step 5: Generate quantitative reports

```bash
python src/make_report.py --sorted_dir data/sorted --masks_dir outputs/masks/BMODE --out_csv outputs/reports/results.csv --debug
```

`make_report.py` searches a single mask directory for matching image filenames and supports image masks and NumPy masks. The example uses the B-mode mask directory; rows without a matching mask are retained with empty features. For a combined report, provide a flat directory of verified masks with unambiguous filenames, or adapt the mask lookup to use modality-specific subdirectories.

For an individual image with a matching PNG/JPEG/BMP mask:

```bash
python src/make_report_singel.py --img path/to/image.png --mask_dir path/to/image_masks --out_csv outputs/single_report.csv
```

### Step 6: Apply the experimental classification rules

```bash
python src/diagnose_rules.py --in_csv outputs/reports/results.csv --out_csv outputs/reports/diagnosis.csv
```

Use `--px_per_mm` only if a valid pixel-to-millimeter calibration is available. Review rows with missing masks or missing features before applying classification: the current implementation can assign a `BENIGN` label simply because insufficient features contribute to the score.

## Generated outputs

- YOLO training, validation and test datasets with polygon annotations.
- Binary segmentation masks and visual overlays.
- CSV reports with morphological, vascular and elastographic measurements.
- Experimental classification labels, heuristic scores and explanatory reasons.
- Ultralytics training artifacts, when training is run with plots enabled.

No numerical performance results are reported here because verified evaluation results were not provided with the source code. Model performance should be assessed on independently annotated, held-out data before drawing conclusions.

## Limitations and future work

- The current dataset builders copy annotated images, including visible overlays, into the training dataset. This can introduce label leakage; a stronger evaluation should use clean images paired with independently generated labels.
- Current splits are image-level random splits, not verified patient-level splits. Related frames or modalities from the same patient should be grouped to avoid leakage.
- Modality detection, annotation extraction, HIL estimation and color-based measurements use heuristic thresholds that may require adjustment for different ultrasound systems.
- Mask transfer between imaging modalities assumes spatial correspondence and may require registration.
- Pixel-based measurements require validated calibration before conversion to physical units.
- Missing features should be handled explicitly rather than interpreted as evidence of benignity.
- Future work includes independent segmentation evaluation (e.g., mask IoU and Dice), patient-level validation and evaluation of the rule-based classification against verified reference labels.

## Data privacy and intended use

This repository is intended for educational and research purposes. Patient images, individual diagnostic reports and model checkpoints are not distributed with the source code. Use only data that you are authorized to process and share.

**This project is an experimental prototype, not a clinically validated diagnostic tool. It must not be used to make patient-care decisions.**

## Author

**Delia Constantin** — [GitHub profile](https://github.com/deliaconstantin878)
