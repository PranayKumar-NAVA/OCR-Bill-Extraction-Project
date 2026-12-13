# OCR Document Data Extraction Pipeline

A Python pipeline for preprocessing document images, detecting text with open-source OCR engines, analyzing the page layout, generating structured JSON candidates, and exporting an HTML view.

## Pipeline flow


data/raw
   -> preprocessing
   -> OCR (RapidOCR, PaddleOCR, EasyOCR)
   -> layout analysis
   -> structured extraction
   -> HTML export


Each pipeline run is stored in a new timestamped directory under `outputs/runs/`; results from previous runs are not overwritten.

## Project structure


├── data/
│   └── raw/                     # Original document images
├── groundtruths/
│   ├── Test_groundtruths/       # Reference OCR text
│   └── Json_groundtruths/       # Reference structured/table JSON
├── outputs/
│   └── runs/                    # Timestamped pipeline outputs
├── src/
│   ├── preprocess.py            # Adaptive image preprocessing
│   ├── ocr.py                   # OCR engines and detection outputs
│   ├── layout.py                # Detection normalization and grouping
│   ├── extract.py               # Geometric table/field candidates
│   └── export.py                # Positioned HTML export
├── testing/
│   ├── evaluate-ocr.py          # OCR text evaluation
│   └── compare-json.py          # Structured/table evaluation
├── OCR_BASICS.md                 # Beginner guide to OCR and the engines
├── pipeline.py                  # Runs all stages in sequence
└── requirements.txt             # Python dependencies

For a beginner-friendly explanation of OCR, bounding boxes, confidence scores, and the three engines, see [OCR_BASICS.md](OCR_BASICS.md).

## Setup

From the project root, create and activate a virtual environment and install dependencies:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the pipeline

```powershell
.\venv\Scripts\python.exe pipeline.py
```

By default, the pipeline reads supported images from `data/raw/` and runs all three OCR engines.

Optional examples:

```powershell
# Run one OCR engine
.\venv\Scripts\python.exe pipeline.py --engines paddle

# Save before/after preprocessing images for debugging
.\venv\Scripts\python.exe pipeline.py --debug

# Enable optional adaptive binarization
.\venv\Scripts\python.exe pipeline.py --binarize

# Disable deskewing
.\venv\Scripts\python.exe pipeline.py --no-deskew
```

Use `.\venv\Scripts\python.exe pipeline.py --help` to see all options.

## Run output

Each run creates a directory like `outputs/runs/<RUN_ID>/`:

```text
<RUN_ID>/
├── preprocessed/        # Images passed to OCR
├── ocr/
│   ├── rapidocr/
│   ├── paddle/
│   ├── easyocr/
│   └── summary.json     # Timing, confidence, box, and memory metrics
├── layout/              # Normalized detections and layout groups
├── extracted/           # Structured JSON candidates
├── html/                # Positioned HTML output
└── manifest.json        # Stage status, output counts, and timings
```

OCR results include recognized text, bounding boxes, confidence scores, text files, and images with detected boxes. Layout analysis normalizes detections and groups them geometrically. Extraction proposes rows, cells, and key-value candidates; these are heuristics and are not guaranteed to match every document's true structure.

Bounding-box coordinates are relative to the **preprocessed image**, which is the image passed to OCR. The HTML export positions recognized text using those coordinates; it is a visual positioned-text view, not a semantic HTML `<table>`.



## Evaluate results after the pipeline

The pipeline creates OCR and extracted outputs, but it does **not** run the evaluation scripts automatically. The scripts in `testing/` are used afterward to compare a completed run with the manually prepared ground truth files:

- `testing/evaluate-ocr.py` compares recognized text with `groundtruths/Test_groundtruths/`. It reports character and word error/accuracy metrics.
- `testing/compare-json.py` compares extracted table/structured output with `groundtruths/Json_groundtruths/`. It reports row, cell, and text comparisons, including an HTML comparison view.

Select the completed run you want to evaluate. This PowerShell example selects the latest timestamped run:

```powershell
$run = Get-ChildItem "outputs\runs" -Directory | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
```

Run the text evaluation:

```powershell
.\venv\Scripts\python.exe testing\evaluate-ocr.py "$run\ocr" -g groundtruths\Test_groundtruths -o "$run\text-evaluation"
```

Run the structured/table evaluation:

```powershell
.\venv\Scripts\python.exe testing\compare-json.py "$run\extracted" -g groundtruths\Json_groundtruths -o "$run\json-evaluation"
```

The evaluation reports are saved inside the selected run folder:

```text
<RUN_ID>/
├── text-evaluation/
│   ├── evaluation_report.txt
│   └── evaluation_report.md
└── json-evaluation/
    ├── comparison_report.txt
    ├── comparison_report.md
    └── comparison_report.html
```

These are separate from the pipeline's `ocr/`, `layout/`, `extracted/`, and `html/` outputs. OCR confidence is not accuracy: use the evaluation metrics to judge results against ground truth. The preprocessing unit tests in `tests/` check preprocessing behavior; they do not measure OCR accuracy or bounding-box IoU.

## Observed benchmark

The completed run `20261214_002014_574410` processed four images using all three engines. The OCR stage took 905.9 seconds according to the run manifest. The following averages are calculated from the per-image entries in `ocr/summary.json`:

| Engine | Average OCR time per image | Average reported RAM | Average confidence |
|---|---:|---:|---:|
| RapidOCR | 9.43 s | 113 MB | 0.963 |
| PaddleOCR | 131.30 s | 634 MB | 0.992 |
| EasyOCR | 78.42 s | 597 MB | 0.711 |

Text evaluation against `groundtruths/Test_groundtruths/`:

| Engine | Character accuracy | Word accuracy | Token F1 |
|---|---:|---:|---:|
| PaddleOCR | 98.36% | 91.53% | 95.11% |
| RapidOCR | 89.84% | 46.01% | 56.16% |
| EasyOCR | 71.00% | 58.77% | 71.15% |

Structured extraction evaluation against `groundtruths/Json_groundtruths/`:

| Engine | Cell accuracy | Cell character accuracy | Row accuracy | Cell F1 |
|---|---:|---:|---:|---:|
| PaddleOCR | 85.33% | 22.78% | 95.83% | 78.11% |
| EasyOCR | 53.11% | 19.06% | 37.54% | 52.56% |
| RapidOCR | 47.87% | 0.00% | 34.83% | 47.36% |

PaddleOCR ranked highest in both evaluations. All three engines scored 0% cell accuracy on Image3 in the structured extraction evaluation, indicating a significant extraction/layout issue for that image. Reports are saved under `outputs/runs/20261214_002014_574410/text-evaluation/` and `outputs/runs/20261214_002014_574410/json-evaluation/`.

These are measurements from one run and machine, not universal performance guarantees. Confidence is the OCR engine's reported score, not a ground-truth accuracy measurement. Record the machine details and use the evaluation scripts when comparing models.
