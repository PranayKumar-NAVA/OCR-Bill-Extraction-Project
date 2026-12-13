# OCR JSON Comparison Report

Ground-truth JSON vs extracted JSON.

## 1. Settings

- **Date:** 2026-12-14 00:46:39
- **Models folder:** outputs\runs\20261214_002014_574410\extracted
- **Ground-truth folder:** groundtruths\Json_groundtruths
- **Models compared:** paddle, easyocr, rapidocr
- **Images compared:** Image1, Image2, Image3, Image4
- **Ignored characters:** '|'
- **Case sensitive:** Yes
- **Row match threshold:** 0.4

**How the data was prepared:** Before comparison all cell texts are trimmed, whitespace is collapsed and the ignored characters (default '|') are removed in BOTH the ground truth and the extracted JSON. Empty trailing cells and completely empty rows are dropped.

## 2. Metrics explained

### Cell Accuracy (%)
- **Formula:** `correct cells / non-empty ground-truth cells x 100`
- **Meaning:** A cell is correct when its text is identical to the ground truth AND it is in the same row and the same column. Rows are first aligned, so one missing or extra row does not shift everything below it.
- **How to read:** Higher is better. This is the strictest and most important score for table extraction.

### Cell Char Accuracy (%)
- **Formula:** `100 - Cell CER`
- **Meaning:** How close the extracted cell texts are to the ground truth at character level. Cell CER = (character edits over all cells, including missing and extra rows) / (characters in ground-truth cells).
- **How to read:** Higher is better. Gives partial credit for a cell that is almost right (for example 'Appel' instead of 'Apple').

### Row Accuracy (%)
- **Formula:** `rows that match completely / ground-truth rows x 100`
- **Meaning:** A row is correct only if all of its cells match exactly.
- **How to read:** Higher is better.

### Cell F1 (%)
- **Formula:** `2 x Precision x Recall / (Precision + Recall)`
- **Meaning:** Cell texts compared as a bag, ignoring position. Recall = ground-truth cells found / ground-truth cells. Precision = extracted cells that are real / extracted cells.
- **How to read:** If Cell F1 is much higher than Cell Accuracy, the content is right but it is placed in the wrong row or column.

### Row Count Match (%) / Column Count Match (%)
- **Formula:** `min(rows) / max(rows) x 100 (same for columns)`
- **Meaning:** Compares the size of the extracted table with the ground-truth table.
- **How to read:** 100% means the same number of rows (or columns).

### Missing rows / Extra rows
- **Formula:** `ground-truth rows without a partner / extracted rows without a partner`
- **Meaning:** A row is 'missing' when nothing in the model output resembles it (similarity below the row-matching threshold) and 'extra' when the model produced a row that is not in the ground truth.
- **How to read:** Lower is better.

### Overall vs per-image
- **Formula:** `Overall = totals of all images added up first`
- **Meaning:** Per-image scores are calculated for each image alone. Overall scores add up cells, characters and rows of all images first, so bigger tables weigh more.
- **How to read:** The ranking uses the Overall Cell Accuracy (ties: Cell Char Accuracy).

## 3. Overall ranking (best Cell Accuracy first)

| Rank | Model | Images | Cell Acc % | Cell Char Acc % | Row Acc % | Cell F1 % | Precision % | Recall % | Missing rows | Extra rows |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | paddle | 4 | 85.33 | 22.78 | 95.83 | 78.11 | 67.71 | 92.29 | 40 | 636 |
| 2 | easyocr | 4 | 53.11 | 19.06 | 37.54 | 52.56 | 46.08 | 61.16 | 69 | 615 |
| 3 | rapidocr | 4 | 47.87 | 0.00 | 34.83 | 47.36 | 41.01 | 56.04 | 106 | 714 |

## 4. Results per model

### paddle

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 100.00 | 100.00 | 100.00 | 100.00 | 251 | 251 | 2 | 2 | 0 | 0 | 399/399 |
| Image2 | 100.00 | 100.00 | 100.00 | 100.00 | 362 | 362 | 2 | 2 | 0 | 0 | 588/588 |
| Image3 | 0.00 | 0.00 | 0.00 | 21.21 | 40 | 636 | 10 | 2 | 40 | 636 | 0/255 |
| Image4 | 100.00 | 100.00 | 100.00 | 100.00 | 306 | 306 | 2 | 2 | 0 | 0 | 496/496 |

### easyocr

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 63.41 | 86.42 | 41.83 | 71.82 | 251 | 255 | 2 | 2 | 8 | 12 | 253/399 |
| Image2 | 62.24 | 79.47 | 38.95 | 70.18 | 362 | 383 | 2 | 2 | 10 | 31 | 366/588 |
| Image3 | 0.00 | 0.00 | 0.00 | 0.38 | 40 | 559 | 10 | 2 | 40 | 559 | 0/255 |
| Image4 | 61.29 | 85.84 | 37.25 | 71.03 | 306 | 308 | 2 | 2 | 11 | 13 | 304/496 |

### rapidocr

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 56.39 | 43.36 | 38.25 | 61.15 | 251 | 251 | 2 | 2 | 19 | 19 | 225/399 |
| Image2 | 55.95 | 33.16 | 35.08 | 58.83 | 362 | 386 | 2 | 2 | 24 | 48 | 329/588 |
| Image3 | 0.00 | 0.00 | 0.00 | 13.63 | 40 | 616 | 10 | 2 | 40 | 616 | 0/255 |
| Image4 | 56.05 | 37.21 | 36.27 | 60.20 | 306 | 314 | 2 | 2 | 23 | 31 | 278/496 |

## 5. Image-wise comparison

| Image | paddle Cell Acc % | easyocr Cell Acc % | rapidocr Cell Acc % | paddle Char Acc % | easyocr Char Acc % | rapidocr Char Acc % | Best (Cell Acc) |
|---|---|---|---|---|---|---|---|
| Image1 | 100.00 | 63.41 | 56.39 | 100.00 | 86.42 | 43.36 | paddle |
| Image2 | 100.00 | 62.24 | 55.95 | 100.00 | 79.47 | 33.16 | paddle |
| Image3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | all equal |
| Image4 | 100.00 | 61.29 | 56.05 | 100.00 | 85.84 | 37.21 | paddle |

## 6. Key findings

- Best overall model: paddle (Cell Accuracy 85.33%, Cell Char Accuracy 22.78%, Cell F1 78.11%).
- paddle: best image Image1 (100.00% Cell Acc), weakest image Image3 (0.00% Cell Acc).
- paddle: 40 ground-truth row(s) missing and 636 extra row(s) in total.
- easyocr: best image Image1 (63.41% Cell Acc), weakest image Image3 (0.00% Cell Acc).
- easyocr: 69 ground-truth row(s) missing and 615 extra row(s) in total.
- rapidocr: best image Image1 (56.39% Cell Acc), weakest image Image3 (0.00% Cell Acc).
- rapidocr: 106 ground-truth row(s) missing and 714 extra row(s) in total.

**Conclusion:** paddle extracted the tables most accurately in this evaluation.
