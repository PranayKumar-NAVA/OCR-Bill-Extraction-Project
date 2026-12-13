# OCR JSON Comparison Report

Ground-truth JSON vs extracted JSON.

## 1. Settings

- **Date:** 2026-12-14 00:44:01
- **Models folder:** outputs\runs\20261214_002014_574410\ocr
- **Ground-truth folder:** groundtruths\Json_groundtruths
- **Models compared:** paddle, rapidocr, easyocr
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
| 1 | paddle | 4 | 2.70 | 0.00 | 0.00 | 18.33 | 44.18 | 11.57 | 922 | 92 |
| 2 | rapidocr | 4 | 1.04 | 0.00 | 0.00 | 11.25 | 27.46 | 7.08 | 927 | 96 |
| 3 | easyocr | 4 | 0.35 | 0.00 | 0.00 | 7.74 | 19.44 | 4.83 | 945 | 113 |

## 4. Results per model

### paddle

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 0.75 | 0.00 | 0.00 | 13.76 | 251 | 23 | 2 | 8 | 247 | 19 | 3/399 |
| Image2 | 0.51 | 0.00 | 0.00 | 6.91 | 362 | 36 | 2 | 8 | 358 | 32 | 3/588 |
| Image3 | 15.69 | 0.00 | 0.00 | 53.78 | 40 | 40 | 10 | 9 | 16 | 16 | 40/255 |
| Image4 | 0.20 | 0.00 | 0.00 | 8.23 | 306 | 30 | 2 | 8 | 301 | 25 | 1/496 |

### rapidocr

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 0.00 | 0.00 | 0.00 | 9.03 | 251 | 23 | 2 | 8 | 247 | 19 | 0/399 |
| Image2 | 0.17 | 0.00 | 0.00 | 3.45 | 362 | 36 | 2 | 8 | 358 | 32 | 1/588 |
| Image3 | 6.67 | 0.00 | 0.00 | 33.86 | 40 | 39 | 10 | 9 | 21 | 20 | 17/255 |
| Image4 | 0.00 | 0.00 | 0.00 | 5.15 | 306 | 30 | 2 | 8 | 301 | 25 | 0/496 |

### easyocr

| Image | Cell Acc % | Char Acc % | Row Acc % | F1 % | GT rows | OCR rows | GT cols | OCR cols | Missing | Extra | Correct cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 0.50 | 0.00 | 0.00 | 12.88 | 251 | 23 | 2 | 8 | 247 | 19 | 2/399 |
| Image2 | 0.51 | 0.00 | 0.00 | 7.76 | 362 | 36 | 2 | 8 | 358 | 32 | 3/588 |
| Image3 | 0.00 | 0.00 | 0.00 | 0.47 | 40 | 38 | 10 | 9 | 39 | 37 | 0/255 |
| Image4 | 0.20 | 0.00 | 0.00 | 8.92 | 306 | 30 | 2 | 8 | 301 | 25 | 1/496 |

## 5. Image-wise comparison

| Image | paddle Cell Acc % | rapidocr Cell Acc % | easyocr Cell Acc % | paddle Char Acc % | rapidocr Char Acc % | easyocr Char Acc % | Best (Cell Acc) |
|---|---|---|---|---|---|---|---|
| Image1 | 0.75 | 0.00 | 0.50 | 0.00 | 0.00 | 0.00 | paddle |
| Image2 | 0.51 | 0.17 | 0.51 | 0.00 | 0.00 | 0.00 | paddle, easyocr |
| Image3 | 15.69 | 6.67 | 0.00 | 0.00 | 0.00 | 0.00 | paddle |
| Image4 | 0.20 | 0.00 | 0.20 | 0.00 | 0.00 | 0.00 | paddle, easyocr |

## 6. Key findings

- Best overall model: paddle (Cell Accuracy 2.70%, Cell Char Accuracy 0.00%, Cell F1 18.33%).
- paddle: best image Image3 (15.69% Cell Acc), weakest image Image4 (0.20% Cell Acc).
- paddle: 922 ground-truth row(s) missing and 92 extra row(s) in total.
- paddle: Cell F1 (18.33%) is much higher than Cell Accuracy (2.70%): the text is found but placed in the wrong row/column.
- rapidocr: best image Image3 (6.67% Cell Acc), weakest image Image1 (0.00% Cell Acc).
- rapidocr: 927 ground-truth row(s) missing and 96 extra row(s) in total.
- easyocr: best image Image2 (0.51% Cell Acc), weakest image Image3 (0.00% Cell Acc).
- easyocr: 945 ground-truth row(s) missing and 113 extra row(s) in total.

**Conclusion:** paddle extracted the tables most accurately in this evaluation.
