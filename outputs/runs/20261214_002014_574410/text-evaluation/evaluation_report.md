# OCR Model Evaluation Report

## 1. Settings

- **Date:** 2026-12-14 00:46:19
- **Models folder:** outputs\runs\20261214_002014_574410\ocr
- **Ground-truth folder:** groundtruths\Test_groundtruths
- **Models evaluated:** paddle, rapidocr, easyocr
- **Images evaluated:** Image1, Image2, Image3, Image4
- **Ignored characters:** '|'
- **Case sensitive:** Yes

**How the text was prepared:** Before comparison, the ignored characters (default '|') are removed from BOTH the ground truth and the OCR text, and all spaces, tabs and line breaks are collapsed into a single space. Line-break and column-spacing differences are therefore not counted as errors.

## 2. Metrics explained

### Character Accuracy (Char Acc %)
- **Formula:** `100 - CER`
- **Meaning:** The percentage of characters the model read correctly.
- **How to read:** Higher is better. 100% means every character matches the ground truth.

### Word Accuracy (Word Acc %)
- **Formula:** `100 - WER`
- **Meaning:** The percentage of words the model read correctly and in the correct order.
- **How to read:** Higher is better. It is stricter than Char Acc: one wrong character makes the whole word wrong, and merged or split words count as errors.

### CER - Character Error Rate (%)
- **Formula:** `(substitutions + deletions + insertions) / characters in ground truth x 100`
- **Meaning:** How many single-character edits are needed to turn the OCR text into the ground truth (Levenshtein distance).
- **How to read:** Lower is better. 0% is a perfect match.

### WER - Word Error Rate (%)
- **Formula:** `(substituted + deleted + inserted words) / words in ground truth x 100`
- **Meaning:** The same calculation as CER, but on whole words.
- **How to read:** Lower is better. 0% is a perfect match.

### Token F1 (%)
- **Formula:** `2 x Precision x Recall / (Precision + Recall), on the bag of words`
- **Meaning:** How much the words of the OCR text overlap with the ground truth, ignoring word ORDER.
- **How to read:** Higher is better. If Token F1 is much higher than Word Acc, the model found the right words but in a different order (common in tables and multi-column layouts).

### Per-image vs Overall scores
- **Formula:** `Overall = total errors of all images / total ground-truth length of all images`
- **Meaning:** Per-image scores are calculated for each image on its own. Overall scores add up the errors and lengths of all images first, so a longer image has more influence. 'Avg' columns are plain averages of the per-image scores, where every image counts equally.
- **How to read:** Use Overall for the final ranking and the per-image scores to see where a model fails.

## 3. Overall ranking (best Char Acc first)

| Rank | Model | Images | Char Acc % | Word Acc % | CER % | WER % | Token F1 % | Avg Char Acc % | Avg Word Acc % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | paddle | 4 | 98.36 | 91.53 | 1.64 | 8.47 | 95.11 | 98.97 | 94.33 |
| 2 | rapidocr | 4 | 89.84 | 46.01 | 10.16 | 53.99 | 56.16 | 91.23 | 46.51 |
| 3 | easyocr | 4 | 71.00 | 58.77 | 29.00 | 41.23 | 71.15 | 81.12 | 69.87 |

## 4. Results per model

### paddle

| Image | Char Acc % | Word Acc % | CER % | WER % | Token F1 % | GT chars | OCR chars | Char edits | GT words | OCR words | Word edits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 100.00 | 100.00 | 0.00 | 0.00 | 100.00 | 736 | 736 | 0 | 128 | 128 | 0 |
| Image2 | 100.00 | 100.00 | 0.00 | 0.00 | 100.00 | 1272 | 1272 | 0 | 216 | 216 | 0 |
| Image3 | 95.87 | 77.30 | 4.13 | 22.70 | 80.45 | 1984 | 1996 | 82 | 304 | 315 | 69 |
| Image4 | 100.00 | 100.00 | 0.00 | 0.00 | 100.00 | 998 | 998 | 0 | 167 | 167 | 0 |

### rapidocr

| Image | Char Acc % | Word Acc % | CER % | WER % | Token F1 % | GT chars | OCR chars | Char edits | GT words | OCR words | Word edits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 92.66 | 42.97 | 7.34 | 57.03 | 53.40 | 736 | 686 | 54 | 128 | 78 | 73 |
| Image2 | 93.95 | 48.61 | 6.05 | 51.39 | 58.82 | 1272 | 1197 | 77 | 216 | 141 | 111 |
| Image3 | 83.82 | 41.78 | 16.18 | 58.22 | 49.52 | 1984 | 1814 | 321 | 304 | 221 | 177 |
| Image4 | 94.49 | 52.69 | 5.51 | 47.31 | 62.90 | 998 | 947 | 55 | 167 | 116 | 79 |

### easyocr

| Image | Char Acc % | Word Acc % | CER % | WER % | Token F1 % | GT chars | OCR chars | Char edits | GT words | OCR words | Word edits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Image1 | 97.96 | 92.97 | 2.04 | 7.03 | 94.44 | 736 | 724 | 15 | 128 | 124 | 9 |
| Image2 | 98.82 | 94.44 | 1.18 | 5.56 | 94.66 | 1272 | 1263 | 15 | 216 | 215 | 12 |
| Image3 | 29.49 | 1.64 | 70.51 | 98.36 | 3.28 | 1984 | 1407 | 1399 | 304 | 245 | 299 |
| Image4 | 98.20 | 90.42 | 1.80 | 9.58 | 92.22 | 998 | 991 | 18 | 167 | 167 | 16 |

## 5. Image-wise comparison

| Image | paddle Char% | rapidocr Char% | easyocr Char% | paddle Word% | rapidocr Word% | easyocr Word% | Best (Char Acc) |
|---|---|---|---|---|---|---|---|
| Image1 | 100.00 | 92.66 | 97.96 | 100.00 | 42.97 | 92.97 | paddle |
| Image2 | 100.00 | 93.95 | 98.82 | 100.00 | 48.61 | 94.44 | paddle |
| Image3 | 95.87 | 83.82 | 29.49 | 77.30 | 41.78 | 1.64 | paddle |
| Image4 | 100.00 | 94.49 | 98.20 | 100.00 | 52.69 | 90.42 | paddle |

## 6. Key findings

- Best overall model: paddle (Char Acc 98.36%, Word Acc 91.53%, Token F1 95.11%).
- paddle: best image is Image1 (100.00% Char Acc), weakest image is Image3 (95.87% Char Acc).
- rapidocr: best image is Image4 (94.49% Char Acc), weakest image is Image3 (83.82% Char Acc).
- rapidocr: Char Acc (89.84%) is much higher than Word Acc (46.01%). Small character or spacing errors (split or merged words) break many words.
- easyocr: best image is Image2 (98.82% Char Acc), weakest image is Image3 (29.49% Char Acc).
- easyocr: failed on Image3 (Char Acc below 50%). These images pull its overall score down; check the raw OCR output for them.

**Conclusion:** paddle is the most accurate model in this evaluation.
