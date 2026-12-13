#!/usr/bin/env python3
"""
compare_json.py

Compare the EXTRACTED JSON of each OCR model with the GROUND-TRUTH JSON and report how
accurate the extraction is (structure, rows, cells, characters).

Usage:
    python compare_json.py <models_path> -g <groundtruth_json_path> -o <outputpath>

Example:
    python testing\\compare_json.py outputs\\runs\\RUN_ID\\ocr -g groundtruths -o results

Expected layout:
    groundtruths/  Image1_groundtruth.json  Image2_groundtruth.json ...
    ocr/
      easyocr/   Image1.json  (or image1_easyocr_structured.json ...)
      paddle/    Image1.json ...
      rapidocr/  Image1.json ...

How it works (no fixed schema needed):
  1. Every JSON file (ground truth and model) is converted to a list of ROWS of CELLS.
     Supported shapes: list of rows, list of records, {"tables": [...]}, {"rows": [...]},
     cell lists with row/col indexes, key/value fields, and raw OCR detections
     (box + text), which are grouped into lines.
  2. Rows of the ground truth are aligned with rows of the model output (insertions and
     deletions are handled), then cells are compared.
  3. Metrics are calculated per image and overall, and saved as a readable report.

Outputs (in the -o folder):
    comparison_report.txt   readable report with metric explanations
    comparison_report.md    same report in Markdown (for README / GitHub)
    comparison_report.html  same results + side-by-side difference view of every table
"""

import argparse
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Edit distance
# --------------------------------------------------------------------------
try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    def edit_distance(a, b):
        return _RFLev.distance(a, b)

except ImportError:

    def edit_distance(a, b):
        """Levenshtein distance (pure Python fallback)."""
        if a == b:
            return 0
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i]
            for j, cb in enumerate(b, 1):
                curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = curr
        return prev[-1]


# --------------------------------------------------------------------------
# JSON -> rows of cells
# --------------------------------------------------------------------------
TEXT_KEYS = ("text", "rec_text", "transcription", "value", "content", "label", "word")
BOX_KEYS = ("bbox", "box", "points", "poly", "polygon", "dt_poly", "position", "coordinates")
CONTAINER_KEYS = ("tables", "table", "rows", "data", "results", "result", "cells",
                  "items", "lines", "ocr", "output", "content", "predictions", "words")
ROW_KEYS = ("row", "row_index", "row_idx", "r", "start_row", "row_id")
COL_KEYS = ("col", "column", "col_index", "column_index", "col_idx", "c", "start_col", "col_id")


def is_scalar(v):
    return not isinstance(v, (dict, list))


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def to_str(v):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def box_center(box):
    try:
        if isinstance(box, (list, tuple)) and box and isinstance(box[0], (list, tuple)):
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
        elif isinstance(box, (list, tuple)) and len(box) == 4 and all(is_num(v) for v in box):
            xs, ys = [box[0], box[2]], [box[1], box[3]]
        elif isinstance(box, (list, tuple)) and len(box) >= 8 and all(is_num(v) for v in box):
            xs, ys = box[0::2], box[1::2]
        else:
            return None
        return (sum(xs) / len(xs), sum(ys) / len(ys), max(ys) - min(ys))
    except (TypeError, ValueError, IndexError):
        return None


def as_ocr_item(it):
    if isinstance(it, (list, tuple)) and len(it) >= 2 and box_center(it[0]):
        if isinstance(it[1], str):
            return it[1], it[0]
        if isinstance(it[1], (list, tuple)) and it[1] and isinstance(it[1][0], str):
            return it[1][0], it[0]
    if isinstance(it, dict):
        text = next((it[k] for k in TEXT_KEYS if isinstance(it.get(k), str)), None)
        box = next((it[k] for k in BOX_KEYS if k in it), None)
        if text is not None and box is not None and box_center(box):
            return text, box
    return None


def boxes_to_grid(items):
    pts = []
    for text, box in items:
        cx, cy, h = box_center(box)
        pts.append((cy, cx, h, text))
    pts.sort()
    heights = sorted(p[2] for p in pts)
    med = heights[len(heights) // 2] or 10.0
    rows, cur, cur_y = [], [], None
    for cy, cx, h, text in pts:
        if cur_y is None or abs(cy - cur_y) <= 0.6 * med:
            cur.append((cx, text))
            cur_y = cy if cur_y is None else (cur_y * (len(cur) - 1) + cy) / len(cur)
        else:
            rows.append(cur)
            cur, cur_y = [(cx, text)], cy
    if cur:
        rows.append(cur)
    return [[t for _, t in sorted(r)] for r in rows]


def cells_to_grid(cells):
    rk = next((k for k in ROW_KEYS if all(k in c for c in cells)), None)
    ck = next((k for k in COL_KEYS if all(k in c for c in cells)), None)
    tk = next((k for k in TEXT_KEYS if all(k in c for c in cells)), None)
    if not (rk and ck and tk):
        return None
    try:
        grid = {(int(c[rk]), int(c[ck])): to_str(c[tk]) for c in cells}
    except (TypeError, ValueError):
        return None
    nr = max(r for r, _ in grid) + 1
    nc = max(c for _, c in grid) + 1
    return [[grid.get((r, c), "") for c in range(nc)] for r in range(nr)]


def extract_tables(obj, title="Table"):
    """Return a list of (title, grid)."""
    if isinstance(obj, dict) and isinstance(obj.get("rec_texts"), list):
        texts = obj["rec_texts"]
        boxes = obj.get("rec_polys") or obj.get("rec_boxes") or obj.get("dt_polys") or []
        if texts and len(boxes) == len(texts):
            return [(title, boxes_to_grid(list(zip(texts, boxes))))]
        return [(title, [[to_str(t)] for t in texts])]

    if isinstance(obj, list):
        if not obj:
            return []
        items = [as_ocr_item(i) for i in obj]
        if all(items):
            return [(title, boxes_to_grid(items))]
        if all(is_scalar(x) for x in obj):
            return [(title, [[to_str(x)] for x in obj])]
        if all(isinstance(r, (list, tuple)) and all(is_scalar(c) for c in r) for r in obj):
            return [(title, [[to_str(c) for c in r] for r in obj])]
        if all(isinstance(r, dict) and all(is_scalar(v) for v in r.values()) for r in obj):
            grid = cells_to_grid(obj)
            if grid:
                return [(title, grid)]
            keys = []
            for r in obj:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            return [(title, [keys] + [[to_str(r.get(k)) for k in keys] for r in obj])]
        out = []
        for i, x in enumerate(obj, 1):
            out += extract_tables(x, f"{title} {i}" if len(obj) > 1 else title)
        return out

    if isinstance(obj, dict):
        out = []
        for k in CONTAINER_KEYS:
            if isinstance(obj.get(k), (list, dict)):
                out += extract_tables(obj[k], f"{title} / {k}" if title != "Table" else k)
        if out:
            return out
        if obj and all(isinstance(v, list) and all(is_scalar(x) for x in v) for v in obj.values()) \
                and len({len(v) for v in obj.values()}) == 1:
            keys = list(obj)
            n = len(obj[keys[0]])
            return [(title, [keys] + [[to_str(obj[k][i]) for k in keys] for i in range(n)])]
        for k, v in obj.items():
            if isinstance(v, (list, dict)):
                out += extract_tables(v, f"{title} / {k}" if title != "Table" else k)
        if out:
            return out
        scalars = [[k, to_str(v)] for k, v in obj.items() if is_scalar(v)]
        if scalars:
            return [(title, scalars)]
    return []


# --------------------------------------------------------------------------
# Loading / normalising
# --------------------------------------------------------------------------
def read_text(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def norm_cell(s, ignore, lowercase):
    for ch in ignore:
        s = s.replace(ch, " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lowercase else s


def load_rows(path, ignore, lowercase):
    """JSON file -> (rows, number_of_tables). Each row is a list of normalised cell strings."""
    data = json.loads(read_text(path))
    tables = extract_tables(data)
    rows = []
    for _, grid in tables:
        for r in grid:
            cells = [norm_cell(c, ignore, lowercase) for c in r]
            while cells and not cells[-1]:
                cells.pop()
            if cells:
                rows.append(cells)
    return rows, len(tables)


GT_RE = re.compile(r"[_\-\s]*ground[_\-\s]*truths?$", re.IGNORECASE)


def is_gt_name(stem, suffix):
    """suffix 'auto' accepts _groundtruth, _ground_truth, -ground-truth, ' ground truth' ..."""
    if suffix == "auto":
        return bool(GT_RE.search(stem))
    return bool(suffix) and stem.lower().endswith(suffix.lower())


def base_name(stem, suffix):
    if suffix == "auto":
        return GT_RE.sub("", stem)
    return stem[: -len(suffix)] if is_gt_name(stem, suffix) else stem


def find_pred(preds, key, model, skipped):
    """Find the model JSON for image `key` (lowercase, e.g. 'image1').
    Accepts Image1.json, image1_easyocr_structured.json, Image1-paddle.json ...
    (the file name must START with the image name, followed by a non-alphanumeric
    character or the end, so 'image1' does not match 'image10')."""
    pat = re.compile(re.escape(key) + r"(?![0-9a-z])")
    cands = {stem: p for stem, p in preds.items() if pat.match(stem)}
    if not cands:
        return None
    if len(cands) == 1:
        return next(iter(cands.values()))
    stems = sorted(cands, key=lambda x: (0 if "structured" in x else 1, len(x), x))
    skipped.append(f"{model}: several files match '{key}' ({', '.join(stems)}); using '{stems[0]}'.")
    return cands[stems[0]]


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------
def sim(a, b):
    if not a and not b:
        return 1.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


def align_rows(gt_rows, pred_rows, min_sim):
    """Align rows (handles missing / extra rows). Returns sorted [(gt_idx, pred_idx)]."""
    g = [" ".join(r) for r in gt_rows]
    p = [" ".join(r) for r in pred_rows]
    n, m = len(g), len(p)
    S = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = sim(g[i], p[j])
            S[i][j] = s if s >= min_sim else 0.0
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            if S[i - 1][j - 1] > 0:
                best = max(best, dp[i - 1][j - 1] + S[i - 1][j - 1])
            dp[i][j] = best
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if S[i - 1][j - 1] > 0 and abs(dp[i][j] - (dp[i - 1][j - 1] + S[i - 1][j - 1])) < 1e-9:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif abs(dp[i][j] - dp[i - 1][j]) < 1e-9:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def compare(gt_rows, pred_rows, min_sim):
    pairs = align_rows(gt_rows, pred_rows, min_sim)
    m_g = {i: j for i, j in pairs}
    m_p = {j: i for i, j in pairs}

    gt_cells_n = sum(1 for r in gt_rows for c in r if c)
    pred_cells_n = sum(1 for r in pred_rows for c in r if c)
    gt_chars = sum(len(c) for r in gt_rows for c in r)

    correct = rows_exact = edits = 0
    for i, row in enumerate(gt_rows):
        if i in m_g:
            prow = pred_rows[m_g[i]]
            for c in range(max(len(row), len(prow))):
                gc = row[c] if c < len(row) else ""
                pc = prow[c] if c < len(prow) else ""
                if gc and gc == pc:
                    correct += 1
                edits += edit_distance(gc, pc)
            if row == prow:
                rows_exact += 1
        else:
            edits += sum(len(c) for c in row)
    for j, prow in enumerate(pred_rows):
        if j not in m_p:
            edits += sum(len(c) for c in prow)

    overlap = sum((Counter(c for r in gt_rows for c in r if c) &
                   Counter(c for r in pred_rows for c in r if c)).values())
    precision = overlap / pred_cells_n if pred_cells_n else (1.0 if not gt_cells_n else 0.0)
    recall = overlap / gt_cells_n if gt_cells_n else (1.0 if not pred_cells_n else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    gt_cols = max((len(r) for r in gt_rows), default=0)
    pred_cols = max((len(r) for r in pred_rows), default=0)

    def ratio(a, b):
        return 1.0 if a == b == 0 else min(a, b) / max(a, b)

    return {
        "gt_rows": len(gt_rows), "pred_rows": len(pred_rows),
        "gt_cols": gt_cols, "pred_cols": pred_cols,
        "row_count_match": ratio(len(gt_rows), len(pred_rows)),
        "col_count_match": ratio(gt_cols, pred_cols),
        "matched_rows": len(pairs),
        "missing_rows": len(gt_rows) - len(pairs),
        "extra_rows": len(pred_rows) - len(pairs),
        "gt_cells": gt_cells_n, "pred_cells": pred_cells_n, "correct_cells": correct,
        "cell_acc": correct / gt_cells_n if gt_cells_n else (1.0 if not pred_cells_n else 0.0),
        "row_acc": rows_exact / len(gt_rows) if gt_rows else (1.0 if not pred_rows else 0.0),
        "rows_exact": rows_exact,
        "gt_chars": gt_chars, "char_edits": edits,
        "cer": edits / max(gt_chars, 1),
        "char_acc": max(0.0, 1.0 - edits / max(gt_chars, 1)),
        "precision": precision, "recall": recall, "f1": f1, "overlap": overlap,
        "pairs": pairs,
    }


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def pct(x):
    return f"{x * 100:.2f}"


def text_table(headers, rows, left_cols=(0,)):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]

    def fmt(row):
        return "  ".join(str(c).ljust(widths[i]) if i in left_cols else str(c).rjust(widths[i])
                         for i, c in enumerate(row))

    return "\n".join([fmt(headers), "-" * (sum(widths) + 2 * (len(widths) - 1))] + [fmt(r) for r in rows])


METRICS = [
    ("Cell Accuracy (%)",
     "correct cells / non-empty ground-truth cells x 100",
     "A cell is correct when its text is identical to the ground truth AND it is in the "
     "same row and the same column. Rows are first aligned, so one missing or extra row does "
     "not shift everything below it.",
     "Higher is better. This is the strictest and most important score for table extraction."),
    ("Cell Char Accuracy (%)",
     "100 - Cell CER",
     "How close the extracted cell texts are to the ground truth at character level. "
     "Cell CER = (character edits over all cells, including missing and extra rows) / "
     "(characters in ground-truth cells).",
     "Higher is better. Gives partial credit for a cell that is almost right (for example "
     "'Appel' instead of 'Apple')."),
    ("Row Accuracy (%)",
     "rows that match completely / ground-truth rows x 100",
     "A row is correct only if all of its cells match exactly.",
     "Higher is better."),
    ("Cell F1 (%)",
     "2 x Precision x Recall / (Precision + Recall)",
     "Cell texts compared as a bag, ignoring position. Recall = ground-truth cells found / "
     "ground-truth cells. Precision = extracted cells that are real / extracted cells.",
     "If Cell F1 is much higher than Cell Accuracy, the content is right but it is placed in "
     "the wrong row or column."),
    ("Row Count Match (%) / Column Count Match (%)",
     "min(rows) / max(rows) x 100 (same for columns)",
     "Compares the size of the extracted table with the ground-truth table.",
     "100% means the same number of rows (or columns)."),
    ("Missing rows / Extra rows",
     "ground-truth rows without a partner / extracted rows without a partner",
     "A row is 'missing' when nothing in the model output resembles it (similarity below the "
     "row-matching threshold) and 'extra' when the model produced a row that is not in the "
     "ground truth.",
     "Lower is better."),
    ("Overall vs per-image",
     "Overall = totals of all images added up first",
     "Per-image scores are calculated for each image alone. Overall scores add up cells, "
     "characters and rows of all images first, so bigger tables weigh more.",
     "The ranking uses the Overall Cell Accuracy (ties: Cell Char Accuracy)."),
]

PREP = ("Before comparison all cell texts are trimmed, whitespace is collapsed and the ignored "
        "characters (default '|') are removed in BOTH the ground truth and the extracted JSON. "
        "Empty trailing cells and completely empty rows are dropped.")


def make_findings(rows, summary):
    f = []
    b = summary[0]
    f.append(f"Best overall model: {b['model']} (Cell Accuracy {pct(b['cell_acc'])}%, "
             f"Cell Char Accuracy {pct(b['char_acc'])}%, Cell F1 {pct(b['f1'])}%).")
    for s in summary:
        mr = [r for r in rows if r["model"] == s["model"]]
        worst = min(mr, key=lambda r: r["cell_acc"])
        best = max(mr, key=lambda r: r["cell_acc"])
        if best["cell_acc"] == worst["cell_acc"]:
            f.append(f"{s['model']}: Cell Accuracy is {pct(best['cell_acc'])}% on every image.")
        else:
            f.append(f"{s['model']}: best image {best['file']} ({pct(best['cell_acc'])}% Cell Acc), "
                     f"weakest image {worst['file']} ({pct(worst['cell_acc'])}% Cell Acc).")
        if s["missing_rows"] or s["extra_rows"]:
            f.append(f"{s['model']}: {s['missing_rows']} ground-truth row(s) missing and "
                     f"{s['extra_rows']} extra row(s) in total.")
        if s["f1"] - s["cell_acc"] > 0.15:
            f.append(f"{s['model']}: Cell F1 ({pct(s['f1'])}%) is much higher than Cell Accuracy "
                     f"({pct(s['cell_acc'])}%): the text is found but placed in the wrong row/column.")
        if s["char_acc"] - s["cell_acc"] > 0.25:
            f.append(f"{s['model']}: Cell Char Accuracy ({pct(s['char_acc'])}%) is far above Cell Accuracy "
                     f"({pct(s['cell_acc'])}%): many cells are almost right with small character errors.")
    return f


def image_compare(rows, summary, images):
    """Side-by-side scores of all models for each image."""
    models = [s["model"] for s in summary]
    look = {(r["model"], r["file"]): r for r in rows}
    headers = ["Image"] + [f"{m} Cell Acc %" for m in models] + [f"{m} Char Acc %" for m in models] + ["Best (Cell Acc)"]
    body = []
    for img in images:
        present = [m for m in models if (m, img) in look]
        if not present:
            continue
        top = max(look[(m, img)]["cell_acc"] for m in present)
        winners = [m for m in present if look[(m, img)]["cell_acc"] == top]
        label = "all equal" if len(winners) == len(present) and len(present) > 1 else ", ".join(winners)
        body.append([img]
                    + [pct(look[(m, img)]["cell_acc"]) if (m, img) in look else "-" for m in models]
                    + [pct(look[(m, img)]["char_acc"]) if (m, img) in look else "-" for m in models]
                    + [label])
    return headers, body


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build_md_report(ctx, rows, summary, findings):
    sh = ["Rank", "Model", "Images", "Cell Acc %", "Cell Char Acc %", "Row Acc %", "Cell F1 %",
          "Precision %", "Recall %", "Missing rows", "Extra rows"]
    sr = [[i, s["model"], s["images"], pct(s["cell_acc"]), pct(s["char_acc"]), pct(s["row_acc"]),
           pct(s["f1"]), pct(s["precision"]), pct(s["recall"]), s["missing_rows"], s["extra_rows"]]
          for i, s in enumerate(summary, 1)]
    ph = ["Image", "Cell Acc %", "Char Acc %", "Row Acc %", "F1 %", "GT rows", "OCR rows",
          "GT cols", "OCR cols", "Missing", "Extra", "Correct cells"]
    m = ["# OCR JSON Comparison Report", "", "Ground-truth JSON vs extracted JSON.", "", "## 1. Settings", ""]
    m += [f"- **{k}:** {v}" for k, v in ctx["settings"]]
    m += ["", f"**How the data was prepared:** {PREP}", "", "## 2. Metrics explained", ""]
    for name, formula, meaning, reading in METRICS:
        m += [f"### {name}", f"- **Formula:** `{formula}`", f"- **Meaning:** {meaning}",
              f"- **How to read:** {reading}", ""]
    m += ["## 3. Overall ranking (best Cell Accuracy first)", "", md_table(sh, sr), "", "## 4. Results per model", ""]
    for s in summary:
        pr = [[r["file"], pct(r["cell_acc"]), pct(r["char_acc"]), pct(r["row_acc"]), pct(r["f1"]),
               r["gt_rows"], r["pred_rows"], r["gt_cols"], r["pred_cols"], r["missing_rows"],
               r["extra_rows"], f"{r['correct_cells']}/{r['gt_cells']}"]
              for r in rows if r["model"] == s["model"]]
        m += [f"### {s['model']}", "", md_table(ph, pr), ""]
    ih, ib = image_compare(rows, summary, ctx["images"])
    m += ["## 5. Image-wise comparison", "", md_table(ih, ib), ""]
    if ctx["skipped"]:
        m += ["## Skipped / problems", ""] + [f"- {x}" for x in ctx["skipped"]] + [""]
    m += ["## 6. Key findings", ""] + [f"- {x}" for x in findings]
    m += ["", f"**Conclusion:** {summary[0]['model']} extracted the tables most accurately in this evaluation.", ""]
    return "\n".join(m)


def build_text_report(ctx, rows, summary, findings):
    sh = ["Rank", "Model", "Images", "Cell Acc %", "Cell Char Acc %", "Row Acc %", "Cell F1 %",
          "Precision %", "Recall %", "Missing rows", "Extra rows"]
    sr = [[i, s["model"], s["images"], pct(s["cell_acc"]), pct(s["char_acc"]), pct(s["row_acc"]),
           pct(s["f1"]), pct(s["precision"]), pct(s["recall"]), s["missing_rows"], s["extra_rows"]]
          for i, s in enumerate(summary, 1)]
    ph = ["Image", "Cell Acc %", "Char Acc %", "Row Acc %", "F1 %", "GT rows", "OCR rows",
          "GT cols", "OCR cols", "Missing", "Extra", "Correct cells"]

    bar = "=" * 110
    t = [bar, "OCR JSON COMPARISON REPORT (ground truth JSON vs extracted JSON)", bar, "", "1. SETTINGS", "-" * 11]
    t += [f"{k:<24}: {v}" for k, v in ctx["settings"]]
    t += ["", "How the data was prepared:", "  " + PREP, "", "2. METRICS EXPLAINED", "-" * 20]
    for name, formula, meaning, reading in METRICS:
        t += [f"* {name}", f"    Formula    : {formula}", f"    Meaning    : {meaning}",
              f"    How to read: {reading}", ""]
    t += ["3. OVERALL RANKING (best Cell Accuracy first)", "-" * 44, text_table(sh, sr, left_cols=(1,)), "",
          "4. RESULTS PER MODEL", "-" * 20, ""]
    for s in summary:
        pr = [[r["file"], pct(r["cell_acc"]), pct(r["char_acc"]), pct(r["row_acc"]), pct(r["f1"]),
               r["gt_rows"], r["pred_rows"], r["gt_cols"], r["pred_cols"], r["missing_rows"],
               r["extra_rows"], f"{r['correct_cells']}/{r['gt_cells']}"]
              for r in rows if r["model"] == s["model"]]
        t += [f"Model: {s['model']}", text_table(ph, pr), ""]
    ih, ib = image_compare(rows, summary, ctx["images"])
    t += ["5. IMAGE-WISE COMPARISON", "-" * 24, text_table(ih, ib, left_cols=(0, len(ih) - 1)), ""]
    if ctx["skipped"]:
        t += ["Skipped / problems:"] + [f"  - {x}" for x in ctx["skipped"]] + [""]
    t += ["6. KEY FINDINGS", "-" * 15] + [f"* {x}" for x in findings] + [""]
    t += [bar, f"Conclusion: {summary[0]['model']} extracted the tables most accurately in this evaluation.", bar, ""]
    return "\n".join(t)


# --------------------------------------------------------------------------
# HTML report
# --------------------------------------------------------------------------
CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1f2933}
header{background:#1f2937;color:#fff;padding:18px 28px} header h1{margin:0 0 4px;font-size:22px}
header p{margin:0;color:#cbd5e1;font-size:13px}
main{padding:20px 28px;max-width:1500px}
h2{margin:30px 0 10px;font-size:20px;border-left:5px solid #2563eb;padding-left:10px}
h3{margin:22px 0 8px;font-size:17px}
table.m{border-collapse:collapse;background:#fff;margin:6px 0 10px}
table.m th,table.m td{border:1px solid #d9dde3;padding:6px 12px;font-size:13px;text-align:right}
table.m th:first-child,table.m td:first-child,table.m td.l,table.m th.l{text-align:left}
table.m th{background:#eef2f7}
.metric{background:#fff;border:1px solid #d9dde3;border-radius:6px;padding:8px 14px;margin:8px 0;font-size:13.5px}
.metric b{font-size:14.5px} .metric code{background:#eef2f7;padding:1px 5px;border-radius:3px}
.find li{margin:4px 0;font-size:14px}
details{background:#fff;border:1px solid #d9dde3;border-radius:6px;margin:8px 0;padding:6px 12px}
summary{cursor:pointer;font-weight:600;font-size:14px}
summary .s{font-weight:400;color:#64748b;margin-left:8px;font-size:13px}
.scroll{overflow:auto;max-height:560px;margin-top:8px}
table.d{border-collapse:collapse;font-size:13px;width:100%}
table.d td,table.d th{border:1px solid #e2e6ea;padding:4px 8px;vertical-align:top;white-space:pre-wrap}
table.d th{background:#e8eef7;text-align:left;position:sticky;top:0}
tr.okrow td{background:#f0fdf4}
td.bad{background:#fef2f2} td.bad .g{color:#166534} td.bad .p{color:#b91c1c;font-weight:600}
tr.miss td{background:#fee2e2;color:#7f1d1d} tr.extra td{background:#ffedd5;color:#9a3412}
tr.okrow td.st{color:#166534} td.st{font-weight:600;white-space:nowrap}
body.onlydiff tr.okrow{display:none}
.legend{font-size:13px;margin:6px 0 10px;line-height:1.8}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px -1px 12px;border:1px solid #cbd5e1}
.err{color:#b91c1c;font-size:13px}
"""


def esc(x):
    return html.escape(str(x), quote=True)


def diff_table(gt_rows, pred_rows, pairs):
    n, m = len(gt_rows), len(pred_rows)
    ncols = max([len(r) for r in gt_rows + pred_rows] or [0])
    head = "<tr><th>GT row</th><th>Status</th>" + "".join(f"<th>Col {c + 1}</th>" for c in range(ncols)) + "</tr>"
    out, gi, pj = [head], 0, 0

    def cells(row, cls=""):
        return "".join(f"<td{cls}>{esc(row[c]) if c < len(row) and row[c] else '&nbsp;'}</td>" for c in range(ncols))

    for i, j in pairs + [(n, m)]:
        while gi < i:
            out.append(f'<tr class="miss"><td>{gi + 1}</td><td class="st">MISSING in OCR</td>{cells(gt_rows[gi])}</tr>')
            gi += 1
        while pj < j:
            out.append(f'<tr class="extra"><td>-</td><td class="st">EXTRA in OCR</td>{cells(pred_rows[pj])}</tr>')
            pj += 1
        if i < n and j < m:
            g, p = gt_rows[i], pred_rows[j]
            tds, bad = [], 0
            for c in range(ncols):
                gc = g[c] if c < len(g) else ""
                pc = p[c] if c < len(p) else ""
                if gc == pc:
                    tds.append(f"<td>{esc(gc) if gc else '&nbsp;'}</td>")
                else:
                    bad += 1
                    tds.append(f'<td class="bad"><div class="g">GT: {esc(gc) if gc else "(empty)"}</div>'
                               f'<div class="p">OCR: {esc(pc) if pc else "(empty)"}</div></td>')
            status = "OK" if not bad else f"{bad} wrong cell(s)"
            out.append(f'<tr class="{"okrow" if not bad else "diff"}"><td>{i + 1}</td>'
                       f'<td class="st">{status}</td>{"".join(tds)}</tr>')
            gi, pj = i + 1, j + 1
    return '<div class="scroll"><table class="d">' + "".join(out) + "</table></div>"


def build_html(ctx, rows, summary, findings, details):
    def mt(headers, body, left=(0,)):
        h = "".join(f'<th class="{"l" if i in left else ""}">{esc(x)}</th>' for i, x in enumerate(headers))
        b = "".join("<tr>" + "".join(f'<td class="{"l" if i in left else ""}">{esc(c)}</td>'
                                     for i, c in enumerate(r)) + "</tr>" for r in body)
        return f'<table class="m"><tr>{h}</tr>{b}</table>'

    sh = ["Rank", "Model", "Images", "Cell Acc %", "Cell Char Acc %", "Row Acc %", "Cell F1 %",
          "Precision %", "Recall %", "Missing rows", "Extra rows"]
    sr = [[i, s["model"], s["images"], pct(s["cell_acc"]), pct(s["char_acc"]), pct(s["row_acc"]),
           pct(s["f1"]), pct(s["precision"]), pct(s["recall"]), s["missing_rows"], s["extra_rows"]]
          for i, s in enumerate(summary, 1)]
    ph = ["Image", "Cell Acc %", "Char Acc %", "Row Acc %", "F1 %", "GT rows", "OCR rows",
          "GT cols", "OCR cols", "Missing", "Extra", "Correct cells"]

    p = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>OCR JSON comparison</title>"
         f"<style>{CSS}</style></head><body>",
         f"<header><h1>OCR JSON comparison: ground truth vs extracted</h1>"
         f"<p>Generated {esc(ctx['date'])} &middot; models: {esc(', '.join(s['model'] for s in summary))}</p></header><main>",
         "<h2 style='margin-top:0'>1. Overall ranking (best Cell Accuracy first)</h2>", mt(sh, sr, left=(1,)),
         "<h2>2. Key findings</h2><ul class='find'>" + "".join(f"<li>{esc(f)}</li>" for f in findings) + "</ul>",
         "<h2>3. Metrics explained</h2>", f"<div class='metric'>{esc(PREP)}</div>"]
    for name, formula, meaning, reading in METRICS:
        p.append(f"<div class='metric'><b>{esc(name)}</b><br>Formula: <code>{esc(formula)}</code><br>"
                 f"{esc(meaning)}<br><i>How to read: {esc(reading)}</i></div>")
    p.append("<h2>4. Results per model</h2>")
    p.append("<label style='font-size:13px'><input type='checkbox' id='od'> Show only differences in the tables below</label>"
             "<div class='legend'><span class='sw' style='background:#f0fdf4'></span>row fully correct"
             "<span class='sw' style='background:#fef2f2'></span>wrong cell (GT vs OCR shown)"
             "<span class='sw' style='background:#fee2e2'></span>ground-truth row missing in OCR"
             "<span class='sw' style='background:#ffedd5'></span>extra row produced by OCR</div>")
    for s in summary:
        p.append(f"<h3>{esc(s['model'])}</h3>")
        pr = [[r["file"], pct(r["cell_acc"]), pct(r["char_acc"]), pct(r["row_acc"]), pct(r["f1"]),
               r["gt_rows"], r["pred_rows"], r["gt_cols"], r["pred_cols"], r["missing_rows"],
               r["extra_rows"], f"{r['correct_cells']}/{r['gt_cells']}"]
              for r in rows if r["model"] == s["model"]]
        p.append(mt(ph, pr))
        for r in [r for r in rows if r["model"] == s["model"]]:
            gt_rows, pred_rows = details[(s["model"], r["file"])]
            p.append(f"<details><summary>{esc(r['file'])} - side-by-side differences"
                     f"<span class='s'>Cell Acc {pct(r['cell_acc'])}% &middot; {r['missing_rows']} missing / "
                     f"{r['extra_rows']} extra rows</span></summary>"
                     f"{diff_table(gt_rows, pred_rows, r['pairs'])}</details>")
    if ctx["skipped"]:
        p.append("<h3>Skipped / problems</h3><ul>" + "".join(f"<li class='err'>{esc(x)}</li>" for x in ctx["skipped"]) + "</ul>")
    p.append("</main><script>document.getElementById('od').onchange=e=>"
             "document.body.classList.toggle('onlydiff',e.target.checked);</script></body></html>")
    return "".join(p)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Compare extracted JSON of OCR models with ground-truth JSON",
        usage="python compare_json.py models_path -g groundtruth_json_path -o outputpath [options]",
    )
    ap.add_argument("inputpath", help="Folder whose sub-folders are the models (e.g. ocr)")
    ap.add_argument("-g", "--gt_dir", default=None,
                    help="Folder with ground-truth .json files (default: search under inputpath)")
    ap.add_argument("-o", "--output", default="comparison_results", help="Output folder (created if missing)")
    ap.add_argument("--gt_suffix", default="auto",
                    help="Ground-truth file suffix. Default 'auto' accepts _groundtruth, _ground_truth, -ground-truth ...")
    ap.add_argument("--models", nargs="+", default=None, help="Only these model folders")
    ap.add_argument("--ignore", default="|", help="Characters ignored in both texts (default '|')")
    ap.add_argument("--lowercase", action="store_true", help="Case-insensitive comparison")
    ap.add_argument("--min_row_sim", type=float, default=0.4,
                    help="Minimum text similarity (0-1) for two rows to count as the same row (default 0.4)")
    args = ap.parse_args()

    root = Path(args.inputpath)
    if not root.is_dir():
        sys.exit(f"Input path is not a folder: {root}")
    explicit = args.gt_dir is not None
    gt_dir = Path(args.gt_dir) if explicit else root
    if not gt_dir.is_dir():
        sys.exit(f"Ground-truth path is not a folder: {gt_dir}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_files = {}
    for p in sorted(gt_dir.rglob("*.json")):
        if explicit or is_gt_name(p.stem, args.gt_suffix):
            name = base_name(p.stem, args.gt_suffix)
            gt_files[name.lower()] = (name, p)
    if not gt_files:
        sys.exit(f"No ground-truth .json files found in {gt_dir}")

    models = {}
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        if explicit and d.resolve() == gt_dir.resolve():
            continue
        js = {p.stem.lower(): p for p in d.glob("*.json")
              if p.stem.lower() != "summary" and not is_gt_name(p.stem, args.gt_suffix)}
        if js:
            models[d.name] = js
    if args.models:
        models = {m: models[m] for m in args.models if m in models}
    if not models:
        sys.exit(f"No model folders with .json files found under '{root}'.\n"
                 f"First argument = folder that CONTAINS the model folders; ground truth goes in -g.")

    skipped, rows, summary, details = [], [], [], {}
    gt_cache = {}
    for key, (name, path) in sorted(gt_files.items(), key=lambda kv: natural_key(kv[0])):
        try:
            gt_cache[key] = load_rows(path, args.ignore, args.lowercase)[0]
            if not gt_cache[key]:
                skipped.append(f"Ground truth '{path.name}' contains no table/field data - ignored.")
                del gt_cache[key]
        except Exception as e:
            skipped.append(f"Ground truth '{path.name}' could not be read: {e}")

    print(f"Ground-truth files: {', '.join(gt_files[k][0] for k in gt_cache)}")
    print(f"Models detected:    {', '.join(models)}")

    for model, preds in models.items():
        tot = Counter()
        n_img = 0
        for key in sorted(gt_cache, key=natural_key):
            name = gt_files[key][0]
            pp = find_pred(preds, key, model, skipped)
            if pp is None:
                skipped.append(f"{model}: no JSON for '{name}'.")
                continue
            try:
                pred_rows, _ = load_rows(pp, args.ignore, args.lowercase)
            except Exception as e:
                skipped.append(f"{model}: could not read {pp.name}: {e}")
                continue
            if not pred_rows:
                skipped.append(f"{model}: {pp.name} has no table/field data (counted as all missing).")
            m = compare(gt_cache[key], pred_rows, args.min_row_sim)
            rows.append({"model": model, "file": name, **m})
            details[(model, name)] = (gt_cache[key], pred_rows)
            n_img += 1
            for k in ("gt_cells", "pred_cells", "correct_cells", "gt_chars", "char_edits", "gt_rows",
                      "rows_exact", "overlap", "missing_rows", "extra_rows"):
                tot[k] += m[k]
        if not n_img:
            continue
        p = tot["overlap"] / tot["pred_cells"] if tot["pred_cells"] else 0.0
        r = tot["overlap"] / tot["gt_cells"] if tot["gt_cells"] else 0.0
        cer = tot["char_edits"] / max(tot["gt_chars"], 1)
        summary.append({
            "model": model, "images": n_img,
            "cell_acc": tot["correct_cells"] / tot["gt_cells"] if tot["gt_cells"] else 0.0,
            "char_acc": max(0.0, 1 - cer), "cer": cer,
            "row_acc": tot["rows_exact"] / tot["gt_rows"] if tot["gt_rows"] else 0.0,
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "missing_rows": tot["missing_rows"], "extra_rows": tot["extra_rows"],
        })

    if not rows:
        ex_gt = ", ".join(gt_files[k][0] for k in list(gt_cache)[:4]) or "-"
        ex_m = "; ".join(f"{m}: {', '.join(list(p)[:4])}" for m, p in models.items())
        sys.exit("Nothing was compared: no model JSON has the same name as a ground-truth file.\n"
                 f"  Ground-truth names (after removing the suffix): {ex_gt}\n"
                 f"  Model file names: {ex_m}\n"
                 "  A model file must START with the ground-truth name, e.g. Image1_groundtruth.json <-> "
                 "Image1.json or image1_paddle_structured.json.\n"
                 "  If your ground-truth suffix is unusual, set it with --gt_suffix.")

    summary.sort(key=lambda s: (s["cell_acc"], s["char_acc"]), reverse=True)
    ctx = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "skipped": skipped,
        "images": [gt_files[k][0] for k in sorted(gt_cache, key=natural_key)],
        "settings": [
            ("Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Models folder", str(root)), ("Ground-truth folder", str(gt_dir)),
            ("Models compared", ", ".join(s["model"] for s in summary)),
            ("Images compared", ", ".join(gt_files[k][0] for k in sorted(gt_cache, key=natural_key))),
            ("Ignored characters", repr(args.ignore)),
            ("Case sensitive", "No" if args.lowercase else "Yes"),
            ("Row match threshold", str(args.min_row_sim)),
        ],
    }
    findings = make_findings(rows, summary)
    txt = build_text_report(ctx, rows, summary, findings)
    print(txt)
    (out_dir / "comparison_report.txt").write_text(txt, encoding="utf-8")
    (out_dir / "comparison_report.md").write_text(build_md_report(ctx, rows, summary, findings), encoding="utf-8")
    (out_dir / "comparison_report.html").write_text(build_html(ctx, rows, summary, findings, details),
                                                    encoding="utf-8")
    print(f"Saved to {out_dir}: comparison_report.txt, comparison_report.md, comparison_report.html")


if __name__ == "__main__":
    main()