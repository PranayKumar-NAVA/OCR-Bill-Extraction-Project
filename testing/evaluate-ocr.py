#!/usr/bin/env python3
"""
evaluate_ocr.py

Measure the accuracy of several OCR models against ground-truth .txt files
and save one fully explained, easy-to-read report (no CSV files).

Usage:
    python evaluate_ocr.py <models_path> -g <groundtruth_path> -o <outputpath>

Example:
    python testing\\evaluate-ocr.py outputs\\runs\\RUN_ID\\ocr -g groundtruths -o results

Outputs (written to the -o folder, created if missing):
    evaluation_report.txt   readable report (also printed in the terminal)
    evaluation_report.md    same report in Markdown (for README / GitHub)
"""

import argparse
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Edit distance (uses rapidfuzz if installed, otherwise a pure-Python fallback)
# --------------------------------------------------------------------------
try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    def edit_distance(a, b):
        return _RFLev.distance(a, b)

except ImportError:

    def edit_distance(a, b):
        """Classic Levenshtein distance, O(len(a)*len(b)), memory O(min)."""
        if a == b:
            return 0
        if len(a) < len(b):
            a, b = b, a
        if len(b) == 0:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i]
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                curr.append(min(prev[j] + 1,          # deletion
                                curr[j - 1] + 1,      # insertion
                                prev[j - 1] + cost))  # substitution
            prev = curr
        return prev[-1]


# --------------------------------------------------------------------------
# Text handling
# --------------------------------------------------------------------------
def read_text(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def normalize(text: str, ignore_chars: str = "|", lowercase: bool = False) -> str:
    """Remove ignored characters (default '|'), collapse whitespace."""
    for ch in ignore_chars:
        text = text.replace(ch, " ")
    text = re.sub(r"\s+", " ", text).strip()
    if lowercase:
        text = text.lower()
    return text


def is_gt(path: Path, suffix: str) -> bool:
    return bool(suffix) and path.stem.lower().endswith(suffix.lower())


def base_name(stem: str, suffix: str) -> str:
    """'Image1_groundtruth' -> 'Image1'."""
    if suffix and stem.lower().endswith(suffix.lower()):
        return stem[: -len(suffix)]
    return stem


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def token_f1(gt_words, pred_words):
    if not gt_words and not pred_words:
        return 1.0
    if not gt_words or not pred_words:
        return 0.0
    common = Counter(gt_words) & Counter(pred_words)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_words)
    recall = overlap / len(gt_words)
    return 2 * precision * recall / (precision + recall)


def evaluate_pair(gt: str, pred: str):
    gt_words, pred_words = gt.split(), pred.split()

    char_edits = edit_distance(gt, pred)
    word_edits = edit_distance(gt_words, pred_words)
    cer = char_edits / max(len(gt), 1)
    wer = word_edits / max(len(gt_words), 1)

    return {
        "cer": cer,
        "char_acc": max(0.0, 1.0 - cer),
        "wer": wer,
        "word_acc": max(0.0, 1.0 - wer),
        "token_f1": token_f1(gt_words, pred_words),
        "gt_chars": len(gt),
        "pred_chars": len(pred),
        "gt_words": len(gt_words),
        "pred_words": len(pred_words),
        "char_edits": char_edits,
        "word_edits": word_edits,
    }


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------
def find_ground_truth(gt_dir: Path, suffix: str, explicit: bool):
    gt = {}
    for p in sorted(gt_dir.rglob("*.txt")):
        if explicit or is_gt(p, suffix):
            name = base_name(p.stem, suffix)
            gt[name.lower()] = (name, p)
    return gt


def find_models(root: Path, suffix: str, skip_dir: Path = None, only=None):
    models = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if skip_dir is not None and d.resolve() == skip_dir.resolve():
            continue
        txts = [p for p in d.glob("*.txt") if not is_gt(p, suffix)]
        if txts:
            models[d.name] = {p.stem.lower(): p for p in txts}
    if only:
        models = {m: models[m] for m in only if m in models}
    return models


# --------------------------------------------------------------------------
# Report building
# --------------------------------------------------------------------------
def pct(x):
    return f"{x * 100:.2f}"


def text_table(headers, rows, left_cols=(0,)):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]

    def fmt(row):
        return "  ".join(
            str(c).ljust(widths[i]) if i in left_cols else str(c).rjust(widths[i])
            for i, c in enumerate(row)
        )

    line = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([fmt(headers), line] + [fmt(r) for r in rows])


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# (name, formula, meaning, how to read it)
METRICS = [
    ("Character Accuracy (Char Acc %)",
     "100 - CER",
     "The percentage of characters the model read correctly.",
     "Higher is better. 100% means every character matches the ground truth."),
    ("Word Accuracy (Word Acc %)",
     "100 - WER",
     "The percentage of words the model read correctly and in the correct order.",
     "Higher is better. It is stricter than Char Acc: one wrong character makes the "
     "whole word wrong, and merged or split words count as errors."),
    ("CER - Character Error Rate (%)",
     "(substitutions + deletions + insertions) / characters in ground truth x 100",
     "How many single-character edits are needed to turn the OCR text into the "
     "ground truth (Levenshtein distance).",
     "Lower is better. 0% is a perfect match."),
    ("WER - Word Error Rate (%)",
     "(substituted + deleted + inserted words) / words in ground truth x 100",
     "The same calculation as CER, but on whole words.",
     "Lower is better. 0% is a perfect match."),
    ("Token F1 (%)",
     "2 x Precision x Recall / (Precision + Recall), on the bag of words",
     "How much the words of the OCR text overlap with the ground truth, ignoring "
     "word ORDER.",
     "Higher is better. If Token F1 is much higher than Word Acc, the model found "
     "the right words but in a different order (common in tables and multi-column "
     "layouts)."),
    ("Per-image vs Overall scores",
     "Overall = total errors of all images / total ground-truth length of all images",
     "Per-image scores are calculated for each image on its own. Overall scores add "
     "up the errors and lengths of all images first, so a longer image has more "
     "influence. 'Avg' columns are plain averages of the per-image scores, where every "
     "image counts equally.",
     "Use Overall for the final ranking and the per-image scores to see where a "
     "model fails."),
]

PREPROCESSING = (
    "Before comparison, the ignored characters (default '|') are removed from BOTH the "
    "ground truth and the OCR text, and all spaces, tabs and line breaks are collapsed "
    "into a single space. Line-break and column-spacing differences are therefore not "
    "counted as errors."
)


def make_findings(rows, summary):
    findings = []
    best = summary[0]
    best_word = max(summary, key=lambda s: s["word_acc"])
    best_f1 = max(summary, key=lambda s: s["token_f1"])

    findings.append(f"Best overall model: {best['model']} "
                    f"(Char Acc {pct(best['char_acc'])}%, Word Acc {pct(best['word_acc'])}%, "
                    f"Token F1 {pct(best['token_f1'])}%).")
    if best_word["model"] != best["model"]:
        findings.append(f"Best word accuracy: {best_word['model']} ({pct(best_word['word_acc'])}%).")
    if best_f1["model"] != best["model"]:
        findings.append(f"Best Token F1: {best_f1['model']} ({pct(best_f1['token_f1'])}%).")

    for s in summary:
        m_rows = [r for r in rows if r["model"] == s["model"]]
        worst = min(m_rows, key=lambda r: r["char_acc"])
        best_img = max(m_rows, key=lambda r: r["char_acc"])
        findings.append(f"{s['model']}: best image is {best_img['file']} ({pct(best_img['char_acc'])}% Char Acc), "
                        f"weakest image is {worst['file']} ({pct(worst['char_acc'])}% Char Acc).")

        failed = [r["file"] for r in m_rows if r["char_acc"] < 0.5]
        if failed:
            findings.append(f"{s['model']}: failed on {', '.join(failed)} (Char Acc below 50%). "
                            f"These images pull its overall score down; check the raw OCR output for them.")
        elif s["avg_char_acc"] - s["char_acc"] > 0.05:
            findings.append(f"{s['model']}: overall Char Acc ({pct(s['char_acc'])}%) is lower than the per-image "
                            f"average ({pct(s['avg_char_acc'])}%), so a poor result on a long image weighs heavily.")

        if s["token_f1"] - s["word_acc"] > 0.15:
            findings.append(f"{s['model']}: Token F1 ({pct(s['token_f1'])}%) is much higher than Word Acc "
                            f"({pct(s['word_acc'])}%). The words are mostly found but in a different order.")
        elif s["char_acc"] - s["word_acc"] > 0.25:
            findings.append(f"{s['model']}: Char Acc ({pct(s['char_acc'])}%) is much higher than Word Acc "
                            f"({pct(s['word_acc'])}%). Small character or spacing errors "
                            f"(split or merged words) break many words.")
    return findings


def build_reports(ctx, rows, summary):
    models = [s["model"] for s in summary]
    images = ctx["images"]

    settings = [
        ("Date", ctx["date"]),
        ("Models folder", ctx["models_path"]),
        ("Ground-truth folder", ctx["gt_path"]),
        ("Models evaluated", ", ".join(models)),
        ("Images evaluated", ", ".join(images)),
        ("Ignored characters", repr(ctx["ignore"])),
        ("Case sensitive", "No" if ctx["lowercase"] else "Yes"),
    ]

    # --- tables ---
    sum_headers = ["Rank", "Model", "Images", "Char Acc %", "Word Acc %", "CER %", "WER %",
                   "Token F1 %", "Avg Char Acc %", "Avg Word Acc %"]
    sum_rows = [[i, s["model"], s["files"], pct(s["char_acc"]), pct(s["word_acc"]), pct(s["cer"]),
                 pct(s["wer"]), pct(s["token_f1"]), pct(s["avg_char_acc"]), pct(s["avg_word_acc"])]
                for i, s in enumerate(summary, 1)]

    model_headers = ["Image", "Char Acc %", "Word Acc %", "CER %", "WER %", "Token F1 %",
                     "GT chars", "OCR chars", "Char edits", "GT words", "OCR words", "Word edits"]

    def model_rows(model):
        return [[r["file"], pct(r["char_acc"]), pct(r["word_acc"]), pct(r["cer"]), pct(r["wer"]),
                 pct(r["token_f1"]), r["gt_chars"], r["pred_chars"], r["char_edits"],
                 r["gt_words"], r["pred_words"], r["word_edits"]]
                for r in rows if r["model"] == model]

    # image-wise comparison (Char Acc and Word Acc side by side)
    lookup = {(r["model"], r["file"]): r for r in rows}
    cmp_headers = ["Image"] + [f"{m} Char%" for m in models] + [f"{m} Word%" for m in models] + ["Best (Char Acc)"]
    cmp_rows = []
    for img in images:
        present = [m for m in models if (m, img) in lookup]
        if not present:
            continue
        winner = max(present, key=lambda m: lookup[(m, img)]["char_acc"])
        cmp_rows.append(
            [img]
            + [pct(lookup[(m, img)]["char_acc"]) if (m, img) in lookup else "-" for m in models]
            + [pct(lookup[(m, img)]["word_acc"]) if (m, img) in lookup else "-" for m in models]
            + [winner]
        )

    findings = make_findings(rows, summary)

    # ======================= plain text =======================
    bar = "=" * 110
    t = [bar, "OCR MODEL EVALUATION REPORT", bar, ""]

    t += ["1. SETTINGS", "-" * 11]
    t += [f"{k:<22}: {v}" for k, v in settings]
    t += ["", "How the text was prepared:", "  " + PREPROCESSING, ""]

    t += ["2. METRICS EXPLAINED", "-" * 20]
    for name, formula, meaning, reading in METRICS:
        t += [f"* {name}",
              f"    Formula   : {formula}",
              f"    Meaning   : {meaning}",
              f"    How to read: {reading}", ""]

    t += ["3. OVERALL RANKING (best Char Acc first)", "-" * 40,
          text_table(sum_headers, sum_rows, left_cols=(1,)), ""]

    t += ["4. RESULTS PER MODEL", "-" * 20, ""]
    for s in summary:
        t += [f"Model: {s['model']}",
              text_table(model_headers, model_rows(s["model"]), left_cols=(0,)), ""]

    t += ["5. IMAGE-WISE COMPARISON", "-" * 24, text_table(cmp_headers, cmp_rows, left_cols=(0, len(cmp_headers) - 1)), ""]

    t += ["6. KEY FINDINGS", "-" * 15] + [f"* {f}" for f in findings] + [""]
    t += [bar, f"Conclusion: {summary[0]['model']} is the most accurate model in this evaluation.", bar, ""]
    txt = "\n".join(t)

    # ======================= markdown =======================
    m = ["# OCR Model Evaluation Report", "", "## 1. Settings", ""]
    m += [f"- **{k}:** {v}" for k, v in settings]
    m += ["", f"**How the text was prepared:** {PREPROCESSING}", "", "## 2. Metrics explained", ""]
    for name, formula, meaning, reading in METRICS:
        m += [f"### {name}", f"- **Formula:** `{formula}`", f"- **Meaning:** {meaning}",
              f"- **How to read:** {reading}", ""]
    m += ["## 3. Overall ranking (best Char Acc first)", "", md_table(sum_headers, sum_rows), "",
          "## 4. Results per model", ""]
    for s in summary:
        m += [f"### {s['model']}", "", md_table(model_headers, model_rows(s["model"])), ""]
    m += ["## 5. Image-wise comparison", "", md_table(cmp_headers, cmp_rows), "",
          "## 6. Key findings", ""]
    m += [f"- {f}" for f in findings]
    m += ["", f"**Conclusion:** {summary[0]['model']} is the most accurate model in this evaluation.", ""]
    md = "\n".join(m)

    return txt, md


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Evaluate OCR models against ground-truth .txt files",
        usage="python evaluate_ocr.py models_path -g groundtruth_path -o outputpath [options]",
    )
    ap.add_argument("inputpath", help="Folder whose sub-folders are the models (e.g. ocr)")
    ap.add_argument("-g", "--gt_dir", default=None,
                    help="Folder with ground-truth .txt files (default: search under inputpath)")
    ap.add_argument("-o", "--output", default="evaluation_results",
                    help="Output folder (created if missing). Default: evaluation_results")
    ap.add_argument("--gt_suffix", default="_groundtruth",
                    help="Suffix of ground-truth file names (default: _groundtruth)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Only evaluate these model folders (default: auto-detect all)")
    ap.add_argument("--ignore", default="|", help="Characters to ignore in both texts (default: '|')")
    ap.add_argument("--lowercase", action="store_true", help="Case-insensitive comparison")
    args = ap.parse_args()

    root = Path(args.inputpath)
    if not root.is_dir():
        sys.exit(f"Input path is not a folder: {root}")

    explicit_gt = args.gt_dir is not None
    gt_dir = Path(args.gt_dir) if explicit_gt else root
    if not gt_dir.is_dir():
        sys.exit(f"Ground-truth path is not a folder: {gt_dir}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_files = find_ground_truth(gt_dir, args.gt_suffix, explicit_gt)
    if not gt_files:
        sys.exit(f"No ground-truth .txt files found in {gt_dir}")

    models = find_models(root, args.gt_suffix, skip_dir=gt_dir if explicit_gt else None, only=args.models)
    if not models:
        sys.exit(
            f"No model folders with .txt files found under '{root}'.\n"
            f"The first argument must be the folder that CONTAINS the model folders "
            f"(easyocr, paddle, rapidocr), and ground truth goes in -g.\n"
            f"Example: python evaluate-ocr.py ocr -g groundtruths -o results"
        )

    rows = []
    summary = []

    for model, preds in models.items():
        tot = Counter()
        f1_list, char_list, word_list = [], [], []

        for key, (name, gt_path) in gt_files.items():
            pred_path = preds.get(key)
            if pred_path is None:
                print(f"[WARN] {model}: no prediction .txt for '{name}'")
                continue

            gt = normalize(read_text(gt_path), args.ignore, args.lowercase)
            pred = normalize(read_text(pred_path), args.ignore, args.lowercase)
            m = evaluate_pair(gt, pred)

            tot["gt_chars"] += m["gt_chars"]
            tot["char_edits"] += m["char_edits"]
            tot["gt_words"] += m["gt_words"]
            tot["word_edits"] += m["word_edits"]
            f1_list.append(m["token_f1"])
            char_list.append(m["char_acc"])
            word_list.append(m["word_acc"])

            rows.append({"model": model, "file": name, **m})

        if not f1_list:
            continue

        cer = tot["char_edits"] / max(tot["gt_chars"], 1)
        wer = tot["word_edits"] / max(tot["gt_words"], 1)
        summary.append({
            "model": model,
            "files": len(f1_list),
            "cer": cer,
            "char_acc": max(0.0, 1 - cer),
            "wer": wer,
            "word_acc": max(0.0, 1 - wer),
            "token_f1": sum(f1_list) / len(f1_list),
            "avg_char_acc": sum(char_list) / len(char_list),
            "avg_word_acc": sum(word_list) / len(word_list),
        })

    if not rows:
        sys.exit("Nothing was evaluated. Check that file names match (e.g. Image1_groundtruth.txt <-> Image1.txt).")

    summary.sort(key=lambda s: s["char_acc"], reverse=True)

    ctx = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "models_path": str(root),
        "gt_path": str(gt_dir),
        "images": [n for n, _ in gt_files.values()],
        "ignore": args.ignore,
        "lowercase": args.lowercase,
    }
    txt, md = build_reports(ctx, rows, summary)

    print(txt)

    (out_dir / "evaluation_report.txt").write_text(txt, encoding="utf-8")
    (out_dir / "evaluation_report.md").write_text(md, encoding="utf-8")
    print(f"Report saved to: {out_dir / 'evaluation_report.txt'}  and  {out_dir / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()