"""
preprocess.py - adaptive image preprocessing for OCR.

Goal: adapt common document photos/scans (including dim, blurry, and unevenly
lit pages) for OCR while avoiding unnecessary changes to already-readable input.

Pipeline (each step is conditional, decided from measured image quality):
    load (EXIF-aware) -> resize -> measure quality -> illumination fix
    -> denoise -> contrast -> sharpen -> deskew -> (optional) binarize

Usage:
    python src/preprocess.py path/to/images -o out_dir --debug
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# Config: every threshold lives here, nothing is hardcoded per image.
# Calibrate these by looking at the metrics printed for your own images.
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessConfig:
    # size control
    max_long_side: int = 2400      # downscale anything bigger (saves OCR time)
    min_long_side: int = 1800      # upscale small documents while avoiding excessive enlargement
    max_upscale: float = 3.0

    # decision thresholds
    dark_median: float = 105.0     # median gray below this -> image is dim
    low_dyn_range: float = 105.0   # (p99 - p1) below this -> low contrast
    low_text_contrast: float = 70.0
    uneven_ratio: float = 0.10     # std/mean of paper brightness -> uneven lighting
    blur_var: float = 80.0         # Laplacian variance below this -> blurry
    text_blur_var: float = 300.0   # lower-quartile text-tile sharpness threshold
    noise_sigma: float = 7.0       # estimated noise std above this -> denoise

    # deskew
    deskew: bool = True
    max_skew_deg: float = 8.0
    min_skew_deg: float = 0.8

    # output
    binarize: bool = False         # keep OFF by default: hurts handwriting & faint ink
    to_bgr: bool = True            # OCR engines (Paddle/EasyOCR/docTR) expect 3 channels


@dataclass
class PreprocessResult:
    image: np.ndarray
    scale: float                   # resize factor applied vs. original
    skew_deg: float                # rotation applied (deg)
    steps: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Loading and resizing
# --------------------------------------------------------------------------- #
def load_image(src) -> np.ndarray:
    """Load path or ndarray as BGR uint8. Respects EXIF rotation (phone photos)."""
    if isinstance(src, (str, Path)):
        with Image.open(src) as opened:
            pil = ImageOps.exif_transpose(opened).convert("RGB")
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    else:
        img = np.asarray(src)

    if img.size == 0:
        raise ValueError("Cannot preprocess an empty image")
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _resize_long_side(img: np.ndarray, target: int, interp: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = target / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


# --------------------------------------------------------------------------- #
# Quality measurements
# --------------------------------------------------------------------------- #
def _blur_score(gray: np.ndarray) -> float:
    """Variance of Laplacian on a fixed-size copy (so it doesn't depend on resolution)."""
    small = _resize_long_side(gray, 1000, cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def _text_regions(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a normalized gray image and a mask of likely dark text."""
    small = _resize_long_side(gray, 1000, cv2.INTER_AREA)
    block_size = min(31, min(small.shape) if min(small.shape) % 2 else min(small.shape) - 1)
    if block_size < 3:
        _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    else:
        mask = cv2.adaptiveThreshold(
            small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            block_size, 15
        )
    return small, mask > 0


def _text_blur_score(gray: np.ndarray) -> float:
    """Estimate sharpness from text-bearing tiles, not the mostly blank page."""
    small, mask = _text_regions(gray)
    laplacian = cv2.Laplacian(small, cv2.CV_32F)
    tile_size = 64
    step = tile_size // 2
    scores = []
    for y in range(0, small.shape[0] - tile_size + 1, step):
        for x in range(0, small.shape[1] - tile_size + 1, step):
            tile_mask = mask[y:y + tile_size, x:x + tile_size]
            density = float(tile_mask.mean())
            if 0.005 < density < 0.35:
                scores.append(float(laplacian[y:y + tile_size, x:x + tile_size].var()))
    return float(np.percentile(scores, 25)) if scores else _blur_score(gray)


def _text_contrast(gray: np.ndarray) -> float:
    """Estimate ink-to-paper contrast while ignoring most of the blank margins."""
    small, mask = _text_regions(gray)
    fraction = float(mask.mean())
    if fraction < 0.001 or fraction > 0.45:
        return float(np.percentile(small, 99) - np.percentile(small, 1))
    return float(np.median(small[~mask]) - np.median(small[mask]))


def _noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer fast noise estimate."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) / (6.0 * (w - 2) * (h - 2)) * np.abs(conv).sum())


def _background(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Estimate the paper/illumination layer.
    Morphological closing removes dark text (thin strokes) and keeps paper brightness.
    Done on a small copy for speed, then resized back.
    Returns (background at full size, unevenness = std/mean of the paper layer).
    """
    h, w = gray.shape
    small = _resize_long_side(gray, 512, cv2.INTER_AREA)
    k = max(31, (min(small.shape) // 6) | 1)        # must be larger than text / thick strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    uneven = float(bg.std() / max(bg.mean(), 1.0))
    bg_full = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(bg_full, 1), uneven


# --------------------------------------------------------------------------- #
# Enhancement steps
# --------------------------------------------------------------------------- #
def _fix_illumination(gray: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Divide by the paper layer -> flat white background, fixes shadows AND dim images."""
    return cv2.divide(gray, bg.astype(gray.dtype), scale=255)


def _stretch(gray: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_p, hi_p])
    if hi - lo < 20:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _clahe(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray)


def _denoise(gray: np.ndarray, sigma: float) -> np.ndarray:
    h = float(min(8.0, max(4.0, sigma * 0.7)))
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def _sharpen(gray: np.ndarray, blur_var: float, threshold: float) -> np.ndarray:
    """Unsharp mask; the blurrier the image, the stronger the sharpening (capped)."""
    amount = float(np.clip(0.12 + (threshold - blur_var) / threshold * 0.12,
                           0.12, 0.24))
    soft = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return cv2.addWeighted(gray, 1.0 + amount, soft, -amount, 0)


def _estimate_skew(gray: np.ndarray, max_angle: float) -> float:
    """
    Projection-profile skew search on a small binarized copy.
    The right angle is the one where text lines become sharpest horizontal bands.
    Returns degrees (apply with cv2.getRotationMatrix2D(center, angle, 1)).
    """
    small = _resize_long_side(gray, 700, cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    sh, sw = bw.shape
    center = (sw / 2, sh / 2)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        r = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1, dtype=np.float32)
        return float(np.sum(np.diff(prof) ** 2))

    base = score(0.0)
    best = max(np.arange(-max_angle, max_angle + 0.01, 1.0), key=score)       # coarse
    best = max(np.arange(best - 1.0, best + 1.01, 0.1), key=score)            # fine
    # only trust it if it clearly beats "no rotation" (protects handwriting / sparse pages)
    return float(best) if score(best) > 1.05 * base else 0.0


def _rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate and fill the new corners with the paper colour (not replicated edge streaks)."""
    h, w = gray.shape[:2]
    if gray.ndim == 2:
        paper = int(np.percentile(gray, 90))
    else:
        paper = tuple(int(value) for value in np.percentile(gray, 90, axis=(0, 1)))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=paper)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def preprocess(src, cfg: PreprocessConfig | None = None) -> PreprocessResult:
    cfg = cfg or PreprocessConfig()
    t0 = time.perf_counter()
    steps: list[str] = []

    bgr = load_image(src)
    oh, ow = bgr.shape[:2]

    # 1) size normalisation --------------------------------------------------
    long_side = max(oh, ow)
    if long_side > cfg.max_long_side:
        bgr = _resize_long_side(bgr, cfg.max_long_side, cv2.INTER_AREA)
        steps.append("downscale")
    elif long_side < cfg.min_long_side:
        target = min(cfg.min_long_side, int(long_side * cfg.max_upscale))
        bgr = _resize_long_side(bgr, target, cv2.INTER_CUBIC)
        steps.append("upscale")
    scale = max(bgr.shape[:2]) / long_side

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = lab[:, :, 0]

    # 2) measure quality (decides which steps run) ---------------------------
    bg, uneven = _background(gray)
    p1, p99 = np.percentile(gray, [1, 99])
    metrics = {
        "median_brightness": float(np.median(gray)),
        "dyn_range": float(p99 - p1),
        "unevenness": uneven,
        "blur_var": _blur_score(gray),
        "text_blur_var": _text_blur_score(gray),
        "text_contrast": _text_contrast(gray),
        "noise_sigma": _noise_sigma(gray),
    }

    # 3) illumination (dim image and/or shadows) -----------------------------
    if uneven > cfg.uneven_ratio or metrics["median_brightness"] < cfg.dark_median:
        gray = _fix_illumination(gray, bg)
        steps.append("illumination")

    # 4) denoise BEFORE contrast/sharpen so we don't amplify noise -----------
    if metrics["noise_sigma"] > cfg.noise_sigma:
        gray = _denoise(gray, metrics["noise_sigma"])
        steps.append("denoise")

    # 5) contrast (re-measured after illumination fix) -----------------------
    p1, p99 = np.percentile(gray, [1, 99])
    if (p99 - p1) < cfg.low_dyn_range or _text_contrast(gray) < cfg.low_text_contrast:
        gray = _clahe(_stretch(gray))
        steps.append("contrast")

    # 6) sharpen blurry images -------------------------------------------------
    if (metrics["blur_var"] < cfg.blur_var
            or metrics["text_blur_var"] < cfg.text_blur_var):
        sharpness = min(metrics["blur_var"], metrics["text_blur_var"])
        threshold = (cfg.text_blur_var if metrics["text_blur_var"] < cfg.text_blur_var
                     else cfg.blur_var)
        gray = _sharpen(gray, sharpness, threshold)
        steps.append("sharpen")

    # 7) deskew ---------------------------------------------------------------
    skew = 0.0
    chroma = lab[:, :, 1:]
    if cfg.deskew:
        angle = _estimate_skew(gray, cfg.max_skew_deg)
        if abs(angle) >= cfg.min_skew_deg:
            gray = _rotate(gray, angle)
            chroma = _rotate(chroma, angle)
            skew = angle
            steps.append("deskew")

    # 8) optional binarisation ------------------------------------------------
    if cfg.binarize:
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 35, 15)
        steps.append("binarize")

    if cfg.to_bgr:
        out = cv2.cvtColor(np.dstack((gray, chroma)), cv2.COLOR_LAB2BGR)
    else:
        out = gray
    return PreprocessResult(
        image=out, scale=scale, skew_deg=skew, steps=steps, metrics=metrics,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# --------------------------------------------------------------------------- #
# CLI: run on a folder, save results + a JSON report (useful for calibration)
# --------------------------------------------------------------------------- #
def _side_by_side(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    h = 900
    def fit(im):
        s = h / im.shape[0]
        return cv2.resize(im, (max(1, int(im.shape[1] * s)), h), interpolation=cv2.INTER_AREA)
    return np.hstack([fit(before), fit(after)])


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptive OCR preprocessing")
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("-o", "--output", default="data",
                    help="main data output folder")
    ap.add_argument("--compare-output", default=None,
                    help="comparison folder (default: <output>/compared)")
    ap.add_argument("--binarize", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--debug", action="store_true", help="also save before/after comparison")
    args = ap.parse_args()

    cfg = PreprocessConfig(binarize=args.binarize, deskew=not args.no_deskew)
    inp = Path(args.input)
    if not inp.exists():
        ap.error(f"input path does not exist: {inp}")
    if inp.is_file():
        if inp.suffix.lower() not in IMAGE_EXTS:
            ap.error(f"unsupported image type: {inp.suffix}")
        files = [inp]
    else:
        files = sorted(
            p for p in inp.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    if not files:
        ap.error(f"no supported images found in: {inp}")

    output_dir = Path(args.output)
    out_dir = output_dir / "preprocessed"
    compare_dir = (Path(args.compare_output) if args.compare_output
                   else output_dir / "compared")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.debug:
        compare_dir.mkdir(parents=True, exist_ok=True)

    report = []
    for f in files:
        res = preprocess(f, cfg)
        relative_name = f.stem if inp.is_file() else str(f.relative_to(inp).with_suffix(""))
        relative_name = relative_name.replace("/", "__").replace("\\", "__")
        cv2.imwrite(str(out_dir / f"{relative_name}.png"), res.image)
        if args.debug:
            comparison = _side_by_side(load_image(f), res.image)
            cv2.imwrite(str(compare_dir / f"{relative_name}_compare.jpg"), comparison)
        row = {
            "file": f.name, "scale": round(res.scale, 3), "skew_deg": round(res.skew_deg, 2),
            "steps": res.steps, "time_ms": round(res.elapsed_ms, 1),
            **{k: round(v, 3) for k, v in res.metrics.items()},
        }
        report.append(row)
        print(f"{f.name:30s} {res.elapsed_ms:7.1f} ms  steps={res.steps}  "
              f"bright={res.metrics['median_brightness']:.0f} "
              f"blur={res.metrics['text_blur_var']:.0f} "
              f"noise={res.metrics['noise_sigma']:.1f} uneven={res.metrics['unevenness']:.3f}")

    (out_dir / "preprocess_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {len(report)} image(s) + preprocess_report.json to {out_dir}/")


if __name__ == "__main__":
    main()
