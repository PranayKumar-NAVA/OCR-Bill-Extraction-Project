"""Run preprocessing, OCR, layout, extraction, and HTML export as one versioned job."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ENGINE_CHOICES = ("rapidocr", "paddle", "easyocr")


def _resolve_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _run_stage(
    name: str,
    command: list[str],
    output_dir: Path,
    expected_count: int,
    pattern: str,
    manifest: dict,
    manifest_path: Path,
    excluded_names: frozenset[str] = frozenset(),
) -> None:
    stage = {
        "name": name,
        "command": command,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["stages"].append(stage)
    _write_manifest(manifest_path, manifest)
    started = time.perf_counter()

    try:
        subprocess.run(command, cwd=ROOT, check=True)
        produced = sorted(
            path for path in output_dir.rglob(pattern)
            if path.name not in excluded_names
        )
        if len(produced) != expected_count:
            raise RuntimeError(
                f"{name} produced {len(produced)} file(s), "
                f"expected {expected_count} matching {pattern!r} in {output_dir}"
            )
    except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
        stage["status"] = "failed"
        stage["error"] = str(error)
        stage["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        stage["completed_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "failed"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(manifest_path, manifest)
        raise
    except KeyboardInterrupt:
        stage["status"] = "interrupted"
        stage["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        stage["completed_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "interrupted"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(manifest_path, manifest)
        raise

    stage["status"] = "complete"
    stage["output_count"] = len(produced)
    stage["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    stage["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)


def run_pipeline(
    input_dir: Path,
    runs_root: Path,
    engines: list[str],
    debug: bool = False,
    binarize: bool = False,
    deskew: bool = True,
) -> Path:
    input_dir = input_dir.resolve()
    runs_root = runs_root.resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    source_images = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if not source_images:
        raise SystemExit(f"No supported images found in: {input_dir}")

    try:
        runs_root.relative_to(input_dir)
    except ValueError:
        pass
    else:
        raise SystemExit("Output runs directory must not be inside the input directory.")

    runs_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = runs_root / run_id
    run_dir.mkdir()
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "run_id": run_id,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(input_dir),
        "engines": engines,
        "stages": [],
    }
    _write_manifest(manifest_path, manifest)

    preprocessed_dir = run_dir / "preprocessed"
    preprocess_command = [
        sys.executable,
        str(ROOT / "src" / "preprocess.py"),
        str(input_dir),
        "-o",
        str(run_dir),
    ]
    if debug:
        preprocess_command.append("--debug")
    if binarize:
        preprocess_command.append("--binarize")
    if not deskew:
        preprocess_command.append("--no-deskew")

    print(f"Run ID: {run_id}")
    print(f"Versioned output: {run_dir}")
    _run_stage(
        "preprocess",
        preprocess_command,
        preprocessed_dir,
        len(source_images),
        "*.png",
        manifest,
        manifest_path,
    )

    ocr_dir = run_dir / "ocr"
    ocr_command = [
        sys.executable,
        str(ROOT / "src" / "ocr.py"),
        str(preprocessed_dir),
        "-o",
        str(ocr_dir),
        "--engines",
        *engines,
    ]
    _run_stage(
        "ocr",
        ocr_command,
        ocr_dir,
        len(source_images) * len(engines),
        "*.json",
        manifest,
        manifest_path,
        excluded_names=frozenset({"summary.json"}),
    )

    layout_dir = run_dir / "layout"
    _run_stage(
        "layout",
        [
            sys.executable,
            str(ROOT / "src" / "layout.py"),
            str(ocr_dir),
            "-o",
            str(layout_dir),
        ],
        layout_dir,
        len(source_images) * len(engines),
        "*_layout.json",
        manifest,
        manifest_path,
    )

    extracted_dir = run_dir / "extracted"
    _run_stage(
        "extract",
        [
            sys.executable,
            str(ROOT / "src" / "extract.py"),
            str(layout_dir),
            "-o",
            str(extracted_dir),
        ],
        extracted_dir,
        len(source_images) * len(engines),
        "*_structured.json",
        manifest,
        manifest_path,
    )

    html_dir = run_dir / "html"
    _run_stage(
        "export",
        [
            sys.executable,
            str(ROOT / "src" / "export.py"),
            str(extracted_dir),
            "-o",
            str(html_dir),
        ],
        html_dir,
        len(source_images) * len(engines),
        "*.html",
        manifest,
        manifest_path,
    )

    manifest["status"] = "complete"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)
    print(f"\nPipeline completed. All results are in: {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full OCR document pipeline into a timestamped output version."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "data" / "raw"),
        help="Input image folder (default: data/raw).",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(ROOT / "outputs" / "runs"),
        help="Parent folder for versioned pipeline outputs.",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=ENGINE_CHOICES,
        default=list(ENGINE_CHOICES),
        help="OCR engines to run (default: all three).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save before/after preprocessing comparisons for this run.",
    )
    parser.add_argument(
        "--binarize",
        action="store_true",
        help="Apply optional adaptive binarization during preprocessing.",
    )
    parser.add_argument(
        "--no-deskew",
        action="store_true",
        help="Disable deskewing.",
    )
    args = parser.parse_args()

    run_pipeline(
        input_dir=_resolve_path(args.input),
        runs_root=_resolve_path(args.runs_dir),
        engines=args.engines,
        debug=args.debug,
        binarize=args.binarize,
        deskew=not args.no_deskew,
    )


if __name__ == "__main__":
    main()
