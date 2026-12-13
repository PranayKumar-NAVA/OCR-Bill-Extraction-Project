
"""
layout.py
---------
Generic OCR layout analysis for multiple OCR engines.

Features:
1. Automatically discovers OCR engine folders.
2. Recursively discovers OCR JSON files.
3. Supports common PaddleOCR, EasyOCR, RapidOCR and normalized JSON formats.
4. Normalizes bounding boxes.
5. Groups text detections into lines.
6. Groups lines into blocks.
7. Identifies potential table regions using geometric heuristics.
8. Saves one layout JSON per OCR JSON input.
9. Does not modify original OCR JSON, images or TXT files.

Run:
    python src/layout.py outputs -o outputs/layout

Optional:
    python src/layout.py outputs/paddle -o outputs/layout/paddle
"""

import argparse
import json
import re
from pathlib import Path
from collections import Counter
from statistics import median


# ---------------------------------------------------------
# BASIC HELPERS
# ---------------------------------------------------------

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_text(text):
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def get_bbox(points):
    """
    Convert different bounding-box formats into:
    [x1, y1, x2, y2]

    Supported:
    [x1, y1, x2, y2]
    [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """

    if not isinstance(points, (list, tuple)):
        return None

    try:
        # Flat box
        if len(points) == 4 and all(
            isinstance(v, (int, float)) for v in points
        ):
            x1, y1, x2, y2 = map(float, points)

        # Polygon / quadrilateral
        else:
            coords = []

            for point in points:
                if (
                    isinstance(point, (list, tuple))
                    and len(point) >= 2
                ):
                    coords.append(
                        (float(point[0]), float(point[1]))
                    )

            if not coords:
                return None

            xs = [p[0] for p in coords]
            ys = [p[1] for p in coords]

            x1, y1 = min(xs), min(ys)
            x2, y2 = max(xs), max(ys)

        if x2 < x1:
            x1, x2 = x2, x1

        if y2 < y1:
            y1, y2 = y2, y1

        return [x1, y1, x2, y2]

    except (TypeError, ValueError, IndexError):
        return None


def make_detection(text, bbox, confidence=None, detection_id=None):
    text = normalize_text(text)
    box = get_bbox(bbox)

    if not text or box is None:
        return None

    x1, y1, x2, y2 = box

    return {
        "id": detection_id,
        "text": text,
        "confidence": (
            safe_float(confidence)
            if confidence is not None else None
        ),
        "bbox": {
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
            "width": round(x2 - x1, 2),
            "height": round(y2 - y1, 2)
        },
        "center": {
            "x": round((x1 + x2) / 2, 2),
            "y": round((y1 + y2) / 2, 2)
        }
    }


# ---------------------------------------------------------
# OCR JSON PARSERS
# ---------------------------------------------------------

def parse_paddle_list(data):
    """
    PaddleOCR classic output:

    [
      [
        [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
         ("recognized text", 0.98)],
        ...
      ]
    ]
    """

    results = []

    def walk(obj):
        if isinstance(obj, dict):
            return

        if not isinstance(obj, (list, tuple)):
            return

        # Detection: [polygon, (text, confidence)]
        if len(obj) == 2:
            polygon, recognition = obj

            if (
                isinstance(recognition, (list, tuple))
                and len(recognition) >= 1
                and isinstance(recognition[0], str)
            ):
                confidence = (
                    recognition[1]
                    if len(recognition) > 1 else None
                )

                det = make_detection(
                    recognition[0],
                    polygon,
                    confidence
                )

                if det:
                    results.append(det)
                return

        for item in obj:
            walk(item)

    walk(data)
    return results


def parse_easy_rapid_list(data):
    """
    Common EasyOCR / RapidOCR format:

    [
      [bbox, "recognized text", confidence],
      ...
    ]
    """

    results = []

    def walk(obj):
        if not isinstance(obj, (list, tuple)):
            return

        if len(obj) >= 2 and isinstance(obj[1], str):
            confidence = obj[2] if len(obj) >= 3 else None

            det = make_detection(
                obj[1],
                obj[0],
                confidence
            )

            if det:
                results.append(det)
            return

        for item in obj:
            walk(item)

    walk(data)
    return results


def parse_detection_dict(data):
    """
    Supports dictionaries such as:

    {
      "text": "Invoice",
      "bbox": [...],
      "confidence": 0.98
    }

    Also supports parallel arrays used by some OCR outputs.
    """

    results = []

    if isinstance(data, list):
        for item in data:
            results.extend(parse_detection_dict(item))
        return results

    if not isinstance(data, dict):
        return results

    # Single detection object
    text = (
        data.get("text")
        or data.get("transcription")
        or data.get("label")
    )

    bbox = (
        data.get("bbox")
        or data.get("box")
        or data.get("points")
        or data.get("polygon")
    )

    confidence = (
        data.get("confidence")
        if "confidence" in data
        else data.get("score")
    )

    if isinstance(text, str) and bbox is not None:
        det = make_detection(text, bbox, confidence)

        if det:
            results.append(det)
            return results

    # PaddleOCR dictionary output with parallel arrays
    texts = data.get("rec_texts")
    scores = data.get("rec_scores")

    polygons = (
        data.get("dt_polys")
        or data.get("rec_polys")
        or data.get("dt_boxes")
    )

    if (
        isinstance(texts, list)
        and isinstance(polygons, list)
    ):
        for i, text_value in enumerate(texts):
            if i >= len(polygons):
                break

            score = (
                scores[i]
                if isinstance(scores, list) and i < len(scores)
                else None
            )

            det = make_detection(
                text_value,
                polygons[i],
                score
            )

            if det:
                results.append(det)

        if results:
            return results

    # Search nested structures
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            # Avoid parsing parallel arrays a second time
            if key in (
                "rec_texts", "rec_scores",
                "dt_polys", "rec_polys", "dt_boxes"
            ):
                continue

            results.extend(parse_detection_dict(value))

    return results


def parse_ocr_json(data):
    """
    Detects the most suitable parser for the input JSON.
    """

    if isinstance(data, dict):
        detections = parse_detection_dict(data)

    elif isinstance(data, list):
        detections = parse_paddle_list(data)

        if not detections:
            detections = parse_easy_rapid_list(data)

        if not detections:
            detections = parse_detection_dict(data)

    else:
        detections = []

    # Remove duplicate detections
    unique = []
    seen = set()

    for det in detections:
        key = (
            det["text"],
            tuple(det["bbox"].values())
        )

        if key not in seen:
            seen.add(key)
            unique.append(det)

    for index, det in enumerate(unique, start=1):
        det["id"] = index

    return unique


# ---------------------------------------------------------
# GEOMETRY HELPERS
# ---------------------------------------------------------

def vertical_overlap_ratio(a, b):
    top = max(a["bbox"]["y1"], b["bbox"]["y1"])
    bottom = min(a["bbox"]["y2"], b["bbox"]["y2"])

    overlap = max(0, bottom - top)

    min_height = min(
        a["bbox"]["height"],
        b["bbox"]["height"]
    )

    if min_height <= 0:
        return 0

    return overlap / min_height


def same_line(a, b, y_tolerance):
    """
    Determines whether two detections belong to the same line.
    """

    overlap = vertical_overlap_ratio(a, b)

    center_difference = abs(
        a["center"]["y"] - b["center"]["y"]
    )

    return (
        overlap >= 0.40
        or center_difference <= y_tolerance
    )


# ---------------------------------------------------------
# LINE GROUPING
# ---------------------------------------------------------

def group_into_lines(detections):
    if not detections:
        return []

    heights = [
        d["bbox"]["height"]
        for d in detections
        if d["bbox"]["height"] > 0
    ]

    average_height = median(heights) if heights else 10

    y_tolerance = max(3, average_height * 0.45)

    ordered = sorted(
        detections,
        key=lambda d: (
            d["center"]["y"],
            d["bbox"]["x1"]
        )
    )

    lines = []

    for detection in ordered:
        assigned = False

        for line in lines:
            reference = line["detections"][0]

            if same_line(
                detection,
                reference,
                y_tolerance
            ):
                line["detections"].append(detection)
                assigned = True
                break

        if not assigned:
            lines.append({
                "detections": [detection]
            })

    output = []

    for line_id, line in enumerate(lines, start=1):
        items = sorted(
            line["detections"],
            key=lambda d: d["bbox"]["x1"]
        )

        x1 = min(d["bbox"]["x1"] for d in items)
        y1 = min(d["bbox"]["y1"] for d in items)
        x2 = max(d["bbox"]["x2"] for d in items)
        y2 = max(d["bbox"]["y2"] for d in items)

        output.append({
            "line_id": line_id,
            "text": " ".join(d["text"] for d in items),
            "detection_ids": [d["id"] for d in items],
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            },
            "detection_count": len(items)
        })

    return output


# ---------------------------------------------------------
# BLOCK GROUPING
# ---------------------------------------------------------

def group_into_blocks(lines):
    if not lines:
        return []

    heights = [
        line["bbox"]["y2"] - line["bbox"]["y1"]
        for line in lines
    ]

    typical_height = median(heights) if heights else 10

    vertical_gap_limit = max(12, typical_height * 1.8)

    blocks = []
    current = [lines[0]]

    for line in lines[1:]:
        previous = current[-1]

        gap = (
            line["bbox"]["y1"]
            - previous["bbox"]["y2"]
        )

        if gap <= vertical_gap_limit:
            current.append(line)
        else:
            blocks.append(current)
            current = [line]

    blocks.append(current)

    output = []

    for block_id, block in enumerate(blocks, start=1):
        x1 = min(line["bbox"]["x1"] for line in block)
        y1 = min(line["bbox"]["y1"] for line in block)
        x2 = max(line["bbox"]["x2"] for line in block)
        y2 = max(line["bbox"]["y2"] for line in block)

        output.append({
            "block_id": block_id,
            "text": "\n".join(
                line["text"] for line in block
            ),
            "line_ids": [
                line["line_id"] for line in block
            ],
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            },
            "line_count": len(block)
        })

    return output


# ---------------------------------------------------------
# TABLE REGION DETECTION
# ---------------------------------------------------------

def detect_table_regions(lines):
    """
    Heuristic table-region detection.

    It looks for consecutive lines containing multiple detections
    with repeated horizontal alignment.

    This identifies possible table regions, not exact cell
    boundaries or semantic column names.
    """

    if not lines:
        return []

    multi_lines = [
        line for line in lines
        if len(line["detection_ids"]) >= 2
    ]

    if len(multi_lines) < 2:
        return []

    # Find line IDs and their detections using original line data
    candidates = []

    for line in lines:
        if len(line["detection_ids"]) >= 2:
            candidates.append(line)

    if len(candidates) < 2:
        return []

    regions = []
    current = [candidates[0]]

    for line in candidates[1:]:
        previous = current[-1]

        gap = line["bbox"]["y1"] - previous["bbox"]["y2"]

        previous_height = max(
            1,
            previous["bbox"]["y2"] - previous["bbox"]["y1"]
        )

        if gap <= previous_height * 2.5:
            current.append(line)
        else:
            if len(current) >= 2:
                regions.append(current)
            current = [line]

    if len(current) >= 2:
        regions.append(current)

    output = []

    for region_id, region in enumerate(regions, start=1):
        x1 = min(line["bbox"]["x1"] for line in region)
        y1 = min(line["bbox"]["y1"] for line in region)
        x2 = max(line["bbox"]["x2"] for line in region)
        y2 = max(line["bbox"]["y2"] for line in region)

        output.append({
            "table_id": region_id,
            "line_ids": [
                line["line_id"] for line in region
            ],
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            },
            "row_count_estimate": len(region),
            "type": "potential_table"
        })

    return output


# ---------------------------------------------------------
# LAYOUT GENERATION
# ---------------------------------------------------------

def build_layout(data, source_file, model_name):
    detections = parse_ocr_json(data)

    lines = group_into_lines(detections)
    blocks = group_into_blocks(lines)
    tables = detect_table_regions(lines)

    confidence_values = [
        d["confidence"]
        for d in detections
        if d["confidence"] is not None
    ]

    metadata = {
        "model": model_name,
        "total_detections": len(detections),
        "total_lines": len(lines),
        "total_blocks": len(blocks),
        "total_potential_tables": len(tables),
        "average_confidence": (
            round(
                sum(confidence_values) / len(confidence_values),
                4
            )
            if confidence_values else None
        ),
        "confidence_available": bool(confidence_values)
    }

    return {
        "source": {
            "layout_file": source_file.name,
            "ocr_json_file": source_file.name,
            "ocr_model": model_name
        },
        "metadata": metadata,
        "detections": detections,
        "lines": lines,
        "blocks": blocks,
        "tables": tables
    }


# ---------------------------------------------------------
# FILE DISCOVERY
# ---------------------------------------------------------

def discover_json_files(input_root, output_root):
    """
    Recursively discovers OCR JSON files.

    Excludes:
    - output directory and its children
    - generated layout JSON files
    - summary JSON files
    """

    input_root = input_root.resolve()
    output_root = output_root.resolve()

    json_files = []

    for path in input_root.rglob("*.json"):
        resolved = path.resolve()

        # Do not read generated output files
        try:
            resolved.relative_to(output_root)
            continue
        except ValueError:
            pass

        if path.name.lower() == "summary.json":
            continue

        if path.stem.lower().endswith("_layout"):
            continue

        json_files.append(path)

    return sorted(json_files)


def get_model_name(json_file, input_root):
    """
    Uses the first folder below the input root as model name.
    If the JSON file is directly inside the input root,
    uses its parent folder name.
    """

    relative = json_file.relative_to(input_root)

    if len(relative.parts) > 1:
        return relative.parts[0]

    return json_file.parent.name


# ---------------------------------------------------------
# PROCESS ONE FILE
# ---------------------------------------------------------

def process_file(json_file, input_root, output_root):
    try:
        with open(
            json_file,
            "r",
            encoding="utf-8-sig"
        ) as file:
            data = json.load(file)

        model_name = get_model_name(
            json_file,
            input_root
        )

        layout = build_layout(
            data,
            json_file,
            model_name
        )

        relative = json_file.relative_to(input_root)

        output_file = (
            output_root
            / relative.parent
            / f"{json_file.stem}_{model_name}_layout.json"
        )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                layout,
                file,
                indent=4,
                ensure_ascii=False
            )

        return {
            "success": True,
            "input": str(json_file),
            "output": str(output_file),
            "detections": layout["metadata"]["total_detections"],
            "lines": layout["metadata"]["total_lines"],
            "blocks": layout["metadata"]["total_blocks"],
            "tables": layout["metadata"]["total_potential_tables"]
        }

    except Exception as error:
        return {
            "success": False,
            "input": str(json_file),
            "error": str(error)
        }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate layout JSON from OCR JSON files."
    )

    parser.add_argument(
        "input",
        nargs="?",
        default="outputs",
        help="OCR output root folder."
    )

    parser.add_argument(
        "-o",
        "--output",
        default="outputs/layout",
        help="Layout output folder."
    )

    args = parser.parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()

    if not input_root.exists():
        raise SystemExit(
            f"Input folder does not exist: {input_root}"
        )

    if not input_root.is_dir():
        raise SystemExit(
            f"Input path is not a folder: {input_root}"
        )

    json_files = discover_json_files(
        input_root,
        output_root
    )

    if not json_files:
        print("No OCR JSON files found.")
        return

    print("=" * 65)
    print("OCR LAYOUT GENERATION")
    print("=" * 65)
    print(f"Input folder : {input_root}")
    print(f"Output folder: {output_root}")
    print(f"JSON files   : {len(json_files)}")
    print("=" * 65)

    successful = 0
    failed = 0

    for index, json_file in enumerate(json_files, start=1):
        print(
            f"\n[{index}/{len(json_files)}] "
            f"Processing: {json_file.name}"
        )

        result = process_file(
            json_file,
            input_root,
            output_root
        )

        if result["success"]:
            successful += 1

            print("  Status      : SUCCESS")
            print(f"  Detections  : {result['detections']}")
            print(f"  Lines       : {result['lines']}")
            print(f"  Blocks      : {result['blocks']}")
            print(f"  Tables      : {result['tables']}")
            print(f"  Saved       : {result['output']}")

        else:
            failed += 1

            print("  Status      : FAILED")
            print(f"  Error       : {result['error']}")

    print("\n" + "=" * 65)
    print("LAYOUT GENERATION COMPLETED")
    print("=" * 65)
    print(f"Total files : {len(json_files)}")
    print(f"Successful  : {successful}")
    print(f"Failed      : {failed}")
    print("=" * 65)


if __name__ == "__main__":
    main()
