
"""
extract.py
==========

Generic, document-independent structured extraction.

Input:
    outputs/layout/<engine>/*_layout.json

Output:
    outputs/extracted/<engine>/*_structured.json

No predefined:
    - Invoice fields
    - Seller / buyer fields
    - Table headers
    - Table column names
    - Document-specific labels

The script preserves original OCR detections and generates
geometric structure candidates.

Run:
    python src/extract.py outputs/layout -o outputs/extracted
"""

import argparse
import json
import re

from pathlib import Path
from statistics import median


# =========================================================
# GENERAL HELPERS
# =========================================================

def clean_text(value):
    if value is None:
        return ""

    return re.sub(r"\s+", " ", str(value)).strip()


def number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_bbox(item):
    """
    Supports:
        {"x1": ..., "y1": ..., "x2": ..., "y2": ...}
        [x1, y1, x2, y2]
    """

    bbox = item.get("bbox", {})

    if isinstance(bbox, dict):
        x1 = number(bbox.get("x1"))
        y1 = number(bbox.get("y1"))
        x2 = number(bbox.get("x2"))
        y2 = number(bbox.get("y2"))

    elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        x1, y1, x2, y2 = map(number, bbox[:4])

    else:
        x1 = y1 = x2 = y2 = 0.0

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": max(0, x2 - x1),
        "height": max(0, y2 - y1)
    }


def center(box):
    return {
        "x": (box["x1"] + box["x2"]) / 2,
        "y": (box["y1"] + box["y2"]) / 2
    }


def vertical_overlap(a, b):
    top = max(a["y1"], b["y1"])
    bottom = min(a["y2"], b["y2"])

    overlap = max(0, bottom - top)

    min_height = min(a["height"], b["height"])

    if min_height <= 0:
        return 0

    return overlap / min_height


def horizontal_overlap(a, b):
    left = max(a["x1"], b["x1"])
    right = min(a["x2"], b["x2"])

    overlap = max(0, right - left)

    min_width = min(a["width"], b["width"])

    if min_width <= 0:
        return 0

    return overlap / min_width


# =========================================================
# LOAD AND NORMALIZE DETECTIONS
# =========================================================

def normalize_detections(layout_data):

    detections = layout_data.get("detections", [])

    normalized = []

    for index, item in enumerate(detections, start=1):

        text = clean_text(item.get("text"))

        if not text:
            continue

        box = get_bbox(item)
        position = center(box)

        normalized.append({
            "detection_id": item.get("id", index),
            "text": text,
            "confidence": item.get("confidence"),
            "bbox": box,
            "center": position
        })

    return normalized


# =========================================================
# NORMALIZE LINES
# =========================================================

def normalize_lines(layout_data, detections):

    original_lines = layout_data.get("lines", [])

    if not original_lines:
        return generate_lines(detections)

    lines = []

    detection_lookup = {
        str(d["detection_id"]): d
        for d in detections
    }

    for index, line in enumerate(original_lines, start=1):

        text = clean_text(line.get("text"))

        detection_ids = [
            str(x)
            for x in line.get("detection_ids", [])
        ]

        members = [
            detection_lookup[x]
            for x in detection_ids
            if x in detection_lookup
        ]

        box = get_bbox(line)

        if not text:
            continue

        lines.append({
            "line_id": line.get("line_id", index),
            "text": text,
            "detection_ids": [
                d["detection_id"] for d in members
            ],
            "bbox": box,
            "center": center(box),
            "detections": members
        })

    return sorted(
        lines,
        key=lambda x: (
            x["bbox"]["y1"],
            x["bbox"]["x1"]
        )
    )


def generate_lines(detections):

    if not detections:
        return []

    heights = [
        d["bbox"]["height"]
        for d in detections
        if d["bbox"]["height"] > 0
    ]

    tolerance = (
        median(heights) * 0.45
        if heights else 5
    )

    lines = []

    for detection in sorted(
        detections,
        key=lambda d: (
            d["center"]["y"],
            d["bbox"]["x1"]
        )
    ):

        assigned = False

        for line in lines:

            reference = line["detections"][0]

            overlap = vertical_overlap(
                detection["bbox"],
                reference["bbox"]
            )

            y_difference = abs(
                detection["center"]["y"]
                - reference["center"]["y"]
            )

            if overlap >= 0.4 or y_difference <= tolerance:

                line["detections"].append(detection)
                assigned = True
                break

        if not assigned:
            lines.append({
                "detections": [detection]
            })

    output = []

    for index, line in enumerate(lines, start=1):

        members = sorted(
            line["detections"],
            key=lambda d: d["bbox"]["x1"]
        )

        x1 = min(d["bbox"]["x1"] for d in members)
        y1 = min(d["bbox"]["y1"] for d in members)
        x2 = max(d["bbox"]["x2"] for d in members)
        y2 = max(d["bbox"]["y2"] for d in members)

        box = {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": x2 - x1,
            "height": y2 - y1
        }

        output.append({
            "line_id": index,
            "text": " ".join(
                d["text"] for d in members
            ),
            "detection_ids": [
                d["detection_id"] for d in members
            ],
            "bbox": box,
            "center": center(box),
            "detections": members
        })

    return output


# =========================================================
# DYNAMIC KEY-VALUE RELATIONSHIPS
# =========================================================

def detect_key_value_relationships(lines):
    """
    Finds possible label-value relationships using geometry.

    A candidate label and value may appear:
        - On the same line
        - Next to each other
        - On consecutive lines

    No field names or label dictionary is used.

    Relationships remain candidates and are not guaranteed
    to be semantic key-value pairs.
    """

    results = []

    for line in lines:

        members = line["detections"]

        if len(members) < 2:
            continue

        members = sorted(
            members,
            key=lambda d: d["bbox"]["x1"]
        )

        for left, right in zip(members, members[1:]):

            gap = (
                right["bbox"]["x1"]
                - left["bbox"]["x2"]
            )

            average_height = max(
                1,
                (
                    left["bbox"]["height"]
                    + right["bbox"]["height"]
                ) / 2
            )

            # Avoid treating closely joined words as key-value
            # pairs. Keep plausible horizontal relationships.
            if gap < average_height * 0.25:
                continue

            if gap > average_height * 12:
                continue

            results.append({
                "relationship_type": "same_line_candidate",
                "key_candidate": left["text"],
                "value_candidate": right["text"],
                "key_detection_id": left["detection_id"],
                "value_detection_id": right["detection_id"],
                "spatial_gap": round(gap, 2),
                "confidence": None,
                "review_required": True
            })

    # Candidate relationship between consecutive lines:
    # short upper line followed by a nearby line to its right.
    for index in range(len(lines) - 1):

        upper = lines[index]
        lower = lines[index + 1]

        upper_text = upper["text"]
        lower_text = lower["text"]

        if len(upper_text) > 45:
            continue

        vertical_gap = (
            lower["bbox"]["y1"]
            - upper["bbox"]["y2"]
        )

        height = max(1, upper["bbox"]["height"])

        if vertical_gap < 0 or vertical_gap > height * 1.5:
            continue

        if lower["bbox"]["x1"] < upper["bbox"]["x1"]:
            continue

        results.append({
            "relationship_type": "next_line_candidate",
            "key_candidate": upper_text,
            "value_candidate": lower_text,
            "key_line_id": upper["line_id"],
            "value_line_id": lower["line_id"],
            "confidence": None,
            "review_required": True
        })

    return results


# =========================================================
# DYNAMIC SECTION GROUPING
# =========================================================

def group_sections(lines):
    """
    Groups lines using vertical spacing.

    Section titles are not predefined.
    """

    if not lines:
        return []

    heights = [
        line["bbox"]["height"]
        for line in lines
        if line["bbox"]["height"] > 0
    ]

    typical_height = median(heights) if heights else 10

    gap_threshold = max(
        typical_height * 2.2,
        15
    )

    groups = []
    current = [lines[0]]

    for line in lines[1:]:

        previous = current[-1]

        gap = (
            line["bbox"]["y1"]
            - previous["bbox"]["y2"]
        )

        if gap > gap_threshold:
            groups.append(current)
            current = [line]
        else:
            current.append(line)

    groups.append(current)

    output = []

    for index, group in enumerate(groups, start=1):

        x1 = min(line["bbox"]["x1"] for line in group)
        y1 = min(line["bbox"]["y1"] for line in group)
        x2 = max(line["bbox"]["x2"] for line in group)
        y2 = max(line["bbox"]["y2"] for line in group)

        output.append({
            "section_id": index,
            "heading_candidate": group[0]["text"],
            "content": [
                {
                    "line_id": line["line_id"],
                    "text": line["text"],
                    "detection_ids": line["detection_ids"],
                    "bbox": line["bbox"]
                }
                for line in group
            ],
            "bbox": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            },
            "line_count": len(group),
            "review_required": True
        })

    return output


# =========================================================
# DYNAMIC TABLE DETECTION
# =========================================================

def cluster_columns(detections):
    """
    Clusters detection centers by horizontal position.

    These are candidate columns based on repeated alignment,
    not predefined semantic columns.
    """

    if not detections:
        return []

    items = sorted(
        detections,
        key=lambda d: d["center"]["x"]
    )

    widths = [
        d["bbox"]["width"]
        for d in items
        if d["bbox"]["width"] > 0
    ]

    typical_width = median(widths) if widths else 10

    tolerance = max(
        typical_width * 0.45,
        8
    )

    clusters = []

    for detection in items:

        x = detection["center"]["x"]

        assigned = False

        for cluster in clusters:

            cluster_center = median(
                [d["center"]["x"] for d in cluster]
            )

            if abs(x - cluster_center) <= tolerance:
                cluster.append(detection)
                assigned = True
                break

        if not assigned:
            clusters.append([detection])

    return clusters


def build_table_candidates(lines):
    """
    Finds regions with repeated horizontal alignment.

    Table detection is based on:
        - Multiple text detections per line
        - Repeated column alignment
        - Multiple consecutive rows

    It does not assume any column names.
    """

    candidate_lines = [
        line for line in lines
        if len(line["detections"]) >= 2
    ]

    if len(candidate_lines) < 2:
        return []

    regions = []
    current = [candidate_lines[0]]

    for line in candidate_lines[1:]:

        previous = current[-1]

        gap = (
            line["bbox"]["y1"]
            - previous["bbox"]["y2"]
        )

        typical_height = max(
            1,
            previous["bbox"]["height"]
        )

        if gap <= typical_height * 2.5:
            current.append(line)
        else:
            if len(current) >= 2:
                regions.append(current)

            current = [line]

    if len(current) >= 2:
        regions.append(current)

    tables = []

    for table_index, region in enumerate(regions, start=1):

        all_detections = [
            detection
            for line in region
            for detection in line["detections"]
        ]

        columns = cluster_columns(all_detections)

        if len(columns) < 2:
            continue

        # Create row cells by assigning detections to
        # their nearest horizontal column center.
        column_centers = [
            median(
                [d["center"]["x"] for d in column]
            )
            for column in columns
        ]

        rows = []

        for line in region:

            cells = [
                None for _ in column_centers
            ]

            for detection in line["detections"]:

                x = detection["center"]["x"]

                column_index = min(
                    range(len(column_centers)),
                    key=lambda i: abs(
                        column_centers[i] - x
                    )
                )

                existing = cells[column_index]

                if existing is None:
                    cells[column_index] = detection["text"]
                else:
                    cells[column_index] += " " + detection["text"]

            rows.append({
                "source_line_id": line["line_id"],
                "cells": cells,
                "text": line["text"]
            })

        # Dynamic headers: retain the first candidate row
        # as a possible header. Never assume its meaning.
        header_candidate = rows[0]["cells"]

        tables.append({
            "table_id": table_index,
            "header_candidate": header_candidate,
            "header_status": "unverified_candidate",
            "columns": [
                {
                    "column_id": index + 1,
                    "center_x": round(x, 2)
                }
                for index, x in enumerate(column_centers)
            ],
            "rows": rows[1:],
            "all_rows_including_header": rows,
            "row_count": len(rows),
            "column_count": len(column_centers),
            "review_required": True
        })

    return tables


# =========================================================
# UNCLASSIFIED CONTENT
# =========================================================

def find_unclassified_content(
    detections,
    key_value_pairs,
    tables
):
    """
    Retains detections that have not been assigned to a
    candidate key-value relationship or table.

    Original detections are preserved separately regardless.
    """

    used_ids = set()

    for pair in key_value_pairs:
        if pair.get("key_detection_id") is not None:
            used_ids.add(pair["key_detection_id"])

        if pair.get("value_detection_id") is not None:
            used_ids.add(pair["value_detection_id"])

    for table in tables:
        for row in table["all_rows_including_header"]:
            for cell in row["cells"]:
                if cell:
                    # Table cell text is preserved in table output.
                    pass

    return [
        {
            "detection_id": d["detection_id"],
            "text": d["text"],
            "bbox": d["bbox"]
        }
        for d in detections
        if d["detection_id"] not in used_ids
    ]


# =========================================================
# BUILD STRUCTURED JSON
# =========================================================

def build_structured_json(layout_data, layout_path):

    detections = normalize_detections(layout_data)

    lines = normalize_lines(
        layout_data,
        detections
    )

    sections = group_sections(lines)

    key_value_pairs = detect_key_value_relationships(
        lines
    )

    tables = build_table_candidates(lines)

    unclassified = find_unclassified_content(
        detections,
        key_value_pairs,
        tables
    )

    source = layout_data.get("source", {})

    return {
        "schema_version": "1.0",

        "source": {
            "layout_file": layout_path.name,
            "ocr_json_file": source.get("ocr_json_file"),
            "ocr_model": source.get("ocr_model"),
            "document_name": layout_path.stem.replace(
                "_layout", ""
            )
        },

        "document_structure": {

            "sections": sections,

            "key_value_pairs": key_value_pairs,

            "tables": tables,

            "unclassified_content": unclassified
        },

        "raw_content": {
            "detections": [
                {
                    "detection_id": d["detection_id"],
                    "text": d["text"],
                    "confidence": d["confidence"],
                    "bbox": d["bbox"],
                    "center": d["center"]
                }
                for d in detections
            ],

            "lines": [
                {
                    "line_id": line["line_id"],
                    "text": line["text"],
                    "detection_ids": line["detection_ids"],
                    "bbox": line["bbox"]
                }
                for line in lines
            ]
        },

        "statistics": {
            "total_detections": len(detections),
            "total_lines": len(lines),
            "total_sections": len(sections),
            "total_key_value_candidates": len(key_value_pairs),
            "total_tables": len(tables),
            "total_unclassified_detections": len(unclassified)
        },

        "validation": {
            "human_review_required": True,
            "verified": False,
            "notes": [
                "Sections are generated using geometric grouping.",
                "Key-value pairs are spatial relationship candidates.",
                "Table headers and columns are automatically inferred.",
                "Semantic meaning is not guaranteed.",
                "Original OCR text and coordinates are preserved."
            ]
        }
    }


# =========================================================
# FILE DISCOVERY
# =========================================================

def discover_layout_files(input_root, output_root):

    input_root = input_root.resolve()
    output_root = output_root.resolve()

    files = []

    for path in input_root.rglob("*_layout.json"):

        resolved = path.resolve()

        try:
            resolved.relative_to(output_root)
            continue
        except ValueError:
            pass

        files.append(path)

    return sorted(files)


# =========================================================
# PROCESS FILE
# =========================================================

def process_file(layout_path, input_root, output_root):

    try:

        with open(
            layout_path,
            "r",
            encoding="utf-8-sig"
        ) as file:
            layout_data = json.load(file)

        structured = build_structured_json(
            layout_data,
            layout_path
        )

        relative = layout_path.relative_to(input_root)

        output_dir = output_root / relative.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / (
            layout_path.stem.replace(
                "_layout", ""
            ) + "_structured.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                structured,
                file,
                indent=4,
                ensure_ascii=False
            )

        return {
            "success": True,
            "output": str(output_path),
            "statistics": structured["statistics"]
        }

    except Exception as error:

        return {
            "success": False,
            "error": str(error)
        }


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate generic structured JSON from OCR layout JSON."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        default="outputs/layout"
    )

    parser.add_argument(
        "-o",
        "--output",
        default="outputs/extracted"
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

    files = discover_layout_files(
        input_root,
        output_root
    )

    if not files:
        print("No layout JSON files found.")
        return

    print("=" * 65)
    print("DYNAMIC STRUCTURED EXTRACTION")
    print("=" * 65)

    print(f"Input folder : {input_root}")
    print(f"Output folder: {output_root}")
    print(f"Files found  : {len(files)}")

    successful = 0
    failed = 0

    for index, path in enumerate(files, start=1):

        print(
            f"\n[{index}/{len(files)}] "
            f"Processing {path.name}"
        )

        result = process_file(
            path,
            input_root,
            output_root
        )

        if result["success"]:

            successful += 1

            stats = result["statistics"]

            print("  Status      : SUCCESS")
            print(f"  Detections  : {stats['total_detections']}")
            print(f"  Lines       : {stats['total_lines']}")
            print(f"  Sections    : {stats['total_sections']}")
            print(f"  KV candidates: {stats['total_key_value_candidates']}")
            print(f"  Tables      : {stats['total_tables']}")
            print(f"  Saved       : {result['output']}")

        else:

            failed += 1

            print("  Status : FAILED")
            print(f"  Error  : {result['error']}")

    print("\n" + "=" * 65)
    print("EXTRACTION COMPLETED")
    print("=" * 65)
    print(f"Total files : {len(files)}")
    print(f"Successful  : {successful}")
    print(f"Failed      : {failed}")
    print("=" * 65)


if __name__ == "__main__":
    main()
