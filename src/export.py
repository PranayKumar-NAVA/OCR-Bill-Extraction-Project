
import argparse
import json
import html
from pathlib import Path


def generate_html(json_path, output_path, page_width=None, page_height=None):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    detections = data["raw_content"]["detections"]

    if not detections:
        raise ValueError(f"No detections found in {json_path}")

    max_x = max(float(d["bbox"]["x2"]) for d in detections)
    max_y = max(float(d["bbox"]["y2"]) for d in detections)

    width = page_width if page_width else max_x
    height = page_height if page_height else max_y

    elements = []

    for detection in detections:
        text = html.escape(str(detection["text"]))
        bbox = detection["bbox"]

        x = float(bbox["x1"])
        y = float(bbox["y1"])
        box_width = float(bbox["x2"]) - x
        box_height = float(bbox["y2"]) - y
        font_size = max(6.0, min(16.0, box_height * 0.78))

        elements.append(
            f"""
            <div class="text-block"
                 data-detection-id="{detection['detection_id']}"
                 data-box-width="{box_width}"
                 style="
                    left: {x}px;
                    top: {y}px;
                    width: {box_width}px;
                    height: {box_height}px;
                    font-size: {font_size}px;
                 "><span class="fit-text">{text}</span></div>
            """
        )

    document_name = html.escape(
        data.get("source", {}).get("document_name", Path(json_path).stem)
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>{document_name}</title>

<style>
    * {{
        box-sizing: border-box;
    }}

    body {{
        margin: 0;
        padding: 20px;
        background: #e5e5e5;
        overflow: auto;
        font-family: Arial, sans-serif;
    }}

    .document {{
        position: relative;
        width: {width}px;
        height: {height}px;
        background: white;
        margin: 0 auto;
        overflow: visible;
    }}

    .text-block {{
        position: absolute;
        margin: 0;
        padding: 0;
        font-family: Arial, sans-serif;
        font-weight: normal;
        display: flex;
        align-items: center;
        overflow: visible;
        color: black;
    }}

    .fit-text {{
        display: block;
        flex: 0 0 auto;
        width: max-content;
        white-space: pre;
        transform-origin: left center;
    }}
</style>
</head>

<body>
    <div class="document">
        {''.join(elements)}
    </div>
    <script>
        document.querySelectorAll(".text-block").forEach((block) => {{
            const text = block.querySelector(".fit-text");
            const availableWidth = Number(block.dataset.boxWidth);
            const textWidth = text.getBoundingClientRect().width;
            if (textWidth > availableWidth && textWidth > 0) {{
                text.style.transform = `scaleX(${{availableWidth / textWidth}})`;
            }}
        }});
    </script>
</body>
</html>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content, encoding="utf-8")

    print(f"HTML generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert structured OCR JSON into positioned HTML."
    )

    parser.add_argument(
        "input",
        help="Input structured JSON file or directory."
    )

    parser.add_argument(
        "-o",
        "--output",
        default="outputs/html",
        help="Output HTML file or directory."
    )

    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help="Original document image width in pixels."
    )

    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help="Original document image height in pixels."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() != ".json":
            raise ValueError("Input file must be a JSON file.")

        if output_path.suffix.lower() == ".html":
            html_path = output_path
        else:
            html_path = output_path / f"{input_path.stem}.html"

        generate_html(
            input_path,
            html_path,
            args.width,
            args.height
        )

    elif input_path.is_dir():
        json_files = sorted(input_path.rglob("*.json"))

        if not json_files:
            raise FileNotFoundError(
                f"No JSON files found in {input_path}"
            )

        for json_file in json_files:
            relative_path = json_file.relative_to(input_path)
            html_path = (output_path / relative_path).with_suffix(".html")

            generate_html(
                json_file,
                html_path,
                args.width,
                args.height
            )


if __name__ == "__main__":
    main()
