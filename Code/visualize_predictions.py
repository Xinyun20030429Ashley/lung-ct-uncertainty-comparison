#!/usr/bin/env python
import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps


CLASS_SHORT = {
    "adenocarcinoma": "Adeno",
    "large.cell.carcinoma": "LCC",
    "normal": "Normal",
    "squamous.cell.carcinoma": "SCC",
}


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def read_predictions(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def short_name(label: str) -> str:
    return CLASS_SHORT.get(label, label)


def is_correct(row: Dict[str, str]) -> bool:
    return row["label"] == row["prediction"]


def is_deferred(row: Dict[str, str]) -> bool:
    return row.get("action") == "radiologist_review"


def row_sort_float(row: Dict[str, str], field: str) -> float:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return 0.0


def safe_stem(path: str, index: int) -> str:
    raw = Path(path).stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")
    return f"{index:04d}_{cleaned[:60]}"


def open_ct_image(path: str, size: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image = ImageOps.contain(image, (size, size), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (8, 10, 13))
    left = (size - image.width) // 2
    top = (size - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def draw_label_box(draw: ImageDraw.ImageDraw, xy, text: str, font, fill, text_fill=(255, 255, 255)) -> None:
    x, y = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    pad_x = 7
    pad_y = 4
    draw.rounded_rectangle(
        (x, y, x + width + 2 * pad_x, y + height + 2 * pad_y),
        radius=5,
        fill=fill,
    )
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=text_fill)


def annotate_tile(row: Dict[str, str], image_size: int = 220, footer_height: int = 92) -> Image.Image:
    correct = is_correct(row)
    deferred = is_deferred(row)
    image = open_ct_image(row["path"], image_size)
    border_color = (35, 150, 82) if correct else (196, 68, 82)
    if deferred:
        border_color = (230, 159, 0) if correct else (196, 68, 82)

    tile = Image.new("RGB", (image_size, image_size + footer_height), (247, 248, 250))
    tile.paste(image, (0, 0))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, image_size - 1, image_size - 1), outline=border_color, width=6)

    font_small = load_font(13)
    font_mid = load_font(15)
    font_bold = load_font(16, bold=True)
    status = "CORRECT" if correct else "WRONG"
    status_fill = border_color
    if deferred:
        status = f"{status} / REVIEW"
    draw_label_box(draw, (8, 8), status, font_small, status_fill)

    label = short_name(row["label"])
    pred = short_name(row["prediction"])
    confidence = float(row.get("confidence", 0.0))
    entropy = row_sort_float(row, "entropy")
    epistemic = row_sort_float(row, "epistemic")

    y = image_size + 8
    draw.text((8, y), f"GT: {label}", font=font_mid, fill=(42, 45, 52))
    draw.text((8, y + 22), f"Pred: {pred}", font=font_bold, fill=(42, 45, 52))
    draw.text((8, y + 47), f"Conf {confidence:.2f}  H {entropy:.2f}  Epi {epistemic:.2f}", font=font_small, fill=(75, 79, 88))
    draw.text((8, y + 68), Path(row["path"]).name[:34], font=font_small, fill=(112, 117, 128))
    return tile


def make_contact_sheet(rows: Sequence[Dict[str, str]], path: Path, cols: int, image_size: int) -> None:
    if not rows:
        return
    footer = 92
    tile_w = image_size
    tile_h = image_size + footer
    rows_count = math.ceil(len(rows) / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows_count * tile_h), (232, 235, 240))
    for idx, row in enumerate(rows):
        tile = annotate_tile(row, image_size=image_size, footer_height=footer)
        x = (idx % cols) * tile_w
        y = (idx // cols) * tile_h
        sheet.paste(tile, (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def write_annotated_images(rows: Sequence[Dict[str, str]], output_dir: Path, image_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(rows, start=1):
        tile = annotate_tile(row, image_size=image_size, footer_height=104)
        status = "correct" if is_correct(row) else "wrong"
        action = "review" if is_deferred(row) else "auto"
        filename = f"{safe_stem(row['path'], idx)}_{status}_{action}.jpg"
        tile.save(output_dir / filename, quality=92)


def summarize(rows: Sequence[Dict[str, str]]) -> Dict:
    total = len(rows)
    correct = sum(is_correct(row) for row in rows)
    deferred = sum(is_deferred(row) for row in rows)
    automated = total - deferred
    auto_rows = [row for row in rows if not is_deferred(row)]
    deferred_rows = [row for row in rows if is_deferred(row)]
    class_counts: Dict[str, Dict[str, int]] = {}
    for row in rows:
        label = row["label"]
        class_counts.setdefault(label, {"total": 0, "correct": 0})
        class_counts[label]["total"] += 1
        class_counts[label]["correct"] += int(is_correct(row))
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "automated_count": automated,
        "deferred_count": deferred,
        "deferred_rate": deferred / total if total else 0.0,
        "automated_accuracy": (
            sum(is_correct(row) for row in auto_rows) / len(auto_rows) if auto_rows else None
        ),
        "deferred_accuracy": (
            sum(is_correct(row) for row in deferred_rows) / len(deferred_rows)
            if deferred_rows
            else None
        ),
        "per_class": {
            name: {
                "total": values["total"],
                "correct": values["correct"],
                "accuracy": values["correct"] / values["total"] if values["total"] else 0.0,
            }
            for name, values in sorted(class_counts.items())
        },
    }


def write_summary(summary: Dict, output_dir: Path) -> None:
    (output_dir / "recognition_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_dir / "recognition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in [
            "total",
            "correct",
            "accuracy",
            "automated_count",
            "deferred_count",
            "deferred_rate",
            "automated_accuracy",
            "deferred_accuracy",
        ]:
            writer.writerow([key, summary[key]])
        writer.writerow([])
        writer.writerow(["class", "total", "correct", "accuracy"])
        for name, values in summary["per_class"].items():
            writer.writerow([name, values["total"], values["correct"], values["accuracy"]])


def copy_prediction_csv(input_csv: Path, output_dir: Path) -> None:
    target = output_dir / "source_predictions.csv"
    target.write_text(input_csv.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create CT recognition visualizations from prediction CSV.")
    parser.add_argument(
        "--predictions",
        default="results/ablation/bayes_p01_aug_weighted_all/test_mc_predictions.csv",
        help="Prediction CSV generated by run_experiment.py.",
    )
    parser.add_argument("--output-dir", default="results/recognition_visualizations")
    parser.add_argument("--image-size", type=int, default=220)
    parser.add_argument("--all-image-size", type=int, default=160)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--all-cols", type=int, default=9)
    parser.add_argument("--max-samples", type=int, default=25)
    parser.add_argument("--export-all", action="store_true", help="Save one annotated image for every row.")
    args = parser.parse_args()

    input_csv = Path(args.predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_predictions(input_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {input_csv}")

    correct_rows = [row for row in rows if is_correct(row)]
    wrong_rows = [row for row in rows if not is_correct(row)]
    deferred_rows = [row for row in rows if is_deferred(row)]
    automated_rows = [row for row in rows if not is_deferred(row)]
    top_confident = sorted(correct_rows, key=lambda row: row_sort_float(row, "confidence"), reverse=True)
    top_uncertain = sorted(rows, key=lambda row: row_sort_float(row, "entropy"), reverse=True)
    wrong_sorted = sorted(wrong_rows, key=lambda row: row_sort_float(row, "entropy"), reverse=True)
    deferred_sorted = sorted(deferred_rows, key=lambda row: row_sort_float(row, "entropy"), reverse=True)

    make_contact_sheet(
        rows,
        output_dir / "all_test_predictions_contact_sheet.jpg",
        cols=args.all_cols,
        image_size=args.all_image_size,
    )
    make_contact_sheet(
        top_confident[: args.max_samples],
        output_dir / "high_confidence_correct_examples.jpg",
        cols=args.cols,
        image_size=args.image_size,
    )
    make_contact_sheet(
        wrong_sorted[: args.max_samples],
        output_dir / "misclassified_examples.jpg",
        cols=args.cols,
        image_size=args.image_size,
    )
    make_contact_sheet(
        deferred_sorted[: args.max_samples],
        output_dir / "deferred_uncertain_examples.jpg",
        cols=args.cols,
        image_size=args.image_size,
    )
    make_contact_sheet(
        top_uncertain[: args.max_samples],
        output_dir / "top_entropy_uncertain_examples.jpg",
        cols=args.cols,
        image_size=args.image_size,
    )
    make_contact_sheet(
        automated_rows[: args.max_samples],
        output_dir / "automated_examples.jpg",
        cols=args.cols,
        image_size=args.image_size,
    )

    by_class_rows = []
    for label in sorted({row["label"] for row in rows}):
        class_rows = [row for row in rows if row["label"] == label]
        by_class_rows.extend(sorted(class_rows, key=lambda row: row_sort_float(row, "confidence"), reverse=True)[:5])
    make_contact_sheet(
        by_class_rows,
        output_dir / "per_class_recognition_examples.jpg",
        cols=5,
        image_size=args.image_size,
    )

    if args.export_all:
        write_annotated_images(rows, output_dir / "annotated_test_images", image_size=args.image_size)

    summary = summarize(rows)
    summary["source_predictions"] = str(input_csv)
    summary["annotated_images_exported"] = bool(args.export_all)
    write_summary(summary, output_dir)
    copy_prediction_csv(input_csv, output_dir)

    print(json.dumps({"output_dir": str(output_dir), **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
