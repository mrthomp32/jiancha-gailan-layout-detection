"""
Evaluate pre-trained document layout models against our YOLO ground truth annotations.

Compares: hantian/yolo-doclaynet, DocLayout-YOLO, and Surya
against the 69 annotated 检察概览 images.

Ground truth classes (YOLO format):
  0: editor-name, 1: page-header, 2: page-number,
  3: section-head, 4: table, 5: text-box, 6: title
"""

import os
import json
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from collections import defaultdict

# ── Paths ──────────────────────────────────────────────────────────────────────
EXPORT_DIR = Path(__file__).parent / "label_studio_export_feb23"
IMAGE_DIR = EXPORT_DIR / "images"
LABEL_DIR = EXPORT_DIR / "labels"
RESULTS_DIR = Path(__file__).parent / "pretrained_eval_results"

OUR_CLASSES = ["editor-name", "page-header", "page-number",
               "section-head", "table", "text-box", "title"]

# Class mappings: pretrained_label -> our_class_name (or None if no match)
DOCLAYNET_MAP = {
    "Caption": None,
    "Footnote": None,
    "Formula": None,
    "List-item": None,
    "Page-footer": None,
    "Page-header": "page-header",
    "Picture": None,
    "Section-header": "section-head",
    "Table": "table",
    "Text": "text-box",
    "Title": "title",
}

SURYA_MAP = {
    "Caption": None,
    "Footnote": None,
    "Formula": None,
    "List-item": None,
    "Page-footer": None,
    "Page-header": "page-header",
    "Picture": None,
    "Figure": None,
    "Section-header": "section-head",
    "Table": "table",
    "Form": None,
    "Table-of-contents": None,
    "Handwriting": None,
    "Text": "text-box",
    "Text-inline-math": None,
    "SectionHeader": "section-head",
    "PageHeader": "page-header",
    "PageFooter": None,
    "ListItem": None,
    "TextInlineMath": None,
    "TableOfContents": None,
}


def load_gt_boxes(label_path, img_w, img_h):
    """Load YOLO-format ground truth and convert to absolute xyxy."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().split("\n"):
        if not line.strip():
            continue
        parts = line.strip().split()
        cls_id = int(parts[0])
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append({"class": OUR_CLASSES[cls_id], "bbox": [x1, y1, x2, y2]})
    return boxes


def iou(box1, box2):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def match_predictions(gt_boxes, pred_boxes, iou_threshold=0.5):
    """Match predictions to ground truth. Returns per-class TP, FP, FN counts."""
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    matched_gt = set()

    for pred in pred_boxes:
        best_iou = 0
        best_gt_idx = -1
        for i, gt in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            if gt["class"] != pred["class"]:
                continue
            score = iou(gt["bbox"], pred["bbox"])
            if score > best_iou:
                best_iou = score
                best_gt_idx = i

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            stats[pred["class"]]["tp"] += 1
            matched_gt.add(best_gt_idx)
        else:
            stats[pred["class"]]["fp"] += 1

    for i, gt in enumerate(gt_boxes):
        if i not in matched_gt:
            stats[gt["class"]]["fn"] += 1

    return stats


def print_results(model_name, all_stats):
    """Print precision/recall/F1 summary."""
    print(f"\n{'='*60}")
    print(f"  {model_name}")
    print(f"{'='*60}")
    print(f"{'Class':<15} {'Prec':>7} {'Recall':>7} {'F1':>7}  {'TP':>5} {'FP':>5} {'FN':>5}")
    print("-" * 60)

    total_tp = total_fp = total_fn = 0
    for cls in OUR_CLASSES:
        tp = all_stats[cls]["tp"]
        fp = all_stats[cls]["fp"]
        fn = all_stats[cls]["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        print(f"{cls:<15} {prec:>7.1%} {rec:>7.1%} {f1:>7.1%}  {tp:>5} {fp:>5} {fn:>5}")

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    print("-" * 60)
    print(f"{'TOTAL':<15} {prec:>7.1%} {rec:>7.1%} {f1:>7.1%}  {total_tp:>5} {total_fp:>5} {total_fn:>5}")

    return {
        "model": model_name,
        "per_class": {cls: dict(all_stats[cls]) for cls in OUR_CLASSES},
        "total": {"tp": total_tp, "fp": total_fp, "fn": total_fn,
                  "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)},
    }


# ── Model runners ─────────────────────────────────────────────────────────────

def run_doclaynet(images):
    """Run hantian/yolo-doclaynet on images."""
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_download

    print("\n>> Downloading hantian/yolo-doclaynet model...")
    model_path = hf_hub_download(
        repo_id="hantian/yolo-doclaynet",
        filename="yolov11l-doclaynet.pt"
    )
    model = YOLO(model_path)

    # Get class names from model
    class_names = model.names  # {0: 'Caption', 1: 'Footnote', ...}
    print(f"   Model classes: {class_names}")

    all_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for img_path, gt_boxes in images:
        img = Image.open(img_path)
        w, h = img.size
        results = model.predict(str(img_path), imgsz=1024, conf=0.2, verbose=False)

        pred_boxes = []
        for box in results[0].boxes:
            cls_name = class_names[int(box.cls[0])]
            our_cls = DOCLAYNET_MAP.get(cls_name)
            if our_cls is None:
                continue
            xyxy = box.xyxy[0].tolist()
            pred_boxes.append({"class": our_cls, "bbox": xyxy})

        stats = match_predictions(gt_boxes, pred_boxes)
        for cls in set(list(stats.keys()) + [b["class"] for b in gt_boxes]):
            all_stats[cls]["tp"] += stats[cls]["tp"]
            all_stats[cls]["fp"] += stats[cls]["fp"]
            all_stats[cls]["fn"] += stats[cls]["fn"]

    return print_results("hantian/yolo-doclaynet (yolo11x)", all_stats)


def run_doclayout_yolo(images):
    """Run DocLayout-YOLO on images."""
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download

    print("\n>> Downloading DocLayout-YOLO model...")
    model_path = hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained",
        filename="doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt"
    )
    model = YOLOv10(model_path)
    class_names = model.names
    print(f"   Model classes: {class_names}")

    all_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for img_path, gt_boxes in images:
        img = Image.open(img_path)
        w, h = img.size
        results = model.predict(str(img_path), imgsz=1120, conf=0.2, verbose=False)

        pred_boxes = []
        for box in results[0].boxes:
            cls_name = class_names[int(box.cls[0])]
            our_cls = DOCLAYNET_MAP.get(cls_name)
            if our_cls is None:
                continue
            xyxy = box.xyxy[0].tolist()
            pred_boxes.append({"class": our_cls, "bbox": xyxy})

        stats = match_predictions(gt_boxes, pred_boxes)
        for cls in set(list(stats.keys()) + [b["class"] for b in gt_boxes]):
            all_stats[cls]["tp"] += stats[cls]["tp"]
            all_stats[cls]["fp"] += stats[cls]["fp"]
            all_stats[cls]["fn"] += stats[cls]["fn"]

    return print_results("DocLayout-YOLO (DocLayNet pretrained)", all_stats)


def run_surya(images):
    """Run Surya layout detection on images."""
    from surya.foundation import FoundationPredictor
    from surya.layout import LayoutPredictor
    from surya.settings import settings

    print("\n>> Loading Surya layout model...")
    layout_predictor = LayoutPredictor(
        FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT)
    )

    all_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    # Process in batches for efficiency
    batch_size = 4
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        pil_images = [Image.open(img_path).convert("RGB") for img_path, _ in batch]
        predictions = layout_predictor(pil_images)

        for j, (img_path, gt_boxes) in enumerate(batch):
            img = pil_images[j]
            w, h = img.size

            pred_boxes = []
            for block in predictions[j].bboxes:
                label = block.label
                our_cls = SURYA_MAP.get(label)
                if our_cls is None:
                    continue
                # Surya returns [x1, y1, x2, y2] in pixel coordinates
                bbox = block.bbox
                pred_boxes.append({"class": our_cls, "bbox": bbox})

            stats = match_predictions(gt_boxes, pred_boxes)
            for cls in set(list(stats.keys()) + [b["class"] for b in gt_boxes]):
                all_stats[cls]["tp"] += stats[cls]["tp"]
                all_stats[cls]["fp"] += stats[cls]["fp"]
                all_stats[cls]["fn"] += stats[cls]["fn"]

    return print_results("Surya (surya_layout3)", all_stats)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # Load all images and ground truth
    image_files = sorted(IMAGE_DIR.glob("*"))
    print(f"Found {len(image_files)} images in {IMAGE_DIR}")

    images = []
    for img_path in image_files:
        label_path = LABEL_DIR / (img_path.stem + ".txt")
        img = Image.open(img_path)
        w, h = img.size
        gt_boxes = load_gt_boxes(label_path, w, h)
        images.append((img_path, gt_boxes))

    # Count GT boxes per class
    gt_counts = defaultdict(int)
    for _, gt_boxes in images:
        for box in gt_boxes:
            gt_counts[box["class"]] += 1
    print("\nGround truth box counts:")
    for cls in OUR_CLASSES:
        print(f"  {cls}: {gt_counts[cls]}")

    results = []

    # Run each model (skip if import fails)
    models = [
        ("hantian/yolo-doclaynet", run_doclaynet),
        ("DocLayout-YOLO", run_doclayout_yolo),
        ("Surya", run_surya),
    ]

    for name, runner in models:
        try:
            result = runner(images)
            results.append(result)
        except Exception as e:
            print(f"\n>> ERROR running {name}: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    results_path = RESULTS_DIR / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
