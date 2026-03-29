"""Visualize DocLayout-YOLO predictions on a single image with labeled bounding boxes."""

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download
from doclayout_yolo import YOLOv10

# Colors for each class (RGB)
COLORS = {
    "Caption": (255, 165, 0),
    "Footnote": (128, 0, 128),
    "Formula": (255, 0, 255),
    "List-item": (0, 128, 128),
    "Page-footer": (128, 128, 0),
    "Page-header": (0, 0, 255),
    "Picture": (255, 192, 203),
    "Section-header": (255, 0, 0),
    "Table": (0, 255, 0),
    "Text": (64, 64, 255),
    "Title": (255, 255, 0),
}

def main():
    image_dir = Path(__file__).parent / "label_studio_export_feb23" / "images"

    if len(sys.argv) > 1:
        img_path = Path(sys.argv[1])
    else:
        # Pick a representative image
        img_path = image_dir / "071a12e9-page66.png"

    print(f"Loading image: {img_path}")
    img = Image.open(img_path).convert("RGB")

    print("Loading DocLayout-YOLO model...")
    model_path = hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained",
        filename="doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt"
    )
    model = YOLOv10(model_path)
    class_names = model.names

    print("Running inference...")
    results = model.predict(str(img_path), imgsz=1120, conf=0.2, verbose=False)

    # Draw bounding boxes
    draw = ImageDraw.Draw(img)

    # Try to get a readable font
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except (OSError, IOError):
        font = ImageFont.load_default()

    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = class_names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append((cls_name, conf, x1, y1, x2, y2))

    # Sort by area (largest first) so smaller boxes draw on top
    detections.sort(key=lambda d: (d[4] - d[2]) * (d[5] - d[3]), reverse=True)

    for cls_name, conf, x1, y1, x2, y2 in detections:
        color = COLORS.get(cls_name, (200, 200, 200))
        # Draw rectangle
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        # Draw label background
        label = f"{cls_name} {conf:.0%}"
        bbox = font.getbbox(label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        label_y = max(y1 - th - 6, 0)
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=color)
        draw.text((x1 + 4, label_y + 2), label, fill="black", font=font)

    # Save output
    out_path = Path(__file__).parent / "pretrained_eval_results" / f"doclayout_viz_{img_path.stem}.png"
    out_path.parent.mkdir(exist_ok=True)
    img.save(out_path)
    print(f"\nSaved visualization to: {out_path}")

    # Print summary
    print(f"\nDetected {len(detections)} regions:")
    from collections import Counter
    counts = Counter(d[0] for d in detections)
    for cls, count in counts.most_common():
        print(f"  {cls}: {count}")


if __name__ == "__main__":
    main()
