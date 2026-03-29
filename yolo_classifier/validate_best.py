"""
Run per-class validation on the fine-tuned DocLayout-YOLO best.pt (Run 2).

Run 2 used the correct DocLayNet class remapping:
  editor-name (0) → Text (9)
  page-header (1) → Page-header (5)
  page-number (2) → Page-footer (4)
  section-head (3) → Section-header (7)
  table (4) → Table (8)
  text-box (5) → Text (9)
  title (6) → Title (10)

Validates against remapped_doclaynet/val/labels (DocLayNet class IDs).

Usage:
    python validate_best.py
"""

from pathlib import Path
from doclayout_yolo import YOLOv10

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "remapped_doclaynet" / "runs" / "finetune" / "weights" / "best.pt"
DATA_YAML = BASE_DIR / "remapped_doclaynet" / "data.yaml"

# DocLayNet class names (11 classes)
DOCLAYNET_NAMES = [
    "Caption",        # 0
    "Footnote",       # 1
    "Formula",        # 2
    "List-item",      # 3
    "Page-footer",    # 4  ← page-number
    "Page-header",    # 5  ← page-header
    "Picture",        # 6
    "Section-header", # 7  ← section-head
    "Table",          # 8  ← table
    "Text",           # 9  ← editor-name + text-box
    "Title",          # 10 ← title
]

# Reverse map: DocLayNet ID → our Label Studio class name (only trained classes)
LABEL_MAP = {
    4: "page-number",
    5: "page-header",
    7: "section-head",
    8: "table",
    9: "text-box",   # editor-name also mapped here; indistinguishable
    10: "title",
}

model = YOLOv10(str(MODEL_PATH))

metrics = model.val(
    data=str(DATA_YAML),
    imgsz=640,
    batch=1,
    device="cpu",
    split="val",
    plots=True,
    save_json=False,
)

print("\n=== Per-class validation results (Run 2 best.pt, correct DocLayNet remapping) ===\n")
for i, name in enumerate(DOCLAYNET_NAMES):
    if i >= len(metrics.box.ap50):
        continue
    p = metrics.box.p[i]
    r = metrics.box.r[i]
    ap50 = metrics.box.ap50[i]
    ap = metrics.box.ap[i]
    our_name = LABEL_MAP.get(i, "(not in our schema)")
    print(f"  {name:<20} ({our_name:<20}) P:{p*100:.1f}%  R:{r*100:.1f}%  mAP50:{ap50*100:.1f}%  mAP50-95:{ap*100:.1f}%")

print(f"\n  {'Overall':<43} mAP50:{metrics.box.map50*100:.1f}%  mAP50-95:{metrics.box.map*100:.1f}%")
