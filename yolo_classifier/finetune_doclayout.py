"""
Fine-tune DocLayout-YOLO on our 检察概览 data.

Remaps our 7-class labels to DocLayNet's 11-class schema and fine-tunes
the pretrained DocLayout-YOLO model.

Our class mapping:
  0 editor-name  → 9 Text
  1 page-header  → 5 Page-header
  2 page-number  → 4 Page-footer
  3 section-head → 7 Section-header
  4 table        → 8 Table
  5 text-box     → 9 Text
  6 title        → 10 Title
"""

import os
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from doclayout_yolo import YOLOv10

# DocLayNet class schema (11 classes)
DOCLAYNET_NAMES = [
    "Caption",         # 0
    "Footnote",        # 1
    "Formula",         # 2
    "List-item",       # 3
    "Page-footer",     # 4
    "Page-header",     # 5
    "Picture",         # 6
    "Section-header",  # 7
    "Table",           # 8
    "Text",            # 9
    "Title",           # 10
]

# Our class ID → DocLayNet class ID
REMAP = {
    0: 9,   # editor-name  → Text
    1: 5,   # page-header  → Page-header
    2: 4,   # page-number  → Page-footer
    3: 7,   # section-head → Section-header
    4: 8,   # table        → Table
    5: 9,   # text-box     → Text
    6: 10,  # title        → Title
}

BASE_DIR = Path(__file__).parent
ORIG_TRAIN_LABELS = BASE_DIR / "train" / "labels"
ORIG_VAL_LABELS = BASE_DIR / "val" / "labels"
REMAPPED_DIR = BASE_DIR / "remapped_doclaynet"


def remap_labels(src_dir, dst_dir):
    """Remap label files from our class IDs to DocLayNet class IDs."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for label_file in src_dir.glob("*.txt"):
        lines = label_file.read_text().strip().split("\n")
        remapped_lines = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.strip().split()
            old_cls = int(parts[0])
            new_cls = REMAP[old_cls]
            remapped_lines.append(f"{new_cls} {' '.join(parts[1:])}")
        (dst_dir / label_file.name).write_text("\n".join(remapped_lines) + "\n")
        count += 1
    return count


def main():
    # Set up remapped directory structure
    remapped_train = REMAPPED_DIR / "train"
    remapped_val = REMAPPED_DIR / "val"

    # Symlink images, remap labels
    for split, orig_labels in [("train", ORIG_TRAIN_LABELS), ("val", ORIG_VAL_LABELS)]:
        split_dir = REMAPPED_DIR / split
        img_link = split_dir / "images"
        label_dir = split_dir / "labels"

        # Link images to original location.
        # Use individual file symlinks (NOT a directory symlink) so that
        # ultralytics derives the labels path as remapped_doclaynet/{split}/labels/
        # rather than resolving the symlink back to the original {split}/labels/.
        img_link.parent.mkdir(parents=True, exist_ok=True)
        orig_images = BASE_DIR / split / "images"
        if img_link.is_symlink():
            img_link.unlink()
        elif img_link.exists():
            shutil.rmtree(img_link)
        img_link.mkdir()
        for img_file in sorted(orig_images.iterdir()):
            (img_link / img_file.name).symlink_to(img_file)

        # Remap labels
        n = remap_labels(orig_labels, label_dir)
        print(f"Remapped {n} label files for {split}")

    # Write data.yaml for DocLayNet schema
    data_yaml = REMAPPED_DIR / "data.yaml"
    data_yaml.write_text(
        f"train: {remapped_train / 'images'}\n"
        f"val: {remapped_val / 'images'}\n"
        f"\n"
        f"nc: 11\n"
        f"\n"
        f'names: {DOCLAYNET_NAMES}\n'
    )
    print(f"Wrote {data_yaml}")

    # Download pretrained model
    print("\nDownloading DocLayout-YOLO pretrained model...")
    model_path = hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained",
        filename="doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt"
    )
    print(f"Model: {model_path}")

    # Fine-tune
    model = YOLOv10(model_path)
    print("\nStarting fine-tuning...")
    results = model.train(
        data=str(data_yaml),
        epochs=50,
        imgsz=640,
        batch=2,
        device="cpu",
        patience=50,
        plots=True,
        project=str(REMAPPED_DIR / "runs"),
        name="finetune",
    )

    best_path = Path(str(results.save_dir)) / "weights" / "best.pt"
    if best_path.exists():
        print(f"\n[INFO] Fine-tuning complete. Best model: {best_path}")
    else:
        print("\n[WARN] best.pt not found. Check logs.")


if __name__ == "__main__":
    main()
