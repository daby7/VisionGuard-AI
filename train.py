"""
train.py — VisionGuard AI
Custom YOLOv8 training script.

Usage:
    python train.py

Before running:
    1. Place training images in:   dataset/images/train/
    2. Place validation images in: dataset/images/val/
    3. Place YOLO-format labels in: dataset/labels/train/ and dataset/labels/val/
    4. Edit data.yaml if you need to add more classes.

After training:
    Copy the best model weights to models/best.pt so VisionGuard uses them:
        copy runs\\detect\\train\\weights\\best.pt models\\best.pt
"""

import os
import sys
from ultralytics import YOLO

# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML    = "data.yaml"
BASE_MODEL   = "yolov8n.pt"   # starting checkpoint (downloads if not cached)
EPOCHS       = 10             # increase for production training (e.g. 50–100)
IMAGE_SIZE   = 640
PROJECT_DIR  = "runs/detect"
RUN_NAME     = "visionguard_train"


def check_dataset():
    """Warn the user if the dataset folders are empty."""
    train_dir = os.path.join("dataset", "images", "train")
    val_dir   = os.path.join("dataset", "images", "val")

    train_images = [
        f for f in os.listdir(train_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ] if os.path.isdir(train_dir) else []

    val_images = [
        f for f in os.listdir(val_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ] if os.path.isdir(val_dir) else []

    if not train_images:
        print(f"[VisionGuard Train] ERROR: No training images found in {train_dir}/")
        print("  Add images before running training.")
        return False

    if not val_images:
        print(f"[VisionGuard Train] WARNING: No validation images found in {val_dir}/")
        print("  Training will proceed but validation metrics won't be available.")

    print(f"[VisionGuard Train] Dataset ready: {len(train_images)} train | {len(val_images)} val images")
    return True


def main():
    print("=" * 60)
    print("  VisionGuard AI — Custom Training Pipeline")
    print("=" * 60)

    if not os.path.exists(DATA_YAML):
        print(f"[VisionGuard Train] ERROR: {DATA_YAML} not found.")
        sys.exit(1)

    if not check_dataset():
        sys.exit(1)

    print(f"\n[VisionGuard Train] Starting training:")
    print(f"  Base model : {BASE_MODEL}")
    print(f"  Data config: {DATA_YAML}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Image size : {IMAGE_SIZE}")
    print()

    model = YOLO(BASE_MODEL)

    try:
        results = model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            project=PROJECT_DIR,
            name=RUN_NAME,
            exist_ok=True,
        )
    except Exception as e:
        print(f"\n[VisionGuard Train] Training failed: {e}")
        sys.exit(1)

    best_weights = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)

    if os.path.exists(best_weights):
        print(f"\n✅ Best weights saved to: {best_weights}")
        print("\nTo use your custom model with VisionGuard AI, run:")
        print(f"  copy {best_weights} models\\best.pt")
        print("\nAfter copying, restart app.py or live.py — it will")
        print("automatically pick up models/best.pt.")
    else:
        print(f"\n⚠️  Could not find best.pt at expected path: {best_weights}")
        print("  Check the runs/ directory for training outputs.")


if __name__ == "__main__":
    main()
