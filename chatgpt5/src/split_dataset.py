import os
import shutil
import random
from pathlib import Path
import argparse

def split_dataset(source_dir, output_dir, val_ratio=0.2):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    if os.path.exists(output_dir / "train") or os.path.exists(output_dir / "val"):
        shutil.rmtree(output_dir / "train")
        shutil.rmtree(output_dir / "val")
    
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"

    # Create train and val dirs
    for d in [train_dir, val_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # For each class folder
    for class_name in os.listdir(source_dir):
        class_path = source_dir / class_name
        if not class_path.is_dir():
            continue

        images = list(class_path.glob("*"))
        random.shuffle(images)

        split_point = int(len(images) * (1 - val_ratio))
        train_images = images[:split_point]
        val_images = images[split_point:]

        # Copy to train
        train_class_dir = train_dir / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        for img in train_images:
            shutil.copy(img, train_class_dir / img.name)

        # Copy to val
        val_class_dir = val_dir / class_name
        val_class_dir.mkdir(parents=True, exist_ok=True)
        for img in val_images:
            shutil.copy(img, val_class_dir / img.name)

    print(f"Dataset split complete! Train: {train_dir}, Val: {val_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train/val sets")
    parser.add_argument("--source", type=str, required=True, help="Path to source dataset folder")
    parser.add_argument("--output", type=str, required=True, help="Path to output folder")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Ratio of validation set (default 0.2)")

    args = parser.parse_args()

    random.seed(42)
    split_dataset(args.source, args.output, args.val_ratio)