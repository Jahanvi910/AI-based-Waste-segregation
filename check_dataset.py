"""Count images per class in the Organic/Recyclable dataset.

Usage: python check_dataset.py ~/Downloads/archive/dataset
"""

import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

dataset_path = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Downloads" / "archive" / "dataset").expanduser()
print("Dataset found:", dataset_path.exists())

for folder in ["TRAIN", "TEST"]:
    for label in ["O", "R"]:
        path = dataset_path / folder / label
        if path.exists():
            count = sum(1 for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
            print(f"{folder}/{label}: {count} images")
        else:
            print(f"Folder not found: {path}")
