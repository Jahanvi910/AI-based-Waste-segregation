"""Evaluate a trained model: accuracy, per-class report and confusion matrix.

Six-category model (uses the same 20% validation split as train_model.py):
    python evaluate.py --model waste_model.keras --classes class_names.json \\
        --data-dir dataset-resized --img-size 224

Organic/Recyclable model on its TEST folder:
    python evaluate.py --model binary_waste_model.keras --classes binary_class_names.json \\
        --data-dir ~/Downloads/archive/dataset/TEST --img-size 160 --full-folder

Outputs go to the reports/ folder (JSON metrics + confusion-matrix PNG).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 123


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--classes", required=True, help="class names JSON file")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--img-size", type=int, required=True)
    parser.add_argument("--full-folder", action="store_true",
                        help="evaluate every image in the folder (e.g. a TEST set) instead of the 20%% validation split")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    class_names = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    size = (args.img_size, args.img_size)
    kwargs = dict(class_names=class_names, image_size=size, batch_size=32, shuffle=False)
    if not args.full_folder:
        kwargs.update(validation_split=0.2, subset="validation", seed=SEED)
    ds = tf.keras.utils.image_dataset_from_directory(Path(args.data_dir).expanduser(), **kwargs)

    model = tf.keras.models.load_model(args.model)
    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)

    labels = list(range(len(class_names)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, labels=labels, target_names=class_names, zero_division=0))
    print(f"Accuracy: {report['accuracy'] * 100:.2f}%  ({len(y_true)} images)")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    stem = Path(args.model).stem
    (out / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {stem}")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out / f"{stem}_confusion_matrix.png", dpi=150)
    print(f"Saved reports to {out}/")


if __name__ == "__main__":
    main()
