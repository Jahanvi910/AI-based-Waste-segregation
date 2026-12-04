"""Train the Organic (O) / Recyclable (R) model.

Example:
    python train_binary_model.py --data-dir ~/Downloads/archive/dataset

The dataset folder must contain TRAIN/ and TEST/, each with O/ and R/ folders
(Kaggle "Waste Classification Data").
"""

import argparse
from pathlib import Path

import tensorflow as tf

from training_utils import (BATCH_SIZE, build_model, compute_class_weights,
                            load_split, save_class_names, train)

IMG_SIZE = (160, 160)
CLASS_NAMES = ["O", "R"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, help="folder containing TRAIN/ and TEST/")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=8, help="0 disables fine-tuning")
    parser.add_argument("--unfreeze-layers", type=int, default=30)
    parser.add_argument("--output", default="binary_waste_model.keras")
    parser.add_argument("--class-names-out", default="binary_class_names.json")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    train_dir, test_dir = data_dir / "TRAIN", data_dir / "TEST"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"Expected TRAIN/ and TEST/ inside {data_dir}")

    train_ds, val_ds, _ = load_split(train_dir, IMG_SIZE, CLASS_NAMES)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, class_names=CLASS_NAMES, image_size=IMG_SIZE,
        batch_size=BATCH_SIZE, shuffle=False,
    )

    class_weight = compute_class_weights(train_ds, len(CLASS_NAMES))
    print("Class weights:", class_weight)

    model, base = build_model(IMG_SIZE, len(CLASS_NAMES))
    train(model, base, train_ds, val_ds, class_weight,
          args.epochs, args.fine_tune_epochs, args.unfreeze_layers)

    loss, accuracy = model.evaluate(test_ds, verbose=1)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    model.save(args.output)
    save_class_names(args.class_names_out, CLASS_NAMES)
    print(f"Saved {args.output}. Run evaluate.py for the full report.")


if __name__ == "__main__":
    main()
