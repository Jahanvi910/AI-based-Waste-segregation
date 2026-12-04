"""Train the six-category material model (cardboard, glass, metal, paper, plastic, trash).

Example:
    python train_model.py --data-dir dataset-resized --epochs 15 --fine-tune-epochs 10

The dataset folder must contain one sub-folder per class (TrashNet layout).
"""

import argparse

from training_utils import (build_model, compute_class_weights, load_split,
                            save_class_names, train)

IMG_SIZE = (224, 224)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="dataset-resized")
    parser.add_argument("--epochs", type=int, default=15, help="head-training epochs (early stopping applies)")
    parser.add_argument("--fine-tune-epochs", type=int, default=10, help="0 disables fine-tuning")
    parser.add_argument("--unfreeze-layers", type=int, default=30)
    parser.add_argument("--output", default="waste_model.keras")
    parser.add_argument("--class-names-out", default="class_names.json")
    args = parser.parse_args()

    train_ds, val_ds, class_names = load_split(args.data_dir, IMG_SIZE)
    print("Waste categories:", class_names)

    class_weight = compute_class_weights(train_ds, len(class_names))
    print("Class weights:", {class_names[k]: round(v, 2) for k, v in class_weight.items()})

    model, base = build_model(IMG_SIZE, len(class_names))
    train(model, base, train_ds, val_ds, class_weight,
          args.epochs, args.fine_tune_epochs, args.unfreeze_layers)

    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation accuracy: {acc * 100:.2f}%")

    model.save(args.output)
    save_class_names(args.class_names_out, class_names)
    print(f"Saved {args.output}. Run evaluate.py for the full report.")


if __name__ == "__main__":
    main()
