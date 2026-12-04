# ♻️ Waste Wise: AI-Based Smart Waste Segregation

A Streamlit web app that identifies a waste item from a photo using two deep-learning
models, explains how to dispose of it, and tracks eco habits.

* **Six-category model** (cardboard, glass, metal, paper, plastic, trash): MobileNetV2, 224×224
* **Organic / Recyclable model**: MobileNetV2, 160×160
* Confidence scores, low-confidence / conflict / "unsure" detection, disposal tips
* Upload **or camera** input, scan-history dashboard, eco challenges (per-user points), feedback

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Both `.keras` model files must sit next to `app.py` (they are included).

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI (six pages) |
| `inference.py` | Preprocessing, result building, unsure/conflict logic (no UI code) |
| `storage.py` | Safe JSON read/write and points totals |
| `training_utils.py` | Shared training code: augmentation, class weights, fine-tuning |
| `train_model.py` | Train the six-category model |
| `train_binary_model.py` | Train the Organic/Recyclable model |
| `evaluate.py` | Accuracy, per-class report and confusion matrix |
| `check_dataset.py` | Count images in the binary dataset |
| `tests/` | Unit tests (`pytest`) |

## Datasets

* Six categories: TrashNet (Yang & Thung, Stanford CS229), resized copy in `dataset-resized/<class>/`
* Organic/Recyclable: Kaggle "Waste Classification Data" by S. Sekar, folders `TRAIN/{O,R}` and `TEST/{O,R}`

Datasets are not stored in this repository.

## Retraining

```bash
python train_model.py --data-dir dataset-resized --epochs 15 --fine-tune-epochs 10
python train_binary_model.py --data-dir ~/Downloads/archive/dataset
```

Training uses augmentation, class weights, early stopping, and then fine-tunes the top
MobileNetV2 layers at a low learning rate. Pretrained ImageNet weights are downloaded on the first run
(internet needed).

> The `.keras` files currently in this repo were trained with the *original* recipe
> (frozen base, 5 epochs). Re-run the commands above to get the improved models.

## Evaluating (numbers for your report)

```bash
python evaluate.py --model waste_model.keras --classes class_names.json \
    --data-dir dataset-resized --img-size 224

python evaluate.py --model binary_waste_model.keras --classes binary_class_names.json \
    --data-dir ~/Downloads/archive/dataset/TEST --img-size 160 --full-folder
```

Results (metrics JSON and a confusion-matrix PNG) are written to `reports/`.

## How results are judged

| Status | Rule | What the user sees |
|---|---|---|
| unsure | six-class < 40% **and** binary < 60% | Error: probably not a single waste item |
| conflict | both ≥ 70% but a material class is predicted as *Organic* | Warning: models disagree |
| low | either model < 60% | Warning: verify the result |
| ok | otherwise | none |

Thresholds are constants at the top of `inference.py`.

## Feedback and retraining data

When a user marks a prediction wrong on the Feedback page, the image is saved to
`feedback_images/` and referenced from `user_feedback.json`, so corrections can be used for
future retraining. Feedback is not used automatically.

## Tests

```bash
pip install pytest
pytest
```

## Limitations

Accuracy depends on photo quality and training data; one item per image; no food-scrap
class; "Organic" is not the same as "biodegradable"; local recycling rules are not included.
This is an educational prototype.

## Authors

Jahanvi & Bhoomi Raina, 5th Sem CSE, MIET Jammu.
