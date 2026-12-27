# Diabetic Foot Ulcer (DFU) Detection

Binary image classification of foot images into **ulcer** and **no ulcer**.
The project trains and compares 22 deep-learning models (CNNs, vision transformers and a hybrid model) under one protocol, tests them on an independent set of photographs, and includes a small web app that classifies an uploaded image with the ConvNeXt-T model.

> This is research code. It is not a medical device and must not be used for diagnosis.

## Contents

| Path | What it is |
|---|---|
| `benchmark/train.py` | Shared data loading, de-duplication, split, training loop and metrics |
| `benchmark/models.py` | Model registry (torchvision and Hugging Face backbones) |
| `benchmark/hybrid.py` | Hybrid ConvNeXt → Swin V2 model with multi-scale head and CBAM |
| `*-on-DFU-local-dataset.ipynb`, `ViT-Model-DFU-Detection.ipynb` | One training notebook per model (13 notebooks) |
| `efficientnet_family/` | Executed notebooks for EfficientNet-B1 to B7 and EfficientNetV2-M / L |
| `dfu_<model>_results/` | Metrics (`test_metrics.json`) and figures for each model |
| `dfu_<model>_model/` | Trained weights (`model.pt`, not in git) and `history.json` |
| `testset_results/` | Predictions on the independent photographs and their provisional labels |
| `all_models_plots/`, `best_models_plots/` | Confusion matrices and ROC curves, with the scripts that draw them |
| `make_results_tables.py` | Builds the summary CSV files and the Excel workbook |
| `dfu_results_summary.csv`, `dfu_results_all_models.xlsx` | Results for all models |
| `dfud_main.py`, `app.py`, `templates/`, `static/` | Flask web app (ConvNeXt-T) |
| `DFU/` | Dataset (images are not in git; see below) |

## Dataset

| Source | Folder | Class |
|---|---|---|
| Ulcer skin patches | `DFU/Patches/Abnormal(Ulcer)` | ulcer |
| Healthy skin patches | `DFU/Patches/Normal(Healthy skin)` | no ulcer |
| Whole-foot photographs, labelled by eye | `DFU/Original Images` + `DFU/Extra/original_images_labels.csv` | ulcer / no ulcer |
| Plantar warts (Wikimedia Commons) | `DFU/Extra/NonUlcer_Wart` | no ulcer |
| Healthy feet (Wikimedia Commons) | `DFU/Extra/NonUlcer_HealthyFoot` | no ulcer |
| Independent test photographs | `DFU/TestSet` | never used for training |

- Sources and licences of the Wikimedia Commons photographs are listed in `DFU/Extra/SOURCES_wikimedia_commons.csv`.
- 17 healthy-foot photographs were judged unsuitable (injured skin, sand or tape on the foot, greyscale or colour-edited, foot out of frame) and moved to `DFU/Extra/Excluded_HealthyFoot`. The reason for each is in `DFU/Extra/excluded_healthy_foot_images.csv`.
- After removing exact duplicates, the training data holds 1,045 unique images (658 ulcer, 387 no ulcer), split 732 / 160 / 153 into training, validation and internal test.
- The labels of the whole-foot photographs and of `DFU/TestSet` (`testset_results/provisional_labels.csv`) were assigned by eye and have not been confirmed by a clinician.

## Training protocol

- Images resized to 224 × 224 RGB and cached in `benchmark/cache_224.pt` (rebuilt automatically when missing).
- Exact duplicates removed by MD5; near-identical images, including flipped and rotated copies, are kept in one group so that they never fall on both sides of a split.
- One group-aware 70 / 15 / 15 split, stratified by image source, seed 42.
- AdamW, one-cycle learning rate, batch size 32, class-weighted cross-entropy, up to 40 epochs, early stopping on validation AUC with patience 5.
- Decision threshold 0.5; class 0 is ulcer.

## Setup

Tested on Ubuntu 22.04 with Python 3.10 and an NVIDIA RTX A5500.

```bash
conda create -n VisionTransformer python=3.10 -y
conda activate VisionTransformer
pip install torch==2.5.1 torchvision==0.20.1 transformers==4.52.3 \
            scikit-learn numpy pandas pillow matplotlib seaborn openpyxl flask==3.0.3 jupyter
```

`requirements.txt` belongs to the earlier TensorFlow EfficientNet-B3 version of the web app (`dfud_main_tf_efficientnetb3_backup.py`) and is not needed for the PyTorch code.

## Usage

Run every command from this folder.

**Train a model:** open its notebook and run all cells, or execute it from the shell:

```bash
jupyter nbconvert --to notebook --execute --inplace ConvNeXt-T-on-DFU-local-dataset.ipynb
```

The EfficientNet notebooks read the variant from the environment variable `DFU_EFFNET`, for example `DFU_EFFNET=efficientnet_b3`.

**Test all trained models on the independent photographs and rebuild the tables:**

```bash
python testset_results/predict_torch.py
python make_results_tables.py
```

**Redraw confusion matrices and ROC curves:**

```bash
python all_models_plots/make_all_plots.py
python best_models_plots/make_plots.py
```

**Start the web app** (needs `dfu_convnext_t_model/model.pt`):

```bash
python dfud_main.py      # then open http://127.0.0.1:5000
```

## Results

Internal test set: 153 images (99 ulcer, 54 no ulcer). Independent photographs: 134 ulcers and 18 images without an ulcer (16 other lesions such as corns, calluses and warts, and 2 healthy feet).

| Model | Internal accuracy | Internal AUC | Ulcers found (of 134) | False alarms (of 18) |
|---|---|---|---|---|
| ConvNeXt-T | 99.3% | 1.000 | 130 | 1 |
| BEiT-B/16 | 98.0% | 0.999 | 131 | 1 |
| MaxViT-T | 100% | 1.000 | 127 | 1 |
| DINOv2-B/14 | 98.0% | 0.997 | 128 | 2 |
| Swin V2-T | 98.7% | 0.999 | 128 | 3 |
| EfficientNet-B2 | 99.3% | 1.000 | 127 | 3 |
| EfficientNetV2-S | 100% | 1.000 | 119 | 1 |
| ResNet-50 | 96.7% | 0.998 | 94 | 1 |
| Hybrid ConvNeXt → Swin V2 | 96.1% | 0.993 | 125 | 4 |

Results for all 22 models are in `dfu_results_summary.csv` (internal test), `testset_results/summary.csv` (independent photographs) and `dfu_results_all_models.xlsx`.

Points to keep in mind when reading the numbers:

- Each model was trained once (seed 42). Differences of a few images between models are within run-to-run variation.
- The independent set has only 18 images without an ulcer, so the false-alarm rate is a rough estimate.
- Adding whole-foot photographs, warts and healthy feet to the training data cut false alarms on the independent photographs (median 13 → 2 of 18) at the cost of some missed ulcers (median 133 → 124.5 of 134).

## What is not in git

See `.gitignore`. Model weights, the dataset images, caches, the virtual environment, earlier result snapshots and the `manuscript/` folder are excluded. To reproduce the results, place the dataset under `DFU/` as described above and rerun the notebooks.
