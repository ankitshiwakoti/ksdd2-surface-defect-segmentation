# Improving Surface Defect Segmentation Using Image Processing and Mask-Guided Augmentation

This repository implements the complete controlled experiment plan for the University of Winnipeg Digital Image Processing project. It uses the **Kolektor Surface-Defect Dataset 2 (KSDD2)** and a fixed **ImageNet-pretrained ResNet18-U-Net** to detect defective images and produce pixel-level defect masks.

No numerical results are included in advance. All reported scores must be produced by running the code on the official split.

## Research design

| Experiment | Training condition | Direct comparison |
|---|---|---|
| E1 | Original images, BCE loss, no special augmentation | Direct baseline |
| E2 | Balanced sampling + BCE/Dice loss | E2 vs E1: imbalance-handling package |
| E3 | E2 + LAB-lightness CLAHE | E3 vs E2: CLAHE effect |
| E4 | E2 + standard affine/intensity augmentation | E4 vs E2: ordinary augmentation effect |
| E5 | E4 + mask-guided Copy-Paste | E5 vs E4: Copy-Paste effect |

Experiments 3 and 4 are separate branches from Experiment 2. Experiment 4 does **not** include CLAHE. All experiments use the same seed, data split, architecture, input size, optimizer, learning rate, epoch count and evaluation code.

## Outputs

The model produces:

1. A pixel-logit map.
2. A sigmoid probability map.
3. A validation-thresholded binary mask (`1 = defect`, `0 = normal`).
4. An image-level decision derived from the mask using a minimum connected-component area.

Pixel-level metrics: Dice, IoU, precision and recall.  
Image-level metrics: Average Precision, precision, recall, F1 and false-negative rate.

## Recommended environment

Use **VS Code Remote SSH** with the university NVIDIA RTX A4000 server. Google Colab remains a fallback.

### Virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For a CUDA-specific PyTorch build, follow the current PyTorch installation command approved for the server before installing the remaining requirements.

Confirm the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Dataset setup

KSDD2 is not bundled because the archive is approximately 853 MB and has its own license. Review the official page and license:

- Dataset: https://www.vicos.si/resources/kolektorsdd2/
- License: CC BY-NC-SA 4.0 for non-commercial use

Automated setup after reviewing the license:

```bash
python scripts/download_dataset.py --accept-license
```

Or download manually and create:

```text
data/
├── train/
│   ├── 10000.png
│   ├── 10000_GT.png
│   └── ...
└── test/
    ├── 20000.png
    ├── 20000_GT.png
    └── ...
```

Raw images are inputs. Files ending in `_GT.png` are ground-truth masks and must never be treated as input samples.

## Required verification before training

Inspect image-mask pairing:

```bash
python scripts/inspect_dataset.py --folder data/train
```

Open `outputs/dataset_inspection.png` and confirm:

- Every input has its matching mask.
- Defective masks contain white pixels.
- Normal masks are empty/black.
- Overlays align with visible defects.

Run automated tests:

```bash
pytest -q
```

## Smoke test

Before full training, validate the complete baseline pipeline:

```bash
python scripts/train.py --config configs/exp1_baseline.yaml --smoke-test
```

This checks data loading, tensor dimensions, forward propagation, loss, backpropagation and checkpoint writing. A smoke-test checkpoint is not a research result.

## Train and evaluate one experiment

```bash
python scripts/train.py --config configs/exp1_baseline.yaml
python scripts/evaluate.py --config configs/exp1_baseline.yaml
```

Evaluation first calibrates the probability threshold and minimum region area on the validation subset. It then locks those settings and evaluates the official test set once.

## Run the five experiments

Run experiments individually so failures are easier to diagnose:

```bash
python scripts/train.py --config configs/exp1_baseline.yaml
python scripts/evaluate.py --config configs/exp1_baseline.yaml

python scripts/train.py --config configs/exp2_imbalance.yaml
python scripts/evaluate.py --config configs/exp2_imbalance.yaml

python scripts/train.py --config configs/exp3_clahe.yaml
python scripts/evaluate.py --config configs/exp3_clahe.yaml

python scripts/train.py --config configs/exp4_standard_augmentation.yaml
python scripts/evaluate.py --config configs/exp4_standard_augmentation.yaml

python scripts/train.py --config configs/exp5_copy_paste.yaml
python scripts/evaluate.py --config configs/exp5_copy_paste.yaml
```

Or run all sequentially:

```bash
python scripts/run_all.py
```

Compare completed results:

```bash
python scripts/compare_results.py
```

## Result folders

Each experiment creates:

```text
outputs/<experiment>/
├── resolved_config.json
├── best.pt
├── last.pt
├── history.csv
├── validation_threshold_sweep.csv
├── selected_thresholds.json
├── test_metrics.json
├── test_metrics.csv
└── prediction_panels/
```

The final comparison is saved as:

```text
outputs/experiment_comparison.csv
outputs/experiment_comparison.png
```


## Results so far

Evaluation used the same 1,004 held-out KSDD2 test images across the completed experiments.
The probability threshold and minimum defect area were selected on validation,
not on the test set.

| Experiment | Image AP | Image F1 | Dice (defective images) | IoU (defective images) | Missed defects | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| E1: BCE baseline | 95.42% | 90.18% | 70.07% | 59.11% | 9 | 13 |
| E2: Balanced sampling + BCE–Dice | 97.13% | 87.24% | 72.51% | 61.06% | 4 | 27 |
| E3: CLAHE (original evaluation) | 91.95% | 75.19% | 68.05% | 57.39% | 10 | 56 |
| E4: Standard augmentation | 95.49% | 78.07% | 72.87% | 61.58% | 5 | 54 |

E2 missed fewer defects and produced better masks, but it also flagged more
normal images. Since E2 changes both sampling and loss, these results show
their combined effect.


Experiment 3: CLAHE and clip-limit follow-up. We first tested CLAHE with a clip limit of 2.0 and an 8 × 8 tile grid, expecting local contrast enhancement to help reveal faint defects. Compared with Experiment 2 (no CLAHE), test Average Precision fell from 97.13% to 91.95%, and Dice on defective images fell from 72.51% to 68.05%. Missed defects increased from 4 to 10. This shows that CLAHE did not help at the setting tested, but one setting is not enough to conclude that CLAHE is unsuitable for this task.

After observing those results, we added a follow-up sensitivity analysis with clip limits of 1.0 and 3.0. The tile grid, data split, model, and 40-epoch training budget remain fixed. We will compare the variants using validation Dice on defective images, with Experiment 2 as the no-CLAHE reference. The held-out test set will not be used to choose the clip limit.



### Experiment 4: Standard augmentation

Standard augmentation was applied to the training images using horizontal
and vertical flips, shifting, scaling, rotation, and brightness/contrast
adjustments. Geometric transformations were applied consistently to images
and masks, with nearest-neighbor interpolation for the masks.

The best validation Dice on defective images reached 76.83% at epoch 8,
compared with 71.62% for Experiment 2.

On the official test set, defective Dice increased from 72.51% to 72.87%,
and IoU increased from 61.06% to 61.58%. However, image-level F1 decreased
from 87.24% to 78.07%, while false alarms increased from 27 to 54.

These results suggest a small improvement in defect localization but a
reduction in image-level detection performance. Statistical significance
cannot be established from a single training run.

The selected probability threshold was 0.8, with a minimum connected
component area of 20 pixels. Both settings were selected on validation.

## Important methodological rules

- Never tune settings on the official test set.
- Never create Copy-Paste samples from validation or test images.
- Keep `outputs/shared_split_seed42.json` unchanged across all experiments.
- Keep the model and training schedule fixed across experiments.
- Report Mixed SegDec-Net, DSR, SuperSimpleNet and In&Out only as published reference points unless independently reproduced under matching conditions.
- Experiment 2 changes balanced sampling and BCE/Dice together, so it measures an **imbalance-handling package**, not their isolated effects.
- Dice and IoU are reported both across all images and on defective images only. The latter prevents empty normal masks from dominating localization quality.
- Average Precision uses a continuous top-k pixel probability score; the binary image decision uses the calibrated mask and connected-component area.

## Code map

| File | Responsibility |
|---|---|
| `data.py` | Pair images/masks, split data, datasets, weighted sampling |
| `transforms.py` | Resize, normalization, CLAHE and ordinary augmentation |
| `copy_paste.py` | Mask-guided defect extraction, blending and label composition |
| `model.py` | Fixed ResNet18-U-Net |
| `losses.py` | BCE and combined BCE/Dice losses |
| `metrics.py` | Pixel- and image-level measurements |
| `thresholds.py` | Validation-only threshold calibration |
| `engine.py` | Training, inference and checkpoints |
| `visualization.py` | Probability maps, masks and red overlays |

## Reproducibility note

The random seed is fixed, but GPU operations can still show small numerical variation between machines. For a stronger final paper, repeat the final comparison with three seeds if time permits and report mean ± standard deviation. The proposal's core deliverable can be completed with the fixed seed first.

