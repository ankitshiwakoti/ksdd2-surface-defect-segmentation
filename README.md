# Improving Surface Defect Segmentation Using Image Processing and Mask-Guided Augmentation

**Author:** Ankit Shiwakoti  
**Course:** Digital Image Processing (GACS-7205)  
**University:** The University of Winnipeg  
**Term:** Fall 2026

## 1. Introduction

This project was developed as part of my Digital Image Processing course at the University of Winnipeg.

The main objective of this project is to study how different image processing and data augmentation techniques affect surface defect segmentation. I used the Kolektor Surface-Defect Dataset 2 (KSDD2) and ResNet18-U-Net as the segmentation model.

One of the main challenges in this dataset is class imbalance, as the number of defective images is much smaller than the number of normal images. Some defects are also very small and difficult to identify.

Rather than changing the model architecture, I focused on improving the training process through balanced sampling, different loss functions, contrast enhancement, standard augmentation and mask-guided Copy-Paste augmentation.

## 2. Dataset

The Kolektor Surface-Defect Dataset 2 (KSDD2) contains industrial surface images with corresponding pixel-level ground-truth masks.

| Dataset | Total images | Defective | Normal |
|---|---:|---:|---:|
| Official training set | 2,331 | 246 | 2,085 |
| Official test set | 1,004 | 110 | 894 |
| Training subset | 1,864 | 197 | 1,667 |
| Validation subset | 467 | 49 | 418 |

The official training set was divided into training and validation subsets using an 80:20 stratified split. The same split was used throughout all experiments.

The official test set was kept separate from training and threshold selection.

Dataset source: https://www.vicos.si/resources/kolektorsdd2/

Dataset license: CC BY-NC-SA 4.0.

The dataset is not included in this repository because of its size and licensing requirements.

## 3. Model Architecture

I used U-Net with an ImageNet-pretrained ResNet18 encoder for all five experiments.

The encoder extracts features from the input image, while the decoder reconstructs the spatial information required for pixel-level segmentation. Skip connections help preserve spatial details during reconstruction.

The overall process is:

    Input image
        |
    Resize and preprocessing
        |
    ResNet18 encoder
        |
    U-Net decoder with skip connections
        |
    Pixel-level probability map
        |
    Thresholding and connected-component filtering
        |
    Binary defect mask and image-level decision

A separate classification model was not used. The image-level decision was obtained from the segmentation output using a calibrated probability threshold and minimum connected-component area.

## 4. Experimental Design

Five experiments were conducted to understand the effect of different training and image processing techniques.

| Experiment | Method | Compared with |
|---|---|---|
| E1 | BCE loss without special augmentation | Baseline |
| E2 | Balanced sampling and combined BCE-Dice loss | E1 |
| E3 | E2 with CLAHE preprocessing | E2 |
| E4 | E2 with standard augmentation | E2 |
| E5 | E4 with mask-guided Copy-Paste augmentation | E4 |

Experiments 3 and 4 were developed separately from Experiment 2. CLAHE was not included in Experiments 4 and 5.

The model architecture, dataset split, input dimensions, optimizer, learning rate and training duration were kept the same.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | ResNet18-U-Net |
| Encoder weights | ImageNet |
| Input size | 640 x 256 |
| Input channels | 3 |
| Batch size | 8 |
| Epochs | 40 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Hardware | NVIDIA RTX A4000 |

The best checkpoint was selected based on validation Dice on defective images.

### Experiment 1: Baseline

The first experiment was conducted using Binary Cross-Entropy (BCE) loss without special data augmentation or balanced sampling.

This experiment provides the reference performance for the remaining experiments.

### Experiment 2: Handling Class Imbalance

In the second experiment, I introduced balanced sampling and a combined BCE-Dice loss.

Balanced sampling increases the representation of defective images during training, while Dice loss helps the model focus on the overlap between predicted and ground-truth defect regions.

Since both changes were introduced together, their individual contributions cannot be determined from this experiment.

### Experiment 3: CLAHE

Contrast Limited Adaptive Histogram Equalization (CLAHE) was applied to the lightness channel of the LAB color space.

The purpose was to improve local contrast and make faint defects more visible.

The main experiment used a clip limit of 2.0 and an 8 x 8 tile grid.

### Experiment 4: Standard Augmentation

Standard augmentation was introduced to increase the variation of training samples.

The transformations included:

- Horizontal and vertical flipping
- Shifting
- Scaling
- Rotation
- Brightness and contrast adjustment

Geometric transformations were applied to both the image and its corresponding mask. Nearest-neighbor interpolation was used for masks to preserve binary pixel labels.

Augmentation was applied only during training.

### Experiment 5: Mask-Guided Copy-Paste

The final experiment introduced mask-guided Copy-Paste augmentation along with the standard augmentation used in Experiment 4.

The main idea was to extract an existing defect from a defective training image and paste it onto a normal training image.

The process includes:

1. Selecting a defective training image and its ground-truth mask.
2. Extracting the defect region using the mask.
3. Applying random flipping and scaling.
4. Selecting a location on a normal training image.
5. Blending the extracted defect into the target image.
6. Updating the target ground-truth mask.

The Copy-Paste probability was set to 0.5 for eligible normal training samples. The scaling range was 0.8 to 1.2, with a feathering radius of 3 pixels.

During implementation, I added checks to prevent empty or oversized defect regions from being pasted. I also adjusted the blending operation to preserve at least 75% of the original defect contribution inside the defect mask.

Both the source and target images were selected from the training subset. Validation and test images were not used to generate synthetic training samples.

## 5. Evaluation Metrics

The experiments were evaluated at both pixel and image levels.

Pixel-level metrics:

- Dice coefficient
- Intersection over Union (IoU)
- Pixel precision
- Pixel recall

Image-level metrics:

- Average Precision (AP)
- Precision
- Recall
- F1-score
- False-negative rate (FNR)

Dice and IoU were calculated for all images and separately for defective images. The defective-only measurements are particularly important because the large number of normal images can make overall segmentation scores appear higher.

Average Precision was calculated using a continuous top-k pixel probability score.

The probability threshold was used to convert the predicted probability map into a binary defect mask. The minimum connected-component area was used to determine whether an image should be classified as defective. Both parameters were selected using the validation subset before evaluating the official test set.

## 6. Experimental Results

All five experiments were evaluated on the same official test set containing 1,004 images.

### Image-Level Performance

| Experiment | AP (%) | Precision (%) | Recall (%) | F1 (%) | FNR (%) |
|---|---:|---:|---:|---:|---:|
| E1 | 95.42 | 88.60 | 91.82 | 90.18 | 8.18 |
| E2 | 97.13 | 79.70 | 96.36 | 87.24 | 3.64 |
| E3 | 91.95 | 64.10 | 90.91 | 75.19 | 9.09 |
| E4 | 95.49 | 66.04 | 95.45 | 78.07 | 4.55 |
| E5 | 96.12 | 68.18 | 95.45 | 79.55 | 4.55 |

### Pixel-Level Performance on Defective Images

| Experiment | Dice (%) | IoU (%) | Precision (%) | Recall (%) |
|---|---:|---:|---:|---:|
| E1 | 70.07 | 59.11 | 78.10 | 68.52 |
| E2 | 72.51 | 61.06 | 82.65 | 69.93 |
| E3 | 68.05 | 57.39 | 74.55 | 68.47 |
| E4 | 72.87 | 61.58 | 81.06 | 70.57 |
| E5 | 75.88 | 64.96 | 78.31 | 77.78 |

### Missed Defects and False Alarms

| Experiment | Missed defects | False alarms |
|---|---:|---:|
| E1 | 9 | 13 |
| E2 | 4 | 27 |
| E3 | 10 | 56 |
| E4 | 5 | 54 |
| E5 | 5 | 49 |

### Selected Evaluation Thresholds

| Experiment | Probability threshold | Minimum component area |
|---|---:|---:|
| E1 | 0.5 | 20 pixels |
| E2 | 0.6 | 20 pixels |
| E3 | 0.6 | 20 pixels |
| E4 | 0.8 | 20 pixels |
| E5 | 0.2 | 20 pixels |

### Overall Comparison

![Experimental comparison](results/experiment_comparison.png)

The complete numerical results are available in [experiment_comparison.csv](results/experiment_comparison.csv).

## 7. Discussion

### Balanced Sampling and BCE-Dice Loss

Experiment 2 improved defective-image Dice from 70.07% to 72.51% compared with the baseline.

The number of missed defects decreased from 9 to 4. However, the number of false alarms increased from 13 to 27.

This indicates that the imbalance-handling approach helped the model detect more defective images, although it also increased incorrect detections on normal images.

### Effect of CLAHE

I initially expected CLAHE to improve the visibility of small and low-contrast defects. However, the experimental results did not support this expectation at the selected setting.

Compared with Experiment 2, defective-image Dice decreased from 72.51% to 68.05%, and Average Precision decreased from 97.13% to 91.95%.

One possible explanation is that local contrast enhancement also increased the visibility of normal surface textures, making it more difficult for the model to distinguish defects from the background. This explanation was not independently verified.

### CLAHE Clip-Limit Sensitivity

After observing the results of Experiment 3, I conducted additional training runs using clip limits of 1.0 and 3.0.

The tile grid and other training parameters were kept unchanged.

| Configuration | Best validation Dice (%) | Epoch |
|---|---:|---:|
| Without CLAHE (E2) | 71.62 | 6 |
| CLAHE clip limit 1.0 | 73.14 | 10 |
| CLAHE clip limit 2.0 | 71.44 | 6 |
| CLAHE clip limit 3.0 | 70.63 | 6 |

The lower clip limit produced a better validation Dice score than the other CLAHE settings.

During these additional runs, I identified an issue where the configurations used the same experiment output directory. As a result, their saved checkpoints and histories could not be reliably separated.

The original clip-limit 2.0 experiment was rerun and evaluated. The results reported for Experiment 3 are from that completed evaluation.

The clip-limit 1.0 and 3.0 results above are based on the training console logs. Independent test results are not reported for these two settings.

Therefore, this additional analysis provides preliminary observations rather than a complete comparison.

### Effect of Standard Augmentation

Experiment 4 improved defective-image Dice from 72.51% to 72.87% compared with Experiment 2.

The best validation Dice reached 76.83% at epoch 8.

Although segmentation performance improved slightly on the test set, image-level F1 decreased and the number of false alarms increased.

Standard augmentation therefore provided a small improvement in defect localization but did not improve every evaluation metric.

### Effect of Mask-Guided Copy-Paste

Experiment 5 achieved the highest defective-image Dice and IoU among the five experiments.

Compared with Experiment 4:

- Dice increased from 72.87% to 75.88%.
- IoU increased from 61.58% to 64.96%.
- Pixel recall increased from 70.57% to 77.78%.
- False alarms decreased from 54 to 49.
- The number of missed defects remained unchanged at 5.

The improvement in pixel recall indicates that the model identified a larger portion of the actual defect regions.

However, pixel precision decreased from 81.06% to 78.31%. This shows that the improvement in defect coverage came with some additional incorrect pixel predictions.

Compared with the original baseline, the final experiment improved defective-image Dice by approximately 5.80 percentage points and IoU by 5.85 percentage points.

## 8. Installation

Clone the repository:

```bash
git clone https://github.com/ankitshiwakoti/ksdd2-surface-defect-segmentation.git
cd ksdd2-surface-defect-segmentation
```

Create and activate a virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Experimental Environment

The experiments were conducted using:

- Python 3.10.18
- PyTorch 2.7.0+cu128
- Torchvision 0.22.0+cu128
- NVIDIA RTX A4000
- Albumentations 2.0.8
- Segmentation Models PyTorch 0.6.0

For an environment closer to the one used in this project, install the appropriate PyTorch build first.

For CUDA 12.8:

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-reproducible.txt
python -m pip install -e .
```

The CUDA installation must be compatible with the available hardware and driver.

Additional environment information is available in:

- [Tested direct dependencies](requirements-reproducible.txt)
- [Experimental environment](docs/experimental_environment.txt)

Check GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 9. Dataset Preparation

After reviewing the dataset license, download the dataset using:

```bash
python scripts/download_dataset.py --accept-license
```
```bash
mkdir -p data
curl --fail --location --output data/KolektorSDD2.zip https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip
unzip -tq data/KolektorSDD2.zip
unzip -nq data/KolektorSDD2.zip -d data
```

During dataset preparation, I encountered two duplicate files containing
`(copy)` in their filenames. The files were verified against the originals
using the following commands:

```bash
cmp 'data/train/10301.png' 'data/train/10301 (copy).png'
cmp 'data/train/10301_GT.png' 'data/train/10301_GT (copy).png'
```

If both commands return no output and exit successfully, the files are identical
and can be moved outside the training directory:

```bash
mkdir -p data/excluded
mv -n 'data/train/10301 (copy).png' data/excluded/
mv -n 'data/train/10301_GT (copy).png' data/excluded/
```

The original images and ground-truth masks are retained.

Inspect both datasets:

```bash
python scripts/inspect_dataset.py --folder data/train
python scripts/inspect_dataset.py --folder data/test --output outputs/test_dataset_inspection.png
```

After this correction, the dataset inspection confirmed 2,331 training
images and 1,004 test images.

If the automated download fails because of network or SSL restrictions, download the dataset manually from the official website.



The dataset should have the following structure:

```text
data/
    train/
        image.png
        image_GT.png
        ...
    test/
        image.png
        image_GT.png
        ...
```

Files ending in `_GT.png` are ground-truth masks and are not input images.

Inspect the dataset before training:

```bash
python scripts/inspect_dataset.py --folder data/train
```

The inspection image is saved in:

```text
outputs/dataset_inspection.png
```

## 10. Running the Experiments

### Unit Tests

```bash
python -m pytest -q
```

The final development environment passed all 17 unit tests.

### Smoke Test

Before running full training, the baseline pipeline can be checked using:

```bash
python scripts/train.py --config configs/exp1_baseline.yaml --smoke-test
```

This verifies the basic training pipeline without completing the full experiment.

### Experiment 1

```bash
python scripts/train.py --config configs/exp1_baseline.yaml
python scripts/evaluate.py --config configs/exp1_baseline.yaml
```

### Experiment 2

```bash
python scripts/train.py --config configs/exp2_imbalance.yaml
python scripts/evaluate.py --config configs/exp2_imbalance.yaml
```

### Experiment 3

```bash
python scripts/train.py --config configs/exp3_clahe.yaml
python scripts/evaluate.py --config configs/exp3_clahe.yaml
```

### Experiment 4

```bash
python scripts/train.py --config configs/exp4_standard_augmentation.yaml
python scripts/evaluate.py --config configs/exp4_standard_augmentation.yaml
```

### Experiment 5

```bash
python scripts/train.py --config configs/exp5_copy_paste.yaml
python scripts/evaluate.py --config configs/exp5_copy_paste.yaml
```

All five experiments can also be executed sequentially:

```bash
python scripts/run_all.py
```

Generate the final comparison:

```bash
python scripts/compare_results.py
```

For remote servers without a graphical display, use:

```bash
export MPLBACKEND=Agg
```

## 11. Repository Structure

```text
ksdd2-surface-defect-segmentation/
    configs/
    docs/
    results/
    scripts/
    src/
        ksdd2/
    tests/
    requirements.txt
    requirements-reproducible.txt
    pyproject.toml
    README.md
```

| Directory | Description |
|---|---|
| configs | Configuration files for each experiment |
| docs | Experimental environment information |
| results | Archived experimental results and graphs |
| scripts | Dataset preparation, training and evaluation |
| src/ksdd2 | Main implementation |
| tests | Automated unit tests |

### Main Source Files

| File | Description |
|---|---|
| data.py | Dataset loading, splitting and balanced sampling |
| transforms.py | Preprocessing, CLAHE and standard augmentation |
| copy_paste.py | Mask-guided Copy-Paste implementation |
| model.py | ResNet18-U-Net model |
| losses.py | BCE and BCE-Dice loss functions |
| metrics.py | Pixel-level and image-level evaluation |
| thresholds.py | Validation-based threshold selection |
| engine.py | Training and inference |
| visualization.py | Prediction masks and visualization |

## 12. Saved Results

The results directory contains the archived outputs from all five experiments.

Each experiment includes:

- Training history
- Training curves
- Test metrics in CSV and JSON formats
- Precision-recall curve
- Resolved experiment configuration
- Selected evaluation thresholds
- Validation threshold sweep

New training runs generate their outputs inside the outputs directory.

The dataset and trained model checkpoints are not included in GitHub. To generate new checkpoints and prediction panels, the experiments must be trained and evaluated again.

A full training run took approximately 11–13 minutes per experiment on the university's NVIDIA RTX A4000 GPU. Evaluation required additional time for threshold calibration and test predictions. Execution time may vary depending on hardware.

## 13. Limitations

There are several limitations in this project.

- Each main experiment was conducted using one random seed. Statistical significance was not established.
- Balanced sampling and BCE-Dice loss were introduced together, so their individual effects were not measured.
- Copy-Paste augmentation changes the proportion of positive training samples as well as introducing synthetic defects.
- Random defect placement may not always represent realistic industrial surface defects.
- CLAHE was not fully evaluated across different parameter combinations.
- The experiments were conducted using one dataset and one model architecture.
- Differences in hardware and software environments may affect reproducibility.

Future work could include multiple random seeds, additional datasets, more realistic defect placement and separate experiments for balanced sampling and Dice loss.

## 14. Conclusion

The purpose of this project was to investigate whether image processing and data augmentation could improve surface defect segmentation without changing the underlying model architecture.

Among the five experiments, mask-guided Copy-Paste achieved the highest Dice and IoU on defective images. Balanced sampling with BCE-Dice loss achieved the highest image-level Average Precision and recall, while the baseline achieved the highest image-level F1 and precision.

These results show that improving defect segmentation does not necessarily improve every image-level detection metric.

Based on the experiments conducted, mask-guided Copy-Paste was the most effective approach for improving defect localization. However, further experiments are required to establish whether these improvements are consistent across different datasets and training runs.

## 15. References

1. Kolektor Surface-Defect Dataset 2:
   https://www.vicos.si/resources/kolektorsdd2/

2. U-Net: Convolutional Networks for Biomedical Image Segmentation:
   https://arxiv.org/abs/1505.04597

3. Deep Residual Learning for Image Recognition:
   https://arxiv.org/abs/1512.03385

4. Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation:
   https://arxiv.org/abs/2012.07177

5. Segmentation Models PyTorch:
   https://github.com/qubvel-org/segmentation_models.pytorch

6. Albumentations:
   https://github.com/albumentations-team/albumentations

7. J. Bozic, D. Tabernik, and D. Skocaj, “Mixed supervision for surface-defect detection: From weakly to fully supervised       learning,” Computers in Industry, vol. 129, Art. no. 103459, 2021.
https://doi.org/10.1016/j.compind.2021.103459

The published approaches Mixed SegDec-Net, DSR, SuperSimpleNet and In&Out were considered during the literature review. They were not independently reproduced in this project and are not presented as directly comparable experimental results.

## Acknowledgements

This project was completed as part of the Digital Image Processing course at the University of Winnipeg under the guidance of Dr. Qian Liu.

I would also like to acknowledge the university's GPU computing resources and the developers of the open-source libraries and dataset used in this project.
