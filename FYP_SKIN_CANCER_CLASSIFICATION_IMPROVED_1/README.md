# Skin Cancer Classification Using Hybrid Feature Fusion

This project is an end-to-end dermoscopic skin lesion classification pipeline for the HAM10000 dataset. It combines a CNN image classifier, handcrafted dermatology-inspired features, SVM fusion, ensemble prediction, and Grad-CAM visual explanation.

The project is designed so another student can upload the code and dataset to Google Drive, run it on Google Colab, train the model with GPU, and test predictions with clear commands.

## Project Goal

The goal is to classify skin lesion images into 7 HAM10000 classes:

```text
akiec  Actinic keratoses and intraepithelial carcinoma
bcc    Basal cell carcinoma
bkl    Benign keratosis-like lesions
df     Dermatofibroma
mel    Melanoma
nv     Melanocytic nevi
vasc   Vascular lesions
```

The main idea is that one feature type may not be enough for medical images, so this project combines:

- CNN deep features learned from dermoscopic images
- Handcrafted lesion features such as asymmetry, border, color, diameter, and texture
- SVM classifier trained on fused CNN + handcrafted features
- Ensemble prediction using CNN and SVM probabilities
- Grad-CAM heatmaps to show which lesion region influenced the CNN

## Solution Method Flowchart

This flowchart shows the complete solution method for the problem statement: classify dermoscopic skin lesion images into the 7 HAM10000 disease classes while also giving explainable visual evidence through Grad-CAM.

```mermaid
flowchart TD
    A([Start]) --> B[/Problem Statement: classify dermoscopic skin lesion images/]
    B --> C[/Input: HAM10000 metadata CSV and lesion images/]
    C --> D{Dataset files available and paths valid?}

    D -- No --> E[Fix dataset folder, metadata file, or image paths]
    E --> C

    D -- Yes --> F[Load metadata and match image_id values with image files]
    F --> G[Preprocess images: resize, normalize, augment, optional hair removal]
    G --> H[Split dataset into train, validation, and test sets]

    H --> I[Train CNN classifier using EfficientNet-B0 or ResNet50]
    I --> J[(Save best CNN checkpoint and class_to_idx mapping)]

    J --> K[Extract CNN deep features from trained CNN]
    H --> L[Extract handcrafted lesion features: ABCD, color, diameter, texture]
    K --> M[Concatenate CNN features and handcrafted features]
    L --> M

    M --> N[Train SVM classifier on fused feature vector]
    N --> O[(Save trained fusion SVM model)]

    J --> P[Generate CNN class probabilities]
    O --> Q[Generate SVM class probabilities]
    P --> R[Combine CNN and SVM probabilities for ensemble prediction]
    Q --> R

    R --> S{Evaluation or single-image prediction?}
    S -- Evaluation --> T[Evaluate CNN, Fusion SVM, and Ensemble on test set]
    T --> U[/Output: accuracy, precision, recall, F1-score, classification report, confusion matrices/]

    S -- Single image --> V[/Input: one dermoscopic lesion image/]
    V --> W[Preprocess image and run trained CNN plus fusion SVM]
    W --> X[/Output: predicted class, confidence score, class probabilities/]

    J --> Y[Generate Grad-CAM heatmap from CNN]
    Y --> Z[/Output: visual explanation showing lesion regions used by CNN/]

    U --> AA([End])
    X --> AA
    Z --> AA
```

### Flowchart Symbol Meaning

```text
Rounded box     Start or End
Parallelogram   Input or Output
Rectangle       Processing step
Diamond         Decision or condition
Cylinder        Saved model, file, or stored output
```

## Important Note

This is a research/student project and is not a medical diagnosis tool. Predictions should not be used for real clinical decisions.

## Project Files

```text
train.py                  Main training pipeline
evaluate.py               Full test-set evaluation
predict.py                Predict one image
test_pipeline.py          Alias for predict.py
cam.py                    Generate Grad-CAM visualization
gradcam.py                Grad-CAM implementation
data_loader.py            Dataset loading, image discovery, train/val/test split
preprocess.py             Resize, normalization, augmentation, optional hair removal
features.py               CNN feature extraction and handcrafted ABCD/GLCM features
model.py                  CNN classifier, fusion classifier, SVM builder, focal loss
segmentation.py           U-Net segmentation model and Dice loss
setup_dataset.py          Helper to arrange a downloaded HAM10000 folder locally
inspect_dataset.py        Checks if metadata and images match correctly
create_sample_dataset.py  Creates a small fake dataset for quick testing only
utils.py                  Config, checkpoints, JSON helpers, metric printing
requirements.txt          Python dependencies
README.md                 This guide
```

## Dataset Files Needed

For real training, you need these HAM10000 files:

```text
HAM10000_metadata.csv
HAM10000_images_part_1.zip
HAM10000_images_part_2.zip
```

The metadata CSV must contain at least:

```text
image_id
dx
```

Example image IDs look like:

```text
ISIC_0024306
ISIC_0024307
```

The corresponding image files are:

```text
ISIC_0024306.jpg
ISIC_0024307.jpg
```

## Recommended Project Structure

After setup, the Colab/project folder should look like this:

```text
/content/project/
  train.py
  evaluate.py
  predict.py
  ...
  data/
    HAM10000/
      HAM10000_metadata.csv
      ISIC_0024306.jpg
      ISIC_0024307.jpg
      ...
      HAM10000_images_part_1/     optional, if unzip creates folders
      HAM10000_images_part_2/     optional, if unzip creates folders
  outputs/
```

The code can detect images either directly inside `data/HAM10000/` or inside `HAM10000_images_part_1/` and `HAM10000_images_part_2/`.

## What To Upload To Google Drive

Upload these files to Google Drive:

```text
skin_cancer_colab_code.zip
HAM10000_metadata.csv
HAM10000_images_part_1.zip
HAM10000_images_part_2.zip
```

Do not upload these unless needed:

```text
outputs/
__pycache__/
.mplconfig/
Unconfirmed *.crdownload
```

If your files are directly in My Drive, the Drive path is:

```python
DRIVE_DIR = "/content/drive/MyDrive"
```

If your files are inside a folder, for example `FYP_SKIN_CANCER`, use:

```python
DRIVE_DIR = "/content/drive/MyDrive/FYP_SKIN_CANCER"
```

## Google Colab Setup

## Enable GPU


In Colab:

```text
Runtime -> Change runtime type -> Hardware accelerator -> GPU -> Save
```

After runtime restarts, run the mount/setup cells again if needed.

Check GPU:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

```

### 1. Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 2. Set Drive Folder

If files are directly in My Drive:

```python
DRIVE_DIR = "/content/drive/MyDrive"
```

If files are inside a folder:

```python
DRIVE_DIR = "/content/drive/MyDrive/FYP_SKIN_CANCER"
```

Check that files are visible:

```python
!ls "$DRIVE_DIR"
```

You should see:

```text
skin_cancer_colab_code.zip
HAM10000_metadata.csv
HAM10000_images_part_1.zip
HAM10000_images_part_2.zip
```

### 3. Unzip Project Code

```python
!rm -rf /content/project
!unzip "$DRIVE_DIR/skin_cancer_colab_code.zip" -d /content/project
%cd /content/project
```

### 4. Install Dependencies

```python
!pip install -r requirements.txt
```

### 5. Prepare Dataset

```python
!mkdir -p data/HAM10000
!cp "$DRIVE_DIR/HAM10000_metadata.csv" data/HAM10000/
!unzip "$DRIVE_DIR/HAM10000_images_part_1.zip" -d data/HAM10000/
!unzip "$DRIVE_DIR/HAM10000_images_part_2.zip" -d data/HAM10000/
```

### 6. Check Image Paths

```python
!find data/HAM10000 -name "*.jpg" | head -5
```

This command shows where the images were extracted. Use these paths for prediction and Grad-CAM later.

## Dataset Check

Before training, always run:

```python
!python inspect_dataset.py
```

Why this is used:

- Confirms the metadata CSV exists
- Confirms images exist
- Confirms `image_id` values match real `.jpg` files
- Shows class distribution
- Prevents wasting GPU time on broken dataset paths

If this command fails, fix the dataset path before training.




## Training Commands

### Quick 1-Epoch Test

Run this first to check that training works:

```python
!python train.py --train_classification --epochs 1 --batch_size 32 --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs"
```

Why this is used:

- Tests the full CNN training loop quickly
- Creates `class_to_idx.json`
- Creates the first CNN checkpoint
- Saves outputs directly to Google Drive so they are not lost if Colab disconnects

### Main CNN Training

```python
!python train.py --train_classification --epochs 10 --batch_size 32 --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs"
```

Why this is used:

- Trains the CNN classifier on HAM10000 images
- Uses `EfficientNet-B0`, which is faster and lighter than ResNet50
- Saves the best CNN checkpoint based on validation accuracy

Main output:

```text
$DRIVE_DIR/outputs/classification/best_cnn.pt
$DRIVE_DIR/outputs/class_to_idx.json
$DRIVE_DIR/outputs/config.json
```

### Train Fusion SVM

Run this after CNN training:

```python
!python train.py --train_fusion --batch_size 32 --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs"
```

Why this is used:

- Loads the trained CNN
- Extracts CNN deep features
- Extracts handcrafted features
- Fuses both feature types
- Trains an SVM classifier on the fused feature vector

Main output:

```text
$DRIVE_DIR/outputs/fusion/svm_fusion.joblib
$DRIVE_DIR/outputs/fusion/test_fused.npy
$DRIVE_DIR/outputs/fusion/test_labels.npy
```

### Optional Segmentation Training

Only use this if you have real segmentation masks:

```python
!python train.py --train_segmentation --mask_dir data/HAM10000/masks --epochs 20 --batch_size 16 --output_dir "$DRIVE_DIR/outputs"
```

Why this is optional:

- HAM10000 classification downloads usually do not include lesion masks
- Without masks, segmentation training is skipped
- The rest of the project still works using full-image handcrafted features

## Testing And Evaluation

There are four useful testing commands.

### Test 1: Dataset Wiring

```python
!python inspect_dataset.py
```

Use this before training. It checks if the dataset is connected correctly.

### Test 2: Full Model Evaluation

Run after CNN and SVM training:

```python
!python evaluate.py --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs/evaluation" --class_map "$DRIVE_DIR/outputs/class_to_idx.json" --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --svm_checkpoint "$DRIVE_DIR/outputs/fusion/svm_fusion.joblib"
```

Why this is used:

- Tests CNN on the test split
- Tests Fusion SVM on the test split
- Tests CNN + SVM ensemble
- Prints accuracy, precision, recall, F1-score, classification report
- Saves confusion matrix images and metrics JSON

Main outputs:

```text
$DRIVE_DIR/outputs/evaluation/confusion_matrix.png
$DRIVE_DIR/outputs/evaluation/cnn_confusion_matrix.png
$DRIVE_DIR/outputs/evaluation/svm_confusion_matrix.png
$DRIVE_DIR/outputs/evaluation/ensemble_confusion_matrix.png
$DRIVE_DIR/outputs/evaluation/metrics.json
```

### Test 3: Predict One Image

First find real image paths:

```python
TEST_IMAGES = !find data/HAM10000 -name "*.jpg" | head -3
TEST_IMAGES
```

Predict the first image:

```python
img = TEST_IMAGES[0]
!python predict.py --image_path "$img" --backbone efficientnet_b0 --class_map "$DRIVE_DIR/outputs/class_to_idx.json" --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --svm_checkpoint "$DRIVE_DIR/outputs/fusion/svm_fusion.joblib"
```

Predict three images:

```python
for img in TEST_IMAGES[:3]:
    print("Testing:", img)
    !python predict.py --image_path "$img" --backbone efficientnet_b0 --class_map "$DRIVE_DIR/outputs/class_to_idx.json" --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --svm_checkpoint "$DRIVE_DIR/outputs/fusion/svm_fusion.joblib"
```

Why this is used:

- Tests real inference on a single image
- Shows predicted class
- Shows confidence
- Shows class probability distribution

`test_pipeline.py` does the same thing because it calls `predict.py`:

```python
img = TEST_IMAGES[0]
!python test_pipeline.py --image_path "$img" --backbone efficientnet_b0 --class_map "$DRIVE_DIR/outputs/class_to_idx.json" --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --svm_checkpoint "$DRIVE_DIR/outputs/fusion/svm_fusion.joblib"
```

### Test 4: Grad-CAM Visual Explanation

Create output folder and choose images:

```python
!mkdir -p "$DRIVE_DIR/outputs/gradcam"
CAM_IMAGES = !find data/HAM10000 -name "*.jpg" | head -3
CAM_IMAGES
```

Generate Grad-CAM for one image:

```python
img = CAM_IMAGES[0]
!python cam.py --image_path "$img" --backbone efficientnet_b0 --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --output_path "$DRIVE_DIR/outputs/gradcam/gradcam_1.png"
```

Generate Grad-CAM for three images:

```python
!mkdir -p "$DRIVE_DIR/outputs/gradcam"

for i, img in enumerate(CAM_IMAGES[:3], start=1):
    print("Grad-CAM for:", img)
    output = f"{DRIVE_DIR}/outputs/gradcam/gradcam_{i}.png"
    !python cam.py --image_path "$img" --backbone efficientnet_b0 --cnn_checkpoint "$DRIVE_DIR/outputs/classification/best_cnn.pt" --output_path "$output"
```

Check saved files:

```python
!ls "$DRIVE_DIR/outputs/gradcam"
```

Why Grad-CAM is used:

- Shows where the CNN focused before making a prediction
- Helps verify that the model looks at the lesion instead of only background
- Useful for project report screenshots and explainability section

## Complete Colab Run Order

Use this order for a clean run:

```text
Enable GPU
1. Mount Google Drive
2. Set DRIVE_DIR
3. Unzip project code
4. Install requirements
5. Copy/unzip dataset
6. Run inspect_dataset.py on CPU
8. Run 1-epoch training test
9. Run main CNN training
10. Run fusion SVM training
11. Run evaluate.py
12. Run predict.py on sample images
13. Run cam.py for Grad-CAM images
```

## Current Example Results

One trained run produced:

```text
CNN accuracy:        0.7858
CNN macro F1:        0.6442

Fusion SVM accuracy: 0.8108
Fusion SVM macro F1: 0.7184

Ensemble accuracy:   0.8058
Ensemble macro F1:   0.6765
```

Interpretation:

- Fusion SVM performed best overall in this run
- CNN alone had strong weighted accuracy but lower macro F1
- Macro F1 is important because HAM10000 is imbalanced
- `nv` has many more samples than rare classes like `df` and `vasc`

## Output Folder Meaning

```text
outputs/
  config.json                         Training configuration
  class_to_idx.json                   Mapping from class name to numeric ID
  classification/
    best_cnn.pt                       Best CNN model checkpoint
  fusion/
    svm_fusion.joblib                 Trained SVM fusion model
    test_fused.npy                    Saved fused test features
    test_labels.npy                   Saved test labels
  evaluation/
    metrics.json                      Evaluation metrics
    cnn_confusion_matrix.png          CNN confusion matrix
    svm_confusion_matrix.png          SVM confusion matrix
    ensemble_confusion_matrix.png     Ensemble confusion matrix
  gradcam/
    gradcam_1.png                     Grad-CAM visualization
```

## Common Errors And Fixes

### FileNotFoundError for image path

Example:

```text
No such file or directory: data/HAM10000/HAM10000_images_part_1/ISIC_0024306.jpg
```

Fix:

```python
!find data/HAM10000 -name "*.jpg" | head -5
```

Use the exact path printed by this command.

### Missing SVM checkpoint

Example:

```text
outputs/fusion/svm_fusion.joblib not found
```

Fix:

```python
!python train.py --train_fusion --batch_size 32 --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs"
```

### Missing CNN checkpoint

Example:

```text
outputs/classification/best_cnn.pt not found
```

Fix:

```python
!python train.py --train_classification --epochs 10 --batch_size 32 --backbone efficientnet_b0 --output_dir "$DRIVE_DIR/outputs"
```

### Backbone mismatch

If training used `efficientnet_b0`, evaluation, prediction, and Grad-CAM must also use:

```text
--backbone efficientnet_b0
```

If training used `resnet50`, use:

```text
--backbone resnet50
```

### Colab disconnects

Save outputs to Google Drive:

```text
--output_dir "$DRIVE_DIR/outputs"
```

This keeps checkpoints even if Colab runtime disconnects.

## Local Windows Run

Create environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Check dataset:

```bash
python inspect_dataset.py
```

Train:

```bash
python train.py --train_classification --epochs 10 --batch_size 16 --backbone efficientnet_b0
python train.py --train_fusion --batch_size 16 --backbone efficientnet_b0
```

Evaluate:

```bash
python evaluate.py --backbone efficientnet_b0
```

Predict:

```bash
python predict.py --image_path data/HAM10000/ISIC_0024306.jpg --backbone efficientnet_b0
```

## Notes For Future Improvements

- Add ROC-AUC and sensitivity/specificity
- Try class-balanced sampling
- Tune ensemble alpha
- Train longer with early stopping
- Add segmentation masks if available
- Try ResNet50 and compare with EfficientNet-B0
- Add a Streamlit or web interface for demo
- Add cross-validation for more reliable results
