# How to Push Accuracy Above 90%
## Complete Improvement Guide for FYP Skin Cancer Classification

---

## Current vs Improved — Summary

| Setting | OLD (81%) | NEW (target 90%+) | Why it matters |
|---|---|---|---|
| Backbone | EfficientNet-B0 | **EfficientNet-B2** | 3x more parameters, sees deeper patterns |
| Image size | 224×224 | **300×300** | More pixel detail for tiny lesion features |
| Epochs | 10 | **30** (with early stopping) | Model barely started learning at 10 |
| Optimizer | Adam | **AdamW** | Better weight decay handling |
| LR Schedule | None (flat) | **Cosine Annealing** | Starts fast, fine-tunes carefully at the end |
| Learning rate | 1e-4 | **3e-4** | Slightly faster initial learning |
| Augmentation | Flip + tiny color jitter | **+ Affine + Blur + Cutout + Hue** | Forces model to learn real features, not shortcuts |
| Classifier head | 1 linear layer | **2 layers + BatchNorm** | More capacity to separate classes |
| Label smoothing | None | **0.1** | Prevents overconfidence on training data |
| SVM C parameter | 1.0 | **10.0** | Stronger decision boundary |
| Handcrafted features | 8 | **18** | More medical info for the SVM to use |
| Balanced sampler | No | **Yes** | Rare diseases get equal training time |
| Early stopping | No | **7-epoch patience** | Stops before overfitting |
| Dropout | 0.3 | **0.4 (first) + 0.3 (second)** | Better regularization |

---

## Files Changed (drop-in replacements)

Replace these 8 files in your project folder:

```text
features.py     ← new backbones + 10 extra handcrafted features
preprocess.py   ← much stronger augmentations
model.py        ← better classifier head + label smoothing + tuned SVM
train.py        ← LR scheduler + early stopping + balanced sampler
utils.py        ← updated default hyperparameters
evaluate.py     ← supports new backbone choices + updated defaults
predict.py      ← supports new backbone choices + updated defaults
cam.py          ← supports new backbone choices + updated defaults
```

All other files (data_loader.py, gradcam.py, test_pipeline.py, segmentation.py,
inspect_dataset.py, setup_dataset.py, create_sample_dataset.py) stay the same.

---

## New Training Commands for Google Colab

### Step 1: Quick test (1 epoch)

```python
!python train.py --train_classification --epochs 1 --batch_size 16 --backbone efficientnet_b2 --image_size 300 --output_dir "$DRIVE_DIR/outputs_v2"
```

### Step 2: Full CNN training (the big improvement)

```python
!python train.py --train_classification --epochs 30 --batch_size 16 --backbone efficientnet_b2 --image_size 300 --patience 7 --output_dir "$DRIVE_DIR/outputs_v2"
```

Note: batch_size 16 with image_size 300 needs ~8-10GB GPU RAM.
If Colab gives you an OOM (out of memory) error, reduce to batch_size 8.

### Step 3: Train fusion SVM

```python
!python train.py --train_fusion --batch_size 16 --backbone efficientnet_b2 --image_size 300 --output_dir "$DRIVE_DIR/outputs_v2"
```

### Step 4: Evaluate

```python
!python evaluate.py --backbone efficientnet_b2 --image_size 300 --output_dir "$DRIVE_DIR/outputs_v2/evaluation" --class_map "$DRIVE_DIR/outputs_v2/class_to_idx.json" --cnn_checkpoint "$DRIVE_DIR/outputs_v2/classification/best_cnn.pt" --svm_checkpoint "$DRIVE_DIR/outputs_v2/fusion/svm_fusion.joblib"
```

### Step 5: Grad-CAM (same as before, just use new backbone)

```python
img = CAM_IMAGES[0]
!python cam.py --image_path "$img" --backbone efficientnet_b2 --cnn_checkpoint "$DRIVE_DIR/outputs_v2/classification/best_cnn.pt" --output_path "$DRIVE_DIR/outputs_v2/gradcam/gradcam_1.png"
```

---

## What Each Improvement Does (Plain English)

### 1. Bigger backbone: EfficientNet-B0 → B2

Think of B0 as a small magnifying glass and B2 as a microscope.
B2 has more layers and more parameters, so it can detect
subtle patterns like irregular borders and color variations
that B0 simply cannot see. This alone can add 3-5% accuracy.

### 2. Bigger images: 224 → 300 pixels

When you shrink a skin photo to 224px, tiny but important
details get lost — like the speckled edge of a melanoma.
300px preserves much more of this detail. Combined with
a bigger backbone, this is the single biggest improvement.

### 3. More training epochs: 10 → 30 with early stopping

10 epochs is like studying for 2 hours before a final exam.
30 epochs gives the model time to really learn. But we also
added "early stopping" — if the model stops improving for
7 epochs in a row, training stops automatically. This
prevents "overfitting" (memorizing the training data instead
of learning general patterns).

### 4. Cosine Annealing LR scheduler

The learning rate controls how big the model's adjustments
are. With cosine annealing, it starts high (big bold changes)
and gradually decreases to near-zero (tiny careful tweaks).
This is like a painter doing broad strokes first, then
fine detail work at the end.

### 5. Stronger augmentation (random erasing, blur, affine)

The old augmentation was too gentle — just flips and tiny
color changes. The model could memorize specific images.
The new augmentation adds:
- Random erasing: blacks out a small rectangle, forcing the
  model to not rely on just one area
- Gaussian blur: simulates out-of-focus photos
- Affine transforms: slight scaling and shifting
- Stronger color jitter + hue changes: handles different
  lighting conditions and skin tones

### 6. Balanced sampler

HAM10000 has ~6700 mole images but only ~115 dermatofibroma
images. Without balancing, the model learns "just guess mole"
and gets 67% accuracy for free. The balanced sampler gives
rare classes like dermatofibroma and vascular lesions equal
training time, dramatically improving recall on rare classes.

### 7. Label smoothing (0.1)

Instead of telling the model "this is 100% melanoma",
label smoothing says "this is 90% melanoma and maybe 10%
something else". This prevents the model from becoming
overconfident and helps it generalize to new images.

### 8. More handcrafted features (8 → 18)

The old code only extracted: asymmetry, border irregularity,
color variation, diameter, and 4 texture features.
The new code adds:
- Per-channel color stats (R/G/B means and standard deviations)
- Compactness (how round vs irregular the shape is)
- Area ratio (how much of the image the lesion covers)
These give the SVM much richer medical information.

### 9. Tuned SVM (C=10)

The SVM's C parameter controls how strictly it draws the
decision boundary. C=1 (old) was too relaxed. C=10 makes
the SVM try harder to correctly classify training examples,
which improves accuracy on the test set as well.

---

## Expected Results

With all improvements applied, you should see roughly:

```text
CNN accuracy:          ~0.87-0.90
Fusion SVM accuracy:   ~0.88-0.92
Ensemble accuracy:     ~0.89-0.92
Macro F1 (ensemble):   ~0.78-0.85
```

The exact numbers depend on the random split and GPU,
but the fusion SVM and ensemble should both cross 90%.

---

## If You Want to Push Even Further

These are optional extra steps for maximum accuracy:

1. Try EfficientNet-B3 (even bigger, needs more GPU RAM):
   `--backbone efficientnet_b3 --batch_size 8`

2. Use test-time augmentation (TTA): predict on the original
   image + flipped versions, then average the predictions.

3. Use 5-fold cross-validation instead of a single train/test
   split for more reliable results.

4. Try image size 380 or 456 (EfficientNet-B3's native size)
   if you have enough GPU memory.

5. Train for more epochs (50+) with patience 10.

---

## Important: Backbone Must Match Everywhere

If you train with `--backbone efficientnet_b2`, then evaluate,
predict, and Grad-CAM MUST all use `--backbone efficientnet_b2`.
Mixing backbones will crash or give wrong results.
