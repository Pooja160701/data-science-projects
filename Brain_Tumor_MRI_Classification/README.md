# Brain Tumor MRI Classification and Analysis

## Project title

**Brain Tumor MRI Classification, Explainability, and Super-Resolution**

## Problem statement

Brain MRI images contain visual patterns that can be used to distinguish among four dataset labels: **glioma, meningioma, no tumor, and pituitary**. This project explores image-classification models implemented with TensorFlow/Keras and PyTorch, examines model predictions using explainable-AI (XAI) methods, and evaluates image super-resolution using ESRGAN against conventional interpolation methods.

The project is an educational and experimental image-analysis project. It is **not a medical diagnostic system**.

## Project scope

1. Train and evaluate custom CNN classifiers.

2. Compare alternative model implementations: PyTorch CNN, EfficientNetB3, and VGG16 with a simulated federated-learning workflow.

3. Explain CNN predictions using multiple XAI techniques.

4. Benchmark 4× MRI image super-resolution using ESRGAN, bicubic, and Lanczos.

## Dataset and labels

The classification notebooks use a Brain Tumor MRI dataset organized into four classes:

- Glioma
- Meningioma
- No tumor
- Pituitary

The Unified CNN and XAI notebooks report 5,600 training images and 1,600 test images. XAI further reports 840 validation images, zero exact byte-identical train/test overlaps, and zero unreadable train/test images in its audit. Other notebooks use different splits or report different test-set sizes; therefore, their scores should not be treated as a perfectly controlled model benchmark.

The ESRGAN notebook discovers 7,200 images and evaluates a balanced sample of 80 images (20 per class).

## Architecture

### Overall workflow

```text
Brain Tumor MRI Dataset
        |
        +--> Image loading, resizing, normalization, augmentation
        |          |
        |          +--> Custom CNN (TensorFlow/Keras)
        |          |       +--> CNN baseline
        |          |       +--> Unified CNN [recommended classifier]
        |          |
        |          +--> Custom CNN (PyTorch)
        |          |
        |          +--> EfficientNetB3 feature-extractor architecture
        |          |
        |          +--> VGG16 + simulated multi-client federated workflow
        |
        +--> Classification evaluation
        |       +--> Accuracy / loss
        |       +--> Precision / recall / F1-score
        |       +--> Confusion matrices
        |
        +--> Explainability branch
        |       +--> Saliency, SmoothGrad, Integrated Gradients
        |       +--> Input × Gradient, Grad-CAM, Grad-CAM++
        |       +--> LayerCAM, Occlusion, LIME, SHAP
        |
        +--> Super-resolution branch
                +--> 4× bicubic downsampling
                +--> Bicubic / Lanczos / pretrained ESRGAN upscaling
                +--> PSNR / SSIM / MAE comparison
```

### Notebook architectures

| Notebook | Main architecture / workflow |
|---|---|
| `Unified_CNN.ipynb` | 150×150 RGB input → four Conv2D layers (32, 64, 128, 128 filters; 4×4 kernels) with max-pooling after the first three → Flatten → Dense(512, ReLU) → Dropout(0.5) → four-class softmax. Adam; categorical cross-entropy; augmentation; EarlyStopping and ReduceLROnPlateau. |
| `CNN.ipynb` | 150×150 RGB input → Conv2D layers (32, 64, 128, 128) with max-pooling → Flatten → Dense(512, ReLU) → Dropout(0.5) → four-class softmax. Adam; categorical cross-entropy; augmentation. |
| `PyTorch.ipynb` | 224×224 RGB input → four convolution blocks (32, 64, 128, 128) with BatchNorm, ReLU, and max-pooling → Flatten → Dense(512, ReLU) → Dropout(0.5) → output layer. PyTorch, Adam, and CrossEntropyLoss. |
| `EfficientNetB3.ipynb` | 224×224 RGB input → EfficientNetB3 (`include_top=False`, `weights=None`) → global max pooling → BatchNorm → Dense(256, ReLU, L1/L2 regularization) → Dropout(0.45) → four-class softmax. |
| `VGG16.ipynb` | 128×128 RGB input → VGG16 (`include_top=False`) with only the final four base layers unfrozen → Flatten → Dropout → Dense(128, ReLU) → Dropout → four-class softmax. Includes a simulated 10-client, 3-round federated workflow. |
| `XAI.ipynb` | 160×160 RGB input → three CNN blocks (24, 48, 96 filters; two 3×3 convolutions per block, BatchNorm, ReLU, max-pooling, dropout) → Conv2D(128) → GlobalAveragePooling → Dense(128) → Dropout(0.35) → four-class softmax. Adds ten XAI approaches. |
| `ESRGAN.ipynb` | MRI image → synthetic 4× low-resolution input → upscaling with bicubic, Lanczos, and pretrained ESRGAN → comparison against original image using PSNR, SSIM, MSE, and MAE. This is an image-quality benchmark, not a classifier. |

## Metric summary

### Classification results

| Notebook | Test result reported | Additional reported metrics / notes |
|---|---:|---|
| **Unified CNN** | **93.625% accuracy**; loss **1.07135** | Per-class F1: glioma 0.878, meningioma 0.931, no tumor 0.938, pituitary 0.993. Test set: 1,600 (400/class). |
| CNN baseline | 91.00% accuracy; loss 0.900929 | Per-class F1: glioma 0.8719, meningioma 0.9035, no tumor 0.9050, pituitary 0.9549. |
| Custom CNN PyTorch | 92.00% best-model test accuracy | Training accuracy 96.00%; validation accuracy 85.75% at epoch 11. Test set: 800. The notebook's recorded test result is a single accuracy value. |
| EfficientNetB3 | 81.88% `model.evaluate` test accuracy; loss 0.7022 | Classification report over 800 predictions reports 84% accuracy and macro/weighted F1 of 0.83. These two recorded accuracy values differ and are both retained here rather than reconciled. `weights=None` means random initialization, not ImageNet pretrained weights. |
| Federated VGG16 | 79% after federated loop; 80% after a subsequent training pass | First report per-class F1: 0.66, 0.69, 0.90, 0.90. Second report: 0.73, 0.64, 0.87, 0.92. Test set: 1,600. The federated process is described as a simplified simulation. |
| XAI CNN | 80.50% accuracy | Macro precision 81.96%; macro recall 80.50%; macro F1 79.65%; macro one-vs-rest ROC-AUC 0.9404. Per-class F1: glioma 0.7683, meningioma 0.6722, no tumor 0.8480, pituitary 0.8973. Test set: 1,600. |

### Unified CNN class-wise metrics

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Glioma | 0.988 | 0.790 | 0.878 |
| Meningioma | 0.907 | 0.955 | 0.931 |
| No tumor | 0.883 | 1.000 | 0.938 |
| Pituitary | 0.985 | 1.000 | 0.993 |

### ESRGAN super-resolution results

Mean metrics over the 80-image evaluation sample:

| Method | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ |
|---|---:|---:|---:|
| Bicubic | 29.9947 | 0.8715 | 5.6088 |
| Lanczos | 30.5240 | 0.8791 | 5.3979 |
| **ESRGAN** | **31.8036** | **0.8960** | **4.7801** |

ESRGAN has the best mean PSNR and SSIM and the lowest mean MAE among the three methods in this sample. The notebook notes that the pretrained ESRGAN model is intended for natural images rather than specifically for MRI.

## Which notebook should be selected?

### Recommended primary classifier: `Unified_CNN.ipynb`

Select **Unified CNN** as the main classification notebook because it records the highest test accuracy among the two CNN notebooks (**93.625% vs. 91.00%**) and higher F1-scores for all four classes in their reported classification summaries.

Keep `CNN.ipynb` as a **baseline / comparison notebook** if you want to demonstrate model iteration. It has a lower reported test accuracy but a lower test loss (0.900929 vs. 1.07135). Accuracy and loss are different measures, and the two notebooks' training configurations are not identical, so this is not a strictly controlled head-to-head experiment.

## Advantages

- Covers multiple deep-learning implementations and model architectures.

- Reports class-wise metrics and confusion matrices for the main classification experiments.

- Includes a high-performing custom CNN result in the Unified CNN notebook.

- Adds explainability analysis using ten XAI approaches.

- Includes a separate super-resolution benchmark with classical interpolation baselines.

- The XAI notebook reports dataset-integrity checks for exact train/test duplicates and unreadable images.

## Limitations and cautions

- Results come from different notebook configurations and, in some cases, different test-set sizes. Do not present the table as a controlled leaderboard.

- XAI heatmaps are model explanations, not tumor segmentation masks or proof of clinical reasoning.

- ESRGAN may generate or alter image texture. Similarity metrics do not prove anatomical fidelity or clinical usefulness.

- No notebook establishes external clinical validation. These models must not be used to diagnose patients.

---