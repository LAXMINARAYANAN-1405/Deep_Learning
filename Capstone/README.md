# Reliability, Generalization, and Explainability Analysis in Oral Cancer Histopathology Classification

Academic Capstone Research Project comparing **EfficientNetB0** and **ResNet50** architectures on oral histopathology image classification, with systematic stress testing across controlled clinical distribution shifts and Grad-CAM explainability.

---

## Project Overview

In clinical digital pathology, automated deep learning models frequently face variations in tissue preparation, laboratory staining reagents, microscope illumination, and optical focus. While modern CNNs can report $>95\%$ benchmark accuracy on clean test partitions, their clinical utility hinges on **diagnostic reliability** and **attribution stability** under real-world domain shifts.

This project investigates:
1. **Comparative Accuracy & Sensitivity:** Evaluating EfficientNetB0 vs. ResNet50 for binary classification of oral tissue patches into **Normal** vs. **Oral Squamous Cell Carcinoma (OSCC)**.
2. **Leakage-Safe Data Engineering:** Enforcing patient/specimen isolation across train, validation, and test splits to ensure unbiased performance estimation.
3. **Five-Category Robustness Stress Testing:** Measuring performance degradation across 3 severity levels under:
   - **Brightness variations** (illumination drift)
   - **Contrast variations** (tissue thickness / condenser variation)
   - **Staining variations** (Hematoxylin & Eosin color shifts)
   - **Focal blur** (optical defocus)
   - **Compression artifacts** (JPEG telepathology transmission)
4. **Grad-CAM Interpretability:** Visualizing saliency maps on true positives, false negatives, and corrupted samples to verify biological relevance and attribution stability.
5. **Interactive Research Prototype:** A lightweight web demonstration featuring side-by-side inference, real-time perturbation sliders, and live Grad-CAM heatmaps.

---

## Directory Structure

```
Capstone/
├── dataset/                    # Dataset directory
│   ├── original/               # Raw downloaded histopathology images
│   ├── processed/              # Verified preprocessed image tiles
│   ├── train/                  # Leakage-safe training partition
│   ├── validation/             # Validation partition for checkpointing
│   └── test/                   # Untouched held-out test partition
├── models/                     # Saved model checkpoints and final weights
│   ├── efficientnetb0_best.keras
│   └── resnet50_best.keras
├── results/                    # Quantitative evaluation outputs
│   ├── baseline_metrics.csv    # Benchmark performance metrics
│   ├── degradation_curves.csv  # Robustness performance drop tables
│   ├── error_transitions.csv   # False positive/negative trajectory data
│   └── figures/                # ROC curves, confusion matrices, Grad-CAM plots
├── src/                        # Modular source code
│   ├── data/                   # Audit, preprocessing, and leakage-safe splitting
│   ├── models/                 # Architecture builders and transfer learning routines
│   ├── evaluation/             # Baseline metrics and error analysis
│   ├── robustness/             # Five-category perturbation engines
│   └── explainability/         # Grad-CAM heatmap generation utilities
├── webapp/                     # Interactive Flask research prototype
│   ├── app.py                  # Server endpoints
│   ├── templates/              # HTML views (dashboard, inference, sandbox)
│   ├── static/                 # CSS stylesheets, JS logic, and Chart.js configs
│   └── uploads/                # Temporary user-uploaded tiles
├── PROJECT_CONTEXT.md          # Comprehensive research specifications
├── requirements.txt            # Project Python dependencies
├── .gitignore                  # Git tracking rules and data exclusions
└── README.md                   # Project documentation
```

---

## Research Workflow Phases

| Phase | Description | Key Deliverable |
|---|---|---|
| **Phase 1: Dataset Audit** | Inspect patient metadata, verify class distribution, prevent tile-leakage | Leakage-safe train/val/test splits |
| **Phase 2: Preprocessing** | Standardize dimensions ($224 \times 224$), architecture-specific normalizations | Reproducible data pipeline |
| **Phase 3: Model Training** | Two-stage transfer learning with early stopping & mixed precision | Best model checkpoints (`.keras`) |
| **Phase 4: Baseline Evaluation** | Evaluate accuracy, recall, precision, F1, ROC-AUC, and latency | Baseline comparison tables & ROC curves |
| **Phase 5: Robustness Testing** | 5 perturbation categories $\times$ 3 severity levels | Relative Degradation Index (RDI) curves |
| **Phase 6: Error Analysis** | Trace prediction flips, false negatives, and calibration confidence | Error taxonomy & safety report |
| **Phase 7: Grad-CAM** | Saliency maps for correct, misclassified, and degraded inputs | Visual explainability gallery |
| **Phase 8: Web Demonstration** | Interactive Flask prototype for live testing and robustness simulation | Local web application |

---

## Environment & Hardware Requirements

- **Operating System:** Windows 10/11 (64-bit)
- **Python Version:** Python 3.10
- **Compute Target:** NVIDIA GeForce RTX 2050 (4 GB VRAM)
- **Memory Optimizations:**
  - `mixed_float16` precision policy enabled
  - Batch size $B = 16$ (or $8$ with gradient accumulation)
  - `tf.data` prefetching and caching

---

## Setup Instructions

1. **Clone or navigate to the repository:**
   ```powershell
   cd c:\Users\laxmi\Documents\DeepLearning\Capstone
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Academic Disclaimer
This project is an academic research prototype designed to assess the robustness, reliability, and explainability of deep learning models under controlled domain shifts. It is not approved or intended for autonomous clinical diagnosis.
