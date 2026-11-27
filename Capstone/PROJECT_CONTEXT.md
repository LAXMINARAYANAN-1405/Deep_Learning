# PROJECT CONTEXT: Reliability, Generalization & Explainability in Oral Cancer Classification

## 1. Project Identification
- **Title:** Comparative Reliability, Generalization, and Explainability Analysis of EfficientNetB0 and ResNet50 for Oral Cancer Histopathology Classification
- **Domain:** Medical Image Classification / Computational Digital Pathology
- **Task:** Binary classification of oral histopathology tiles into **Normal** vs. **Oral Squamous Cell Carcinoma (OSCC)**
- **Candidate Models:** EfficientNetB0 (compound scaled) vs. ResNet50 (residual learning)
- **Target Hardware & Environment:** Windows 11, Python 3.10, NVIDIA GeForce RTX 2050 (4 GB VRAM)

---

## 2. Central Research Hypothesis
High classification accuracy on clean, uniformly scanned benchmark datasets does not guarantee diagnostic reliability when histopathological images undergo typical clinical distribution shifts (reagent staining drifts, illumination variations, scanner focal blur, and telepathology compression). This project evaluates how model performance, calibration, and visual attention (Grad-CAM) degrade under controlled stress conditions.

---

## 3. Core Research Objectives
1. **Leakage-Safe Dataset Partitioning:**
   - Audit oral histopathology images for patient/specimen identifiers, slide IDs, and pre-existing augmentations.
   - Enforce split isolation to prevent identical or adjacent tile leakage between partitions.
   - Maintain the final test set in pristine condition until post-training evaluation.

2. **Comparative Transfer Learning:**
   - Train EfficientNetB0 and ResNet50 using transfer learning on ImageNet pre-trained backbones.
   - Execute a two-stage training scheme: frozen backbone feature extraction followed by selective fine-tuning of top convolutional blocks.
   - Optimize hyperparameters under RTX 2050 4GB memory constraints.

3. **Baseline Discriminative Performance:**
   - Evaluate unaltered test data using clinical and classification metrics:
     - Accuracy, Sensitivity / OSCC Recall (primary safety metric), Specificity (Normal Recall)
     - Precision / Positive Predictive Value, F1-Score (macro & weighted)
     - Area Under ROC Curve (ROC-AUC) & Precision-Recall AUC (PR-AUC)
     - Confusion Matrix, Inference Latency (ms/tile on CPU & GPU)

4. **Five-Category Robustness & Generalization Stress Testing:**
   Subject identical held-out test tiles to controlled perturbations across 3 severity tiers (Mild, Moderate, Strong):
   - **Brightness Shifts:** Simulating microscope lamp illumination drift ($\pm\beta$).
   - **Contrast Variations:** Simulating tissue slice thickness and condenser aperture changes ($\alpha$).
   - **Staining Drift:** Simulating inter-laboratory Hematoxylin & Eosin (H&E) staining variability and reagent batch inconsistencies.
   - **Focal Blur:** Simulating scanner out-of-focus optics and uneven glass cover slips ($K_\sigma$ Gaussian blur).
   - **Compression Artifacts:** Simulating bandwidth-constrained digital telepathology transmission (JPEG lossy DCT quantization).

5. **Diagnostic Safety & Error Transition Analysis:**
   - Track classification transition trajectories ($\text{OSCC} \to \text{Normal}$ false negatives, $\text{Normal} \to \text{OSCC}$ false alarms).
   - Quantify relative performance drop per architecture across perturbation categories.
   - Assess confidence calibration (Expected Calibration Error) under image corruption.

6. **Grad-CAM Visual Explainability & Attribution Stability:**
   - Generate Class Activation Maps for target convolutional layers (`top_conv` in EfficientNetB0, `conv5_block3_out` in ResNet50).
   - Assess whether attributions align with genuine histopathological features (dysplastic epithelial pearls, nuclear hyperchromatism, stroma) or background artifacts.
   - Test spatial attribution stability under image perturbations.

7. **Interactive Research Prototype:**
   - Develop a modular Flask-based web application enabling single-tile inference, side-by-side model comparison, real-time corruption sliders, and live Grad-CAM heatmaps.

---

## 4. Dataset Cleaning & Ingestion Protocol
1. **Candidate Dataset Scope:** Use **only the original Kaggle training folder** (`dataset/train/`) as the candidate pool for our new experiment. The original Kaggle validation (`val/`) and test (`test/`) folders will not be used in the new experimental pipeline.
2. **File Immutability:** Preserve all original dataset files as read-only references. Never delete, rename, or modify original files on disk.
3. **Cleaned Dataset Separation:** Create a separate cleaned dataset only after duplicate and label-conflict groups have been explicitly verified.
4. **Group-Level Conflict Removal:** When removing confirmed conflicting duplicate groups, remove them as **complete groups** (all conflicting instances), rather than keeping arbitrary individual files from the group.
5. **Cross-Split Duplicate Handling:** Do **not** automatically remove all seven cross-split duplicate instances identified in the audit, because the legacy validation and test folders are excluded from the new experiment. Only duplicates existing within the candidate training set require deduplication.
6. **Collision Investigation:** Specifically investigate the `aug_39_2866.jpg` cross-class filename collision before deciding whether to exclude or reassign it.

---

## 5. Preprocessing & Input Pipeline Specifications
1. **Image Dimensions:** Resize all images to **$224 \times 224$ RGB** dynamically during loading.
2. **Model-Specific Input Preprocessing:**
   - **EfficientNetB0:** Receives RGB pixel values in the standard $[0, 255]$ range, adhering to standard Keras preprocessing behavior (internal normalization layer).
   - **ResNet50:** Utilizes its native `tf.keras.applications.resnet50.preprocess_input` function (zero-centered ImageNet mean subtraction in BGR mode).
3. **Batch Size Strategy:** Use **batch size 16** initially. Fall back to **8** or **4** if GPU memory headroom on the RTX 2050 (4 GB VRAM) is insufficient.
4. **Prefetching Optimization:** Implement TensorFlow `AUTOTUNE` prefetching (`tf.data.Dataset.prefetch(buffer_size=tf.data.AUTOTUNE)`) for high-throughput, memory-efficient data streaming.

---

## 6. Project Guardrails & Current Execution Status
- **Phase Gate:** Do not create splits, modify images, train models, install packages, or implement the data loader yet.
- **Fair Model Comparison:** Both architectures receive identical source tiles, matching augmentation policies, and standardized evaluation scripts.
- **Measured Evidence Only:** No fabricated or assumed performance metrics; all reported findings stem directly from reproducible experimental runs.
- **Clinical Demarcation:** The system is explicitly designed as an academic research prototype for reliability investigation, not as an autonomous clinical diagnostic tool.
