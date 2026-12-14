# Model Card — MediScan (Pneumonia Detection)

## 1. Model Details
- **Architecture:** ResNet50 (Transfer Learning, fine-tuned `conv5` block) + GlobalAveragePooling2D + Dropout(0.5) + Dense(1, sigmoid)
- **Input:** 224×224 RGB Chest X-ray images
- **Output:** Binary probability (0 = NORMAL, 1 = PNEUMONIA)
- **Training Data:** Kaggle Chest X-Ray Images (Pneumonia) — 5,863 images
- **Augmentation:** Random horizontal flip, 10% rotation, 10% zoom, 10% contrast

## 2. Intended Use
Educational/research prototype for detecting pneumonia in pediatric chest X-rays. **Not for clinical deployment.**

## 3. Performance
- **Validation Accuracy:** 95.27%
- **Test ROC-AUC:** 0.928
- **Baseline Validation Accuracy (frozen):** 82.74%
- **Comparison Model:** EfficientNet-B0 (2 epochs) — 75.70%

## 4. Limitations & Bias
- **Class Imbalance & Domain Shift:** The test set has a different NORMAL/PNEUMONIA ratio than train, leading to high recall (99%) for pneumonia but lower precision (70%) and a high false-positive rate on the test set.
- **Demographics:** Dataset consists primarily of pediatric patients aged 1–5 years. Generalization to adults is unverified.
- **Image Quality:** Blurry scans, lateral views, or foreign artifacts can trigger false positives.

## 5. Ethical Considerations
- Must be used strictly as a decision-support aid, never as a replacement for radiologist evaluation.
- Grad-CAM visualizations help audit whether the model focuses on lung fields vs. text markers/artifacts.