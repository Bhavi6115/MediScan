# MediScan — Model Evaluation Report

## 1. Metrics Summary
- **Baseline ResNet50 (Frozen):** 82.74% Val Accuracy
- **Fine-Tuned ResNet50:** 95.27% Val Accuracy
- **Test ROC-AUC:** 0.928
- **EfficientNet-B0 (2 epochs):** 75.70% Val Accuracy

## 2. Visualizations
- Class Distribution: `reports/class_distribution.png`
- Preprocessed Samples: `reports/preprocessed_samples.png`
- Augmentation Samples: `reports/augmentation_samples.png`
- Model Comparison: `reports/model_comparison.png`
- Confusion Matrix: `reports/confusion_matrix.png`
- ROC Curve: `reports/roc_curve.png`
- Misclassified Samples: `reports/misclassified_samples.png`

## 3. Error Analysis & Limitations
- Test set showed domain/class shift: model achieved high recall for Pneumonia (99%) with elevated false positives on Normal cases.
- Main failure mode: Normal X-rays with strong artifacts/dark lung contrast flagged as Pneumonia.
- Pediatric-focused dataset; adult generalization not validated.

## 4. Explainability (Grad-CAM)
- 10 sample overlays saved in `reports/gradcam/gradcam_1.jpg` … `gradcam_10.jpg`.
- Heatmaps concentrate on lung fields; however, some peripheral artifacts near image borders also activate.