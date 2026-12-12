# 🩻 MediScan — Medical Image Classification System

**15-Day Internship Project (CodeAnova)**  
**Domain:** Machine Learning & Deep Learning  
**Objective:** Build a deep learning-based medical image classification system to detect Pneumonia from Chest X-rays using Transfer Learning, with Grad-CAM explainability.

---

## 📖 Project Overview
MediScan is an end-to-end Machine Learning pipeline designed to classify Chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**. 

The system utilizes a pre-trained **ResNet50** architecture (via TensorFlow/Keras), fine-tuned on the Kaggle Chest X-Ray dataset. To ensure the model's decisions are interpretable, **Grad-CAM** heatmaps are generated to highlight the regions of the X-ray that influenced the model's prediction.

---

## 🛠️ Tech Stack
*   **Framework:** Python 3.12, TensorFlow / Keras
*   **Models:** ResNet50, EfficientNet-B0 (Transfer Learning)
*   **Explainability:** Grad-CAM (Gradient-weighted Class Activation Mapping)
*   **Visualization:** Matplotlib, Seaborn, OpenCV
*   **Web App:** Streamlit
*   **Tracking:** MLflow
*   **Version Control:** Git / GitHub

---

## 📊 Model Performance
*   **Base Model:** ResNet50 (Frozen base + Custom Head)
*   **Fine-Tuned Model:** Unfroze `conv5` block with a low learning rate (1e-5).
*   **Validation Accuracy:** **95.27%**
*   **ROC-AUC Score:** **0.928**

*(Note: The test set showed a class distribution shift compared to the training set, resulting in a higher false-positive rate for Pneumonia. This is documented in the Evaluation Report as a domain shift limitation.)*

---

## 📂 Project Structure
```text
mediscan/
├── .gitignore
├── README.md
├── requirements.txt
├── data/                  # Kaggle dataset (ignored by git)
├── notebooks/             # Daily experiment notebooks (01 to 12)
├── src/                   # Modular Python scripts
│   ├── dataset.py         # Data loading, preprocessing, augmentation
│   ├── model.py           # ResNet50 architecture
│   ├── train.py           # Baseline training loop
│   ├── fine_tune.py       # Gradual unfreezing & fine-tuning
│   ├── evaluate.py        # Metrics, Confusion Matrix, ROC
│   ├── gradcam.py         # Heatmap generation
│   └── compare_models.py  # ResNet vs EfficientNet comparison
├── models/                # Saved .keras weights (ignored by git)
└── reports/               # Generated plots, metrics, and heatmaps
