# 🩻 MediScan — Medical Image Classification System

### Medical Image Classification Using Deep Learning & Explainable AI

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue?logo=mlflow)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Internship](https://img.shields.io/badge/Internship-CodeAnova-purple)

**MediScan** is a deep learning-based medical image classification system developed to classify chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

The project uses Transfer Learning with a pre-trained ResNet50 architecture, Grad-CAM visual explanations, comprehensive model evaluation, MLflow experiment tracking, and an interactive Streamlit web application.

> Developed as part of the 15-Day Machine Learning / Deep Learning Internship at CodeAnova.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Objectives](#-project-objectives)
- [Key Results](#-key-results)
- [Technology Stack](#-technology-stack)
- [Dataset](#-dataset)
- [Project Architecture](#-project-architecture)
- [Model Training](#-model-training-strategy)
- [Model Evaluation](#-model-evaluation)
- [Grad-CAM Explainability](#-grad-cam-explainability)
- [Streamlit Web Application](#-streamlit-web-application)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Reproduce](#-how-to-reproduce-the-results)
- [15-Day Development Timeline](#-15-day-development-timeline)
- [Limitations and Ethical Considerations](#-limitations-and-ethical-considerations)
- [Future Improvements](#-future-improvements)
- [References](#-references)

---

## 🔍 Project Overview

Pneumonia is a respiratory infection that can cause inflammation in the lungs. Chest X-ray imaging is commonly used by healthcare professionals as part of the diagnostic process.

MediScan explores how Deep Learning and Transfer Learning can assist with the automated classification of chest X-ray images.

The system:

1. Accepts a chest X-ray image from the user.
2. Preprocesses and resizes the image.
3. Passes it through a fine-tuned ResNet50 model.
4. Predicts NORMAL or PNEUMONIA.
5. Displays the prediction confidence.
6. Generates a Grad-CAM heatmap to visualize image regions influencing the model's prediction.

**Primary Objective:** Develop an image classification system that achieves greater than 85% validation accuracy while incorporating explainability and a user-friendly interface.

---

## 🎯 Project Objectives

- Understand and explore a medical chest X-ray dataset.
- Perform image preprocessing and normalization.
- Implement data augmentation to improve model generalization.
- Handle class imbalance using class weights.
- Apply Transfer Learning using ResNet50.
- Fine-tune the final convolutional layers.
- Compare ResNet50 with EfficientNet-B0.
- Evaluate performance using multiple classification metrics.
- Implement Grad-CAM for model explainability.
- Track experiments using MLflow.
- Develop an interactive Streamlit application.

---

## 🏆 Key Results

The fine-tuned ResNet50 model achieved **95.27% validation accuracy**, exceeding the project's target of 85%.

### Model Performance

| Model / Stage | Validation Accuracy | Configuration |
|---|---:|---|
| ResNet50 — Frozen Base | 82.74% | 10 epochs |
| ResNet50 — Fine-Tuned | **95.27%** | 5 epochs, learning rate 1e-5 |
| EfficientNet-B0 | 75.70% | 2 epochs, frozen base |

### Final Test Evaluation

| Metric | Result |
|---|---:|
| Test ROC-AUC | **0.928** |
| Pneumonia correctly identified | 387 / 390 |
| Normal cases correctly identified | 66 / 234 |
| Total test images | 624 |

**Important observation:** The model demonstrated high sensitivity towards pneumonia cases but also produced false-positive predictions on a considerable number of normal images.

The validation accuracy and test performance are different measurements and should not be interpreted interchangeably.

### Project Deliverables

- Fine-tuned ResNet50 model.
- EfficientNet-B0 comparison.
- Training and evaluation notebooks.
- Confusion matrix and ROC curve.
- Grad-CAM heatmap visualizations.
- MLflow experiment tracking.
- Error analysis report.
- Model card and evaluation documentation.
- Streamlit prediction interface.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | TensorFlow / Keras |
| Pre-trained Architectures | ResNet50, EfficientNet-B0 |
| Data Processing | NumPy, Pandas, Pillow, OpenCV |
| Data Augmentation | Keras Preprocessing Layers |
| Visualization | Matplotlib, Seaborn |
| Explainable AI | Grad-CAM, TensorFlow GradientTape |
| Web Application | Streamlit |
| Experiment Tracking | MLflow |
| Version Control | Git, GitHub |

---

## 📦 Dataset

**Dataset:** [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The project uses the Kaggle Chest X-Ray Images (Pneumonia) dataset.

| Property | Description |
|---|---|
| Total Images | 5,863 |
| Image Type | Chest X-ray |
| Number of Classes | 2 |
| Class 1 | NORMAL |
| Class 2 | PNEUMONIA |
| Input Dimensions | 224 × 224 × 3 |
| Image Normalization | 1./255 |

### Dataset Splitting

The original training dataset was divided into:

- 85% Training Data
- 15% Validation Data

The official test dataset was kept separate for final evaluation.

The original small validation directory was not used in place of the custom validation split.

### Image Preprocessing

The preprocessing pipeline includes:

- Image loading.
- Resizing to 224 × 224 pixels.
- RGB conversion.
- Pixel normalization.
- Dataset batching.
- Prefetching for efficient training.

### Data Augmentation

The following augmentation techniques were applied to training images only:

- Random horizontal flipping.
- Random rotation (10%).
- Random zoom (10%).
- Random contrast (10%).

### Class Imbalance Handling

Class weights were calculated and supplied to the training process.

| Class | Approximate Class Weight |
|---|---:|
| NORMAL | 1.94 |
| PNEUMONIA | 0.67 |

This approach gives greater training importance to the underrepresented NORMAL class.

---

## 🧠 Project Architecture

### ResNet50 Transfer Learning

The primary classification model uses ResNet50 with ImageNet-pretrained weights.

**Base configuration:**

- Architecture: ResNet50
- Weights: ImageNet
- Include Top: False
- Input Shape: 224 × 224 × 3

### Custom Classification Head

The following layers were added to the pre-trained network:

1. GlobalAveragePooling2D
2. Dropout (0.5)
3. Dense (1, activation='sigmoid')

The final sigmoid layer produces a probability for binary classification.

### Training Strategy

**Stage 1 — Frozen Base Model**

- ResNet50 convolutional base frozen.
- Custom classification head trained.
- Adam optimizer.
- Learning rate: 0.001.
- Binary cross-entropy loss.
- EarlyStopping.
- ReduceLROnPlateau.
- ModelCheckpoint.

Result: **82.74% validation accuracy after 10 epochs.**

**Stage 2 — Fine-Tuning**

Selected deeper convolutional layers were unfrozen, starting from the conv5 block.

Configuration:

- Fine-tuning: conv5 layers.
- Optimizer: Adam.
- Learning rate: 0.00001.
- Epochs: 5.
- Loss: Binary Cross-Entropy.

Result: **95.27% validation accuracy.**

### Architecture Comparison

EfficientNet-B0 was also implemented as a comparison model.

It achieved 75.70% validation accuracy after two epochs with a frozen base.

This is an initial comparison, not a fully optimized comparison, because the models were not trained under identical optimization budgets.

---

## 📊 Model Evaluation

The final model was evaluated using the official test dataset.

Evaluation metrics and visualizations include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.
- ROC Curve.
- ROC-AUC.
- Misclassified Image Analysis.

### Test Set Observations

The model identified 387 out of 390 pneumonia images correctly.

However, it also classified 168 out of 234 normal images as pneumonia.

This indicates that the model has a high pneumonia detection sensitivity but insufficient specificity on the test dataset.

### Error Analysis

The error analysis identified potential factors:

- Class imbalance.
- Distribution differences between training and test datasets.
- Sensitivity to image artifacts.
- Potential dataset-specific patterns.

The detailed findings are documented in:

- `reports/evaluation_report.txt`
- `reports/error_analysis.txt`
- `reports/misclassified_samples.png`
- `EVALUATION_REPORT.md`

---

## 🔥 Grad-CAM Explainability

MediScan incorporates Gradient-weighted Class Activation Mapping (Grad-CAM) to provide visual explanations of model predictions.

Instead of displaying only a classification result, the system generates a heatmap highlighting image regions that contribute to the model's prediction.

**Implementation:** `src/gradcam.py`

**Target Layer:** `conv5_block3_out`

**Method:** Custom TensorFlow GradientTape implementation.

### Generated Outputs

Ten Grad-CAM heatmap visualizations were generated and saved in:

`reports/gradcam/`

These heatmaps are overlaid on the original chest X-ray images to make the model's attention patterns easier to inspect.

Grad-CAM provides an approximate visualization of model sensitivity, not a clinically validated explanation or proof that the model is focusing on medically relevant regions.

---

## 🖥️ Streamlit Web Application

MediScan includes an interactive web application developed using Streamlit.

### Application Features

- Upload chest X-ray images.
- Support for JPG and PNG formats.
- Automatic image preprocessing.
- NORMAL / PNEUMONIA classification.
- Prediction confidence display.
- Probability visualization.
- Original X-ray and Grad-CAM heatmap comparison.

### Application Workflow

`Upload Image → Preprocessing → ResNet50 Prediction → Confidence Score → Grad-CAM Visualization`

### Run the Application

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Open the application in your browser:

`http://localhost:8501`

**Live Demo:** Add your deployed Streamlit Cloud or Hugging Face URL here.

---

## 📁 Project Structure

```text
mediscan/
│
├── README.md
├── MODEL_CARD.md
├── EVALUATION_REPORT.md
├── requirements.txt
├── .gitignore
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── chest_xray/
│       └── chest_xray/
│           ├── train/
│           ├── test/
│           └── val/
│
├── models/
│   ├── resnet50_best.keras
│   ├── resnet50_finetuned.keras
│   └── resnet50_finetuned.h5
│
├── notebooks/
│   ├── 01_explore.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_augmentation.ipynb
│   ├── 04_dataloader.ipynb
│   ├── 05_model.ipynb
│   ├── 06_train.ipynb
│   ├── 07_finetuning.ipynb
│   ├── 08_evaluation.ipynb
│   ├── 09_gradcam.ipynb
│   └── 10_comparison.ipynb
│
├── reports/
│   ├── class_distribution.png
│   ├── class_weights.txt
│   ├── preprocessed_samples.png
│   ├── augmentation_samples.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── evaluation_report.txt
│   ├── model_comparison.png
│   ├── misclassified_samples.png
│   ├── error_analysis.txt
│   ├── experiment_history.csv
│   └── gradcam/
│       ├── gradcam_1.jpg
│       ├── ...
│       └── gradcam_10.jpg
│
└── src/
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── fine_tune.py
    ├── evaluate.py
    ├── gradcam.py
    ├── compare_models.py
    ├── analyze_errors.py
    ├── track_experiments.py
    └── export_h5.py
```

**Note:** Dataset files, trained weights, and generated artifacts are excluded from Git where appropriate because of their size.

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip
- VS Code or Jupyter Notebook
- Sufficient RAM and storage for deep learning workloads

### 1. Clone the Repository

```bash
git clone https://github.com/Bhavi6115/MediScan.git
```

### 2. Navigate to the Project

```bash
cd MediScan
```

### 3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download the Dataset

Download and extract the [Kaggle Chest X-Ray Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

Place it in:

```text
data/chest_xray/chest_xray/
```

Ensure the following folders are available:

```text
train/
test/
val/
```

### 6. Add the Trained Model

Place the fine-tuned model in:

```text
models/resnet50_finetuned.h5
```

The fine-tuned ResNet50 (`.h5`) weights are hosted externally due to GitHub's 100 MB file-size limit: [Download here](https://drive.google.com/file/d/1EacaSjSELXFhNg7X47WAR_Cpwc6iQrUM/view?usp=drive_link).

---

## 🚀 How to Reproduce the Results

Run the following scripts from the repository root.

**1. Train the baseline model**

```bash
python src/train.py
```

**2. Fine-tune ResNet50**

```bash
python src/fine_tune.py
```

**3. Evaluate the trained model**

```bash
python src/evaluate.py
```

**4. Generate Grad-CAM visualizations**

```bash
python src/gradcam.py
```

**5. Perform error analysis**

```bash
python src/analyze_errors.py
```

**6. Track experiments using MLflow**

```bash
python src/track_experiments.py
```

**7. Export the model to H5 format**

```bash
python src/export_h5.py
```

**8. Launch the Streamlit application**

```bash
streamlit run app/streamlit_app.py
```

Run each stage after ensuring its required dataset, model files, and dependencies are available.

---

## 🗓️ 15-Day Development Timeline

| Day | Work Completed |
|---|---|
| Day 1 | Project setup and dataset exploration |
| Day 2 | Preprocessing, normalization and class weights |
| Day 3 | Data augmentation pipeline |
| Day 4 | TensorFlow data loading and batching |
| Day 5 | ResNet50 architecture implementation |
| Day 6 | Baseline training pipeline |
| Day 7 | Baseline model training and evaluation |
| Day 8 | ResNet50 fine-tuning |
| Day 9 | Test evaluation and ROC analysis |
| Day 10 | Grad-CAM explainability |
| Day 11 | EfficientNet-B0 comparison |
| Day 12 | Streamlit application development |
| Day 13 | MLflow experiment tracking |
| Day 14 | Error analysis and model card |
| Day 15 | H5 export, documentation and deployment preparation |

---

## ⚠️ Limitations and Ethical Considerations

MediScan is an educational machine learning project and is not intended for clinical use.

### 1. Not a Medical Device

The model is not approved or validated for medical diagnosis. It must not replace professional medical advice or radiologist assessment.

### 2. Dataset Bias

The dataset primarily contains pediatric chest X-ray images. Performance on adult populations and other clinical settings has not been established.

### 3. Distribution Shift

The test results indicate a substantial number of false-positive predictions on normal X-rays.

### 4. Image Artifacts

The model may respond to image borders, markers, text, and other artifacts instead of exclusively learning medically meaningful features.

### 5. Explainability Limitations

Grad-CAM heatmaps are visual approximations and cannot independently establish the clinical reasoning behind a prediction.

For additional information, refer to `MODEL_CARD.md` and `EVALUATION_REPORT.md`.

---

## 🚧 Future Improvements

Potential future enhancements include:

- Improve model specificity and reduce false-positive predictions.
- Evaluate alternative decision thresholds.
- Perform additional fine-tuning and hyperparameter optimization.
- Explore DenseNet121 and other medical-image architectures.
- Validate performance on external datasets.
- Improve Grad-CAM visualization and artifact robustness.
- Add a more detailed prediction history.
- Deploy the application for demonstration purposes.
- Investigate calibration and uncertainty estimation.

---

## 📚 References

1. [Kaggle — Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. [ResNet — Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
3. [Grad-CAM Research Paper](https://arxiv.org/abs/1610.02391)
4. [TensorFlow Documentation](https://www.tensorflow.org/)
5. [Keras Documentation](https://keras.io/)
6. [Streamlit Documentation](https://docs.streamlit.io/)
7. [MLflow Documentation](https://mlflow.org/docs/latest/)

---

## 👩‍💻 Project Information

**Project:** MediScan — Medical Image Classification System

**Internship:** 15-Day Machine Learning / Deep Learning Internship

**Organization:** Code-A-Nova

**Domain:** Machine Learning and Deep Learning

**Developer:** Bhavika Vasule

**GitHub:** [Bhavi6115](https://github.com/Bhavi6115)

**Repository:** [MediScan](https://github.com/Bhavi6115/MediScan)

## 🌐 Live Web Application
- **Deployed App:** https://bhavi6115-mediscan-appstreamlit-app-wcsivc.streamlit.app/

## 🎥 Presentation & Live Demo Video
- **YouTube (Unlisted):** https://www.youtube.com/watch?v=RNqyA2gfp4M&feature=youtu.be

---

### ⭐ Acknowledgements

Special thanks to **CodeAnova** for providing the opportunity to work on this 15-day Machine Learning internship project.

This project provided practical experience in medical image preprocessing, Transfer Learning, model fine-tuning, evaluation, Explainable AI, and deployment-oriented development.

---

<p align="center">

**MediScan — Exploring Explainable AI for Medical Image Classification.** 🩻

*Built with Python, TensorFlow and Streamlit.*

</p>