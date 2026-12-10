import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import get_datasets

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def evaluate_model():
    print("1. Loading Test Data...")
    _, _, test_ds = get_datasets()

    print("\n2. Loading Model...")
    # Using the fine-tuned model (95% val acc)
    model_path = os.path.join(MODELS_DIR, 'resnet50_finetuned.keras')
    model = tf.keras.models.load_model(model_path)

    print("\n3. Generating Predictions on Test Set...")
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_pred_prob = model.predict(test_ds)
    
    # Standard threshold
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    print("\n--- Classification Report ---")
    report = classification_report(y_true, y_pred, target_names=["NORMAL (0)", "PNEUMONIA (1)"])
    print(report)
    
    with open(os.path.join(REPORTS_DIR, 'evaluation_report.txt'), 'w') as f:
        f.write(report)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["Normal", "Pneumonia"], 
                yticklabels=["Normal", "Pneumonia"])
    plt.title('Confusion Matrix (Test Set)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(REPORTS_DIR, 'confusion_matrix.png'), bbox_inches='tight')
    plt.close()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(REPORTS_DIR, 'roc_curve.png'), bbox_inches='tight')
    plt.close()

    print(f"✅ Evaluation reports saved to reports/")

if __name__ == "__main__":
    evaluate_model()