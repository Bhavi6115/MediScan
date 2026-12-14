import mlflow
import os
import csv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

def log_final_experiments():
    mlflow.set_experiment("MediScan_Pneumonia_Classification")

    runs_summary = []

    # Run 1: ResNet50 Baseline (Frozen)
    with mlflow.start_run(run_name="ResNet50_Baseline_Frozen"):
        params = {
            "architecture": "ResNet50",
            "img_size": "224x224",
            "batch_size": 32,
            "epochs": 10,
            "learning_rate": 0.001,
            "frozen_base": True,
            "augmentation": "flip_rotation_zoom_contrast",
        }
        metrics = {
            "val_accuracy": 0.8274,
            "val_loss": 0.5066,
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        runs_summary.append({
            "run_name": "ResNet50_Baseline_Frozen",
            "architecture": "ResNet50",
            "epochs": 10,
            "learning_rate": 0.001,
            "val_accuracy": 0.8274,
            "val_loss": 0.5066,
            "notes": "Frozen base, custom head only"
        })

    # Run 2: ResNet50 Fine-Tuned (Best Model)
    with mlflow.start_run(run_name="ResNet50_FineTuned"):
        params = {
            "architecture": "ResNet50",
            "unfrozen_layers": "conv5_block1_1_conv onwards",
            "epochs": 5,
            "learning_rate": 1e-5,
            "class_weights": "applied",
        }
        metrics = {
            "val_accuracy": 0.9527,
            "val_loss": 0.1328,
            "test_roc_auc": 0.928,
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # Log report artifacts if they exist
        for fname in [
            "confusion_matrix.png",
            "roc_curve.png",
            "model_comparison.png",
            "evaluation_report.txt",
        ]:
            fpath = os.path.join(REPORTS_DIR, fname)
            if os.path.exists(fpath):
                mlflow.log_artifact(fpath)

        runs_summary.append({
            "run_name": "ResNet50_FineTuned",
            "architecture": "ResNet50",
            "epochs": 5,
            "learning_rate": 1e-5,
            "val_accuracy": 0.9527,
            "val_loss": 0.1328,
            "notes": "Gradual unfreezing + fine-tuning (Best Model)"
        })

    # Run 3: EfficientNet-B0 Comparison
    with mlflow.start_run(run_name="EfficientNetB0_2Epochs"):
        params = {
            "architecture": "EfficientNet-B0",
            "epochs": 2,
            "learning_rate": 0.001,
        }
        metrics = {
            "val_accuracy": 0.7570,
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        runs_summary.append({
            "run_name": "EfficientNetB0_2Epochs",
            "architecture": "EfficientNet-B0",
            "epochs": 2,
            "learning_rate": 0.001,
            "val_accuracy": 0.7570,
            "val_loss": "",
            "notes": "Comparison baseline"
        })

    # Save CSV summary into reports/
    csv_path = os.path.join(REPORTS_DIR, "experiment_history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs_summary[0].keys()))
        writer.writeheader()
        writer.writerows(runs_summary)

    print("✅ MLflow runs logged successfully!")
    print(f"✅ Saved experiment summary CSV to: {csv_path}")

if __name__ == "__main__":
    log_final_experiments()