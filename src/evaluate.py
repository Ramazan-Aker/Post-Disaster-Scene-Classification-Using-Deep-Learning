import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from dataset import get_dataloaders
from model import load_model


def get_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_images.extend(images.cpu())

    return np.array(all_preds), np.array(all_labels), all_images


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("True Label", fontsize=12)
    axes[0].set_xlabel("Predicted Label", fontsize=12)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("True Label", fontsize=12)
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved: {save_path}")


def plot_training_curves(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-o", markersize=4, label="Val Loss")
    axes[0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], "r-o", markersize=4, label="Val Acc")
    axes[1].set_title("Accuracy (%)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Training Curves", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved: {save_path}")


def plot_sample_predictions(images, y_true, y_pred, class_names, save_path, n=16):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    n = min(n, len(images))
    indices = np.random.choice(len(images), n, replace=False)

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = axes.flatten() if n > 1 else [axes]

    for i, idx in enumerate(indices):
        img = images[idx].numpy().transpose(1, 2, 0)
        img = std * img + mean
        img = np.clip(img, 0, 1)

        axes[i].imshow(img)
        true_name = class_names[y_true[idx]]
        pred_name = class_names[y_pred[idx]]
        correct = y_true[idx] == y_pred[idx]
        color = "green" if correct else "red"
        axes[i].set_title(f"T: {true_name}\nP: {pred_name}", fontsize=8,
                          color=color, fontweight="bold")
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions  (Green=Correct, Red=Wrong)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sample predictions saved: {save_path}")


def evaluate(model_path=None):
    if model_path is None:
        model_path = config.MODEL_SAVE_PATH

    device = config.DEVICE
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    _, val_loader, classes = get_dataloaders()

    model = load_model(model_path, num_classes=config.NUM_CLASSES, device=device)

    print("Running evaluation on validation set...")
    y_pred, y_true, images = get_predictions(model, val_loader, device)

    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall Accuracy: {acc * 100:.2f}%\n")

    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    print(report)

    report_path = os.path.join(config.RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Overall Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
    print(f"Classification report saved: {report_path}")

    plot_confusion_matrix(
        y_true, y_pred, classes,
        save_path=os.path.join(config.RESULTS_DIR, "confusion_matrix.png")
    )

    history_path = os.path.join(config.RESULTS_DIR, "history.pt")
    if os.path.exists(history_path):
        history = torch.load(history_path, map_location="cpu", weights_only=False)
        if isinstance(history, dict):
            plot_training_curves(
                history,
                save_path=os.path.join(config.RESULTS_DIR, "training_curves.png")
            )

    plot_sample_predictions(
        images, y_true, y_pred, classes,
        save_path=os.path.join(config.RESULTS_DIR, "sample_predictions.png")
    )

    print("\nEvaluation complete. All results saved to:", config.RESULTS_DIR)
    return acc, report


if __name__ == "__main__":
    evaluate()
