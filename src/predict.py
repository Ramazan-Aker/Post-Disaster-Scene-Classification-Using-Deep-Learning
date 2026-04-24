import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from model import load_model
from dataset import get_transforms

DAMAGE_COLORS = {
    "no_damage":          "#2ecc71",
    "flooded":            "#3498db",
    "fire":               "#e74c3c",
    "collapsed_building": "#8e44ad",
    "traffic_incident":   "#e67e22",
}


def preprocess_image(image):
    _, val_transform = get_transforms()

    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(np.array(image)).convert("RGB")

    tensor = val_transform(image).unsqueeze(0)
    return tensor, image


def predict(image, model=None, model_path=None, device=None):
    if device is None:
        device = config.DEVICE

    if model is None:
        if model_path is None:
            model_path = config.MODEL_SAVE_PATH
        model = load_model(model_path, device=device)

    tensor, pil_image = preprocess_image(image)
    tensor = tensor.to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = config.CLASS_NAMES[predicted_idx]
    confidence = float(probabilities[predicted_idx]) * 100

    result = {
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            name: float(prob) * 100
            for name, prob in zip(config.CLASS_NAMES, probabilities)
        }
    }

    return result


def predict_and_visualize(image, model=None, model_path=None, device=None, save_path=None):
    result = predict(image, model=model, model_path=model_path, device=device)

    _, pil_image = preprocess_image(image)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(pil_image)
    pred_color = DAMAGE_COLORS.get(result["class"], "#3498db")
    axes[0].set_title(
        f"Prediction: {result['class'].replace('_', ' ').title()}\n"
        f"Confidence: {result['confidence']:.1f}%",
        fontsize=13, fontweight="bold", color=pred_color
    )
    axes[0].axis("off")

    classes = list(result["probabilities"].keys())
    probs = list(result["probabilities"].values())
    colors = [DAMAGE_COLORS.get(c, "#3498db") for c in classes]
    bar_labels = [c.replace("_", "\n") for c in classes]

    bars = axes[1].bar(bar_labels, probs, color=colors, edgecolor="white", linewidth=1.2)
    axes[1].set_title("Class Probabilities (%)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Probability (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", alpha=0.3)

    for bar, prob in zip(bars, probs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                     f"{prob:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved: {save_path}")

    plt.show()
    plt.close()

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict building damage class")
    parser.add_argument("image_path", type=str, help="Path to the input image")
    parser.add_argument("--model_path", type=str, default=config.MODEL_SAVE_PATH)
    parser.add_argument("--save", type=str, default=None, help="Path to save visualization")
    args = parser.parse_args()

    result = predict_and_visualize(
        args.image_path,
        model_path=args.model_path,
        save_path=args.save
    )

    print(f"\nPredicted class : {result['class']}")
    print(f"Confidence      : {result['confidence']:.1f}%")
    print("\nAll probabilities:")
    for cls, prob in result["probabilities"].items():
        print(f"  {cls:<20}: {prob:.2f}%")
