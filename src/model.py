import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def create_model(num_classes=config.NUM_CLASSES):
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    num_features = model.fc.in_features  # 512
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_features, num_classes)
    )

    return model


def load_model(model_path, num_classes=config.NUM_CLASSES, device=None):
    if device is None:
        device = config.DEVICE

    model = create_model(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters    : {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return total, trainable
