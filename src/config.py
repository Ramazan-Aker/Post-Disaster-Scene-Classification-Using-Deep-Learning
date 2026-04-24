import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

NUM_CLASSES = 5
CLASS_NAMES = ["collapsed_building", "fire", "flooded", "no_damage", "traffic_incident"]

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2

NUM_EPOCHS = 25
LEARNING_RATE = 0.0001
EARLY_STOP_PATIENCE = 5
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "best_model.pth")
