"""Central configuration for the toxic-content classification project."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

TRAIN_DATA_PATH = DATA_DIR / "train.csv"
DATABASE_PATH = DATA_DIR / "predictions_database.csv"
THRESHOLDS_PATH = MODEL_DIR / "thresholds.json"

LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

TEXT_MODEL_NAME = "distilbert-base-uncased"
CAPTION_MODEL_NAME = "Salesforce/blip-image-captioning-base"

MAX_LENGTH = 256
RANDOM_SEED = 42


def create_project_directories() -> None:
    """Create runtime directories when they do not already exist."""
    for directory in (DATA_DIR, MODEL_DIR, ASSETS_DIR):
        directory.mkdir(parents=True, exist_ok=True)