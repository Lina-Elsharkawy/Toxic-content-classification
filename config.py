"""Central configuration for the Cellula toxic-content application.

All paths are relative to this project folder. No machine-specific absolute paths
are required for inference or for the Streamlit application.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

APP_TITLE = "Multimodal Toxic Content Classifier"
APP_ICON = "🛡️"

LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

LABEL_DISPLAY_NAMES = {
    "toxic": "Toxic",
    "severe_toxic": "Severe toxic",
    "obscene": "Obscene",
    "threat": "Threat",
    "insult": "Insult",
    "identity_hate": "Identity hate",
}

BASE_MODEL_NAME = "distilbert-base-uncased"
CAPTION_MODEL_NAME = "Salesforce/blip2-opt-2.7b"
MAX_LENGTH = 256

MODEL_DIR = PROJECT_ROOT / "models" / "final_distilbert_lora"
ADAPTER_DIR = MODEL_DIR / "final_adapter"
THRESHOLDS_PATH = MODEL_DIR / "thresholds.json"
RUN_METADATA_PATH = MODEL_DIR / "run_metadata.json"
VALIDATION_METRICS_PATH = MODEL_DIR / "validation_metrics.json"
OFFICIAL_TEST_METRICS_PATH = MODEL_DIR / "official_test_metrics.json"

DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "toxicity_records.csv"

SUPPORTED_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
MAX_IMAGE_SIZE_MB = 15
