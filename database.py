"""CSV database operations for submitted text and generated image captions."""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pandas as pd

from config import DATABASE_PATH, LABEL_COLUMNS

if TYPE_CHECKING:
    from classifier import ClassificationResult

_DATABASE_LOCK = threading.Lock()

DATABASE_COLUMNS = [
    "record_id",
    "timestamp_utc",
    "input_type",
    "source_name",
    "content",
    "overall_result",
    "detected_labels",
    "token_count",
    "was_truncated",
    *[f"{label}_probability" for label in LABEL_COLUMNS],
    *[f"{label}_threshold" for label in LABEL_COLUMNS],
    *[f"{label}_detected" for label in LABEL_COLUMNS],
]


def initialize_database(database_path: Path | str = DATABASE_PATH) -> Path:
    """Create the CSV file with its header if it does not already exist."""

    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _DATABASE_LOCK:
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=DATABASE_COLUMNS)
                writer.writeheader()

    return path


def save_classification(
    input_type: str,
    content: str,
    result: "ClassificationResult",
    source_name: str = "",
    database_path: Path | str = DATABASE_PATH,
) -> str:
    """Append one completed classification and return its unique record ID."""

    if input_type not in {"text", "image_caption"}:
        raise ValueError("input_type must be either 'text' or 'image_caption'.")

    path = initialize_database(database_path)
    record_id = str(uuid4())
    prediction_map = result.prediction_map()

    row: dict[str, object] = {
        "record_id": record_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_type": input_type,
        "source_name": source_name,
        "content": content,
        "overall_result": result.overall_result,
        "detected_labels": "; ".join(result.detected_labels),
        "token_count": result.token_count,
        "was_truncated": result.was_truncated,
    }

    for label in LABEL_COLUMNS:
        prediction = prediction_map[label]
        row[f"{label}_probability"] = round(prediction.probability, 8)
        row[f"{label}_threshold"] = round(prediction.threshold, 8)
        row[f"{label}_detected"] = prediction.detected

    with _DATABASE_LOCK:
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=DATABASE_COLUMNS)
            writer.writerow(row)

    return record_id


def load_records(database_path: Path | str = DATABASE_PATH) -> pd.DataFrame:
    """Return every stored record as a DataFrame, newest record first."""

    path = initialize_database(database_path)
    try:
        records = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=DATABASE_COLUMNS)

    missing_columns = [column for column in DATABASE_COLUMNS if column not in records]
    if missing_columns:
        raise ValueError(
            f"The CSV database is missing required columns: {missing_columns}"
        )

    if records.empty:
        return records

    records["timestamp_utc"] = pd.to_datetime(
        records["timestamp_utc"],
        utc=True,
        errors="coerce",
    )
    return records.sort_values("timestamp_utc", ascending=False).reset_index(drop=True)
