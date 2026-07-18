"""Evaluate the saved classifier on Jigsaw test.csv + test_labels.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from classifier import ToxicityClassifier
from config import LABEL_COLUMNS, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained DistilBERT-LoRA model on Jigsaw's scored test rows."
    )
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--test-labels-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "final_distilbert_lora" / "reevaluation_metrics.json",
    )
    return parser.parse_args()


def load_scored_test(test_csv: Path, labels_csv: Path) -> pd.DataFrame:
    test = pd.read_csv(test_csv)
    labels = pd.read_csv(labels_csv)

    required_test = {"id", "comment_text"}
    required_labels = {"id", *LABEL_COLUMNS}
    if not required_test.issubset(test.columns):
        raise ValueError(f"test.csv must contain {sorted(required_test)}")
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"test_labels.csv must contain {sorted(required_labels)}")

    # In the official Jigsaw files, -1 means that the row is not part of the
    # scored test set and must not be evaluated.
    scored = labels[(labels[LABEL_COLUMNS] != -1).all(axis=1)]
    merged = test[["id", "comment_text"]].merge(
        scored[["id", *LABEL_COLUMNS]],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    merged["comment_text"] = merged["comment_text"].fillna("").astype(str)
    return merged[merged["comment_text"].str.strip().ne("")].reset_index(drop=True)


def calculate_metrics(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    threshold_array: np.ndarray,
) -> dict[str, float]:
    predicted = (probabilities >= threshold_array).astype(np.int8)
    metrics = {
        "micro_f1": float(f1_score(true_labels, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, predicted, average="macro", zero_division=0)),
        "micro_precision": float(
            precision_score(true_labels, predicted, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(true_labels, predicted, average="micro", zero_division=0)
        ),
        "macro_roc_auc": float(
            roc_auc_score(true_labels, probabilities, average="macro")
        ),
    }

    for index, label in enumerate(LABEL_COLUMNS):
        metrics[f"{label}_f1"] = float(
            f1_score(true_labels[:, index], predicted[:, index], zero_division=0)
        )
    return metrics


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")

    dataframe = load_scored_test(args.test_csv, args.test_labels_csv)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise SystemExit("--max-rows must be positive.")
        dataframe = dataframe.head(args.max_rows).copy()

    print(f"Evaluating {len(dataframe):,} scored rows...")
    classifier = ToxicityClassifier()
    probabilities = classifier.predict_probabilities(
        dataframe["comment_text"].tolist(),
        batch_size=args.batch_size,
    )
    true_labels = dataframe[LABEL_COLUMNS].to_numpy(dtype=np.int8)
    thresholds = np.asarray(
        [classifier.thresholds[label] for label in LABEL_COLUMNS],
        dtype=np.float64,
    )
    metrics = calculate_metrics(true_labels, probabilities, thresholds)

    payload = {
        "rows": len(dataframe),
        "thresholds": classifier.thresholds,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
