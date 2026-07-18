r"""Fine-tune DistilBERT with LoRA for Jigsaw multi-label toxicity classification.

Training design
---------------
- Fine-tunes only on train.csv.
- Creates a deterministic multi-label-stratified validation split from train.csv.
- Uses train.csv only for training, validation, threshold tuning, and model selection.
- Evaluates test.csv + test_labels.csv only when --evaluate-official-test is explicitly supplied.
- Uses capped per-label positive-class weights for rare toxicity labels.
- Tunes one decision threshold per toxicity label on validation predictions.
- Saves the best LoRA adapter, tokenizer, thresholds, metrics, weights, and metadata.

Example
-------
python train_lora.py `
  --train-csv "D:\cellula\week1\Cellula_1week_Lina_Sameh_Mohamed_Elsharkawy\train.csv" `

# Add these only for the single final official-test run:
#   --evaluate-official-test `
#   --test-csv "D:\cellula\week1\Cellula_1week_Lina_Sameh_Mohamed_Elsharkawy\test.csv" `
#   --test-labels-csv "D:\cellula\week1\Cellula_1week_Lina_Sameh_Mohamed_Elsharkawy\test_labels.csv"
"""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import EvalPrediction


LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

MODEL_NAME = "distilbert-base-uncased"
SEED = 42


class WeightedTrainer(Trainer):
    """Trainer using per-label positive-class weights for multi-label BCE loss."""

    def __init__(
        self,
        *args: Any,
        pos_weight: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight.detach().clone().to(dtype=torch.float32)

        # We intentionally do not use num_items_in_batch in this custom loss.
        # This prevents Trainer from assuming that the model consumes that kwarg.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        del num_items_in_batch, kwargs

        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels").to(dtype=torch.float32)
        outputs = model(**model_inputs)
        logits = outputs.logits

        labels = labels.to(device=logits.device, dtype=logits.dtype)
        pos_weight = self.pos_weight.to(
            device=logits.device,
            dtype=logits.dtype,
        )

        loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss = loss_function(logits, labels)

        return (loss, outputs) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT-LoRA on the Jigsaw toxicity dataset."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        required=True,
        help="Path to Jigsaw train.csv.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help=(
            "Path to Jigsaw test.csv. Required only with "
            "--evaluate-official-test."
        ),
    )
    parser.add_argument(
        "--test-labels-csv",
        type=Path,
        default=None,
        help=(
            "Path to Jigsaw test_labels.csv. Required only with "
            "--evaluate-official-test."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "models" / "distilbert_lora",
        help="Directory for checkpoints, final adapter, thresholds, and metrics.",
    )
    parser.add_argument("--validation-size", type=float, default=0.10)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.10)
    parser.add_argument(
        "--lora-targets",
        nargs="+",
        default=["q_lin", "v_lin"],
        help=(
            "DistilBERT linear-module suffixes adapted by LoRA. "
            "Baseline: q_lin v_lin. Wider experiment: "
            "q_lin v_lin lin1 lin2."
        ),
    )
    parser.add_argument(
        "--use-rslora",
        action="store_true",
        help=(
            "Enable rank-stabilized LoRA. Use this only as a controlled "
            "experiment, normally with a higher rank such as 32."
        ),
    )
    parser.add_argument(
        "--evaluate-official-test",
        action="store_true",
        help=(
            "Evaluate once on test.csv + test_labels.csv. Leave this off "
            "during model selection and hyperparameter experiments."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-pos-weight",
        type=float,
        default=20.0,
        help=(
            "Maximum positive-class weight for any label. "
            "Weights are calculated as negatives/positives and then capped."
        ),
    )
    parser.add_argument(
        "--disable-class-weights",
        action="store_true",
        help="Use unweighted BCE loss for an ablation/comparison run.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU training. Without this flag, the script stops if CUDA is absent.",
    )
    parser.add_argument(
        "--quick-run",
        action="store_true",
        help="Use small stratified subsets to verify the pipeline before full training.",
    )
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_input_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"These input files were not found:\n{formatted}")


def validate_columns(df: pd.DataFrame, required: list[str], file_name: str) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{file_name} is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def normalize_for_deduplication(text: str) -> str:
    """Normalize only the duplicate-detection key, not the model input text."""
    return re.sub(r"\s+", " ", text).strip().lower()


def clean_training_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    validate_columns(df, ["id", "comment_text", *LABEL_COLUMNS], "train.csv")

    original_rows = len(df)
    cleaned = df[["id", "comment_text", *LABEL_COLUMNS]].copy()
    cleaned["comment_text"] = cleaned["comment_text"].fillna("").astype(str).str.strip()

    empty_rows = int((cleaned["comment_text"].str.len() == 0).sum())
    cleaned = cleaned[cleaned["comment_text"].str.len() > 0].copy()

    for label in LABEL_COLUMNS:
        cleaned[label] = pd.to_numeric(cleaned[label], errors="raise").astype(np.int8)
        invalid_values = set(cleaned[label].unique()) - {0, 1}
        if invalid_values:
            raise ValueError(
                f"Unexpected values in train.csv column '{label}': {invalid_values}"
            )

    cleaned["_dedup_key"] = cleaned["comment_text"].map(normalize_for_deduplication)
    duplicate_rows = int(cleaned.duplicated(subset=["_dedup_key"]).sum())

    conflicting_groups = 0
    if duplicate_rows:
        label_nunique = cleaned.groupby("_dedup_key")[LABEL_COLUMNS].nunique()
        conflicting_groups = int((label_nunique > 1).any(axis=1).sum())

        print(
            f"Found {duplicate_rows:,} duplicate/near-duplicate rows after "
            "case and whitespace normalization."
        )
        print(
            f"Label conflicts occurred in {conflicting_groups:,} duplicate groups. "
            "The consolidated row keeps the maximum value for each label."
        )

        aggregation: dict[str, Any] = {
            "id": "first",
            "comment_text": "first",
        }
        aggregation.update({label: "max" for label in LABEL_COLUMNS})

        cleaned = (
            cleaned.groupby("_dedup_key", as_index=False, sort=False)
            .agg(aggregation)
            [["id", "comment_text", *LABEL_COLUMNS]]
        )
    else:
        cleaned = cleaned[["id", "comment_text", *LABEL_COLUMNS]]

    cleaned = cleaned.reset_index(drop=True)

    cleaning_stats = {
        "original_rows": original_rows,
        "empty_rows_removed": empty_rows,
        "duplicate_rows_collapsed": duplicate_rows,
        "duplicate_groups_with_label_conflicts": conflicting_groups,
        "final_rows": len(cleaned),
        "deduplication_key": "lowercase + stripped/collapsed whitespace",
        "duplicate_label_policy": (
            "Preserve the first original text and use the maximum value per "
            "toxicity label within each normalized duplicate group."
        ),
    }
    return cleaned, cleaning_stats


def load_official_test(test_csv: Path, test_labels_csv: Path) -> pd.DataFrame:
    test_df = pd.read_csv(test_csv)
    labels_df = pd.read_csv(test_labels_csv)

    validate_columns(test_df, ["id", "comment_text"], "test.csv")
    validate_columns(labels_df, ["id", *LABEL_COLUMNS], "test_labels.csv")

    # Kaggle uses -1 for rows that were excluded from the scored test set.
    scored_mask = (labels_df[LABEL_COLUMNS] != -1).all(axis=1)
    scored_labels = labels_df.loc[scored_mask, ["id", *LABEL_COLUMNS]].copy()

    merged = test_df[["id", "comment_text"]].merge(
        scored_labels,
        on="id",
        how="inner",
        validate="one_to_one",
    )
    merged["comment_text"] = (
        merged["comment_text"].fillna("").astype(str).str.strip()
    )
    merged = merged[merged["comment_text"].str.len() > 0].reset_index(drop=True)

    for label in LABEL_COLUMNS:
        merged[label] = merged[label].astype(np.int8)

    return merged


def print_dataset_summary(name: str, df: pd.DataFrame) -> None:
    print(f"\n{name}: {len(df):,} rows")
    label_counts = df[LABEL_COLUMNS].sum().astype(int)
    label_rates = (label_counts / len(df) * 100).round(3)

    summary = pd.DataFrame(
        {
            "positive_count": label_counts,
            "positive_percent": label_rates,
        }
    )
    print(summary.to_string())


def multilabel_split(
    df: pd.DataFrame,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < validation_size < 1:
        raise ValueError("--validation-size must be between 0 and 1.")

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=seed,
    )
    labels = df[LABEL_COLUMNS].to_numpy(dtype=np.int8)
    train_indices, validation_indices = next(splitter.split(df, labels))

    return (
        df.iloc[train_indices].reset_index(drop=True),
        df.iloc[validation_indices].reset_index(drop=True),
    )


def stratified_quick_subset(
    df: pd.DataFrame,
    subset_size: int,
    seed: int,
) -> pd.DataFrame:
    if len(df) <= subset_size:
        return df.reset_index(drop=True)

    # iterative-stratification historically used the string sentinel
    # test_size="default". Newer scikit-learn releases reject that sentinel
    # during split validation when only train_size is supplied. Set both sizes
    # explicitly so this quick-run helper remains version-compatible.
    remainder_size = len(df) - subset_size
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        train_size=subset_size,
        test_size=remainder_size,
        random_state=seed,
    )
    labels = df[LABEL_COLUMNS].to_numpy(dtype=np.int8)
    subset_indices, _ = next(splitter.split(df, labels))

    actual_size = len(subset_indices)
    if actual_size != subset_size:
        print(
            f"NOTE: Multi-label stratification returned {actual_size:,} rows "
            f"instead of the requested {subset_size:,}. A small difference "
            "is acceptable because preserving rare-label proportions takes "
            "priority in this smoke test."
        )

    return df.iloc[subset_indices].reset_index(drop=True)


def compute_pos_weight(
    training_df: pd.DataFrame,
    max_pos_weight: float,
    disabled: bool,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if max_pos_weight < 1.0:
        raise ValueError("--max-pos-weight must be at least 1.0.")

    positives = training_df[LABEL_COLUMNS].sum().to_numpy(dtype=np.float64)
    negatives = len(training_df) - positives
    raw_weights = negatives / np.maximum(positives, 1.0)

    if disabled:
        applied_weights = np.ones_like(raw_weights, dtype=np.float64)
    else:
        applied_weights = np.clip(raw_weights, 1.0, max_pos_weight)

    details: dict[str, Any] = {
        "enabled": not disabled,
        "formula": "negative_count / positive_count",
        "minimum_weight": 1.0,
        "maximum_weight_cap": max_pos_weight,
        "labels": {},
    }

    for index, label in enumerate(LABEL_COLUMNS):
        details["labels"][label] = {
            "positive_count": int(positives[index]),
            "negative_count": int(negatives[index]),
            "raw_pos_weight": float(raw_weights[index]),
            "applied_pos_weight": float(applied_weights[index]),
        }

    tensor = torch.tensor(applied_weights, dtype=torch.float32)

    print("\nPositive-class weights:")
    printable = pd.DataFrame(
        {
            "positive_count": positives.astype(int),
            "negative_count": negatives.astype(int),
            "raw_weight": raw_weights.round(4),
            "applied_weight": applied_weights.round(4),
        },
        index=LABEL_COLUMNS,
    )
    print(printable.to_string())

    return tensor, details


def calculate_truncation_stats(
    name: str,
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    batch_size: int = 1024,
) -> dict[str, Any]:
    if max_length <= 0:
        raise ValueError("--max-length must be positive.")

    lengths: list[int] = []
    texts = df["comment_text"].astype(str).tolist()

    original_model_max_length = tokenizer.model_max_length
    tokenizer.model_max_length = 10**9

    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_length=True,
            )
            batch_lengths = encoded["length"]
            lengths.extend(int(length) for length in batch_lengths)
    finally:
        tokenizer.model_max_length = original_model_max_length

    length_array = np.asarray(lengths, dtype=np.int32)
    truncated_count = int((length_array > max_length).sum())
    truncated_percent = float(truncated_count / len(length_array) * 100)

    stats = {
        "rows": len(length_array),
        "max_length_setting": max_length,
        "rows_exceeding_max_length": truncated_count,
        "percent_exceeding_max_length": truncated_percent,
        "median_tokens": float(np.median(length_array)),
        "p95_tokens": float(np.percentile(length_array, 95)),
        "maximum_tokens": int(length_array.max()),
    }

    print(
        f"\n{name} truncation analysis: "
        f"{truncated_count:,}/{len(length_array):,} comments "
        f"({truncated_percent:.2f}%) exceed {max_length} tokens."
    )
    print(
        f"Token lengths — median: {stats['median_tokens']:.0f}, "
        f"p95: {stats['p95_tokens']:.0f}, "
        f"maximum: {stats['maximum_tokens']:,}"
    )

    return stats


def dataframe_to_hf_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
) -> Dataset:
    working = df[["comment_text", *LABEL_COLUMNS]].copy()
    working["labels"] = working[LABEL_COLUMNS].astype(np.float32).values.tolist()
    working = working[["comment_text", "labels"]]

    dataset = Dataset.from_pandas(working, preserve_index=False)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["comment_text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        desc="Tokenizing",
    )
    return tokenized.remove_columns(["comment_text"])


def sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def unwrap_logits(predictions: Any) -> np.ndarray:
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions)


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: float | np.ndarray,
) -> dict[str, float]:
    labels = np.asarray(labels).astype(np.int8)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= thresholds).astype(np.int8)

    metrics: dict[str, float] = {
        "micro_f1": float(
            f1_score(labels, predictions, average="micro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "micro_precision": float(
            precision_score(labels, predictions, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(labels, predictions, average="micro", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
    }

    try:
        metrics["macro_roc_auc"] = float(
            roc_auc_score(labels, probabilities, average="macro")
        )
    except ValueError:
        metrics["macro_roc_auc"] = float("nan")

    for index, label in enumerate(LABEL_COLUMNS):
        true_label = labels[:, index]
        predicted_label = predictions[:, index]

        metrics[f"{label}_precision"] = float(
            precision_score(true_label, predicted_label, zero_division=0)
        )
        metrics[f"{label}_recall"] = float(
            recall_score(true_label, predicted_label, zero_division=0)
        )
        metrics[f"{label}_f1"] = float(
            f1_score(true_label, predicted_label, zero_division=0)
        )

        try:
            metrics[f"{label}_roc_auc"] = float(
                roc_auc_score(true_label, probabilities[:, index])
            )
        except ValueError:
            metrics[f"{label}_roc_auc"] = float("nan")

    true_overall = labels.any(axis=1).astype(np.int8)
    predicted_overall = predictions.any(axis=1).astype(np.int8)
    metrics["overall_binary_precision"] = float(
        precision_score(true_overall, predicted_overall, zero_division=0)
    )
    metrics["overall_binary_recall"] = float(
        recall_score(true_overall, predicted_overall, zero_division=0)
    )
    metrics["overall_binary_f1"] = float(
        f1_score(true_overall, predicted_overall, zero_division=0)
    )

    return metrics


def compute_metrics(eval_prediction: EvalPrediction) -> dict[str, float]:
    logits = unwrap_logits(eval_prediction.predictions)
    probabilities = sigmoid(logits)
    return calculate_metrics(
        labels=np.asarray(eval_prediction.label_ids),
        probabilities=probabilities,
        thresholds=0.5,
    )


def tune_thresholds(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    candidates = np.arange(0.05, 0.951, 0.01)
    best_thresholds: dict[str, float] = {}

    for index, label in enumerate(LABEL_COLUMNS):
        best_threshold = 0.5
        best_f1 = -1.0

        for threshold in candidates:
            predicted = (probabilities[:, index] >= threshold).astype(np.int8)
            score = f1_score(
                labels[:, index],
                predicted,
                zero_division=0,
            )
            if score > best_f1:
                best_f1 = float(score)
                best_threshold = float(threshold)

        best_thresholds[label] = round(best_threshold, 2)
        print(
            f"Best validation threshold for {label:15s}: "
            f"{best_threshold:.2f} (F1={best_f1:.4f})"
        )

    return best_thresholds


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, np.ndarray):
            return [convert(item) for item in value.tolist()]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return value

    with path.open("w", encoding="utf-8") as handle:
        json.dump(convert(payload), handle, indent=2, ensure_ascii=False)


def create_training_arguments(args: argparse.Namespace) -> TrainingArguments:
    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16)

    kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 100,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "report_to": [],
        "seed": SEED,
        "data_seed": SEED,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "tf32": use_cuda,
        "dataloader_num_workers": args.num_workers,
        "dataloader_pin_memory": use_cuda,
        "remove_unused_columns": True,
    }

    signature = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in signature:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def create_trainer(
    model: Any,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    tokenizer: Any,
    data_collator: Any,
    pos_weight: torch.Tensor,
) -> WeightedTrainer:
    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
        "pos_weight": pos_weight,
    }

    trainer_signature = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_signature:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer

    return WeightedTrainer(**kwargs)


def main() -> None:
    args = parse_args()

    verify_input_files(args.train_csv)

    if args.evaluate_official_test:
        if args.test_csv is None or args.test_labels_csv is None:
            raise SystemExit(
                "--evaluate-official-test requires both --test-csv and "
                "--test-labels-csv."
            )
        verify_input_files(args.test_csv, args.test_labels_csv)
    elif args.test_csv is not None or args.test_labels_csv is not None:
        print(
            "NOTE: Test paths were supplied, but the official test set will "
            "not be loaded because --evaluate-official-test was not supplied."
        )

    if len(set(args.lora_targets)) != len(args.lora_targets):
        raise SystemExit("--lora-targets contains duplicate module names.")

    set_all_seeds(SEED)

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "CUDA is not available. The run has been stopped to avoid accidental "
            "CPU training. Fix the PyTorch/CUDA installation, or pass --allow-cpu "
            "only when CPU execution is intentional."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir = args.output_dir / "final_adapter"

    print("=" * 78)
    print("DistilBERT + LoRA multi-label toxicity fine-tuning")
    print("=" * 78)
    print(f"Python:       {sys.version.split()[0]}")
    print(f"Platform:     {platform.platform()}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"CUDA usable:  {torch.cuda.is_available()}")
    print(f"CUDA runtime: {torch.version.cuda}")

    if torch.cuda.is_available():
        print(f"GPU:          {torch.cuda.get_device_name(0)}")
        print(f"BF16:         {torch.cuda.is_bf16_supported()}")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        print("Device:       CPU (--allow-cpu was explicitly provided)")

    print("\nLoading training CSV...")
    full_train, cleaning_stats = clean_training_data(pd.read_csv(args.train_csv))
    official_test: pd.DataFrame | None = None

    if args.evaluate_official_test:
        print("Loading the official scored test set for the final evaluation...")
        official_test = load_official_test(args.test_csv, args.test_labels_csv)

    training_df, validation_df = multilabel_split(
        full_train,
        validation_size=args.validation_size,
        seed=SEED,
    )

    if args.quick_run:
        print("\nQUICK RUN enabled: using small stratified subsets.")
        training_df = stratified_quick_subset(training_df, 8_000, SEED)
        validation_df = stratified_quick_subset(validation_df, 2_000, SEED)
        if official_test is not None:
            official_test = stratified_quick_subset(official_test, 2_000, SEED)

    print_dataset_summary("Training split", training_df)
    print_dataset_summary("Validation split", validation_df)
    if official_test is not None:
        print_dataset_summary("Official scored test set", official_test)

    pos_weight, pos_weight_details = compute_pos_weight(
        training_df=training_df,
        max_pos_weight=args.max_pos_weight,
        disabled=args.disable_class_weights,
    )

    id2label = {index: label for index, label in enumerate(LABEL_COLUMNS)}
    label2id = {label: index for index, label in id2label.items()}

    print(f"\nLoading tokenizer and base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    truncation_stats = {
        "training": calculate_truncation_stats(
            "Training split",
            training_df,
            tokenizer,
            args.max_length,
        ),
        "validation": calculate_truncation_stats(
            "Validation split",
            validation_df,
            tokenizer,
            args.max_length,
        ),
    }
    if official_test is not None:
        truncation_stats["official_test"] = calculate_truncation_stats(
            "Official scored test set",
            official_test,
            tokenizer,
            args.max_length,
        )

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_COLUMNS),
        id2label=id2label,
        label2id=label2id,
        problem_type="multi_label_classification",
    )

    available_module_names = [
        name for name, _ in base_model.named_modules()
    ]
    matched_targets: dict[str, list[str]] = {
        target: [
            name
            for name in available_module_names
            if name.endswith(target)
        ]
        for target in args.lora_targets
    }
    missing_targets = [
        target for target, names in matched_targets.items() if not names
    ]
    if missing_targets:
        raise RuntimeError(
            "The following requested LoRA target modules were not found in "
            f"DistilBERT: {missing_targets}. Do not continue."
        )

    print("\nVerified LoRA target modules:")
    for target, names in matched_targets.items():
        print(f"  {target:10s}: {len(names)} matching modules")

    lora_kwargs: dict[str, Any] = {
        "task_type": TaskType.SEQ_CLS,
        "inference_mode": False,
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.lora_targets,
        "modules_to_save": ["pre_classifier", "classifier"],
        "bias": "none",
    }

    lora_signature = inspect.signature(LoraConfig.__init__).parameters
    if args.use_rslora:
        if "use_rslora" not in lora_signature:
            raise RuntimeError(
                "Your installed PEFT version does not support use_rslora. "
                "Upgrade PEFT or run without --use-rslora."
            )
        lora_kwargs["use_rslora"] = True

    lora_config = LoraConfig(**lora_kwargs)
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    print("\nPreparing tokenized datasets...")
    train_dataset = dataframe_to_hf_dataset(
        training_df,
        tokenizer,
        args.max_length,
    )
    validation_dataset = dataframe_to_hf_dataset(
        validation_df,
        tokenizer,
        args.max_length,
    )
    test_dataset: Dataset | None = None
    if official_test is not None:
        test_dataset = dataframe_to_hf_dataset(
            official_test,
            tokenizer,
            args.max_length,
        )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )
    training_args = create_training_arguments(args)
    trainer = create_trainer(
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        pos_weight=pos_weight,
    )

    run_metadata = {
        "base_model": MODEL_NAME,
        "labels": LABEL_COLUMNS,
        "id2label": id2label,
        "label2id": label2id,
        "seed": SEED,
        "train_rows": len(training_df),
        "validation_rows": len(validation_df),
        "official_test_rows": len(official_test) if official_test is not None else None,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_targets": args.lora_targets,
        "use_rslora": args.use_rslora,
        "evaluate_official_test": args.evaluate_official_test,
        "class_weighting": pos_weight_details,
        "data_cleaning": cleaning_stats,
        "truncation_analysis": truncation_stats,
        "quick_run": args.quick_run,
        "train_csv": args.train_csv,
        "test_csv": args.test_csv if args.evaluate_official_test else None,
        "test_labels_csv": (
            args.test_labels_csv if args.evaluate_official_test else None
        ),
    }
    save_json(args.output_dir / "run_metadata.json", run_metadata)
    save_json(args.output_dir / "class_weights.json", pos_weight_details)

    print("\nStarting training...")
    train_result = trainer.train()
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(final_model_dir)
    trainer.save_state()

    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    print("\nGenerating validation predictions for threshold calibration...")
    validation_output = trainer.predict(validation_dataset)
    validation_logits = unwrap_logits(validation_output.predictions)
    validation_probabilities = sigmoid(validation_logits)
    validation_labels = np.asarray(validation_output.label_ids).astype(np.int8)

    thresholds = tune_thresholds(
        validation_labels,
        validation_probabilities,
    )
    save_json(args.output_dir / "thresholds.json", thresholds)

    threshold_array = np.array(
        [thresholds[label] for label in LABEL_COLUMNS],
        dtype=np.float32,
    )
    validation_default_metrics = calculate_metrics(
        validation_labels,
        validation_probabilities,
        thresholds=0.5,
    )
    validation_calibrated_metrics = calculate_metrics(
        validation_labels,
        validation_probabilities,
        threshold_array,
    )
    validation_metrics = {
        "default_threshold_0.5": validation_default_metrics,
        "validation_calibrated_thresholds": validation_calibrated_metrics,
    }
    save_json(
        args.output_dir / "validation_metrics.json",
        validation_metrics,
    )

    print("\nValidation summary with calibrated thresholds:")
    for metric_name in [
        "micro_f1",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_roc_auc",
        "overall_binary_f1",
    ]:
        value = validation_calibrated_metrics.get(metric_name)
        print(f"  {metric_name:20s}: {value:.4f}")

    if official_test is None or test_dataset is None:
        print("\nTraining and validation are complete.")
        print("The official test set was intentionally NOT evaluated.")
        print(
            "Choose the final configuration using validation_metrics.json. "
            "Then run that one configuration with --evaluate-official-test."
        )
        print(f"Final LoRA adapter: {final_model_dir}")
        print(f"Class weights:      {args.output_dir / 'class_weights.json'}")
        print(f"Thresholds:         {args.output_dir / 'thresholds.json'}")
        print(f"Validation metrics: {args.output_dir / 'validation_metrics.json'}")
        return

    print("\nEvaluating once on the untouched official scored test set...")
    test_output = trainer.predict(test_dataset)
    test_logits = unwrap_logits(test_output.predictions)
    test_probabilities = sigmoid(test_logits)
    test_labels = np.asarray(test_output.label_ids).astype(np.int8)

    test_metrics_default = calculate_metrics(
        test_labels,
        test_probabilities,
        thresholds=0.5,
    )
    test_metrics_calibrated = calculate_metrics(
        test_labels,
        test_probabilities,
        thresholds=threshold_array,
    )

    final_metrics = {
        "default_threshold_0.5": test_metrics_default,
        "validation_calibrated_thresholds": test_metrics_calibrated,
    }
    save_json(args.output_dir / "official_test_metrics.json", final_metrics)

    print("\nTraining complete.")
    print(f"Final LoRA adapter: {final_model_dir}")
    print(f"Class weights:      {args.output_dir / 'class_weights.json'}")
    print(f"Thresholds:         {args.output_dir / 'thresholds.json'}")
    print(f"Validation metrics: {args.output_dir / 'validation_metrics.json'}")
    print(f"Test metrics:       {args.output_dir / 'official_test_metrics.json'}")
    print("\nCalibrated official-test summary:")
    for metric_name in [
        "micro_f1",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_roc_auc",
        "overall_binary_f1",
    ]:
        value = test_metrics_calibrated.get(metric_name)
        print(f"  {metric_name:20s}: {value:.4f}")


if __name__ == "__main__":
    main()
