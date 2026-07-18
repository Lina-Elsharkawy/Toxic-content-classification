"""Inference for the fine-tuned DistilBERT LoRA toxicity classifier."""

from __future__ import annotations

import inspect
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    ADAPTER_DIR,
    BASE_MODEL_NAME,
    LABEL_COLUMNS,
    LABEL_DISPLAY_NAMES,
    MAX_LENGTH,
    RUN_METADATA_PATH,
    THRESHOLDS_PATH,
)
from preprocessing import prepare_text


@dataclass(frozen=True)
class LabelPrediction:
    """Prediction details for one Jigsaw toxicity label."""

    label: str
    display_name: str
    probability: float
    threshold: float
    detected: bool


@dataclass(frozen=True)
class ClassificationResult:
    """Complete result returned for one text or generated image caption."""

    text: str
    is_toxic: bool
    overall_result: str
    detected_labels: tuple[str, ...]
    predictions: tuple[LabelPrediction, ...]
    token_count: int
    was_truncated: bool
    device: str
    base_model: str

    def prediction_map(self) -> dict[str, LabelPrediction]:
        return {prediction.label: prediction for prediction in self.predictions}


class ToxicityClassifier:
    """Load the base DistilBERT model and attach the trained LoRA adapter.

    LoRA stores small learned adapter matrices rather than another complete copy
    of DistilBERT. Inference therefore requires both the original base model and
    the local trained adapter directory.
    """

    def __init__(
        self,
        adapter_dir: Path | str = ADAPTER_DIR,
        thresholds_path: Path | str = THRESHOLDS_PATH,
        metadata_path: Path | str = RUN_METADATA_PATH,
        device: str | None = None,
    ) -> None:
        self.adapter_dir = Path(adapter_dir)
        self.thresholds_path = Path(thresholds_path)
        self.metadata_path = Path(metadata_path)
        self._inference_lock = threading.Lock()

        self._validate_local_files()
        self.metadata = self._load_json(self.metadata_path)
        self.labels = self._load_label_order()
        self.thresholds = self._load_thresholds()
        self.max_length = int(self.metadata.get("max_length", MAX_LENGTH))
        self.base_model_name = str(
            self.metadata.get("base_model", BASE_MODEL_NAME)
        )
        self.device = self._resolve_device(device)

        id2label = {index: label for index, label in enumerate(self.labels)}
        label2id = {label: index for index, label in id2label.items()}

        # The tokenizer was saved with the adapter. Loading it locally guarantees
        # that inference uses the same tokenization settings as training.
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.adapter_dir),
            use_fast=True,
        )

        # The base classifier must be created with six output neurons before the
        # adapter is attached. The adapter package also contains the trained
        # pre-classifier and classifier head saved by modules_to_save.
        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=len(self.labels),
            id2label=id2label,
            label2id=label2id,
            problem_type="multi_label_classification",
        )

        # Some saved tokenizer configurations include token_type_ids even though
        # DistilBERT does not accept that argument. Record the actual forward
        # parameters of the base model and pass only supported tensors. This is
        # safer than hard-coding one field and also protects the app from future
        # tokenizer metadata differences.
        self.accepted_model_inputs = self._accepted_forward_inputs(base_model)

        self.model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_dir),
            is_trainable=False,
        )
        self.model.to(self.device)
        self.model.eval()


    @staticmethod
    def _accepted_forward_inputs(model: torch.nn.Module) -> set[str]:
        """Return keyword inputs explicitly accepted by the base model."""

        parameters = inspect.signature(model.forward).parameters
        return {
            name
            for name, parameter in parameters.items()
            if name != "self"
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        }

    @staticmethod
    def _filter_model_inputs(
        encoded: dict[str, torch.Tensor],
        accepted_inputs: set[str],
    ) -> dict[str, torch.Tensor]:
        """Drop tokenizer outputs unsupported by the selected base model."""

        filtered = {
            name: tensor
            for name, tensor in encoded.items()
            if name in accepted_inputs
        }
        if "input_ids" not in filtered and "inputs_embeds" not in filtered:
            raise RuntimeError(
                "Tokenizer output did not contain a usable DistilBERT input."
            )
        return filtered

    @staticmethod
    def _load_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected a JSON object in {path}.")
        return payload

    def _validate_local_files(self) -> None:
        required = [
            self.adapter_dir / "adapter_config.json",
            self.adapter_dir / "adapter_model.safetensors",
            self.adapter_dir / "tokenizer.json",
            self.thresholds_path,
            self.metadata_path,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "The trained LoRA model package is incomplete. Missing files:\n"
                f"{formatted}\n\n"
                "Extract final_distilbert_lora into "
                "models/final_distilbert_lora inside the project folder."
            )

    def _load_label_order(self) -> list[str]:
        labels = self.metadata.get("labels", LABEL_COLUMNS)
        if not isinstance(labels, list) or labels != LABEL_COLUMNS:
            raise ValueError(
                "The model metadata label order does not match the application's "
                f"required Jigsaw order: {LABEL_COLUMNS}. Found: {labels}"
            )
        return list(labels)

    def _load_thresholds(self) -> dict[str, float]:
        payload = self._load_json(self.thresholds_path)
        if set(payload) != set(LABEL_COLUMNS):
            raise ValueError(
                "thresholds.json must contain exactly these labels: "
                f"{LABEL_COLUMNS}. Found: {list(payload)}"
            )

        thresholds = {label: float(payload[label]) for label in LABEL_COLUMNS}
        invalid = {
            label: value
            for label, value in thresholds.items()
            if not 0.0 < value < 1.0
        }
        if invalid:
            raise ValueError(f"Invalid threshold values: {invalid}")
        return thresholds

    @staticmethod
    def _resolve_device(requested: str | None) -> torch.device:
        if requested:
            normalized = requested.lower().strip()
            if normalized.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested, but PyTorch cannot access it.")
            if normalized == "mps" and not (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ):
                raise RuntimeError("MPS was requested, but it is not available.")
            return torch.device(normalized)

        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _probabilities_for_batch(self, texts: Sequence[str]) -> np.ndarray:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        encoded = self._filter_model_inputs(encoded, self.accepted_model_inputs)

        # A Streamlit resource can be shared between sessions. The lock prevents
        # two sessions from entering the same model forward pass simultaneously.
        with self._inference_lock, torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = torch.sigmoid(logits)

        return probabilities.detach().cpu().numpy().astype(np.float64)

    def predict_probabilities(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return an N x 6 probability matrix for evaluation or bulk inference."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        prepared = [prepare_text(text) for text in texts]
        if not prepared:
            return np.empty((0, len(self.labels)), dtype=np.float64)

        batches: list[np.ndarray] = []
        for start in range(0, len(prepared), batch_size):
            batches.append(
                self._probabilities_for_batch(prepared[start : start + batch_size])
            )
        return np.vstack(batches)

    def classify(self, text: str) -> ClassificationResult:
        """Classify one text using the validation-calibrated label thresholds."""

        prepared_text = prepare_text(text)
        token_ids = self.tokenizer(
            prepared_text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
        token_count = len(token_ids)

        probabilities = self._probabilities_for_batch([prepared_text])[0]
        predictions: list[LabelPrediction] = []

        for index, label in enumerate(self.labels):
            probability = float(probabilities[index])
            threshold = self.thresholds[label]
            predictions.append(
                LabelPrediction(
                    label=label,
                    display_name=LABEL_DISPLAY_NAMES[label],
                    probability=probability,
                    threshold=threshold,
                    detected=probability >= threshold,
                )
            )

        detected_labels = tuple(
            prediction.label for prediction in predictions if prediction.detected
        )
        is_toxic = bool(detected_labels)

        return ClassificationResult(
            text=prepared_text,
            is_toxic=is_toxic,
            overall_result="TOXIC" if is_toxic else "NON-TOXIC",
            detected_labels=detected_labels,
            predictions=tuple(predictions),
            token_count=token_count,
            was_truncated=token_count > self.max_length,
            device=str(self.device),
            base_model=self.base_model_name,
        )
