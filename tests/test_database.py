from dataclasses import dataclass

from config import LABEL_COLUMNS
from database import load_records, save_classification


@dataclass(frozen=True)
class FakePrediction:
    label: str
    probability: float
    threshold: float
    detected: bool


class FakeResult:
    overall_result = "TOXIC"
    detected_labels = ("toxic",)
    token_count = 4
    was_truncated = False

    def prediction_map(self):
        return {
            label: FakePrediction(
                label=label,
                probability=0.9 if label == "toxic" else 0.1,
                threshold=0.85,
                detected=label == "toxic",
            )
            for label in LABEL_COLUMNS
        }


def test_save_and_load_record(tmp_path):
    database_path = tmp_path / "records.csv"
    save_classification(
        input_type="text",
        content="test content",
        result=FakeResult(),
        database_path=database_path,
    )
    records = load_records(database_path)
    assert len(records) == 1
    assert records.loc[0, "content"] == "test content"
    assert records.loc[0, "overall_result"] == "TOXIC"
