"""Lightweight input preparation shared by the application and tests.

Toxicity-bearing words, punctuation, capitalization, and spelling are intentionally
preserved. Heavy text cleaning would change the evidence the trained model needs.
"""

from __future__ import annotations

import re
import unicodedata

MAX_INPUT_CHARACTERS = 50_000


def prepare_text(text: str) -> str:
    """Validate text and normalize only invisible/whitespace differences.

    DistilBERT's tokenizer performs its own lowercasing and tokenization. This
    function therefore avoids stemming, stop-word removal, profanity removal,
    punctuation stripping, or other transformations that could change meaning.
    """

    if not isinstance(text, str):
        raise TypeError("The submitted content must be a string.")

    normalized = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if not normalized:
        raise ValueError("Please enter text containing at least one visible character.")

    if len(normalized) > MAX_INPUT_CHARACTERS:
        raise ValueError(
            f"The submitted text contains {len(normalized):,} characters. "
            f"The application limit is {MAX_INPUT_CHARACTERS:,}."
        )

    return normalized
