import pytest

from preprocessing import prepare_text


def test_prepare_text_collapses_whitespace_without_removing_words():
    assert prepare_text("  You\n are\tawful!  ") == "You are awful!"


def test_prepare_text_rejects_empty_content():
    with pytest.raises(ValueError):
        prepare_text("   \n\t ")
